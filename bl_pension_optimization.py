#!/usr/bin/env python3
"""
End-to-end pension portfolio optimization example:
1) Black-Litterman posterior return estimation.
2) Strategic allocation under pension-specific constraints.
3) Optimal execution schedule for post-allocation trades.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, minimize
import warnings
from instruments import build_demo_portfolio
from black_litterman import (
    BlackLittermanConfig,
    BlackLittermanEngine,
    ConfidenceRegime,
    LinearView,
    run_confidence_sensitivity,
    run_regime_sensitivity,
    run_tau_sensitivity,
)


np.set_printoptions(precision=6, suppress=True)
warnings.filterwarnings(
    "ignore",
    message="Values in x were outside bounds during a minimize step, clipping to bounds",
    category=RuntimeWarning,
)


@dataclass
class UniverseData:
    """Container for asset universe inputs."""

    assets: List[str]
    asset_class: List[str]
    covariance: np.ndarray
    market_weights: np.ndarray
    benchmark_weights: np.ndarray
    current_weights: np.ndarray
    durations: np.ndarray
    liability_hedge_beta: np.ndarray
    lower_bounds: np.ndarray
    upper_bounds: np.ndarray


@dataclass
class PensionConstraints:
    """High-level pension policy constraints."""

    required_return: float
    stock_min: float
    stock_max: float
    bond_min: float
    bond_max: float
    swap_min: float
    swap_max: float
    max_turnover: float
    tracking_error_limit: float
    min_liability_hedge_ratio: float
    min_duration: float
    max_duration: float
    gross_leverage_limit: float


@dataclass
class ObjectiveWeights:
    """Penalty weights in the allocation objective."""

    risk: float
    tracking_error: float
    turnover: float
    liability_duration: float


@dataclass
class ExecutionInputs:
    """Inputs for Almgren-Chriss-style execution."""

    nav: float
    periods: int
    participation_limit: float
    risk_aversion: float
    spread_bps: Dict[str, float]
    temp_impact_coeff: Dict[str, float]
    transient_impact_coeff: Dict[str, float]
    daily_notional_volume: Dict[str, float]
    daily_volatility: Dict[str, float]
    volume_curve: np.ndarray
    smoothness_penalty: float
    min_trade_size: float = 1_000.0
    auto_horizon_extension: bool = True
    max_solver_iter: int = 1200


@dataclass
class ExecutionRunResult:
    """Container for execution optimizer outputs."""

    schedules: Dict[str, pd.DataFrame]
    asset_summary: pd.DataFrame
    horizon_days: int
    solver_status: str
    objective_value: float
    used_fallback: bool


def validate_universe(data: UniverseData) -> None:
    """Validate dimensions and basic assumptions."""
    n = len(data.assets)
    arrays_1d = [
        data.market_weights,
        data.benchmark_weights,
        data.current_weights,
        data.durations,
        data.liability_hedge_beta,
        data.lower_bounds,
        data.upper_bounds,
    ]
    if data.covariance.shape != (n, n):
        raise ValueError("Covariance matrix shape mismatch.")
    for arr in arrays_1d:
        if arr.shape != (n,):
            raise ValueError("One or more 1D input vectors have invalid shape.")
    if len(data.asset_class) != n:
        raise ValueError("Asset class length mismatch.")
    if np.any(data.lower_bounds > data.upper_bounds):
        raise ValueError("Lower bounds must be <= upper bounds.")


def class_exposure_indices(asset_class: Iterable[str]) -> Dict[str, np.ndarray]:
    """Map asset class to index array."""
    cls = np.array(list(asset_class))
    return {
        "stock": np.where(cls == "stock")[0],
        "bond": np.where(cls == "bond")[0],
        "swap": np.where(cls == "swap")[0],
    }


def pension_allocation_objective(
    w: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    benchmark_weights: np.ndarray,
    current_weights: np.ndarray,
    durations: np.ndarray,
    liability_duration_target: float,
    obj_weights: ObjectiveWeights,
) -> float:
    """
    Penalized utility objective for pension allocation.

    The objective is minimized and combines:
    - Mean-variance utility (negative return + risk penalty).
    - Tracking-error penalty vs benchmark.
    - Turnover penalty vs current holdings.
    - Liability-duration mismatch penalty.
    """
    expected_return_term = -w @ mu
    risk_term = obj_weights.risk * (w @ sigma @ w)
    te_diff = w - benchmark_weights
    tracking_error_term = obj_weights.tracking_error * (te_diff @ sigma @ te_diff)
    turnover = w - current_weights
    turnover_term = obj_weights.turnover * (turnover @ turnover)
    duration_gap = w @ durations - liability_duration_target
    duration_term = obj_weights.liability_duration * (duration_gap**2)
    return expected_return_term + risk_term + tracking_error_term + turnover_term + duration_term


def solve_pension_allocation(
    universe: UniverseData,
    posterior_mean: np.ndarray,
    posterior_covariance: np.ndarray,
    pension_c: PensionConstraints,
    obj_weights: ObjectiveWeights,
    liability_duration_target: float,
) -> np.ndarray:
    """Solve allocation with pension policy constraints using SLSQP."""
    n = len(universe.assets)
    idx = class_exposure_indices(universe.asset_class)

    def wsum(x: np.ndarray) -> float:
        return float(np.sum(x))

    def expected_ret(x: np.ndarray) -> float:
        return float(x @ posterior_mean)

    def tracking_error_variance(x: np.ndarray) -> float:
        d = x - universe.benchmark_weights
        return float(d @ posterior_covariance @ d)

    def turnover_abs(x: np.ndarray) -> float:
        return float(np.sum(np.abs(x - universe.current_weights)))

    def hedge_ratio(x: np.ndarray) -> float:
        return float(x @ universe.liability_hedge_beta)

    def duration(x: np.ndarray) -> float:
        return float(x @ universe.durations)

    def gross_leverage(x: np.ndarray) -> float:
        return float(np.sum(np.abs(x)))

    def stock_exposure(x: np.ndarray) -> float:
        return float(np.sum(x[idx["stock"]]))

    def bond_exposure(x: np.ndarray) -> float:
        return float(np.sum(x[idx["bond"]]))

    def swap_exposure(x: np.ndarray) -> float:
        return float(np.sum(x[idx["swap"]]))

    constraints_common = [
        {"type": "eq", "fun": lambda x: wsum(x) - 1.0},
        {
            "type": "ineq",
            "fun": lambda x: pension_c.tracking_error_limit**2 - tracking_error_variance(x),
        },
        {"type": "ineq", "fun": lambda x: pension_c.max_turnover - turnover_abs(x)},
        {
            "type": "ineq",
            "fun": lambda x: hedge_ratio(x) - pension_c.min_liability_hedge_ratio,
        },
        {"type": "ineq", "fun": lambda x: duration(x) - pension_c.min_duration},
        {"type": "ineq", "fun": lambda x: pension_c.max_duration - duration(x)},
        {"type": "ineq", "fun": lambda x: pension_c.gross_leverage_limit - gross_leverage(x)},
        {"type": "ineq", "fun": lambda x: stock_exposure(x) - pension_c.stock_min},
        {"type": "ineq", "fun": lambda x: pension_c.stock_max - stock_exposure(x)},
        {"type": "ineq", "fun": lambda x: bond_exposure(x) - pension_c.bond_min},
        {"type": "ineq", "fun": lambda x: pension_c.bond_max - bond_exposure(x)},
        {"type": "ineq", "fun": lambda x: swap_exposure(x) - pension_c.swap_min},
        {"type": "ineq", "fun": lambda x: pension_c.swap_max - swap_exposure(x)},
    ]
    constraints = constraints_common + [
        {"type": "ineq", "fun": lambda x: expected_ret(x) - pension_c.required_return}
    ]

    bounds = Bounds(universe.lower_bounds, universe.upper_bounds)

    def objective(x: np.ndarray) -> float:
        return pension_allocation_objective(
            w=x,
            mu=posterior_mean,
            sigma=posterior_covariance,
            benchmark_weights=universe.benchmark_weights,
            current_weights=universe.current_weights,
            durations=universe.durations,
            liability_duration_target=liability_duration_target,
            obj_weights=obj_weights,
        )

    # Use benchmark as primary start, then a fallback to current weights.
    starts = [
        np.clip(universe.benchmark_weights.copy(), universe.lower_bounds, universe.upper_bounds),
        np.clip(universe.current_weights.copy(), universe.lower_bounds, universe.upper_bounds),
    ]

    # Estimate max feasible return before applying return floor.
    max_ret = None
    for x0 in starts:
        x0 = x0 / np.sum(x0)
        ret_probe = minimize(
            lambda x: -expected_ret(x),
            x0=x0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints_common,
            options={"maxiter": 700, "ftol": 1e-10, "disp": False},
        )
        if ret_probe.success:
            candidate = expected_ret(ret_probe.x)
            max_ret = candidate if max_ret is None else max(max_ret, candidate)

    if max_ret is not None and pension_c.required_return > max_ret + 1e-8:
        raise RuntimeError(
            "Required return is not feasible under current constraints. "
            f"Required={pension_c.required_return:.2%}, "
            f"Max feasible~{max_ret:.2%}. Relax constraints or lower return target."
        )

    best_result = None
    for x0 in starts:
        x0 = x0 / np.sum(x0)
        result = minimize(
            objective,
            x0=x0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 1000, "ftol": 1e-10, "disp": False},
        )
        if result.success and (best_result is None or result.fun < best_result.fun):
            best_result = result

    if best_result is None:
        raise RuntimeError(
            "Allocation optimizer failed. Try relaxing constraints or revising return assumptions."
        )
    return best_result.x


def _normalized_volume_curve(periods: int, volume_curve: np.ndarray) -> np.ndarray:
    """Normalize and validate intraday volume profile."""
    curve = np.asarray(volume_curve, dtype=float)
    if curve.shape != (periods,):
        raise ValueError("Execution volume curve length must match periods.")
    if np.any(curve < 0):
        raise ValueError("Execution volume curve cannot contain negative values.")
    total = float(np.sum(curve))
    if total <= 0:
        raise ValueError("Execution volume curve must have positive sum.")
    return curve / total


def _regularize_psd(matrix: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Project matrix to a numerically stable PSD matrix."""
    sym = 0.5 * (matrix + matrix.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.clip(eigvals, eps, None)
    return eigvecs @ np.diag(eigvals) @ eigvecs.T


def _build_execution_risk_covariance(
    assets: List[str],
    ex: ExecutionInputs,
    risk_covariance: np.ndarray | None,
) -> np.ndarray:
    """Build daily risk covariance used in inventory-risk term."""
    n = len(assets)
    if risk_covariance is None:
        vol = np.array([ex.daily_volatility[a] for a in assets], dtype=float)
        return np.diag(vol * vol)

    cov = np.asarray(risk_covariance, dtype=float)
    if cov.shape != (n, n):
        raise ValueError("Execution risk covariance shape mismatch.")
    cov = _regularize_psd(cov, eps=1e-12)

    # Heuristic: BL/posterior covariance is annualized, convert to daily scale.
    if float(np.max(np.diag(cov))) > 5e-4:
        cov = cov / 252.0
    return cov


def _construct_feasible_schedule(
    target_notional: float,
    caps: np.ndarray,
    volume_profile: np.ndarray,
    frontload_strength: float,
) -> np.ndarray:
    """Construct a cap-feasible signed schedule using iterative water-filling."""
    q_abs = abs(float(target_notional))
    if q_abs <= 1e-12:
        return np.zeros_like(caps, dtype=float)
    if q_abs > float(np.sum(caps)) + 1e-6:
        raise ValueError("Target notional exceeds execution capacity for the horizon.")

    sign = 1.0 if target_notional >= 0 else -1.0
    t_grid = np.linspace(0.0, 1.0, len(caps))
    base = np.exp(-frontload_strength * t_grid) * volume_profile
    if float(np.sum(base)) <= 0.0:
        base = np.ones_like(caps, dtype=float)
    schedule = q_abs * base / np.sum(base)

    # Iterative water-filling:
    # clamp cap violations, then redistribute excess proportionally
    # over non-saturated slices until all slices are feasible.
    for _ in range(300):
        over = schedule > caps + 1e-10
        if not np.any(over):
            break
        excess = float(np.sum(schedule[over] - caps[over]))
        schedule[over] = caps[over]
        under = ~over
        if not np.any(under):
            break
        w = base[under]
        if float(np.sum(w)) <= 0.0:
            w = np.ones(np.sum(under))
        schedule[under] += excess * w / np.sum(w)

    diff = q_abs - float(np.sum(schedule))
    if abs(diff) > 1e-8:
        slack = caps - schedule
        if diff > 0:
            for i in np.argsort(-slack):
                if slack[i] <= 0:
                    continue
                add = min(slack[i], diff)
                schedule[i] += add
                diff -= add
                if diff <= 1e-8:
                    break
        else:
            for i in np.argsort(-schedule):
                if schedule[i] <= 0:
                    continue
                cut = min(schedule[i], -diff)
                schedule[i] -= cut
                diff += cut
                if diff >= -1e-8:
                    break

    # Hard feasibility check: all target notional must be allocated.
    if abs(q_abs - float(np.sum(schedule))) > 1e-5:
        raise RuntimeError("Could not build a feasible schedule under caps.")
    return sign * schedule


def run_execution(
    trades_notional: pd.Series,
    ex: ExecutionInputs,
    risk_covariance: np.ndarray | None = None,
) -> ExecutionRunResult:
    """
    Run multi-asset optimal execution with inventory risk, impact, and cap constraints.

    Decision variable:
    - U[i, t]: signed traded notional for asset i in period t.

    Objective:
    - Spread cost + temporary impact + transient impact
    - Inventory risk term with cross-asset covariance
    - Smoothness penalty on trade trajectory
    """
    assets = list(trades_notional.index)
    n_assets = len(assets)
    t_periods = ex.periods
    # 1) Build normalized intraday profile. This profile is reused by all assets
    # and later scaled by asset-specific ADV and effective horizon.
    profile = _normalized_volume_curve(t_periods, ex.volume_curve)

    q_full = trades_notional.to_numpy(dtype=float)
    daily_volume_full = np.array([ex.daily_notional_volume[a] for a in assets], dtype=float)
    activity_threshold = np.maximum(ex.min_trade_size, 1e-4 * daily_volume_full)
    active_mask = np.abs(q_full) >= activity_threshold
    active_assets = [a for a, m in zip(assets, active_mask) if m]
    q = q_full[active_mask]

    # Early exit for portfolios where all target trades are below execution significance.
    # This keeps downstream diagnostics consistent while avoiding unnecessary optimization.
    if len(active_assets) == 0:
        schedules = {}
        rows = []
        for i, asset in enumerate(assets):
            vol_slice = ex.daily_notional_volume[asset] * profile
            schedules[asset] = pd.DataFrame(
                {
                    "period": np.arange(1, t_periods + 1),
                    "trade_notional": np.zeros(t_periods),
                    "remaining_notional": np.zeros(t_periods),
                    "slice_volume": vol_slice,
                    "participation_rate": np.zeros(t_periods),
                }
            )
            rows.append(
                {
                    "asset": asset,
                    "active": 0.0,
                    "target_notional": float(q_full[i]),
                    "avg_participation": 0.0,
                    "max_participation": 0.0,
                    "spread_cost": 0.0,
                    "temp_impact_cost": 0.0,
                    "transient_impact_cost": 0.0,
                    "inventory_risk_proxy": 0.0,
                }
            )
        return ExecutionRunResult(
            schedules=schedules,
            asset_summary=pd.DataFrame(rows),
            horizon_days=1,
            solver_status="skipped_no_active_trades",
            objective_value=0.0,
            used_fallback=False,
        )

    n_active = len(active_assets)
    spread = np.array([ex.spread_bps[a] * 1e-4 for a in active_assets], dtype=float)
    eta = np.array([ex.temp_impact_coeff[a] for a in active_assets], dtype=float)
    gamma = np.array([ex.transient_impact_coeff[a] for a in active_assets], dtype=float)
    daily_volume = np.array([ex.daily_notional_volume[a] for a in active_assets], dtype=float)
    daily_vol = np.array([ex.daily_volatility[a] for a in active_assets], dtype=float)

    base_slice_volume = daily_volume[:, None] * profile[None, :]
    base_caps = ex.participation_limit * base_slice_volume
    # If target exceeds one-day cap capacity, horizon is extended by integer multiples.
    # This mirrors operational practice when participation limits are strict.
    needed_ratio = np.abs(q) / np.maximum(np.sum(base_caps, axis=1), 1.0)
    horizon_days = int(max(1, int(np.ceil(float(np.max(needed_ratio))))))

    if horizon_days > 1 and not ex.auto_horizon_extension:
        offenders = [a for a, r in zip(active_assets, needed_ratio) if r > 1.0 + 1e-12]
        raise ValueError(
            "Execution horizon infeasible under participation caps for assets: "
            + ", ".join(offenders)
        )

    slice_volume = base_slice_volume * horizon_days
    caps = ex.participation_limit * slice_volume
    risk_cov_active = None
    if risk_covariance is not None:
        full_cov = np.asarray(risk_covariance, dtype=float)
        if full_cov.shape == (n_assets, n_assets):
            active_idx = np.where(active_mask)[0]
            risk_cov_active = full_cov[np.ix_(active_idx, active_idx)]
        else:
            risk_cov_active = full_cov
    risk_cov = _build_execution_risk_covariance(active_assets, ex, risk_cov_active)
    dt = float(horizon_days) / float(t_periods)
    trade_direction = np.where(q >= 0.0, 1.0, -1.0)

    def unpack(y_flat: np.ndarray) -> np.ndarray:
        return y_flat.reshape(n_active, t_periods)

    def objective(y_flat: np.ndarray) -> float:
        y = unpack(y_flat)
        u = y * slice_volume
        trade_magnitude = trade_direction[:, None] * u
        cumulative_exec = np.cumsum(u, axis=1)
        inventory = q[:, None] - cumulative_exec

        spread_cost = np.sum(spread[:, None] * trade_magnitude)
        temp_cost = np.sum(eta[:, None] * (y * y) * slice_volume)
        transient_cost = np.sum(
            gamma[:, None]
            * (cumulative_exec * cumulative_exec)
            / np.maximum(daily_volume[:, None] * horizon_days, 1.0)
        )

        # Cross-asset risk term:
        # inventory vectors are evaluated through a covariance matrix to penalize
        # concentrated residual risk across the execution horizon.
        risk_cost = 0.0
        for t in range(t_periods):
            x_t = inventory[:, t]
            risk_cost += float(x_t @ risk_cov @ x_t)
        risk_cost *= ex.risk_aversion * dt

        if t_periods > 1:
            dy = np.diff(y, axis=1)
            smooth_cost = ex.smoothness_penalty * np.sum((dy * dy) * slice_volume[:, 1:])
        else:
            smooth_cost = 0.0

        return float(spread_cost + temp_cost + transient_cost + risk_cost + smooth_cost)

    y0 = np.zeros((n_active, t_periods), dtype=float)
    for i in range(n_active):
        urgency = np.clip(7.0 * ex.risk_aversion * daily_vol[i] * abs(q[i]), 0.0, 3.0)
        u_seed = _construct_feasible_schedule(
            q[i], caps[i], profile, frontload_strength=float(urgency)
        )
        y0[i] = u_seed / np.maximum(slice_volume[i], 1.0)
    x0_flat = y0.ravel()

    lb = []
    ub = []
    for i in range(n_active):
        for t in range(t_periods):
            if q[i] >= 0:
                lb.append(0.0)
                ub.append(ex.participation_limit)
            else:
                lb.append(-ex.participation_limit)
                ub.append(0.0)
    bounds = Bounds(np.array(lb, dtype=float), np.array(ub, dtype=float))

    # Exact linear completion constraints: each active asset must complete its parent order.
    n_vars = n_active * t_periods
    a_eq = np.zeros((n_active, n_vars), dtype=float)
    for i in range(n_active):
        a_eq[i, i * t_periods : (i + 1) * t_periods] = slice_volume[i]
    eq_constraint = LinearConstraint(a_eq, q, q)

    result_primary = minimize(
        objective,
        x0=x0_flat,
        method="trust-constr",
        bounds=bounds,
        constraints=[eq_constraint],
        options={
            "maxiter": ex.max_solver_iter,
            "gtol": 1e-8,
            "xtol": 1e-10,
            "barrier_tol": 1e-10,
            "verbose": 0,
        },
    )
    # trust-constr may report non-success while being numerically close to feasible optimum.
    # We accept such near-feasible solutions to avoid unnecessary fallback cascades.
    primary_feasible = (
        np.isfinite(getattr(result_primary, "fun", np.nan))
        and float(getattr(result_primary, "constr_violation", np.inf)) <= 1e-5
    )

    if result_primary.success or primary_feasible:
        result = result_primary
        solver_status = (
            "optimal_trust_constr"
            if result_primary.success
            else "near_optimal_trust_constr"
        )
        used_fallback = False
    else:
        # Secondary attempt with SLSQP before deterministic fallback.
        # This improves robustness on degenerate Hessian / barrier cases.
        constraints = [
            {
                "type": "eq",
                "fun": lambda y_flat, i=i: float(
                    np.sum(unpack(y_flat)[i] * slice_volume[i]) - q[i]
                ),
            }
            for i in range(n_active)
        ]
        result = minimize(
            objective,
            x0=x0_flat,
            method="SLSQP",
            bounds=[(float(l), float(u)) for l, u in zip(lb, ub)],
            constraints=constraints,
            options={"maxiter": ex.max_solver_iter, "ftol": 1e-11, "disp": False},
        )
        if result.success:
            solver_status = "optimal_slsqp"
            used_fallback = False
        else:
            solver_status = f"fallback_after_{result.message}"
            used_fallback = True

    if not used_fallback:
        y_opt = unpack(result.x)
    else:
        # Deterministic feasible fallback schedule guarantees tradability even when
        # nonlinear solvers struggle with conditioning.
        y_opt = np.zeros((n_active, t_periods), dtype=float)
        for i in range(n_active):
            urgency = np.clip(12.0 * ex.risk_aversion * daily_vol[i] * abs(q[i]), 0.3, 3.0)
            u_fb = _construct_feasible_schedule(
                q[i], caps[i], profile, frontload_strength=float(urgency)
            )
            y_opt[i] = u_fb / np.maximum(slice_volume[i], 1.0)

    objective_value = objective(y_opt.ravel())
    schedules: Dict[str, pd.DataFrame] = {}
    asset_rows = []

    active_to_idx = {a: i for i, a in enumerate(active_assets)}
    for asset_idx, asset in enumerate(assets):
        vol_slice = ex.daily_notional_volume[asset] * profile * horizon_days
        if asset in active_to_idx:
            i = active_to_idx[asset]
            trades = y_opt[i] * vol_slice
            remaining = q[i] - np.cumsum(trades)
            participation = np.abs(trades) / np.maximum(vol_slice, 1.0)

            spread_cost = float(np.sum(ex.spread_bps[asset] * 1e-4 * np.abs(trades)))
            temp_cost = float(
                np.sum(ex.temp_impact_coeff[asset] * (trades * trades) / np.maximum(vol_slice, 1.0))
            )
            transient_cost = float(
                np.sum(
                    ex.transient_impact_coeff[asset]
                    * (np.cumsum(trades) ** 2)
                    / max(ex.daily_notional_volume[asset] * horizon_days, 1.0)
                )
            )
            inv_proxy = float(
                ex.risk_aversion
                * (ex.daily_volatility[asset] ** 2)
                * dt
                * np.sum(remaining * remaining)
            )

            schedules[asset] = pd.DataFrame(
                {
                    "period": np.arange(1, t_periods + 1),
                    "trade_notional": trades,
                    "remaining_notional": remaining,
                    "slice_volume": vol_slice,
                    "participation_rate": participation,
                }
            )
            asset_rows.append(
                {
                    "asset": asset,
                    "active": 1.0,
                    "target_notional": float(q[i]),
                    "avg_participation": float(np.mean(participation)),
                    "max_participation": float(np.max(participation)),
                    "spread_cost": spread_cost,
                    "temp_impact_cost": temp_cost,
                    "transient_impact_cost": transient_cost,
                    "inventory_risk_proxy": inv_proxy,
                }
            )
        else:
            schedules[asset] = pd.DataFrame(
                {
                    "period": np.arange(1, t_periods + 1),
                    "trade_notional": np.zeros(t_periods),
                    "remaining_notional": np.zeros(t_periods),
                    "slice_volume": vol_slice,
                    "participation_rate": np.zeros(t_periods),
                }
            )
            asset_rows.append(
                {
                    "asset": asset,
                    "active": 0.0,
                    "target_notional": float(q_full[asset_idx]),
                    "avg_participation": 0.0,
                    "max_participation": 0.0,
                    "spread_cost": 0.0,
                    "temp_impact_cost": 0.0,
                    "transient_impact_cost": 0.0,
                    "inventory_risk_proxy": 0.0,
                }
            )

    summary = pd.DataFrame(asset_rows)
    return ExecutionRunResult(
        schedules=schedules,
        asset_summary=summary,
        horizon_days=horizon_days,
        solver_status=solver_status,
        objective_value=float(objective_value),
        used_fallback=used_fallback,
    )


def build_demo_universe() -> Tuple[UniverseData, BlackLittermanConfig, List[LinearView], PensionConstraints]:
    """
    Build demo universe from an instrument-managed portfolio layer.

    The instrument layer owns:
    - Position-level holdings.
    - Instrument metadata (class, bounds, hedge beta, duration).
    - Portfolio-to-optimizer bridge.
    """
    nav = 5_000_000_000.0
    _, portfolio = build_demo_portfolio(nav=nav)
    bridge = portfolio.to_black_litterman_bridge(nav=nav)

    assets = bridge.assets
    asset_class = bridge.asset_class
    market_weights = bridge.market_weights
    benchmark_weights = bridge.benchmark_weights
    current_weights = bridge.current_weights
    durations = bridge.durations
    liability_hedge_beta = bridge.liability_hedge_beta
    lower_bounds = bridge.lower_bounds
    upper_bounds = bridge.upper_bounds

    base_assets = [
        "US_Equity",
        "Europe_Equity",
        "EM_Equity",
        "Gov_Bond_10Y",
        "Corp_Bond_IG",
        "Inflation_Linked_Bond",
        "IRS_ReceiveFixed_10Y",
        "Equity_TRS",
    ]
    vol = np.array([0.18, 0.20, 0.24, 0.07, 0.09, 0.08, 0.06, 0.15], dtype=float)
    corr = np.array(
        [
            [1.00, 0.80, 0.70, -0.20, -0.15, -0.10, -0.20, 0.85],
            [0.80, 1.00, 0.65, -0.15, -0.10, -0.08, -0.15, 0.80],
            [0.70, 0.65, 1.00, -0.10, -0.05, -0.05, -0.10, 0.70],
            [-0.20, -0.15, -0.10, 1.00, 0.65, 0.70, 0.80, -0.15],
            [-0.15, -0.10, -0.05, 0.65, 1.00, 0.60, 0.50, -0.05],
            [-0.10, -0.08, -0.05, 0.70, 0.60, 1.00, 0.75, -0.08],
            [-0.20, -0.15, -0.10, 0.80, 0.50, 0.75, 1.00, -0.12],
            [0.85, 0.80, 0.70, -0.15, -0.05, -0.08, -0.12, 1.00],
        ]
    )
    cov_matrix = pd.DataFrame(np.outer(vol, vol) * corr, index=base_assets, columns=base_assets)
    missing_assets = [a for a in assets if a not in cov_matrix.index]
    if missing_assets:
        raise KeyError(f"Covariance assumptions missing assets: {missing_assets}")
    covariance = cov_matrix.loc[assets, assets].to_numpy()

    def normalize_weights(weights: np.ndarray) -> np.ndarray:
        total = float(np.sum(weights))
        if total <= 0.0:
            raise ValueError("Weight vector has non-positive sum.")
        if not np.isclose(total, 1.0, atol=1e-8):
            return weights / total
        return weights

    market_weights = normalize_weights(market_weights)
    benchmark_weights = normalize_weights(benchmark_weights)
    current_weights = normalize_weights(current_weights)

    universe = UniverseData(
        assets=assets,
        asset_class=asset_class,
        covariance=covariance,
        market_weights=market_weights,
        benchmark_weights=benchmark_weights,
        current_weights=current_weights,
        durations=durations,
        liability_hedge_beta=liability_hedge_beta,
        lower_bounds=lower_bounds,
        upper_bounds=upper_bounds,
    )

    # Build structured views for Black-Litterman engine.
    required_for_views = [
        "US_Equity",
        "Europe_Equity",
        "EM_Equity",
        "Gov_Bond_10Y",
        "Inflation_Linked_Bond",
        "IRS_ReceiveFixed_10Y",
    ]
    missing_for_views = [a for a in required_for_views if a not in assets]
    if missing_for_views:
        raise KeyError(f"Missing assets for BL views: {missing_for_views}")

    views = [
        LinearView(
            name="US_vs_Europe_Equity",
            exposures={"US_Equity": 1.0, "Europe_Equity": -1.0},
            expected_return=0.0200,
            confidence=0.72,
            tags=("equity", "relative", "dm"),
        ),
        LinearView(
            name="InflationLinked_vs_GovBond",
            exposures={"Inflation_Linked_Bond": 1.0, "Gov_Bond_10Y": -1.0},
            expected_return=0.0100,
            confidence=0.67,
            tags=("rates", "inflation", "relative"),
        ),
        LinearView(
            name="IRS_vs_GovBond",
            exposures={"IRS_ReceiveFixed_10Y": 1.0, "Gov_Bond_10Y": -1.0},
            expected_return=-0.0030,
            confidence=0.60,
            tags=("rates", "relative"),
        ),
        LinearView(
            name="EM_Equity_Absolute",
            exposures={"EM_Equity": 1.0},
            expected_return=0.0600,
            confidence=0.55,
            tags=("equity", "absolute", "em"),
        ),
    ]
    regimes = {
        "neutral": ConfidenceRegime(
            name="neutral",
            global_confidence_scale=1.00,
            tag_confidence_scale={},
            omega_scale=1.00,
            view_correlation_scale=1.00,
        ),
        "risk_on": ConfidenceRegime(
            name="risk_on",
            global_confidence_scale=1.06,
            tag_confidence_scale={
                "equity": 1.15,
                "em": 1.10,
                "rates": 0.88,
                "inflation": 0.92,
            },
            per_view_confidence_scale={"IRS_vs_GovBond": 0.82},
            omega_scale=0.88,
            view_correlation_scale=0.90,
        ),
        "risk_off": ConfidenceRegime(
            name="risk_off",
            global_confidence_scale=0.94,
            tag_confidence_scale={
                "equity": 0.82,
                "em": 0.72,
                "rates": 1.20,
                "inflation": 1.15,
            },
            per_view_confidence_scale={"InflationLinked_vs_GovBond": 1.08},
            omega_scale=1.18,
            view_correlation_scale=1.12,
        ),
    }
    bl_config = BlackLittermanConfig(
        tau=0.05,
        risk_aversion=3.2,
        omega_method="idzorek_full_cov",
        omega_scale=1.0,
        full_cov_similarity_weight=0.35,
        full_cov_correlation_cap=0.95,
        confidence_floor=0.05,
        confidence_ceiling=0.95,
        active_regime="neutral",
        regimes=regimes,
        covariance_regularization=1e-10,
    )

    pension_c = PensionConstraints(
        required_return=0.020,
        stock_min=0.30,
        stock_max=0.55,
        bond_min=0.30,
        bond_max=0.70,
        swap_min=0.00,
        swap_max=0.22,
        max_turnover=0.30,
        tracking_error_limit=0.06,
        min_liability_hedge_ratio=0.62,
        min_duration=5.0,
        max_duration=8.5,
        gross_leverage_limit=1.10,
    )
    return universe, bl_config, views, pension_c


def build_demo_execution_inputs(assets: List[str]) -> ExecutionInputs:
    """Build execution parameters in notional terms."""
    spread_bps = {
        "US_Equity": 4.0,
        "Europe_Equity": 6.0,
        "EM_Equity": 10.0,
        "Gov_Bond_10Y": 1.2,
        "Corp_Bond_IG": 3.0,
        "Inflation_Linked_Bond": 4.0,
        "IRS_ReceiveFixed_10Y": 0.8,
        "Equity_TRS": 5.0,
    }
    temp_impact_coeff = {
        "US_Equity": 2.4,
        "Europe_Equity": 3.2,
        "EM_Equity": 5.0,
        "Gov_Bond_10Y": 0.8,
        "Corp_Bond_IG": 1.6,
        "Inflation_Linked_Bond": 1.8,
        "IRS_ReceiveFixed_10Y": 0.6,
        "Equity_TRS": 2.0,
    }
    transient_impact_coeff = {
        "US_Equity": 1.0,
        "Europe_Equity": 1.4,
        "EM_Equity": 2.2,
        "Gov_Bond_10Y": 0.4,
        "Corp_Bond_IG": 0.8,
        "Inflation_Linked_Bond": 0.9,
        "IRS_ReceiveFixed_10Y": 0.3,
        "Equity_TRS": 0.9,
    }
    daily_notional_volume = {
        "US_Equity": 220_000_000.0,
        "Europe_Equity": 120_000_000.0,
        "EM_Equity": 70_000_000.0,
        "Gov_Bond_10Y": 350_000_000.0,
        "Corp_Bond_IG": 90_000_000.0,
        "Inflation_Linked_Bond": 65_000_000.0,
        "IRS_ReceiveFixed_10Y": 450_000_000.0,
        "Equity_TRS": 100_000_000.0,
    }
    daily_volatility = {
        "US_Equity": 0.012,
        "Europe_Equity": 0.013,
        "EM_Equity": 0.017,
        "Gov_Bond_10Y": 0.004,
        "Corp_Bond_IG": 0.006,
        "Inflation_Linked_Bond": 0.005,
        "IRS_ReceiveFixed_10Y": 0.003,
        "Equity_TRS": 0.011,
    }

    for a in assets:
        if a not in spread_bps:
            raise KeyError(f"Missing execution parameter for {a}.")

    # U-shaped intraday liquidity profile.
    volume_curve = np.array([0.13, 0.11, 0.10, 0.09, 0.08, 0.08, 0.09, 0.10, 0.11, 0.11])

    return ExecutionInputs(
        nav=5_000_000_000.0,
        periods=10,
        participation_limit=0.15,
        risk_aversion=3e-8,
        spread_bps=spread_bps,
        temp_impact_coeff=temp_impact_coeff,
        transient_impact_coeff=transient_impact_coeff,
        daily_notional_volume=daily_notional_volume,
        daily_volatility=daily_volatility,
        volume_curve=volume_curve,
        smoothness_penalty=2.5,
        min_trade_size=1_000.0,
        auto_horizon_extension=True,
        max_solver_iter=1200,
    )


def summarize_allocation(
    universe: UniverseData,
    weights: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
) -> pd.DataFrame:
    """Create a report table for portfolio allocation."""
    df = pd.DataFrame(
        {
            "asset": universe.assets,
            "class": universe.asset_class,
            "weight": weights,
            "expected_return": mu,
            "marginal_risk_proxy": sigma @ weights,
            "duration": universe.durations,
            "liability_hedge_beta": universe.liability_hedge_beta,
        }
    )
    return df


def main() -> None:
    """Run end-to-end optimization demo."""
    universe, bl_config, bl_views, pension_c = build_demo_universe()
    validate_universe(universe)

    bl_engine = BlackLittermanEngine(
        assets=universe.assets,
        covariance=universe.covariance,
        market_weights=universe.market_weights,
        config=bl_config,
    )
    bl_result = bl_engine.run(bl_views)
    posterior_mean = bl_result.posterior_mean
    posterior_cov = bl_result.posterior_covariance

    obj_weights = ObjectiveWeights(
        risk=8.5,
        tracking_error=5.0,
        turnover=0.8,
        liability_duration=1.2,
    )
    liability_duration_target = 6.8

    optimal_weights = solve_pension_allocation(
        universe=universe,
        posterior_mean=posterior_mean,
        posterior_covariance=posterior_cov,
        pension_c=pension_c,
        obj_weights=obj_weights,
        liability_duration_target=liability_duration_target,
    )

    allocation_report = summarize_allocation(universe, optimal_weights, posterior_mean, posterior_cov)
    allocation_report = allocation_report.sort_values("class").reset_index(drop=True)

    portfolio_return = float(optimal_weights @ posterior_mean)
    portfolio_vol = float(np.sqrt(optimal_weights @ posterior_cov @ optimal_weights))
    te = float(
        np.sqrt(
            (optimal_weights - universe.benchmark_weights)
            @ posterior_cov
            @ (optimal_weights - universe.benchmark_weights)
        )
    )
    turnover = float(np.sum(np.abs(optimal_weights - universe.current_weights)))
    duration = float(optimal_weights @ universe.durations)
    hedge_ratio = float(optimal_weights @ universe.liability_hedge_beta)

    trades_weights = optimal_weights - universe.current_weights
    ex_inputs = build_demo_execution_inputs(universe.assets)
    trades_notional = pd.Series(trades_weights * ex_inputs.nav, index=universe.assets)
    trades_notional[np.abs(trades_notional) < ex_inputs.min_trade_size] = 0.0
    execution_result = run_execution(
        trades_notional,
        ex_inputs,
        risk_covariance=posterior_cov,
    )
    execution_schedules = execution_result.schedules

    asset_bl_report = bl_result.asset_diagnostics()
    view_bl_report = bl_result.view_diagnostics()
    view_contrib = bl_result.view_contributions()
    tau_sensitivity = run_tau_sensitivity(
        assets=universe.assets,
        covariance=universe.covariance,
        market_weights=universe.market_weights,
        views=bl_views,
        base_config=bl_config,
        tau_grid=[0.01, 0.03, 0.05, 0.08, 0.12],
    )
    confidence_sensitivity = run_confidence_sensitivity(
        assets=universe.assets,
        covariance=universe.covariance,
        market_weights=universe.market_weights,
        views=bl_views,
        base_config=bl_config,
        confidence_scale_grid=[0.6, 0.8, 1.0, 1.2, 1.4],
    )
    regime_sensitivity = run_regime_sensitivity(
        assets=universe.assets,
        covariance=universe.covariance,
        market_weights=universe.market_weights,
        views=bl_views,
        base_config=bl_config,
        regime_names=list(bl_config.regimes.keys())
        if bl_config.regimes
        else [bl_config.active_regime],
    )

    print("\n=== Black-Litterman Configuration ===")
    print(
        f"tau={bl_config.tau:.4f}, risk_aversion={bl_config.risk_aversion:.2f}, "
        f"omega_method={bl_config.omega_method}, omega_scale={bl_config.omega_scale:.2f}, "
        f"active_regime={bl_config.active_regime}"
    )
    print(f"number_of_views={len(bl_views)}")

    print("\n=== BL Asset Diagnostics (annualized) ===")
    print(
        asset_bl_report[
            ["asset", "prior_return", "posterior_return", "posterior_adjustment", "adjustment_bp"]
        ].to_string(index=False, float_format=lambda x: f"{x: .6f}")
    )

    print("\n=== BL View Diagnostics ===")
    print(
        view_bl_report[
            [
                "view_name",
                "active_regime",
                "base_confidence",
                "confidence",
                "expected_view_return",
                "implied_prior_view_return",
                "view_mispricing",
                "omega_diag",
                "omega_offdiag_l1",
            ]
        ].to_string(index=False, float_format=lambda x: f"{x: .6f}")
    )

    print("\n=== BL View Contribution Matrix (asset adjustment decomposition) ===")
    print(view_contrib.to_string(float_format=lambda x: f"{x: .6f}"))

    print("\n=== BL Tau Sensitivity ===")
    print(tau_sensitivity.to_string(index=False, float_format=lambda x: f"{x: .6f}"))

    print("\n=== BL Confidence Sensitivity ===")
    print(confidence_sensitivity.to_string(index=False, float_format=lambda x: f"{x: .6f}"))

    print("\n=== BL Regime Sensitivity ===")
    print(regime_sensitivity.to_string(index=False, float_format=lambda x: f"{x: .6f}"))

    print("\n=== Optimal Allocation ===")
    print(
        allocation_report[
            ["asset", "class", "weight", "expected_return", "duration", "liability_hedge_beta"]
        ].to_string(index=False, float_format=lambda x: f"{x: .4f}")
    )

    print("\n=== Portfolio Metrics ===")
    print(f"Expected return:      {portfolio_return: .2%}")
    print(f"Volatility:           {portfolio_vol: .2%}")
    print(f"Tracking error:       {te: .2%}")
    print(f"Turnover vs current:  {turnover: .2%}")
    print(f"Duration:             {duration: .2f}")
    print(f"Liability hedge ratio:{hedge_ratio: .2f}")

    print("\n=== Trade List (Notional) ===")
    for asset, q in trades_notional.items():
        print(f"{asset:24s} {q:>15,.0f}")

    print("\n=== Execution Diagnostics ===")
    print(
        f"solver_status={execution_result.solver_status}, "
        f"objective_value={execution_result.objective_value:,.2f}, "
        f"horizon_days={execution_result.horizon_days}, "
        f"used_fallback={execution_result.used_fallback}"
    )
    print(
        execution_result.asset_summary[
            [
                "asset",
                "active",
                "target_notional",
                "avg_participation",
                "max_participation",
                "spread_cost",
                "temp_impact_cost",
                "transient_impact_cost",
                "inventory_risk_proxy",
            ]
        ].to_string(index=False, float_format=lambda x: f"{x: .6f}")
    )

    print("\n=== Execution Example (first 3 assets) ===")
    for asset in universe.assets[:3]:
        print(f"\n[{asset}]")
        print(
            execution_schedules[asset]
            .head(10)
            .to_string(index=False, float_format=lambda x: f"{x:,.6f}")
        )


if __name__ == "__main__":
    main()
