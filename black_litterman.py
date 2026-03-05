#!/usr/bin/env python3
"""
Black-Litterman modeling module.

This module provides:
1) Structured view definitions.
2) Configurable prior and view uncertainty models.
3) Posterior estimation with diagnostics.
4) Sensitivity analysis utilities for tau and confidence assumptions.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class LinearView:
    """Linear return view: exposures * returns = expected_return."""

    name: str
    exposures: Dict[str, float]
    expected_return: float
    confidence: float = 0.60
    tags: Tuple[str, ...] = ()


@dataclass(frozen=True)
class ConfidenceRegime:
    """Confidence and Omega modifiers under a named market regime."""

    name: str
    global_confidence_scale: float = 1.0
    per_view_confidence_scale: Dict[str, float] = field(default_factory=dict)
    tag_confidence_scale: Dict[str, float] = field(default_factory=dict)
    omega_scale: float = 1.0
    view_correlation_scale: float = 1.0


@dataclass(frozen=True)
class BlackLittermanConfig:
    """Configuration for Black-Litterman posterior construction."""

    tau: float = 0.05
    risk_aversion: float = 3.0
    omega_method: str = "idzorek"
    omega_scale: float = 1.0
    full_cov_similarity_weight: float = 0.35
    full_cov_correlation_cap: float = 0.95
    confidence_floor: float = 0.01
    confidence_ceiling: float = 0.99
    active_regime: str = "neutral"
    regimes: Dict[str, ConfidenceRegime] = field(default_factory=dict)
    covariance_regularization: float = 1e-10


@dataclass
class BlackLittermanPosterior:
    """Result object with posterior outputs and diagnostics helpers."""

    assets: List[str]
    covariance: np.ndarray
    prior_mean: np.ndarray
    posterior_mean: np.ndarray
    posterior_covariance: np.ndarray
    tau: float
    risk_aversion: float
    P: np.ndarray
    Q: np.ndarray
    omega: np.ndarray
    view_names: List[str]
    active_regime: str
    base_view_confidences: np.ndarray
    view_confidences: np.ndarray
    omega_method: str
    regime_omega_scale: float
    regime_view_correlation_scale: float
    implied_view_returns: np.ndarray
    view_mispricing: np.ndarray
    view_contribution_matrix: np.ndarray
    view_loading_matrix: np.ndarray

    def asset_diagnostics(self) -> pd.DataFrame:
        """Asset-level prior/posterior diagnostics."""
        adjustment = self.posterior_mean - self.prior_mean
        return pd.DataFrame(
            {
                "asset": self.assets,
                "prior_return": self.prior_mean,
                "posterior_return": self.posterior_mean,
                "posterior_adjustment": adjustment,
                "adjustment_bp": adjustment * 1e4,
            }
        )

    def view_diagnostics(self) -> pd.DataFrame:
        """View-level diagnostics including mispricing and uncertainty."""
        if self.P.shape[0] == 0:
            return pd.DataFrame(
                columns=[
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
            )
        omega_offdiag = np.sum(np.abs(self.omega), axis=1) - np.abs(np.diag(self.omega))
        return pd.DataFrame(
            {
                "view_name": self.view_names,
                "active_regime": [self.active_regime] * len(self.view_names),
                "base_confidence": self.base_view_confidences,
                "confidence": self.view_confidences,
                "expected_view_return": self.Q,
                "implied_prior_view_return": self.implied_view_returns,
                "view_mispricing": self.view_mispricing,
                "omega_diag": np.diag(self.omega),
                "omega_offdiag_l1": omega_offdiag,
            }
        )

    def view_contributions(self) -> pd.DataFrame:
        """Asset-view contribution matrix (posterior adjustment decomposition)."""
        if self.P.shape[0] == 0:
            return pd.DataFrame(index=self.assets)
        return pd.DataFrame(
            self.view_contribution_matrix,
            index=self.assets,
            columns=self.view_names,
        )

    def summary(self) -> Dict[str, float]:
        """Compact scalar diagnostics for quick model quality checks."""
        adjustment = self.posterior_mean - self.prior_mean
        return {
            "tau": float(self.tau),
            "risk_aversion": float(self.risk_aversion),
            "mean_prior_return": float(np.mean(self.prior_mean)),
            "mean_posterior_return": float(np.mean(self.posterior_mean)),
            "adjustment_norm_l2": float(np.linalg.norm(adjustment, ord=2)),
            "max_abs_adjustment_bp": float(np.max(np.abs(adjustment)) * 1e4),
            "num_views": float(self.P.shape[0]),
            "mean_effective_confidence": float(np.mean(self.view_confidences))
            if self.view_confidences.size
            else 0.0,
            "omega_offdiag_l1": float(
                np.sum(np.abs(self.omega - np.diag(np.diag(self.omega))))
            )
            if self.omega.size
            else 0.0,
        }


def _regularize_covariance(covariance: np.ndarray, eps: float) -> np.ndarray:
    """Symmetrize and regularize covariance matrix to be numerically stable."""
    sym = 0.5 * (covariance + covariance.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.clip(eigvals, eps, None)
    return eigvecs @ np.diag(eigvals) @ eigvecs.T


class BlackLittermanEngine:
    """Full Black-Litterman workflow engine with diagnostics."""

    def __init__(
        self,
        assets: Sequence[str],
        covariance: np.ndarray,
        market_weights: np.ndarray,
        config: BlackLittermanConfig,
    ) -> None:
        self.assets = list(assets)
        self.asset_index = {a: i for i, a in enumerate(self.assets)}
        self.n_assets = len(self.assets)
        self.config = config

        cov = np.asarray(covariance, dtype=float)
        if cov.shape != (self.n_assets, self.n_assets):
            raise ValueError("Covariance matrix shape mismatch for Black-Litterman engine.")
        self.covariance = _regularize_covariance(cov, eps=config.covariance_regularization)

        w = np.asarray(market_weights, dtype=float)
        if w.shape != (self.n_assets,):
            raise ValueError("Market weights shape mismatch for Black-Litterman engine.")
        w_sum = float(np.sum(w))
        if w_sum <= 0.0:
            raise ValueError("Market weights must have positive sum.")
        self.market_weights = w / w_sum

    def implied_equilibrium_returns(self, risk_aversion: Optional[float] = None) -> np.ndarray:
        """Compute equilibrium prior returns: pi = delta * Sigma * w_market."""
        delta = self.config.risk_aversion if risk_aversion is None else float(risk_aversion)
        return delta * self.covariance @ self.market_weights

    def build_views(
        self, views: Sequence[LinearView]
    ) -> Tuple[np.ndarray, np.ndarray, List[str], np.ndarray, List[Tuple[str, ...]]]:
        """Build P matrix and Q vector from structured linear views."""
        if not views:
            return np.zeros((0, self.n_assets)), np.zeros(0), [], np.zeros(0), []

        P = np.zeros((len(views), self.n_assets), dtype=float)
        Q = np.zeros(len(views), dtype=float)
        names: List[str] = []
        conf = np.zeros(len(views), dtype=float)
        tags: List[Tuple[str, ...]] = []

        for i, view in enumerate(views):
            if not view.exposures:
                raise ValueError(f"View '{view.name}' has empty exposures.")
            row = np.zeros(self.n_assets, dtype=float)
            for asset, coeff in view.exposures.items():
                if asset not in self.asset_index:
                    raise KeyError(f"View '{view.name}' references unknown asset '{asset}'.")
                row[self.asset_index[asset]] += float(coeff)
            if np.allclose(row, 0.0):
                raise ValueError(f"View '{view.name}' produces zero loading row.")

            P[i] = row
            Q[i] = float(view.expected_return)
            names.append(view.name)
            conf[i] = float(view.confidence)
            tags.append(tuple(view.tags))

        return P, Q, names, conf, tags

    def _resolve_regime(self) -> Optional[ConfidenceRegime]:
        """Resolve active regime object from config."""
        active = self.config.active_regime.strip()
        if not self.config.regimes:
            return None
        if active in self.config.regimes:
            return self.config.regimes[active]
        if active.lower() in {"", "neutral", "none"}:
            return None
        raise KeyError(
            f"Active regime '{self.config.active_regime}' not found in configured regimes."
        )

    def _apply_regime_to_confidences(
        self,
        base_confidences: np.ndarray,
        view_names: Sequence[str],
        view_tags: Sequence[Tuple[str, ...]],
    ) -> Tuple[np.ndarray, str, float, float]:
        """Apply regime rules to base confidence vector."""
        # The regime transform is intentionally multiplicative:
        # base -> global scalar -> per-view scalar -> per-tag scalar.
        # This design allows orthogonal overlay knobs (macro regime + desk overrides)
        # without rewriting the underlying views.
        c = np.asarray(base_confidences, dtype=float).copy()
        c = np.clip(c, self.config.confidence_floor, self.config.confidence_ceiling)
        regime = self._resolve_regime()
        if regime is None:
            return c, self.config.active_regime, 1.0, 1.0

        c *= regime.global_confidence_scale
        for i, v_name in enumerate(view_names):
            c[i] *= regime.per_view_confidence_scale.get(v_name, 1.0)
            for tag in view_tags[i]:
                c[i] *= regime.tag_confidence_scale.get(tag, 1.0)

        c = np.clip(c, self.config.confidence_floor, self.config.confidence_ceiling)
        return c, regime.name, regime.omega_scale, regime.view_correlation_scale

    @staticmethod
    def _view_similarity_corr(P: np.ndarray) -> np.ndarray:
        """Build positive similarity-correlation matrix from view loadings."""
        if P.shape[0] == 0:
            return np.zeros((0, 0))
        norms = np.linalg.norm(P, axis=1, keepdims=True)
        norms = np.where(norms <= 1e-16, 1.0, norms)
        p_norm = P / norms
        sim = np.abs(p_norm @ p_norm.T)
        sim = np.clip(sim, 0.0, 1.0)
        np.fill_diagonal(sim, 1.0)
        return sim

    def build_omega(
        self,
        P: np.ndarray,
        confidences: np.ndarray,
        omega_override: Optional[np.ndarray] = None,
        regime_omega_scale: float = 1.0,
        regime_view_correlation_scale: float = 1.0,
    ) -> np.ndarray:
        """Build view uncertainty matrix Omega under configured method."""
        k = P.shape[0]
        if k == 0:
            return np.zeros((0, 0))

        if omega_override is not None:
            omega = np.asarray(omega_override, dtype=float)
            if omega.shape != (k, k):
                raise ValueError("Omega override shape mismatch.")
            return _regularize_covariance(omega, eps=self.config.covariance_regularization)

        tau_sigma = self.config.tau * self.covariance
        base_cov = _regularize_covariance(
            P @ tau_sigma @ P.T, eps=self.config.covariance_regularization
        )
        base_diag = np.diag(base_cov)
        method = self.config.omega_method.lower()

        c = np.clip(
            confidences,
            self.config.confidence_floor,
            self.config.confidence_ceiling,
        )
        alpha = (1.0 - c) / np.maximum(c, 1e-12)

        global_scale = self.config.omega_scale * float(regime_omega_scale)
        eps = self.config.covariance_regularization

        if method == "he_litterman":
            diag = global_scale * np.maximum(base_diag, 1e-16)
            return np.diag(diag)
        elif method == "idzorek":
            diag = global_scale * np.maximum(alpha * base_diag, 1e-16)
            return np.diag(diag)
        elif method in {"he_litterman_full_cov", "full_cov_he_litterman"}:
            # Full-cov variant:
            # 1) Start from view-space covariance induced by tau*Sigma and P.
            # 2) Convert to correlation space, cap extreme values.
            # 3) Blend with loading-similarity correlation to stabilize small-sample noise.
            # 4) Reinflate with model-implied standard deviations.
            var = np.maximum(base_diag, 1e-16)
            corr_base = base_cov / np.sqrt(np.outer(var, var))
            corr_base = np.clip(
                corr_base,
                -self.config.full_cov_correlation_cap,
                self.config.full_cov_correlation_cap,
            )
            np.fill_diagonal(corr_base, 1.0)
            corr_base = np.eye(k) + regime_view_correlation_scale * (corr_base - np.eye(k))
            sim = self._view_similarity_corr(P)
            w = float(np.clip(self.config.full_cov_similarity_weight, 0.0, 1.0))
            corr_mix = (1.0 - w) * corr_base + w * sim
            corr_mix = np.clip(
                corr_mix,
                -self.config.full_cov_correlation_cap,
                self.config.full_cov_correlation_cap,
            )
            np.fill_diagonal(corr_mix, 1.0)
            std = np.sqrt(global_scale * var)
            omega = np.outer(std, std) * corr_mix
            return _regularize_covariance(omega, eps=eps)
        elif method in {"idzorek_full_cov", "full_cov", "full_cov_idzorek"}:
            # Idzorek full-cov:
            # confidence controls each view variance through alpha,
            # while non-diagonal dependencies are still inherited from view-space correlation.
            var = np.maximum(alpha * base_diag, 1e-16)
            base_var = np.maximum(base_diag, 1e-16)
            corr_base = base_cov / np.sqrt(np.outer(base_var, base_var))
            corr_base = np.clip(
                corr_base,
                -self.config.full_cov_correlation_cap,
                self.config.full_cov_correlation_cap,
            )
            np.fill_diagonal(corr_base, 1.0)
            corr_base = np.eye(k) + regime_view_correlation_scale * (corr_base - np.eye(k))
            sim = self._view_similarity_corr(P)
            w = float(np.clip(self.config.full_cov_similarity_weight, 0.0, 1.0))
            corr_mix = (1.0 - w) * corr_base + w * sim
            corr_mix = np.clip(
                corr_mix,
                -self.config.full_cov_correlation_cap,
                self.config.full_cov_correlation_cap,
            )
            np.fill_diagonal(corr_mix, 1.0)
            std = np.sqrt(global_scale * var)
            omega = np.outer(std, std) * corr_mix
            return _regularize_covariance(omega, eps=eps)
        else:
            raise ValueError(f"Unsupported omega method: {self.config.omega_method}")

    def run(
        self,
        views: Sequence[LinearView],
        prior_mean_override: Optional[np.ndarray] = None,
        omega_override: Optional[np.ndarray] = None,
    ) -> BlackLittermanPosterior:
        """Run full Black-Litterman posterior estimation."""
        prior = (
            self.implied_equilibrium_returns()
            if prior_mean_override is None
            else np.asarray(prior_mean_override, dtype=float)
        )
        if prior.shape != (self.n_assets,):
            raise ValueError("Prior mean shape mismatch.")

        P, Q, view_names, base_confidences, view_tags = self.build_views(views)
        confidences, active_regime, regime_omega_scale, regime_corr_scale = (
            self._apply_regime_to_confidences(
                base_confidences=base_confidences,
                view_names=view_names,
                view_tags=view_tags,
            )
        )
        if P.shape[0] == 0:
            return BlackLittermanPosterior(
                assets=self.assets,
                covariance=self.covariance,
                prior_mean=prior,
                posterior_mean=prior.copy(),
                posterior_covariance=self.covariance.copy(),
                tau=self.config.tau,
                risk_aversion=self.config.risk_aversion,
                P=P,
                Q=Q,
                omega=np.zeros((0, 0)),
                view_names=[],
                active_regime=active_regime,
                base_view_confidences=np.zeros(0),
                view_confidences=np.zeros(0),
                omega_method=self.config.omega_method,
                regime_omega_scale=regime_omega_scale,
                regime_view_correlation_scale=regime_corr_scale,
                implied_view_returns=np.zeros(0),
                view_mispricing=np.zeros(0),
                view_contribution_matrix=np.zeros((self.n_assets, 0)),
                view_loading_matrix=np.zeros((self.n_assets, 0)),
            )

        omega = self.build_omega(
            P=P,
            confidences=confidences,
            omega_override=omega_override,
            regime_omega_scale=regime_omega_scale,
            regime_view_correlation_scale=regime_corr_scale,
        )
        tau_sigma = self.config.tau * self.covariance

        implied_view = P @ prior
        mispricing = Q - implied_view

        # Posterior mean in Kalman-style update form:
        # mu_post = mu_prior + K * (Q - P*mu_prior)
        # K = tau*Sigma*P' * inv(P*tau*Sigma*P' + Omega)
        # Intuition:
        # - large Omega -> lower trust in views -> smaller K
        # - high confidence or low view uncertainty -> larger K
        # - correlated views propagate through full Omega inverse.
        s_mat = P @ tau_sigma @ P.T + omega
        s_mat = _regularize_covariance(s_mat, eps=self.config.covariance_regularization)
        s_inv = np.linalg.inv(s_mat)
        k_mat = tau_sigma @ P.T @ s_inv
        posterior_mean = prior + k_mat @ mispricing

        # Posterior uncertainty of expected return.
        posterior_mean_cov = tau_sigma - k_mat @ P @ tau_sigma
        posterior_mean_cov = _regularize_covariance(
            posterior_mean_cov,
            eps=self.config.covariance_regularization,
        )

        # Predictive return covariance (used by allocation): Sigma + uncertainty of mean.
        posterior_cov = self.covariance + posterior_mean_cov
        posterior_cov = _regularize_covariance(
            posterior_cov, eps=self.config.covariance_regularization
        )

        # Contribution decomposition by view.
        # Each column i equals K[:, i] * mispricing[i].
        view_contrib = k_mat * mispricing.reshape(1, -1)

        return BlackLittermanPosterior(
            assets=self.assets,
            covariance=self.covariance,
            prior_mean=prior,
            posterior_mean=posterior_mean,
            posterior_covariance=posterior_cov,
            tau=self.config.tau,
            risk_aversion=self.config.risk_aversion,
            P=P,
            Q=Q,
            omega=omega,
            view_names=view_names,
            active_regime=active_regime,
            base_view_confidences=base_confidences,
            view_confidences=confidences,
            omega_method=self.config.omega_method,
            regime_omega_scale=regime_omega_scale,
            regime_view_correlation_scale=regime_corr_scale,
            implied_view_returns=implied_view,
            view_mispricing=mispricing,
            view_contribution_matrix=view_contrib,
            view_loading_matrix=k_mat,
        )


def run_tau_sensitivity(
    assets: Sequence[str],
    covariance: np.ndarray,
    market_weights: np.ndarray,
    views: Sequence[LinearView],
    base_config: BlackLittermanConfig,
    tau_grid: Sequence[float],
    freeze_omega: bool = True,
) -> pd.DataFrame:
    """Run a tau sweep and return summarized posterior diagnostics."""
    omega_fixed: Optional[np.ndarray] = None
    if freeze_omega and len(views) > 0:
        base_engine = BlackLittermanEngine(
            assets=assets,
            covariance=covariance,
            market_weights=market_weights,
            config=base_config,
        )
        p_base, _, names_base, c_base, tags_base = base_engine.build_views(views)
        c_eff, _, omega_scale, corr_scale = base_engine._apply_regime_to_confidences(
            base_confidences=c_base,
            view_names=names_base,
            view_tags=tags_base,
        )
        omega_fixed = base_engine.build_omega(
            P=p_base,
            confidences=c_eff,
            regime_omega_scale=omega_scale,
            regime_view_correlation_scale=corr_scale,
        )

    rows: List[Dict[str, float]] = []
    for tau in tau_grid:
        cfg = replace(base_config, tau=float(tau))
        engine = BlackLittermanEngine(
            assets=assets,
            covariance=covariance,
            market_weights=market_weights,
            config=cfg,
        )
        result = engine.run(views=views, omega_override=omega_fixed)
        summary = result.summary()
        rows.append(
            {
                "tau": float(tau),
                "freeze_omega": float(freeze_omega),
                "mean_prior_return": summary["mean_prior_return"],
                "mean_posterior_return": summary["mean_posterior_return"],
                "adjustment_norm_l2": summary["adjustment_norm_l2"],
                "max_abs_adjustment_bp": summary["max_abs_adjustment_bp"],
                "mean_effective_confidence": summary["mean_effective_confidence"],
                "omega_offdiag_l1": summary["omega_offdiag_l1"],
            }
        )
    return pd.DataFrame(rows).sort_values("tau").reset_index(drop=True)


def run_confidence_sensitivity(
    assets: Sequence[str],
    covariance: np.ndarray,
    market_weights: np.ndarray,
    views: Sequence[LinearView],
    base_config: BlackLittermanConfig,
    confidence_scale_grid: Sequence[float],
) -> pd.DataFrame:
    """Scale view confidences and measure posterior adjustment response."""
    rows: List[Dict[str, float]] = []
    for scale in confidence_scale_grid:
        scaled_views = [
            LinearView(
                name=v.name,
                exposures=v.exposures,
                expected_return=v.expected_return,
                confidence=float(
                    np.clip(
                        v.confidence * scale,
                        base_config.confidence_floor,
                        base_config.confidence_ceiling,
                    )
                ),
                tags=v.tags,
            )
            for v in views
        ]
        engine = BlackLittermanEngine(
            assets=assets,
            covariance=covariance,
            market_weights=market_weights,
            config=base_config,
        )
        result = engine.run(views=scaled_views)
        summary = result.summary()
        rows.append(
            {
                "confidence_scale": float(scale),
                "mean_prior_return": summary["mean_prior_return"],
                "mean_posterior_return": summary["mean_posterior_return"],
                "adjustment_norm_l2": summary["adjustment_norm_l2"],
                "max_abs_adjustment_bp": summary["max_abs_adjustment_bp"],
                "mean_effective_confidence": summary["mean_effective_confidence"],
                "omega_offdiag_l1": summary["omega_offdiag_l1"],
            }
        )
    return pd.DataFrame(rows).sort_values("confidence_scale").reset_index(drop=True)


def run_regime_sensitivity(
    assets: Sequence[str],
    covariance: np.ndarray,
    market_weights: np.ndarray,
    views: Sequence[LinearView],
    base_config: BlackLittermanConfig,
    regime_names: Sequence[str],
) -> pd.DataFrame:
    """Run posterior diagnostics across configured confidence regimes."""
    rows: List[Dict[str, float]] = []
    for regime_name in regime_names:
        cfg = replace(base_config, active_regime=str(regime_name))
        engine = BlackLittermanEngine(
            assets=assets,
            covariance=covariance,
            market_weights=market_weights,
            config=cfg,
        )
        result = engine.run(views=views)
        summary = result.summary()
        rows.append(
            {
                "regime": str(regime_name),
                "mean_prior_return": summary["mean_prior_return"],
                "mean_posterior_return": summary["mean_posterior_return"],
                "adjustment_norm_l2": summary["adjustment_norm_l2"],
                "max_abs_adjustment_bp": summary["max_abs_adjustment_bp"],
                "mean_effective_confidence": summary["mean_effective_confidence"],
                "omega_offdiag_l1": summary["omega_offdiag_l1"],
            }
        )
    return pd.DataFrame(rows).reset_index(drop=True)
