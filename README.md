# Pension Optimization with Detailed Black-Litterman and Optimal Execution

This project is an end-to-end pension allocation framework with three tightly integrated layers:

1. Instrument and holding management (`stock`, `bond`, `swap`, and `cash`)
2. Detailed Black-Litterman posterior modeling with diagnostics and sensitivity analysis
3. Pension-constrained strategic allocation plus optimal execution scheduling

The codebase is designed for research iteration, model validation, and production-oriented documentation.

## File Structure

- `instruments.py`
  - Instrument hierarchy and market linkage
  - QuantLib integration for bond/swap valuation (with analytic fallback)
  - Holding/portfolio aggregation and Black-Litterman bridge export
- `black_litterman.py`
  - Structured view model (`LinearView`)
  - Regime model (`ConfidenceRegime`)
  - Config model (`BlackLittermanConfig`)
  - Full engine (`BlackLittermanEngine`) with posterior diagnostics
  - Tau/confidence/regime sensitivity utilities
- `bl_pension_optimization.py`
  - Universe construction from portfolio bridge
  - Pension-constrained allocation optimization
  - Execution optimization and reporting

## Architecture Overview

### 1) Instrument Layer

The instrument layer is object-oriented and position-aware.

- `Instrument` base class
  - Common market attributes (`currency`, `clean_market_price`, `accrued_interest`, `spread`, `market_yield`)
  - Links to `MarketContext` and `Holding`
  - Supports dirty price and default amortisation logic
- `CashInstrument`
  - Cash yield = market short rate + spread
  - Compounded roll-forward accrual
- `EquityInstrument`
  - Equity carry via dividend yield and forward return assumptions
- `FixedIncomeInstrument`
  - Clean/dirty pricing, spread duration, KRDs
  - QuantLib `DiscountingBondEngine` path
- `BulletFixedRateBond`, `CallableFixedRateBond`
  - Callable bond supports Hull-White tree engine pricing and OAS-like solve
- `SwapInstrument`
  - Vanilla/OIS swap valuation, KRDs, and curve-bump scenario handling
  - Specialized wrappers: `Euribor6mSwap`, `SofrSwap`, `EstrSwap`, `SoniaSwap`, `EquityTotalReturnSwap`
- `Holding`
  - Position-level market value and attribution buckets
- `Portfolio`
  - Aggregates holdings
  - Tracks roll-forward history
  - Exports optimizer-ready vectors via `to_black_litterman_bridge(...)`

### 2) Black-Litterman Layer

The Black-Litterman layer is implemented as a complete subsystem covering prior construction, views, uncertainty modeling, posterior estimation, and diagnostics.

#### 2.1 Prior Construction

- Equilibrium prior:
  - `pi = risk_aversion * Sigma * w_market`
- Covariance is symmetrized and regularized for numerical stability.

#### 2.2 Structured Views

Views are represented as `LinearView`:

- `name`
- `exposures` (asset-weight map; supports relative and absolute views)
- `expected_return`
- `confidence`
- `tags` (e.g., `equity`, `rates`, `inflation`, `em`) for regime-aware confidence scaling

The engine converts this into:

- Pick matrix `P`
- View return vector `Q`
- Confidence vector

#### 2.3 Omega (View Uncertainty) Modeling

Supported methods:

- Diagonal Omega:
  - `idzorek`
  - `he_litterman`
- Full-covariance Omega (non-diagonal):
  - `idzorek_full_cov` / `full_cov` / `full_cov_idzorek`
  - `he_litterman_full_cov` / `full_cov_he_litterman`
- `omega_override` for externally supplied matrices

For full-cov methods, Omega uses:

- view-space covariance from `P * tau*Sigma * P'`
- confidence-adjusted marginal variances
- non-diagonal correlation structure
- optional similarity blending from view loadings
- eigenvalue regularization for numerical stability

#### 2.3.1 Regime-Dependent Confidence

Regime logic is configured through `ConfidenceRegime` objects and `active_regime` in `BlackLittermanConfig`.

Each regime can control:

- global confidence multiplier
- per-view confidence multipliers
- tag-based confidence multipliers
- regime-level omega scale
- regime-level view-correlation scale

This enables confidence and view-uncertainty to adapt to macro conditions (e.g., `risk_on`, `risk_off`) without changing view definitions.

#### 2.4 Posterior Estimation

The posterior is solved in Kalman-update form:

- `mu_post = mu_prior + K * (Q - P*mu_prior)`
- `K = tau*Sigma*P' * inv(P*tau*Sigma*P' + Omega)`

The predictive covariance used by allocation is:

- `Sigma_post = Sigma + posterior_mean_uncertainty`

#### 2.5 Diagnostics

`BlackLittermanPosterior` provides:

- Asset-level diagnostics:
  - prior return
  - posterior return
  - adjustment (and bps)
- View-level diagnostics:
  - expected view return
  - implied prior view return
  - mispricing (`Q - P*pi`)
  - base/effective confidence under active regime
  - omega diagonal and off-diagonal concentration
- View contribution matrix:
  - decomposition of each asset’s posterior adjustment by view

#### 2.6 Sensitivity Analysis

Included utilities:

- `run_tau_sensitivity(...)`
  - supports `freeze_omega=True` mode to avoid tau/omega proportional cancellation
- `run_confidence_sensitivity(...)`
  - scales view confidence assumptions and tracks posterior impact
- `run_regime_sensitivity(...)`
  - compares posterior diagnostics across regimes (`neutral`, `risk_on`, `risk_off`, etc.)

### 3) Pension Allocation Layer

The optimizer solves a constrained penalized objective with:

- expected return reward
- variance penalty
- tracking-error penalty vs benchmark
- turnover penalty vs current holdings
- liability-duration mismatch penalty

Constraints include:

- full investment
- required expected return
- tracking error limit
- turnover limit
- liability hedge ratio floor
- duration band
- gross leverage cap
- class-level buckets (`stock` / `bond` / `swap`)
- per-asset bounds

### 4) Execution Layer

Execution now uses a multi-asset optimization framework with slice-level controls.

#### 4.1 Decision Variable and Horizon

- Decision variable is a participation-rate matrix `y[i, t]` by asset and time slice.
- Signed trades are recovered as `u[i, t] = y[i, t] * slice_volume[i, t]`.
- If target size exceeds participation capacity, horizon auto-extends by integer days.

#### 4.2 Objective Components

The execution objective combines:

- linear spread cost
- convex temporary impact cost
- transient impact cost (path-dependent via cumulative executed notional)
- cross-asset inventory risk penalty using covariance matrix
- smoothness penalty on participation trajectory

#### 4.3 Constraints

- per-asset completion equality (`sum_t u[i, t] = target_trade[i]`)
- per-slice participation bounds (`|y[i, t]| <= participation_limit`)
- trade direction consistency via sign-constrained bounds
- dynamic activity threshold to suppress micro-trades

#### 4.4 Solver and Robustness

- Primary solver: `trust-constr` with exact linear completion constraints
- Secondary solver: `SLSQP` retry
- Deterministic feasible schedule fallback (water-filling with cap enforcement)

The run reports solver status (`optimal`, `near_optimal`, or fallback reason).

## Methodology

This section describes the full modeling logic from instrument valuation to post-trade execution.

### A) Notation

- `N`: number of BL assets
- `K`: number of views
- `T`: number of execution time slices
- `w`: portfolio weight vector
- `Sigma`: asset return covariance
- `pi`: equilibrium implied return
- `P, Q`: view loading matrix and expected view vector
- `Omega`: view uncertainty matrix
- `mu_post`: Black-Litterman posterior expected return
- `u[i, t]`: traded notional for asset `i` at slice `t`
- `y[i, t]`: participation-rate decision variable (`u = y * slice_volume`)

### B) Instrument Valuation and Exposure Mapping

The portfolio layer first produces instrument-level values and risk attributes:

- Cash:
  - carry from market cash rate + spread
- Fixed income:
  - QuantLib discounting path (or analytic fallback)
  - clean/dirty price, spread duration, key-rate sensitivities
- Callable bond:
  - Hull-White tree pricing path
  - optional OAS-like solve from target dirty price
- Swaps:
  - OIS/vanilla construction with relinked curves
  - NPV and curve-bump sensitivities

Position-level holdings are then aggregated into optimizer-ready vectors:

- current weights
- benchmark weights
- market weights
- duration exposure
- liability hedge beta
- lower/upper bounds
- asset class labels

### C) Black-Litterman Estimation

#### C.1 Prior

Equilibrium return prior:

- `pi = delta * Sigma * w_market`

`Sigma` is regularized to ensure stable inversion and positive semidefiniteness.

#### C.2 Views

Views are linear constraints over returns:

- `P * r = Q`

Each view has:

- direction (`exposures`)
- expected spread/absolute return (`expected_return`)
- confidence and semantic tags (`tags`)

#### C.3 Regime-Dependent Confidence

Effective confidence is derived from:

- base confidence
- global regime scalar
- per-view scalar
- tag-level scalar

This supports macro overlays (for example `risk_on`, `risk_off`) without changing base views.

#### C.4 Omega Construction

Supported uncertainty structures:

- diagonal (`idzorek`, `he_litterman`)
- full-covariance (non-diagonal) variants (`*_full_cov`)

Full-cov Omega blends:

- view-space covariance from `P * tau*Sigma * P'`
- confidence-adjusted marginal variances
- correlation regularization/capping
- optional view-loading similarity blending

#### C.5 Posterior

Kalman-style update:

- `mu_post = mu_prior + K * (Q - P*mu_prior)`
- `K = tau*Sigma*P' * inv(P*tau*Sigma*P' + Omega)`

Predictive covariance used by allocation:

- `Sigma_post = Sigma + posterior_mean_uncertainty`

### D) Strategic Allocation Optimization

The allocation problem is solved as constrained nonlinear optimization.

#### D.1 Objective

Minimize:

- `-w'mu_post`
- `+ lambda_risk * w'Sigma_post*w`
- `+ lambda_te * (w-w_b)'Sigma_post(w-w_b)`
- `+ lambda_turn * ||w-w_current||^2`
- `+ lambda_dur * (w'duration - target_duration)^2`

#### D.2 Policy Constraints

- full investment (`sum(w)=1`)
- required return floor
- tracking error cap
- turnover cap
- liability hedge ratio floor
- duration band
- gross leverage cap
- class bucket bounds (`stock/bond/swap`)
- per-asset bounds

A feasibility guard probes max achievable return under non-return constraints before final solve.

### E) Multi-Asset Optimal Execution

Execution is solved jointly across active assets and slices.

#### E.1 Decision Variables and Horizon

- optimize `y[i, t]` under participation bounds
- convert to trades `u[i, t] = y[i, t] * slice_volume[i, t]`
- auto-extend horizon if parent order exceeds one-day participation capacity

#### E.2 Objective

Total execution objective combines:

- spread cost
- temporary impact
- transient impact (path-dependent)
- cross-asset inventory risk (uses risk covariance)
- smoothness penalty

#### E.3 Constraints and Robustness

- exact completion per asset (`sum_t u[i, t] = target_i`)
- participation bounds by slice
- sign consistency with parent order direction
- dynamic threshold to filter micro-trades

Solver sequence:

- `trust-constr` primary
- `SLSQP` retry
- deterministic cap-feasible fallback

### F) Diagnostics and Governance Outputs

The run emits diagnostics suitable for model review:

- BL asset/view diagnostics and contribution decomposition
- tau/confidence/regime sensitivity tables
- portfolio-level metrics (return, vol, TE, turnover, hedge ratio, duration)
- execution diagnostics (solver status, horizon extension, per-asset cost buckets)

## Data Pipeline

This project uses an explicit, stage-based data pipeline from market assumptions to trade schedule.

### 1) Input Data Domains

- Instrument static data:
  - identifiers, asset class, currency, maturity, coupon, bounds
- Holdings data:
  - quantity, book clean price, allocation notional override
- Market data:
  - discount/projection curves
  - cash rates
  - swap par assumptions
  - equity forward return assumptions
- Risk/optimization data:
  - covariance matrix assumptions
  - benchmark and market weights
  - pension policy constraints
- Execution data:
  - spreads, impact coefficients, ADV, daily vol, volume profile

### 2) Pipeline Stages

1. Build `MarketContext` and instrument universe.
2. Link instruments to market and holdings.
3. Aggregate holdings in `Portfolio`.
4. Convert portfolio to BL bridge vectors.
5. Build covariance and structured views.
6. Run BL engine to obtain posterior moments and diagnostics.
7. Solve pension allocation with policy constraints.
8. Convert allocation deltas to target trade notionals.
9. Run multi-asset execution optimizer.
10. Generate reporting tables and execution schedules.

### 3) Validation and Quality Checks

- shape and dimension validation for vectors/matrices
- covariance regularization and PSD stabilization
- view asset reference checks
- return-floor feasibility check before final allocation solve
- execution capacity check via horizon extension
- deterministic fallback schedule to guarantee executable output

### 4) Data Lineage (What Feeds What)

- `instruments.py`:
  - produces bridge vectors and instrument diagnostics
- `black_litterman.py`:
  - consumes bridge + covariance + views and returns posterior moments
- `bl_pension_optimization.py`:
  - consumes posterior moments and policy/execution inputs to produce final allocation and schedule

## End-to-End Optimization Flow

The end-to-end optimization flow is:

1. Define market state and instrument universe.
2. Value holdings and compute portfolio-level exposures.
3. Build optimizer universe (`assets`, classes, weights, bounds, durations).
4. Construct BL prior from `market_weights` and covariance.
5. Encode structured views and select active regime.
6. Build Omega (diagonal or full-cov) and compute posterior.
7. Run BL diagnostics and sensitivity analyses.
8. Solve strategic allocation under pension policy constraints.
9. Compute trade list from `optimal_weights - current_weights`.
10. Build execution inputs (cost, ADV, profile, risk aversion).
11. Solve multi-asset execution with capacity-aware horizon.
12. Publish final report package (allocation, risks, costs, schedules).

## Requirements

- Python 3.9+
- `numpy`
- `pandas`
- `scipy`
- `QuantLib` (recommended; QuantLib pricing paths are enabled by default when available)

Install:

```bash
pip install numpy pandas scipy QuantLib
```

## Run

```bash
python3 bl_pension_optimization.py
```

Main output sections include:

- Black-Litterman configuration
- BL asset diagnostics
- BL view diagnostics
- BL view contribution matrix
- BL tau, confidence, and regime sensitivity tables
- optimal strategic allocation
- portfolio risk/return metrics
- trade list and execution schedules
- execution diagnostics (solver status, horizon extension, cost decomposition)

## Unit Tests

The repository includes `unittest` coverage for:

- Black-Litterman engine behavior (`tests/test_black_litterman.py`)
- Execution optimizer constraints and completion (`tests/test_execution.py`)
- Instrument/portfolio bridge and QuantLib paths (`tests/test_instruments.py`)

Run all tests:

```bash
python3 -m unittest discover -s tests -v
```

## Key Configuration Points

- `build_demo_market()` in `instruments.py`
  - discount/projection/cash/swap curve assumptions
- `build_demo_portfolio()` in `instruments.py`
  - instrument universe, bounds, hedge metrics, benchmark/market weights, holding notionals
- `build_demo_universe()` in `bl_pension_optimization.py`
  - covariance assumptions
  - structured BL views
  - BL config (`tau`, `risk_aversion`, `omega_method`, confidence limits, full-cov controls, active regime)
  - regime map (`ConfidenceRegime`) for regime-dependent confidence/Omega behavior
- `ObjectiveWeights(...)` in `bl_pension_optimization.py`
  - risk/TE/turnover/duration penalty calibration
- `build_demo_execution_inputs()` in `bl_pension_optimization.py`
  - execution costs, liquidity, and horizon assumptions
  - volume profile (`volume_curve`)
  - transient impact and smoothness calibration
  - minimum trade threshold and auto horizon extension controls

## Notes

- This repository is for research and engineering purposes and does not constitute investment advice.
- Replace synthetic assumptions with real market/liability/execution data for production use.
- If QuantLib is unavailable, instrument pricing paths automatically fall back to analytic approximations.
- Feasibility checks are included for allocation return targets under policy constraints.
