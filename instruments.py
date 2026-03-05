#!/usr/bin/env python3
"""
Instrument and portfolio layer for pension optimization workflows.

This module focuses on:
1) Instrument abstractions for cash, equities, bonds, and swaps.
2) Holding-level valuation and attribution hooks.
3) Portfolio aggregation and bridge utilities to Black-Litterman inputs.

QuantLib support is optional. If QuantLib is unavailable, pricing uses
analytic approximations designed for scenario and optimization workflows.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import date
from math import exp
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    import QuantLib as ql  # type: ignore

    HAS_QUANTLIB = True
except Exception:
    HAS_QUANTLIB = False


def to_ql_date(d: date) -> "ql.Date":
    """Convert Python date to QuantLib Date."""
    if not HAS_QUANTLIB:
        raise RuntimeError("QuantLib is not available.")
    return ql.Date(d.day, d.month, d.year)


def from_ql_date(d: "ql.Date") -> date:
    """Convert QuantLib Date to Python date."""
    return date(d.year(), d.month(), d.dayOfMonth())


def ql_day_count(day_count: str) -> "ql.DayCounter":
    """Map textual day-count convention into QuantLib day counter."""
    if not HAS_QUANTLIB:
        raise RuntimeError("QuantLib is not available.")
    dc = day_count.upper()
    if dc in {"ACT/365F", "ACT365F", "ACTUAL/365"}:
        return ql.Actual365Fixed()
    if dc in {"ACT/360", "ACT360", "ACTUAL/360"}:
        return ql.Actual360()
    if dc in {"30/360", "30E/360"}:
        return ql.Thirty360(ql.Thirty360.BondBasis)
    return ql.Actual365Fixed()


def ql_calendar(currency: str) -> "ql.Calendar":
    """Map currency code into a reasonable QuantLib calendar."""
    if not HAS_QUANTLIB:
        raise RuntimeError("QuantLib is not available.")
    ccy = currency.upper()
    if ccy == "USD":
        return ql.UnitedStates(ql.UnitedStates.GovernmentBond)
    if ccy == "EUR":
        return ql.TARGET()
    if ccy == "GBP":
        return ql.UnitedKingdom(ql.UnitedKingdom.Exchange)
    return ql.NullCalendar()


def ql_period_from_frequency(payment_frequency: int) -> "ql.Period":
    """Translate payments per year into a QuantLib period."""
    if not HAS_QUANTLIB:
        raise RuntimeError("QuantLib is not available.")
    freq = max(int(payment_frequency), 1)
    if freq == 1:
        return ql.Period(ql.Annual)
    if freq == 2:
        return ql.Period(ql.Semiannual)
    if freq == 4:
        return ql.Period(ql.Quarterly)
    if freq == 12:
        return ql.Period(ql.Monthly)
    months = max(int(round(12.0 / freq)), 1)
    return ql.Period(months, ql.Months)


def ql_swap_tenor(valuation_date: date, maturity_date: date) -> "ql.Period":
    """Build swap tenor period from valuation date to maturity date."""
    if not HAS_QUANTLIB:
        raise RuntimeError("QuantLib is not available.")
    months = max(1, int(round(year_fraction(valuation_date, maturity_date) * 12.0)))
    return ql.Period(months, ql.Months)


def build_ql_zero_curve_handle(
    curve_nodes: Dict[float, float],
    valuation_date: date,
    currency: str,
    day_count: str,
) -> "ql.YieldTermStructureHandle":
    """Create a QuantLib zero curve handle from tenor-year nodes."""
    if not HAS_QUANTLIB:
        raise RuntimeError("QuantLib is not available.")

    ql_eval = to_ql_date(valuation_date)
    ql.Settings.instance().evaluationDate = ql_eval
    calendar = ql_calendar(currency)
    dc = ql_day_count(day_count)

    if not curve_nodes:
        flat = ql.FlatForward(ql_eval, 0.0, dc)
        flat.enableExtrapolation()
        return ql.YieldTermStructureHandle(flat)

    sorted_nodes = sorted((float(k), float(v)) for k, v in curve_nodes.items())
    first_rate = sorted_nodes[0][1]
    dates = [ql_eval]
    rates = [first_rate]

    last_serial = ql_eval.serialNumber()
    for tenor, rate in sorted_nodes:
        days = max(1, int(round(tenor * 365.0)))
        node_date = calendar.advance(ql_eval, ql.Period(days, ql.Days), ql.ModifiedFollowing)
        if node_date.serialNumber() <= last_serial:
            node_date = ql.Date(last_serial + 1)
        dates.append(node_date)
        rates.append(rate)
        last_serial = node_date.serialNumber()

    curve = ql.ZeroCurve(dates, rates, dc, calendar, ql.Linear(), ql.Continuous, ql.Annual)
    curve.enableExtrapolation()
    return ql.YieldTermStructureHandle(curve)


def add_months(d: date, months: int) -> date:
    """Add months to a date without external dependencies."""
    y = d.year + (d.month - 1 + months) // 12
    m = (d.month - 1 + months) % 12 + 1
    day = min(
        d.day,
        [
            31,
            29 if (y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)) else 28,
            31,
            30,
            31,
            30,
            31,
            31,
            30,
            31,
            30,
            31,
        ][m - 1],
    )
    return date(y, m, day)


def year_fraction(start: date, end: date, basis: str = "ACT/365F") -> float:
    """Compute year fraction under a simple day-count convention."""
    if end <= start:
        return 0.0
    days = (end - start).days
    if basis.upper() == "30/360":
        return days / 360.0
    return days / 365.0


def linear_interp_curve(curve: Dict[float, float], tenor: float) -> float:
    """Interpolate a curve represented by tenor-year -> zero-rate."""
    if not curve:
        return 0.0
    t = max(float(tenor), 1e-6)
    tenors = sorted(curve)
    if t <= tenors[0]:
        return float(curve[tenors[0]])
    if t >= tenors[-1]:
        return float(curve[tenors[-1]])
    for t0, t1 in zip(tenors[:-1], tenors[1:]):
        if t0 <= t <= t1:
            r0 = curve[t0]
            r1 = curve[t1]
            w = (t - t0) / max(t1 - t0, 1e-12)
            return float((1.0 - w) * r0 + w * r1)
    return float(curve[tenors[-1]])


@dataclass
class MarketContext:
    """Market container with curves and rates used by instruments."""

    valuation_date: date
    cash_rates: Dict[str, float] = field(default_factory=dict)
    discount_curves: Dict[str, Dict[float, float]] = field(default_factory=dict)
    projection_curves: Dict[str, Dict[float, float]] = field(default_factory=dict)
    swap_par_rates: Dict[str, Dict[float, float]] = field(default_factory=dict)
    equity_forward_returns: Dict[str, float] = field(default_factory=dict)

    def clone(self) -> "MarketContext":
        """Deep clone market object for scenario analysis."""
        return deepcopy(self)

    def with_valuation_date(self, new_date: date) -> "MarketContext":
        """Return a cloned market with updated valuation date."""
        cloned = self.clone()
        cloned.valuation_date = new_date
        return cloned

    def get_cash_rate(self, currency: str) -> float:
        """Return short cash rate for a currency."""
        return float(self.cash_rates.get(currency, 0.0))

    def get_discount_rate(self, curve_name: str, tenor_years: float) -> float:
        """Return interpolated zero rate from discount curve."""
        curve = self.discount_curves.get(curve_name, {})
        return linear_interp_curve(curve, tenor_years)

    def get_projection_rate(self, curve_name: str, tenor_years: float) -> float:
        """Return interpolated zero rate from projection curve."""
        curve = self.projection_curves.get(curve_name, {})
        return linear_interp_curve(curve, tenor_years)

    def get_swap_par_rate(self, index_name: str, maturity_years: float) -> float:
        """Return interpolated par swap rate for a given index and maturity."""
        curve = self.swap_par_rates.get(index_name, {})
        if curve:
            return linear_interp_curve(curve, maturity_years)
        return self.get_projection_rate(index_name, maturity_years)

    def bump_discount_key_rate(
        self, curve_name: str, tenor_years: float, bump_bp: float
    ) -> "MarketContext":
        """Return market scenario with one bumped discount key rate."""
        bumped = self.clone()
        curve = dict(bumped.discount_curves.get(curve_name, {}))
        curve[float(tenor_years)] = curve.get(float(tenor_years), linear_interp_curve(curve, tenor_years))
        curve[float(tenor_years)] += bump_bp * 1e-4
        bumped.discount_curves[curve_name] = curve
        return bumped

    def bump_projection_key_rate(
        self, curve_name: str, tenor_years: float, bump_bp: float
    ) -> "MarketContext":
        """Return market scenario with one bumped projection key rate."""
        bumped = self.clone()
        curve = dict(bumped.projection_curves.get(curve_name, {}))
        curve[float(tenor_years)] = curve.get(float(tenor_years), linear_interp_curve(curve, tenor_years))
        curve[float(tenor_years)] += bump_bp * 1e-4
        bumped.projection_curves[curve_name] = curve
        return bumped


@dataclass
class RollForwardResult:
    """Simple holding attribution bucket from one roll-forward step."""

    realized_flows: float = 0.0
    accrued_income: float = 0.0
    amortisation: float = 0.0
    ending_clean_price: float = 0.0


class Instrument:
    """Base instrument abstraction with generic market linkage."""

    def __init__(
        self,
        instrument_id: str,
        asset_class: str,
        currency: str,
        clean_market_price: float,
        accrued_interest: float = 0.0,
        spread: float = 0.0,
        market_yield: float = 0.0,
        duration_exposure: float = 0.0,
        liability_hedge_beta: float = 0.0,
        lower_bound: float = -1.0,
        upper_bound: float = 1.0,
        market_weight: float = 0.0,
        benchmark_weight: float = 0.0,
        include_in_bl: bool = True,
    ) -> None:
        self.instrument_id = instrument_id
        self.asset_class = asset_class
        self.currency = currency
        self.clean_market_price = float(clean_market_price)
        self.accrued_interest = float(accrued_interest)
        self.spread = float(spread)
        self.market_yield = float(market_yield)
        self.duration_exposure = float(duration_exposure)
        self.liability_hedge_beta = float(liability_hedge_beta)
        self.lower_bound = float(lower_bound)
        self.upper_bound = float(upper_bound)
        self.market_weight = float(market_weight)
        self.benchmark_weight = float(benchmark_weight)
        self.include_in_bl = bool(include_in_bl)

        self.market: Optional[MarketContext] = None
        self.holdings: List["Holding"] = []

    @property
    def dirty_market_price(self) -> float:
        """Dirty market price from clean plus accrued."""
        return self.clean_market_price + self.accrued_interest

    def link_market(self, market: MarketContext) -> None:
        """Attach a market snapshot to instrument."""
        self.market = market

    def link_holding(self, holding: "Holding") -> None:
        """Attach holding reference to instrument."""
        self.holdings.append(holding)

    def default_amortisation(self, book_clean_price: float, elapsed_years: float) -> float:
        """Default amortisation proxy for generic instruments."""
        carry = book_clean_price * (self.market_yield + self.spread) * elapsed_years
        pull_to_par = (100.0 - book_clean_price) * min(elapsed_years, 1.0)
        return carry + 0.1 * pull_to_par

    def market_value(self, quantity: float) -> float:
        """Generic market value as quantity times dirty price."""
        return float(quantity) * self.dirty_market_price

    def roll_forward(
        self,
        start_date: date,
        end_date: date,
        quantity: float,
        book_clean_price: float,
        **_: object,
    ) -> RollForwardResult:
        """Generic roll-forward attribution placeholder."""
        elapsed = year_fraction(start_date, end_date)
        accrued = quantity * self.dirty_market_price * (self.market_yield + self.spread) * elapsed
        amort = quantity * self.default_amortisation(book_clean_price, elapsed)
        return RollForwardResult(
            realized_flows=0.0,
            accrued_income=float(accrued),
            amortisation=float(amort),
            ending_clean_price=float(self.clean_market_price),
        )


class CashInstrument(Instrument):
    """Cash instrument with compounded carry roll-forward."""

    def __init__(
        self,
        instrument_id: str,
        currency: str,
        spread: float = 0.0,
        market_weight: float = 0.0,
        benchmark_weight: float = 0.0,
        include_in_bl: bool = False,
    ) -> None:
        super().__init__(
            instrument_id=instrument_id,
            asset_class="cash",
            currency=currency,
            clean_market_price=1.0,
            accrued_interest=0.0,
            spread=spread,
            market_yield=0.0,
            duration_exposure=0.0,
            liability_hedge_beta=0.0,
            lower_bound=0.0,
            upper_bound=1.0,
            market_weight=market_weight,
            benchmark_weight=benchmark_weight,
            include_in_bl=include_in_bl,
        )

    def cash_yield(self, market: Optional[MarketContext] = None) -> float:
        """Cash yield as market cash rate plus spread."""
        market_to_use = market if market is not None else self.market
        if market_to_use is None:
            return self.spread
        return market_to_use.get_cash_rate(self.currency) + self.spread

    def market_value(self, quantity: float) -> float:
        """Cash market value equals currency amount."""
        return float(quantity)

    def roll_forward(
        self,
        start_date: date,
        end_date: date,
        quantity: float,
        book_clean_price: float,
        **_: object,
    ) -> RollForwardResult:
        """Compound cash over period using currency cash rate."""
        elapsed = year_fraction(start_date, end_date)
        yld = self.cash_yield()
        accrued = float(quantity) * ((1.0 + yld) ** elapsed - 1.0)
        return RollForwardResult(
            realized_flows=0.0,
            accrued_income=accrued,
            amortisation=0.0,
            ending_clean_price=1.0,
        )


class EquityInstrument(Instrument):
    """Simple equity instrument with optional dividend carry."""

    def __init__(
        self,
        instrument_id: str,
        currency: str,
        clean_market_price: float,
        dividend_yield: float = 0.0,
        spread: float = 0.0,
        market_yield: float = 0.0,
        duration_exposure: float = 0.0,
        liability_hedge_beta: float = 0.0,
        lower_bound: float = 0.0,
        upper_bound: float = 1.0,
        market_weight: float = 0.0,
        benchmark_weight: float = 0.0,
    ) -> None:
        super().__init__(
            instrument_id=instrument_id,
            asset_class="stock",
            currency=currency,
            clean_market_price=clean_market_price,
            accrued_interest=0.0,
            spread=spread,
            market_yield=market_yield,
            duration_exposure=duration_exposure,
            liability_hedge_beta=liability_hedge_beta,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            market_weight=market_weight,
            benchmark_weight=benchmark_weight,
            include_in_bl=True,
        )
        self.dividend_yield = float(dividend_yield)

    def expected_forward_return(self, market: Optional[MarketContext] = None) -> float:
        """Forward total return from market assumptions plus dividend carry."""
        market_to_use = market if market is not None else self.market
        fwd = 0.0 if market_to_use is None else market_to_use.equity_forward_returns.get(self.instrument_id, 0.0)
        return float(fwd + self.dividend_yield + self.spread)

    def roll_forward(
        self,
        start_date: date,
        end_date: date,
        quantity: float,
        book_clean_price: float,
        **_: object,
    ) -> RollForwardResult:
        """Equity roll-forward with dividend accrual bucket."""
        elapsed = year_fraction(start_date, end_date)
        accrued = quantity * self.clean_market_price * self.dividend_yield * elapsed
        return RollForwardResult(
            realized_flows=0.0,
            accrued_income=float(accrued),
            amortisation=0.0,
            ending_clean_price=float(self.clean_market_price),
        )


class FixedIncomeInstrument(Instrument):
    """Fixed-income base class with pricing, spread duration, and KRD helpers."""

    def __init__(
        self,
        instrument_id: str,
        currency: str,
        issue_date: date,
        maturity_date: date,
        coupon_rate: float,
        clean_market_price: float = 100.0,
        accrued_interest: float = 0.0,
        spread: float = 0.0,
        market_yield: float = 0.0,
        payment_frequency: int = 2,
        day_count: str = "ACT/365F",
        face_value: float = 100.0,
        discount_curve_name: str = "USD_OIS",
        duration_exposure: float = 0.0,
        liability_hedge_beta: float = 0.0,
        lower_bound: float = 0.0,
        upper_bound: float = 1.0,
        market_weight: float = 0.0,
        benchmark_weight: float = 0.0,
        use_quantlib: bool = False,
    ) -> None:
        super().__init__(
            instrument_id=instrument_id,
            asset_class="bond",
            currency=currency,
            clean_market_price=clean_market_price,
            accrued_interest=accrued_interest,
            spread=spread,
            market_yield=market_yield,
            duration_exposure=duration_exposure,
            liability_hedge_beta=liability_hedge_beta,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            market_weight=market_weight,
            benchmark_weight=benchmark_weight,
            include_in_bl=True,
        )
        self.issue_date = issue_date
        self.maturity_date = maturity_date
        self.coupon_rate = float(coupon_rate)
        self.payment_frequency = int(payment_frequency)
        self.day_count = day_count
        self.face_value = float(face_value)
        self.discount_curve_name = discount_curve_name
        self.use_quantlib = bool(use_quantlib and HAS_QUANTLIB)

    def _ql_set_evaluation_date(self, market: MarketContext) -> "ql.Date":
        """Set QuantLib evaluation date and return QuantLib date object."""
        ql_eval = to_ql_date(market.valuation_date)
        ql.Settings.instance().evaluationDate = ql_eval
        return ql_eval

    def _ql_discount_curve_handle(
        self,
        market: MarketContext,
        z_spread: float = 0.0,
    ) -> "ql.YieldTermStructureHandle":
        """Build discount curve handle, optionally applying z-spread."""
        base = build_ql_zero_curve_handle(
            curve_nodes=market.discount_curves.get(self.discount_curve_name, {}),
            valuation_date=market.valuation_date,
            currency=self.currency,
            day_count=self.day_count,
        )
        if abs(z_spread) < 1e-16:
            return base
        spread_quote = ql.QuoteHandle(ql.SimpleQuote(float(z_spread)))
        spreaded = ql.ZeroSpreadedTermStructure(base, spread_quote)
        spreaded.enableExtrapolation()
        return ql.YieldTermStructureHandle(spreaded)

    def _ql_bond_schedule(self) -> "ql.Schedule":
        """Create QuantLib schedule for fixed-rate bond coupons."""
        calendar = ql_calendar(self.currency)
        issue = to_ql_date(self.issue_date)
        maturity = to_ql_date(self.maturity_date)
        return ql.Schedule(
            issue,
            maturity,
            ql_period_from_frequency(self.payment_frequency),
            calendar,
            ql.Unadjusted,
            ql.Unadjusted,
            ql.DateGeneration.Backward,
            False,
        )

    def _ql_fixed_rate_bond(
        self,
        market: MarketContext,
        z_spread: float = 0.0,
    ) -> "ql.FixedRateBond":
        """Build a QuantLib fixed-rate bond with discounting engine."""
        self._ql_set_evaluation_date(market)
        schedule = self._ql_bond_schedule()
        bond = ql.FixedRateBond(
            0,
            self.face_value,
            schedule,
            [self.coupon_rate],
            ql_day_count(self.day_count),
        )
        engine = ql.DiscountingBondEngine(self._ql_discount_curve_handle(market, z_spread=z_spread))
        bond.setPricingEngine(engine)
        return bond

    def schedule(self) -> List[date]:
        """Generate coupon schedule from issue to maturity."""
        step = max(1, int(12 / max(self.payment_frequency, 1)))
        d = self.maturity_date
        dates = [d]
        while d > self.issue_date:
            d = add_months(d, -step)
            if d > self.issue_date:
                dates.append(d)
        return sorted(dates)

    def accrued_interest_on(self, valuation_date: date) -> float:
        """Compute accrued coupon interest using straight-line accrual."""
        if valuation_date <= self.issue_date or valuation_date >= self.maturity_date:
            return 0.0
        schedule = self.schedule()
        prev_coupon = self.issue_date
        next_coupon = self.maturity_date
        for d in schedule:
            if d <= valuation_date:
                prev_coupon = d
            if d > valuation_date:
                next_coupon = d
                break
        total = year_fraction(prev_coupon, next_coupon, self.day_count)
        done = year_fraction(prev_coupon, valuation_date, self.day_count)
        frac = 0.0 if total <= 0 else done / total
        coupon_amt = self.face_value * self.coupon_rate / self.payment_frequency
        return float(max(frac, 0.0) * coupon_amt)

    def _yield_level(self, market: Optional[MarketContext] = None, z_spread: float = 0.0) -> float:
        """Compute all-in pricing yield used by analytic PV."""
        market_to_use = market if market is not None else self.market
        tenor = year_fraction(
            market_to_use.valuation_date if market_to_use is not None else date.today(),
            self.maturity_date,
        )
        curve_yield = (
            0.0
            if market_to_use is None
            else market_to_use.get_discount_rate(self.discount_curve_name, max(tenor, 0.25))
        )
        base = self.market_yield if self.market_yield > 0 else curve_yield
        return float(base + self.spread + z_spread)

    def calc_clean_market_price(
        self,
        market: Optional[MarketContext] = None,
        z_spread: float = 0.0,
    ) -> float:
        """Calculate clean market price using QuantLib or analytic fallback."""
        if self.use_quantlib and HAS_QUANTLIB:
            market_to_use = market if market is not None else self.market
            if market_to_use is not None:
                try:
                    bond = self._ql_fixed_rate_bond(market_to_use, z_spread=z_spread)
                    ql_eval = self._ql_set_evaluation_date(market_to_use)
                    clean = float(bond.cleanPrice())
                    accrued = float(bond.accruedAmount(ql_eval))
                    self.clean_market_price = clean
                    self.accrued_interest = accrued
                    return clean
                except Exception:
                    # Fall through to analytic fallback for robustness.
                    pass

        market_to_use = market if market is not None else self.market
        valuation_date = date.today() if market_to_use is None else market_to_use.valuation_date
        yld = self._yield_level(market=market_to_use, z_spread=z_spread)
        coupon_amt = self.face_value * self.coupon_rate / self.payment_frequency

        dirty = 0.0
        for pay_date in self.schedule():
            if pay_date <= valuation_date:
                continue
            t = year_fraction(valuation_date, pay_date, self.day_count)
            df = exp(-yld * t)
            cf = coupon_amt
            if pay_date >= self.maturity_date:
                cf += self.face_value
            dirty += cf * df
        accrued = self.accrued_interest_on(valuation_date)
        return float(dirty - accrued)

    def calc_dirty_market_price(
        self,
        market: Optional[MarketContext] = None,
        z_spread: float = 0.0,
    ) -> float:
        """Calculate dirty price from QuantLib or clean+accrued fallback."""
        if self.use_quantlib and HAS_QUANTLIB:
            market_to_use = market if market is not None else self.market
            if market_to_use is not None:
                try:
                    bond = self._ql_fixed_rate_bond(market_to_use, z_spread=z_spread)
                    ql_eval = self._ql_set_evaluation_date(market_to_use)
                    dirty = float(bond.dirtyPrice())
                    clean = float(bond.cleanPrice())
                    accrued = float(bond.accruedAmount(ql_eval))
                    self.clean_market_price = clean
                    self.accrued_interest = accrued
                    return dirty
                except Exception:
                    # Fall through to analytic fallback for robustness.
                    pass

        market_to_use = market if market is not None else self.market
        valuation_date = date.today() if market_to_use is None else market_to_use.valuation_date
        clean = self.calc_clean_market_price(market=market_to_use, z_spread=z_spread)
        accrued = self.accrued_interest_on(valuation_date)
        return float(clean + accrued)

    def calc_spread_duration(self, market: Optional[MarketContext] = None, bump_bp: float = 1.0) -> float:
        """Calculate spread duration by central finite differences."""
        b = bump_bp * 1e-4
        p0 = self.calc_dirty_market_price(market=market, z_spread=0.0)
        p_up = self.calc_dirty_market_price(market=market, z_spread=+b)
        p_dn = self.calc_dirty_market_price(market=market, z_spread=-b)
        if abs(p0) < 1e-12:
            return 0.0
        return float(-(p_up - p_dn) / (2.0 * p0 * b))

    def calc_krds(
        self,
        market: Optional[MarketContext] = None,
        tenors: Sequence[float] = (1.0, 2.0, 5.0, 10.0, 20.0),
        bump_bp: float = 1.0,
    ) -> Dict[float, float]:
        """Calculate key-rate durations by bumping discount curve nodes."""
        market_to_use = market if market is not None else self.market
        if market_to_use is None:
            return {float(t): 0.0 for t in tenors}
        p0 = self.calc_dirty_market_price(market=market_to_use)
        if abs(p0) < 1e-12:
            return {float(t): 0.0 for t in tenors}
        out: Dict[float, float] = {}
        for t in tenors:
            up = market_to_use.bump_discount_key_rate(self.discount_curve_name, t, bump_bp)
            dn = market_to_use.bump_discount_key_rate(self.discount_curve_name, t, -bump_bp)
            p_up = self.calc_dirty_market_price(market=up)
            p_dn = self.calc_dirty_market_price(market=dn)
            out[float(t)] = float(-(p_up - p_dn) / (2.0 * p0 * bump_bp * 1e-4))
        return out

    def market_value(self, quantity: float) -> float:
        """Bond market value from face notional and dirty price."""
        return float(quantity) * self.dirty_market_price / 100.0

    def roll_forward(
        self,
        start_date: date,
        end_date: date,
        quantity: float,
        book_clean_price: float,
        **_: object,
    ) -> RollForwardResult:
        """Roll-forward with coupon/redemption flows and amortisation."""
        coupon_amt = self.face_value * self.coupon_rate / self.payment_frequency
        realized = 0.0
        for d in self.schedule():
            if start_date < d <= end_date:
                realized += quantity * coupon_amt / 100.0
        if start_date < self.maturity_date <= end_date:
            realized += quantity * self.face_value / 100.0

        elapsed = year_fraction(start_date, end_date, self.day_count)
        amort = quantity * self.default_amortisation(book_clean_price, elapsed) / 100.0
        end_market = self.market.with_valuation_date(end_date) if self.market is not None else None
        ending_clean = self.calc_clean_market_price(market=end_market)
        return RollForwardResult(
            realized_flows=float(realized),
            accrued_income=float(realized),
            amortisation=float(amort),
            ending_clean_price=float(ending_clean),
        )


class BulletFixedRateBond(FixedIncomeInstrument):
    """Plain fixed-rate bond."""


class CallableFixedRateBond(FixedIncomeInstrument):
    """Callable fixed-rate bond with optional call-date truncation."""

    def __init__(
        self,
        *args: object,
        first_call_date: Optional[date] = None,
        call_price: float = 100.0,
        **kwargs: object,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.first_call_date = first_call_date
        self.call_price = float(call_price)

    def _ql_callable_bond(
        self,
        market: MarketContext,
        z_spread: float = 0.0,
    ) -> "ql.CallableFixedRateBond":
        """Build QuantLib callable bond with Hull-White tree engine."""
        self._ql_set_evaluation_date(market)
        schedule = self._ql_bond_schedule()
        issue = to_ql_date(self.issue_date)

        callability_schedule = ql.CallabilitySchedule()
        if self.first_call_date is not None and self.first_call_date > market.valuation_date:
            callability_schedule.append(
                ql.Callability(
                    ql.BondPrice(self.call_price, ql.BondPrice.Clean),
                    ql.Callability.Call,
                    to_ql_date(self.first_call_date),
                )
            )

        callable_bond = ql.CallableFixedRateBond(
            0,
            self.face_value,
            schedule,
            [self.coupon_rate],
            ql_day_count(self.day_count),
            ql.Unadjusted,
            self.face_value,
            issue,
            callability_schedule,
        )

        discount_handle = self._ql_discount_curve_handle(market, z_spread=z_spread)
        model = ql.HullWhite(discount_handle)
        engine = ql.TreeCallableFixedRateBondEngine(model, 80)
        callable_bond.setPricingEngine(engine)
        return callable_bond

    def calc_clean_market_price(
        self,
        market: Optional[MarketContext] = None,
        z_spread: float = 0.0,
    ) -> float:
        """Price callable bond with QuantLib tree model when enabled."""
        if self.use_quantlib and HAS_QUANTLIB:
            market_to_use = market if market is not None else self.market
            if market_to_use is not None:
                try:
                    bond = self._ql_callable_bond(market_to_use, z_spread=z_spread)
                    ql_eval = self._ql_set_evaluation_date(market_to_use)
                    clean = float(bond.cleanPrice())
                    accrued = float(bond.accruedAmount(ql_eval))
                    self.clean_market_price = clean
                    self.accrued_interest = accrued
                    return clean
                except Exception:
                    pass
        return super().calc_clean_market_price(market=market, z_spread=z_spread)

    def calc_dirty_market_price(
        self,
        market: Optional[MarketContext] = None,
        z_spread: float = 0.0,
    ) -> float:
        """Return callable bond dirty price with QuantLib tree model when enabled."""
        if self.use_quantlib and HAS_QUANTLIB:
            market_to_use = market if market is not None else self.market
            if market_to_use is not None:
                try:
                    bond = self._ql_callable_bond(market_to_use, z_spread=z_spread)
                    ql_eval = self._ql_set_evaluation_date(market_to_use)
                    dirty = float(bond.dirtyPrice())
                    clean = float(bond.cleanPrice())
                    accrued = float(bond.accruedAmount(ql_eval))
                    self.clean_market_price = clean
                    self.accrued_interest = accrued
                    return dirty
                except Exception:
                    pass
        return super().calc_dirty_market_price(market=market, z_spread=z_spread)

    def solve_oas_from_target_dirty_price(
        self,
        target_dirty_price: float,
        market: Optional[MarketContext] = None,
        low: float = -0.05,
        high: float = 0.05,
        tol: float = 1e-8,
        max_iter: int = 100,
    ) -> float:
        """Solve OAS-like spread from target dirty price by bisection."""
        lo = float(low)
        hi = float(high)
        for _ in range(max_iter):
            mid = 0.5 * (lo + hi)
            p_mid = self.calc_dirty_market_price(market=market, z_spread=mid)
            if abs(p_mid - target_dirty_price) < tol:
                return mid
            p_lo = self.calc_dirty_market_price(market=market, z_spread=lo)
            if (p_lo - target_dirty_price) * (p_mid - target_dirty_price) <= 0:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)

    def roll_forward(
        self,
        start_date: date,
        end_date: date,
        quantity: float,
        book_clean_price: float,
        actual_call_date: Optional[date] = None,
        **_: object,
    ) -> RollForwardResult:
        """Roll-forward with optional truncation at actual call date."""
        effective_end = end_date
        if actual_call_date is not None and start_date < actual_call_date <= end_date:
            effective_end = actual_call_date

        base = super().roll_forward(
            start_date=start_date,
            end_date=effective_end,
            quantity=quantity,
            book_clean_price=book_clean_price,
        )
        if effective_end != end_date:
            base.realized_flows += quantity * self.call_price / 100.0
            base.ending_clean_price = self.call_price
        return base


class SwapInstrument(Instrument):
    """Base swap abstraction with vanilla fixed-float analytics."""

    def __init__(
        self,
        instrument_id: str,
        currency: str,
        index_name: str,
        maturity_date: date,
        fixed_rate: float,
        pay_fixed: bool,
        discount_curve_name: str,
        projection_curve_name: str,
        spread: float = 0.0,
        market_yield: float = 0.0,
        payment_frequency: int = 2,
        duration_exposure: float = 0.0,
        liability_hedge_beta: float = 0.0,
        lower_bound: float = -1.0,
        upper_bound: float = 1.0,
        market_weight: float = 0.0,
        benchmark_weight: float = 0.0,
        use_quantlib: bool = False,
    ) -> None:
        super().__init__(
            instrument_id=instrument_id,
            asset_class="swap",
            currency=currency,
            clean_market_price=0.0,
            accrued_interest=0.0,
            spread=spread,
            market_yield=market_yield,
            duration_exposure=duration_exposure,
            liability_hedge_beta=liability_hedge_beta,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            market_weight=market_weight,
            benchmark_weight=benchmark_weight,
            include_in_bl=True,
        )
        self.index_name = index_name
        self.maturity_date = maturity_date
        self.fixed_rate = float(fixed_rate)
        self.pay_fixed = bool(pay_fixed)
        self.discount_curve_name = discount_curve_name
        self.projection_curve_name = projection_curve_name
        self.payment_frequency = int(payment_frequency)
        self.use_quantlib = bool(use_quantlib and HAS_QUANTLIB)

    def _ql_discount_curve_handle(self, market: MarketContext) -> "ql.YieldTermStructureHandle":
        """Build QuantLib discount curve handle for the swap."""
        return build_ql_zero_curve_handle(
            curve_nodes=market.discount_curves.get(self.discount_curve_name, {}),
            valuation_date=market.valuation_date,
            currency=self.currency,
            day_count="ACT/365F",
        )

    def _ql_projection_curve_handle(self, market: MarketContext) -> "ql.YieldTermStructureHandle":
        """Build QuantLib projection curve handle for the swap index."""
        return build_ql_zero_curve_handle(
            curve_nodes=market.projection_curves.get(self.projection_curve_name, {}),
            valuation_date=market.valuation_date,
            currency=self.currency,
            day_count="ACT/365F",
        )

    def _ql_swap(
        self,
        market: MarketContext,
        fixed_rate: float,
    ) -> Optional[object]:
        """Build QuantLib swap instance for supported index families."""
        if not (self.use_quantlib and HAS_QUANTLIB):
            return None

        ql_eval = to_ql_date(market.valuation_date)
        ql.Settings.instance().evaluationDate = ql_eval

        discount_handle = self._ql_discount_curve_handle(market)
        projection_handle = self._ql_projection_curve_handle(market)
        swap_tenor = ql_swap_tenor(market.valuation_date, self.maturity_date)

        if self.index_name == "EURIBOR6M":
            index = ql.Euribor6M(projection_handle)
            swap = ql.MakeVanillaSwap(
                swap_tenor,
                index,
                fixedRate=float(fixed_rate),
                nominal=1.0,
                swapType=ql.VanillaSwap.Payer if self.pay_fixed else ql.VanillaSwap.Receiver,
            )
        elif self.index_name == "SOFR":
            index = ql.Sofr(projection_handle)
            swap = ql.MakeOIS(
                swap_tenor,
                index,
                fixedRate=float(fixed_rate),
                nominal=1.0,
                swapType=ql.OvernightIndexedSwap.Payer
                if self.pay_fixed
                else ql.OvernightIndexedSwap.Receiver,
            )
        elif self.index_name == "ESTR":
            index = ql.Estr(projection_handle)
            swap = ql.MakeOIS(
                swap_tenor,
                index,
                fixedRate=float(fixed_rate),
                nominal=1.0,
                swapType=ql.OvernightIndexedSwap.Payer
                if self.pay_fixed
                else ql.OvernightIndexedSwap.Receiver,
            )
        elif self.index_name == "SONIA":
            index = ql.Sonia(projection_handle)
            swap = ql.MakeOIS(
                swap_tenor,
                index,
                fixedRate=float(fixed_rate),
                nominal=1.0,
                swapType=ql.OvernightIndexedSwap.Payer
                if self.pay_fixed
                else ql.OvernightIndexedSwap.Receiver,
            )
        elif self.index_name == "EQ_TRS":
            # Use a custom floating index as a proxy for equity TRS funding leg.
            # This keeps QuantLib-based scenario relinking and valuation flow unified.
            custom_index = ql.IborIndex(
                "EQ_TRS_PROXY",
                ql.Period(3, ql.Months),
                2,
                ql.USDCurrency() if self.currency.upper() == "USD" else ql.EURCurrency(),
                ql_calendar(self.currency),
                ql.ModifiedFollowing,
                False,
                ql.Actual365Fixed(),
                projection_handle,
            )
            swap = ql.MakeVanillaSwap(
                swap_tenor,
                custom_index,
                fixedRate=float(fixed_rate),
                nominal=1.0,
                swapType=ql.VanillaSwap.Payer if self.pay_fixed else ql.VanillaSwap.Receiver,
            )
        else:
            return None

        swap.setPricingEngine(ql.DiscountingSwapEngine(discount_handle))
        return swap

    def payment_dates(self, valuation_date: date) -> List[date]:
        """Generate future payment dates from valuation date to maturity."""
        if valuation_date >= self.maturity_date:
            return []
        step = max(1, int(12 / max(self.payment_frequency, 1)))
        d = self.maturity_date
        dates = [d]
        while d > valuation_date:
            d = add_months(d, -step)
            if d > valuation_date:
                dates.append(d)
        return sorted(dates)

    def par_rate(self, market: Optional[MarketContext] = None) -> float:
        """Get market par swap rate from dedicated curve or projection curve."""
        market_to_use = market if market is not None else self.market
        if market_to_use is None:
            return self.market_yield + self.spread
        if self.use_quantlib and HAS_QUANTLIB:
            try:
                swap = self._ql_swap(market_to_use, fixed_rate=self.fixed_rate + self.spread)
                if swap is not None:
                    return float(swap.fairRate())
            except Exception:
                pass
        maturity_years = year_fraction(market_to_use.valuation_date, self.maturity_date)
        return market_to_use.get_swap_par_rate(self.index_name, max(maturity_years, 0.25))

    def npv_per_notional(self, market: Optional[MarketContext] = None) -> float:
        """Swap PV per unit notional using QuantLib or analytic fallback."""
        market_to_use = market if market is not None else self.market
        if market_to_use is None:
            return 0.0

        if self.use_quantlib and HAS_QUANTLIB:
            try:
                swap = self._ql_swap(market_to_use, fixed_rate=self.fixed_rate + self.spread)
                if swap is not None:
                    return float(swap.NPV())
            except Exception:
                pass

        valuation_date = market_to_use.valuation_date
        dates = self.payment_dates(valuation_date)
        if not dates:
            return 0.0

        annuity = 0.0
        prev = valuation_date
        for d in dates:
            dt = year_fraction(prev, d)
            t = year_fraction(valuation_date, d)
            r = market_to_use.get_discount_rate(self.discount_curve_name, max(t, 0.25))
            df = exp(-r * t)
            annuity += df * dt
            prev = d

        par = self.par_rate(market_to_use)
        fixed_spread = self.fixed_rate + self.spread
        # Receive-fixed value is positive when fixed > par.
        receive_fixed_npv = (fixed_spread - par) * annuity
        return float(-receive_fixed_npv if self.pay_fixed else receive_fixed_npv)

    def market_value(self, quantity: float) -> float:
        """Swap market value from notional times NPV per notional."""
        return float(quantity) * self.npv_per_notional()

    def calc_krds(
        self,
        market: Optional[MarketContext] = None,
        tenors: Sequence[float] = (1.0, 2.0, 5.0, 10.0, 20.0),
        bump_bp: float = 1.0,
    ) -> Dict[float, float]:
        """Swap key-rate sensitivity from discount and projection bumps."""
        market_to_use = market if market is not None else self.market
        if market_to_use is None:
            return {float(t): 0.0 for t in tenors}
        out: Dict[float, float] = {}
        for t in tenors:
            up = market_to_use.bump_discount_key_rate(self.discount_curve_name, t, bump_bp)
            up = up.bump_projection_key_rate(self.projection_curve_name, t, bump_bp)
            dn = market_to_use.bump_discount_key_rate(self.discount_curve_name, t, -bump_bp)
            dn = dn.bump_projection_key_rate(self.projection_curve_name, t, -bump_bp)
            v_up = self.npv_per_notional(up)
            v_dn = self.npv_per_notional(dn)
            out[float(t)] = float((v_dn - v_up) / (2.0 * bump_bp * 1e-4))
        return out

    def roll_forward(
        self,
        start_date: date,
        end_date: date,
        quantity: float,
        book_clean_price: float,
        **_: object,
    ) -> RollForwardResult:
        """Roll-forward swap with simple carry approximation."""
        elapsed = year_fraction(start_date, end_date)
        fair = self.par_rate()
        rate_diff = (self.fixed_rate + self.spread - fair) * (1.0 if not self.pay_fixed else -1.0)
        carry = float(quantity) * rate_diff * elapsed
        return RollForwardResult(
            realized_flows=carry,
            accrued_income=carry,
            amortisation=0.0,
            ending_clean_price=0.0,
        )


class Euribor6mSwap(SwapInstrument):
    """EUR Euribor 6M vanilla swap."""

    def __init__(self, instrument_id: str, maturity_date: date, fixed_rate: float, pay_fixed: bool, **kwargs: object) -> None:
        super().__init__(
            instrument_id=instrument_id,
            currency="EUR",
            index_name="EURIBOR6M",
            maturity_date=maturity_date,
            fixed_rate=fixed_rate,
            pay_fixed=pay_fixed,
            discount_curve_name="EUR_OIS",
            projection_curve_name="EURIBOR6M",
            **kwargs,
        )


class SofrSwap(SwapInstrument):
    """USD SOFR swap."""

    def __init__(self, instrument_id: str, maturity_date: date, fixed_rate: float, pay_fixed: bool, **kwargs: object) -> None:
        super().__init__(
            instrument_id=instrument_id,
            currency="USD",
            index_name="SOFR",
            maturity_date=maturity_date,
            fixed_rate=fixed_rate,
            pay_fixed=pay_fixed,
            discount_curve_name="USD_OIS",
            projection_curve_name="SOFR",
            **kwargs,
        )


class EstrSwap(SwapInstrument):
    """EUR ESTR OIS swap."""

    def __init__(self, instrument_id: str, maturity_date: date, fixed_rate: float, pay_fixed: bool, **kwargs: object) -> None:
        super().__init__(
            instrument_id=instrument_id,
            currency="EUR",
            index_name="ESTR",
            maturity_date=maturity_date,
            fixed_rate=fixed_rate,
            pay_fixed=pay_fixed,
            discount_curve_name="EUR_OIS",
            projection_curve_name="ESTR",
            **kwargs,
        )


class SoniaSwap(SwapInstrument):
    """GBP SONIA OIS swap."""

    def __init__(self, instrument_id: str, maturity_date: date, fixed_rate: float, pay_fixed: bool, **kwargs: object) -> None:
        super().__init__(
            instrument_id=instrument_id,
            currency="GBP",
            index_name="SONIA",
            maturity_date=maturity_date,
            fixed_rate=fixed_rate,
            pay_fixed=pay_fixed,
            discount_curve_name="GBP_OIS",
            projection_curve_name="SONIA",
            **kwargs,
        )


class EquityTotalReturnSwap(SwapInstrument):
    """Equity total return swap represented in fixed-vs-index form."""

    def __init__(self, instrument_id: str, currency: str, maturity_date: date, fixed_rate: float, pay_fixed: bool, **kwargs: object) -> None:
        super().__init__(
            instrument_id=instrument_id,
            currency=currency,
            index_name="EQ_TRS",
            maturity_date=maturity_date,
            fixed_rate=fixed_rate,
            pay_fixed=pay_fixed,
            discount_curve_name=f"{currency}_OIS",
            projection_curve_name="EQ_TRS",
            **kwargs,
        )


@dataclass
class Holding:
    """Position-level container linked to exactly one instrument."""

    instrument: Instrument
    quantity: float
    book_clean_price: float
    allocation_notional_override: Optional[float] = None

    def __post_init__(self) -> None:
        self.instrument.link_holding(self)

    def market_value(self) -> float:
        """Current market value of holding."""
        return self.instrument.market_value(self.quantity)

    def allocation_notional(self) -> float:
        """Strategic allocation notionals used by portfolio optimizer."""
        if self.allocation_notional_override is not None:
            return float(self.allocation_notional_override)
        return float(self.market_value())

    def attribution(
        self,
        start_date: date,
        end_date: date,
        **kwargs: object,
    ) -> Dict[str, float]:
        """Compute holding attribution buckets across one period."""
        start_mv = self.market_value()
        rf = self.instrument.roll_forward(
            start_date=start_date,
            end_date=end_date,
            quantity=self.quantity,
            book_clean_price=self.book_clean_price,
            **kwargs,
        )
        end_price = rf.ending_clean_price
        if self.instrument.asset_class == "bond":
            end_mv = self.quantity * (end_price + self.instrument.accrued_interest) / 100.0
        else:
            end_mv = self.quantity * end_price
        mtm = end_mv - start_mv - rf.realized_flows
        total = rf.realized_flows + rf.amortisation + mtm
        return {
            "start_market_value": float(start_mv),
            "end_market_value": float(end_mv),
            "realized_flows": float(rf.realized_flows),
            "accrued_income": float(rf.accrued_income),
            "amortisation": float(rf.amortisation),
            "mark_to_market": float(mtm),
            "total_pnl": float(total),
        }


@dataclass
class BLBridgeData:
    """Bridge payload from instrument portfolio into BL universe arrays."""

    assets: List[str]
    asset_class: List[str]
    market_weights: np.ndarray
    benchmark_weights: np.ndarray
    current_weights: np.ndarray
    durations: np.ndarray
    liability_hedge_beta: np.ndarray
    lower_bounds: np.ndarray
    upper_bounds: np.ndarray
    diagnostics: pd.DataFrame


class Portfolio:
    """Portfolio abstraction with holdings aggregation and BL bridge conversion."""

    def __init__(self, name: str, holdings: Optional[Iterable[Holding]] = None) -> None:
        self.name = name
        self.holdings: List[Holding] = list(holdings) if holdings is not None else []
        self.history: List[Dict[str, object]] = []

    def add_holding(self, holding: Holding) -> None:
        """Add a holding to portfolio."""
        self.holdings.append(holding)

    def link_market(self, market: MarketContext) -> None:
        """Link market snapshot to all instruments in holdings."""
        for h in self.holdings:
            h.instrument.link_market(market)

    def total_market_value(self) -> float:
        """Total market value across holdings."""
        return float(sum(h.market_value() for h in self.holdings))

    def identify_cash_holdings_by_currency(self) -> Dict[str, List[Holding]]:
        """Find cash holdings by currency for flow routing/reinvestment."""
        out: Dict[str, List[Holding]] = {}
        for h in self.holdings:
            if isinstance(h.instrument, CashInstrument):
                out.setdefault(h.instrument.currency, []).append(h)
        return out

    def holdings_report(self, include_non_bl: bool = True) -> pd.DataFrame:
        """Tabular view of holdings and allocation notionals."""
        rows: List[Dict[str, object]] = []
        for h in self.holdings:
            inst = h.instrument
            if not include_non_bl and not inst.include_in_bl:
                continue
            rows.append(
                {
                    "instrument": inst.instrument_id,
                    "asset_class": inst.asset_class,
                    "currency": inst.currency,
                    "market_value": h.market_value(),
                    "allocation_notional": h.allocation_notional(),
                    "market_weight_input": inst.market_weight,
                    "benchmark_weight_input": inst.benchmark_weight,
                    "duration_exposure": inst.duration_exposure,
                    "liability_hedge_beta": inst.liability_hedge_beta,
                    "lower_bound": inst.lower_bound,
                    "upper_bound": inst.upper_bound,
                }
            )
        return pd.DataFrame(rows)

    def roll_forward(
        self,
        start_date: date,
        end_date: date,
        **kwargs: object,
    ) -> pd.DataFrame:
        """Run holding-level attribution and store result in portfolio history."""
        rows = []
        for h in self.holdings:
            att = h.attribution(start_date=start_date, end_date=end_date, **kwargs)
            att["instrument"] = h.instrument.instrument_id
            att["asset_class"] = h.instrument.asset_class
            rows.append(att)
        df = pd.DataFrame(rows)
        self.history.append(
            {"start_date": start_date, "end_date": end_date, "attribution": df.copy()}
        )
        return df

    def to_black_litterman_bridge(self, nav: float) -> BLBridgeData:
        """Convert BL-eligible holdings into vectorized optimizer inputs."""
        rows = []
        for h in self.holdings:
            inst = h.instrument
            if not inst.include_in_bl:
                continue
            rows.append(
                {
                    "asset": inst.instrument_id,
                    "asset_class": inst.asset_class,
                    "market_weight": inst.market_weight,
                    "benchmark_weight": inst.benchmark_weight,
                    "current_weight": h.allocation_notional() / nav,
                    "duration": inst.duration_exposure,
                    "liability_hedge_beta": inst.liability_hedge_beta,
                    "lower_bound": inst.lower_bound,
                    "upper_bound": inst.upper_bound,
                }
            )
        if not rows:
            raise ValueError("Portfolio has no BL-eligible holdings.")
        df = pd.DataFrame(rows)
        return BLBridgeData(
            assets=df["asset"].tolist(),
            asset_class=df["asset_class"].tolist(),
            market_weights=df["market_weight"].to_numpy(dtype=float),
            benchmark_weights=df["benchmark_weight"].to_numpy(dtype=float),
            current_weights=df["current_weight"].to_numpy(dtype=float),
            durations=df["duration"].to_numpy(dtype=float),
            liability_hedge_beta=df["liability_hedge_beta"].to_numpy(dtype=float),
            lower_bounds=df["lower_bound"].to_numpy(dtype=float),
            upper_bounds=df["upper_bound"].to_numpy(dtype=float),
            diagnostics=df,
        )


def build_demo_market(valuation_date: date) -> MarketContext:
    """Create synthetic multi-curve market inputs for demo workflows."""
    return MarketContext(
        valuation_date=valuation_date,
        cash_rates={"USD": 0.0440, "EUR": 0.0280, "GBP": 0.0400},
        discount_curves={
            "USD_OIS": {0.5: 0.0440, 1.0: 0.0420, 2.0: 0.0400, 5.0: 0.0370, 10.0: 0.0350, 20.0: 0.0340},
            "EUR_OIS": {0.5: 0.0290, 1.0: 0.0280, 2.0: 0.0260, 5.0: 0.0240, 10.0: 0.0230, 20.0: 0.0220},
            "GBP_OIS": {0.5: 0.0410, 1.0: 0.0400, 2.0: 0.0380, 5.0: 0.0360, 10.0: 0.0345, 20.0: 0.0335},
        },
        projection_curves={
            "SOFR": {0.5: 0.0445, 1.0: 0.0425, 2.0: 0.0405, 5.0: 0.0375, 10.0: 0.0355},
            "EURIBOR6M": {0.5: 0.0295, 1.0: 0.0285, 2.0: 0.0265, 5.0: 0.0245, 10.0: 0.0235},
            "ESTR": {0.5: 0.0288, 1.0: 0.0278, 2.0: 0.0258, 5.0: 0.0238, 10.0: 0.0228},
            "SONIA": {0.5: 0.0412, 1.0: 0.0402, 2.0: 0.0382, 5.0: 0.0362, 10.0: 0.0347},
            "EQ_TRS": {0.5: 0.0520, 1.0: 0.0530, 2.0: 0.0550, 5.0: 0.0570, 10.0: 0.0600},
        },
        swap_par_rates={
            "SOFR": {2.0: 0.0395, 5.0: 0.0365, 10.0: 0.0353},
            "EURIBOR6M": {2.0: 0.0265, 5.0: 0.0245, 10.0: 0.0236},
            "ESTR": {2.0: 0.0258, 5.0: 0.0239, 10.0: 0.0231},
            "SONIA": {2.0: 0.0388, 5.0: 0.0361, 10.0: 0.0348},
            "EQ_TRS": {2.0: 0.0570, 5.0: 0.0590, 10.0: 0.0610},
        },
        equity_forward_returns={
            "US_Equity": 0.0620,
            "Europe_Equity": 0.0510,
            "EM_Equity": 0.0670,
        },
    )


def build_demo_portfolio(nav: float = 5_000_000_000.0) -> Tuple[MarketContext, Portfolio]:
    """
    Build demo portfolio with stock, fixed income, swap, and cash instruments.

    The BL bridge excludes cash while cash holdings are still available in portfolio
    for flow management and reinvestment logic.
    """
    valuation_date = date(2026, 3, 5)
    market = build_demo_market(valuation_date)

    instruments: Dict[str, Instrument] = {
        "US_Equity": EquityInstrument(
            instrument_id="US_Equity",
            currency="USD",
            clean_market_price=100.0,
            dividend_yield=0.018,
            market_weight=0.24,
            benchmark_weight=0.22,
            duration_exposure=0.0,
            liability_hedge_beta=0.05,
            lower_bound=0.05,
            upper_bound=0.35,
        ),
        "Europe_Equity": EquityInstrument(
            instrument_id="Europe_Equity",
            currency="EUR",
            clean_market_price=100.0,
            dividend_yield=0.022,
            market_weight=0.14,
            benchmark_weight=0.12,
            duration_exposure=0.0,
            liability_hedge_beta=0.05,
            lower_bound=0.02,
            upper_bound=0.25,
        ),
        "EM_Equity": EquityInstrument(
            instrument_id="EM_Equity",
            currency="USD",
            clean_market_price=100.0,
            dividend_yield=0.020,
            market_weight=0.07,
            benchmark_weight=0.06,
            duration_exposure=0.0,
            liability_hedge_beta=0.03,
            lower_bound=0.00,
            upper_bound=0.15,
        ),
        "Gov_Bond_10Y": BulletFixedRateBond(
            instrument_id="Gov_Bond_10Y",
            currency="USD",
            issue_date=date(2024, 1, 15),
            maturity_date=date(2034, 1, 15),
            coupon_rate=0.035,
            clean_market_price=99.8,
            accrued_interest=1.1,
            market_yield=0.036,
            discount_curve_name="USD_OIS",
            duration_exposure=8.5,
            liability_hedge_beta=0.95,
            market_weight=0.20,
            benchmark_weight=0.22,
            lower_bound=0.05,
            upper_bound=0.35,
            use_quantlib=True,
        ),
        "Corp_Bond_IG": BulletFixedRateBond(
            instrument_id="Corp_Bond_IG",
            currency="USD",
            issue_date=date(2023, 6, 1),
            maturity_date=date(2031, 6, 1),
            coupon_rate=0.048,
            clean_market_price=101.2,
            accrued_interest=0.8,
            market_yield=0.045,
            spread=0.008,
            discount_curve_name="USD_OIS",
            duration_exposure=6.0,
            liability_hedge_beta=0.75,
            market_weight=0.12,
            benchmark_weight=0.13,
            lower_bound=0.03,
            upper_bound=0.25,
            use_quantlib=True,
        ),
        "Inflation_Linked_Bond": CallableFixedRateBond(
            instrument_id="Inflation_Linked_Bond",
            currency="USD",
            issue_date=date(2022, 2, 1),
            maturity_date=date(2036, 2, 1),
            coupon_rate=0.028,
            clean_market_price=100.4,
            accrued_interest=0.7,
            market_yield=0.030,
            spread=0.004,
            discount_curve_name="USD_OIS",
            duration_exposure=10.0,
            liability_hedge_beta=1.00,
            market_weight=0.11,
            benchmark_weight=0.13,
            lower_bound=0.03,
            upper_bound=0.25,
            first_call_date=date(2031, 2, 1),
            call_price=100.0,
            use_quantlib=True,
        ),
        "IRS_ReceiveFixed_10Y": SofrSwap(
            instrument_id="IRS_ReceiveFixed_10Y",
            maturity_date=date(2036, 3, 5),
            fixed_rate=0.036,
            pay_fixed=False,
            duration_exposure=9.0,
            liability_hedge_beta=1.10,
            market_weight=0.07,
            benchmark_weight=0.08,
            lower_bound=-0.05,
            upper_bound=0.20,
            use_quantlib=True,
        ),
        "Equity_TRS": EquityTotalReturnSwap(
            instrument_id="Equity_TRS",
            currency="USD",
            maturity_date=date(2031, 3, 5),
            fixed_rate=0.058,
            pay_fixed=True,
            duration_exposure=0.0,
            liability_hedge_beta=0.10,
            market_weight=0.05,
            benchmark_weight=0.04,
            lower_bound=-0.03,
            upper_bound=0.12,
            use_quantlib=True,
        ),
        "USD_Cash": CashInstrument(
            instrument_id="USD_Cash",
            currency="USD",
            spread=0.0010,
            include_in_bl=False,
        ),
    }

    current_weights = {
        "US_Equity": 0.25,
        "Europe_Equity": 0.10,
        "EM_Equity": 0.05,
        "Gov_Bond_10Y": 0.20,
        "Corp_Bond_IG": 0.14,
        "Inflation_Linked_Bond": 0.14,
        "IRS_ReceiveFixed_10Y": 0.09,
        "Equity_TRS": 0.03,
    }
    cash_buffer = 25_000_000.0

    holdings: List[Holding] = []
    for asset, w in current_weights.items():
        inst = instruments[asset]
        target = w * nav
        if isinstance(inst, FixedIncomeInstrument):
            quantity = target * 100.0 / max(inst.dirty_market_price, 1e-8)
            holdings.append(
                Holding(
                    instrument=inst,
                    quantity=quantity,
                    book_clean_price=inst.clean_market_price,
                    allocation_notional_override=target,
                )
            )
        elif isinstance(inst, (SwapInstrument, EquityTotalReturnSwap)):
            holdings.append(
                Holding(
                    instrument=inst,
                    quantity=target,
                    book_clean_price=0.0,
                    allocation_notional_override=target,
                )
            )
        else:
            quantity = target / max(inst.dirty_market_price, 1e-8)
            holdings.append(
                Holding(
                    instrument=inst,
                    quantity=quantity,
                    book_clean_price=inst.clean_market_price,
                    allocation_notional_override=target,
                )
            )

    holdings.append(
        Holding(
            instrument=instruments["USD_Cash"],
            quantity=cash_buffer,
            book_clean_price=1.0,
            allocation_notional_override=None,
        )
    )

    portfolio = Portfolio(name="Demo Pension Portfolio", holdings=holdings)
    portfolio.link_market(market)
    return market, portfolio
