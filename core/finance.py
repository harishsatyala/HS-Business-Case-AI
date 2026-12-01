"""
Financial appraisal engine.

Methods follow:
- HM Treasury Green Book (discounting, optimism bias, Economic/Financial case)
- EU Guide to Cost-Benefit Analysis of Investment Projects (DG REGIO) - FNPV/FIRR, B/C ratio
- IEA / NREL LCOE methodology
- IEC 60300-3-3 life-cycle costing
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import optimize


# --------------------------------------------------------------------------- #
# Core DCF primitives
# --------------------------------------------------------------------------- #
def npv(rate: float, cashflows) -> float:
    """NPV with cash flow at t=0 undiscounted (finance convention, not Excel's NPV())."""
    cf = np.asarray(cashflows, dtype=float)
    t = np.arange(len(cf))
    return float(np.sum(cf / (1.0 + rate) ** t))


def irr(cashflows) -> Optional[float]:
    """Internal rate of return. Returns None if no sign change / no root."""
    cf = np.asarray(cashflows, dtype=float)
    if not (np.any(cf > 0) and np.any(cf < 0)):
        return None
    f = lambda r: npv(r, cf)
    # bracket search over a wide range
    grid = np.concatenate([np.linspace(-0.99, 1.0, 400), np.linspace(1.0, 10.0, 200)])
    vals = [f(r) for r in grid]
    for i in range(len(grid) - 1):
        if np.sign(vals[i]) != np.sign(vals[i + 1]) and np.isfinite(vals[i]) and np.isfinite(vals[i + 1]):
            try:
                return float(optimize.brentq(f, grid[i], grid[i + 1], maxiter=500))
            except ValueError:
                continue
    return None


def mirr(cashflows, finance_rate: float, reinvest_rate: float) -> Optional[float]:
    cf = np.asarray(cashflows, dtype=float)
    n = len(cf) - 1
    if n <= 0:
        return None
    pos = np.where(cf > 0, cf, 0.0)
    neg = np.where(cf < 0, cf, 0.0)
    t = np.arange(len(cf))
    fv_pos = np.sum(pos * (1 + reinvest_rate) ** (n - t))
    pv_neg = np.sum(neg / (1 + finance_rate) ** t)
    if pv_neg == 0 or fv_pos == 0:
        return None
    return float((fv_pos / -pv_neg) ** (1.0 / n) - 1.0)


def payback_period(cashflows, rate: Optional[float] = None) -> Optional[float]:
    """Simple (rate=None) or discounted payback in years, linear interpolation inside the year."""
    cf = np.asarray(cashflows, dtype=float)
    if rate is not None:
        cf = cf / (1 + rate) ** np.arange(len(cf))
    cum = np.cumsum(cf)
    if cum[-1] < 0:
        return None
    for i in range(1, len(cum)):
        if cum[i - 1] < 0 <= cum[i]:
            return float(i - 1 + (-cum[i - 1]) / cf[i])
    return 0.0 if cum[0] >= 0 else None


def profitability_index(rate: float, cashflows) -> Optional[float]:
    cf = np.asarray(cashflows, dtype=float)
    t = np.arange(len(cf))
    disc = cf / (1 + rate) ** t
    pv_in = disc[disc > 0].sum()
    pv_out = -disc[disc < 0].sum()
    return float(pv_in / pv_out) if pv_out > 0 else None


# --------------------------------------------------------------------------- #
# Project model
# --------------------------------------------------------------------------- #
@dataclass
class ProjectAssumptions:
    name: str = "New Project"
    currency: str = "EUR"
    sector: str = "Capital Investment Project"
    capex: float = 50_000_000.0               # total investment
    capex_phasing: List[float] = field(default_factory=lambda: [0.4, 0.6])  # share by construction year
    life_years: int = 25                     # operating years
    annual_revenue: float = 9_000_000.0      # yr-1 operating revenue / benefit
    revenue_growth: float = 0.015
    annual_opex: float = 2_000_000.0
    opex_escalation: float = 0.02
    discount_rate: float = 0.07              # WACC / hurdle
    tax_rate: float = 0.30
    depreciation_years: int = 20
    residual_value_pct: float = 0.05         # % of capex recovered at end
    decommissioning_pct: float = 0.03        # % of capex spent at end
    optimism_bias_capex: float = 0.0         # Green Book uplift (e.g. 0.10 = +10%)
    optimism_bias_benefits: float = 0.0      # downward adjustment to benefits
    annual_energy_mwh: float = 0.0           # optional output units/yr for levelised cost (0 = n/a)
    degradation: float = 0.005               # annual output degradation
    contingency_pct: float = 0.10

    def to_dict(self) -> Dict:
        return asdict(self)


def build_cashflow(a: ProjectAssumptions) -> pd.DataFrame:
    """Annual cash-flow table: construction years then operating years."""
    phasing = np.asarray(a.capex_phasing, dtype=float)
    phasing = phasing / phasing.sum() if phasing.sum() > 0 else np.array([1.0])
    build_years = len(phasing)
    capex_total = a.capex * (1 + a.contingency_pct) * (1 + a.optimism_bias_capex)
    years = build_years + a.life_years
    rows = []
    dep_annual = capex_total / max(a.depreciation_years, 1)
    for y in range(years):
        op_idx = y - build_years  # 0 = first operating year
        capex = capex_total * phasing[y] if y < build_years else 0.0
        if op_idx >= 0:
            rev = a.annual_revenue * (1 + a.revenue_growth) ** op_idx * (1 - a.optimism_bias_benefits)
            if a.annual_energy_mwh > 0:
                rev *= (1 - a.degradation) ** op_idx
            opex = a.annual_opex * (1 + a.opex_escalation) ** op_idx
            dep = dep_annual if op_idx < a.depreciation_years else 0.0
            energy = a.annual_energy_mwh * (1 - a.degradation) ** op_idx if a.annual_energy_mwh > 0 else 0.0
        else:
            rev = opex = dep = energy = 0.0
        ebitda = rev - opex
        ebit = ebitda - dep
        tax = max(ebit, 0.0) * a.tax_rate
        terminal = 0.0
        if y == years - 1:
            terminal = capex_total * (a.residual_value_pct - a.decommissioning_pct)
        fcf = ebitda - tax - capex + terminal
        rows.append(dict(year=y, phase="Construction" if op_idx < 0 else "Operation",
                         capex=capex, revenue=rev, opex=opex, ebitda=ebitda, depreciation=dep,
                         ebit=ebit, tax=tax, terminal=terminal, free_cash_flow=fcf, energy_mwh=energy))
    df = pd.DataFrame(rows)
    df["discount_factor"] = 1 / (1 + a.discount_rate) ** df["year"]
    df["discounted_fcf"] = df["free_cash_flow"] * df["discount_factor"]
    df["cumulative_fcf"] = df["free_cash_flow"].cumsum()
    df["cumulative_dcf"] = df["discounted_fcf"].cumsum()
    return df


def lcoe(a: ProjectAssumptions, df: Optional[pd.DataFrame] = None) -> Optional[float]:
    """Levelised cost per unit of output: PV(costs) / PV(output). Optional."""
    if a.annual_energy_mwh <= 0:
        return None
    df = build_cashflow(a) if df is None else df
    costs = df["capex"] + df["opex"] - df["terminal"]
    pv_cost = (costs * df["discount_factor"]).sum()
    pv_energy = (df["energy_mwh"] * df["discount_factor"]).sum()
    return float(pv_cost / pv_energy) if pv_energy > 0 else None


def appraisal(a: ProjectAssumptions) -> Dict:
    df = build_cashflow(a)
    cf = df["free_cash_flow"].values
    r = a.discount_rate
    pv_benefits = (df["revenue"] * df["discount_factor"]).sum()
    pv_costs = ((df["capex"] + df["opex"]) * df["discount_factor"]).sum()
    res = dict(
        npv=npv(r, cf),
        irr=irr(cf),
        mirr=mirr(cf, r, r),
        payback=payback_period(cf),
        discounted_payback=payback_period(cf, r),
        profitability_index=profitability_index(r, cf),
        bcr=float(pv_benefits / pv_costs) if pv_costs else None,
        lcoe=lcoe(a, df),
        total_capex=float(df["capex"].sum()),
        peak_funding=float(-df["cumulative_fcf"].min()) if df["cumulative_fcf"].min() < 0 else 0.0,
    )
    return {"metrics": res, "cashflow": df}


# --------------------------------------------------------------------------- #
# Sensitivity / tornado / scenarios
# --------------------------------------------------------------------------- #
SENSITIVITY_VARS = {
    "capex": "CAPEX",
    "annual_revenue": "Revenue / Benefits",
    "annual_opex": "OPEX",
    "discount_rate": "Discount rate",
    "life_years": "Asset life",
    "tax_rate": "Tax rate",
}


def tornado(a: ProjectAssumptions, swing: float = 0.20, metric: str = "npv") -> pd.DataFrame:
    base = appraisal(a)["metrics"][metric]
    rows = []
    for var, label in SENSITIVITY_VARS.items():
        out = []
        for s in (-swing, swing):
            d = a.to_dict()
            v = d[var] * (1 + s)
            d[var] = int(round(v)) if var == "life_years" else v
            out.append(appraisal(ProjectAssumptions(**d))["metrics"][metric])
        rows.append(dict(variable=label, low=out[0], high=out[1], base=base,
                         range=abs(out[1] - out[0])))
    return pd.DataFrame(rows).sort_values("range", ascending=True).reset_index(drop=True)


def scenarios(a: ProjectAssumptions) -> pd.DataFrame:
    defs = {
        "Pessimistic": dict(capex=1.15, annual_revenue=0.85, annual_opex=1.10),
        "Base": dict(capex=1.0, annual_revenue=1.0, annual_opex=1.0),
        "Optimistic": dict(capex=0.92, annual_revenue=1.10, annual_opex=0.95),
    }
    rows = []
    for name, mult in defs.items():
        d = a.to_dict()
        for k, m in mult.items():
            d[k] = d[k] * m
        m = appraisal(ProjectAssumptions(**d))["metrics"]
        rows.append(dict(scenario=name, npv=m["npv"], irr=m["irr"], payback=m["payback"],
                         bcr=m["bcr"], lcoe=m["lcoe"]))
    return pd.DataFrame(rows)


def breakeven(a: ProjectAssumptions, var: str = "annual_revenue") -> Optional[float]:
    """Value of `var` at which NPV = 0."""
    def f(x):
        d = a.to_dict(); d[var] = x
        return appraisal(ProjectAssumptions(**d))["metrics"]["npv"]
    base = getattr(a, var)
    lo, hi = base * 0.01, base * 5
    try:
        if np.sign(f(lo)) == np.sign(f(hi)):
            return None
        return float(optimize.brentq(f, lo, hi, xtol=base * 1e-5))
    except Exception:
        return None
