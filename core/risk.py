"""
Risk-adjusted analysis.

- Monte Carlo on appraisal drivers (AACE RP 41R-08 range estimating, RP 57R-09 integrated cost/schedule)
- P-values and contingency (P80 - P50 / base)
- AACE RP 18R-97 estimate classification
- ISO 31000-style risk register scoring with expected monetary value (EMV)
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from .finance import ProjectAssumptions, build_cashflow, npv, irr

# AACE 18R-97 Cost Estimate Classification Matrix (process industries)
AACE_CLASSES = pd.DataFrame([
    dict(cls="Class 5", maturity="0% - 2%", purpose="Concept screening", method="Capacity factored / parametric / judgement", low="-20% to -50%", high="+30% to +100%"),
    dict(cls="Class 4", maturity="1% - 15%", purpose="Study or feasibility", method="Equipment factored / parametric", low="-15% to -30%", high="+20% to +50%"),
    dict(cls="Class 3", maturity="10% - 40%", purpose="Budget authorisation / control", method="Semi-detailed unit costs", low="-10% to -20%", high="+10% to +30%"),
    dict(cls="Class 2", maturity="30% - 75%", purpose="Control or bid / tender", method="Detailed unit cost, forced take-off", low="-5% to -15%", high="+5% to +20%"),
    dict(cls="Class 1", maturity="65% - 100%", purpose="Check estimate or bid / tender", method="Detailed unit cost, detailed take-off", low="-3% to -10%", high="+3% to +15%"),
])

# mid-point accuracy ranges used to drive the Monte Carlo when the user selects a class
AACE_RANGE = {
    "Class 5": (-0.35, 0.65), "Class 4": (-0.22, 0.35), "Class 3": (-0.15, 0.20),
    "Class 2": (-0.10, 0.12), "Class 1": (-0.06, 0.09),
}


def aace_class_from_maturity(definition_pct: float) -> str:
    if definition_pct < 2: return "Class 5"
    if definition_pct < 15: return "Class 4"
    if definition_pct < 40: return "Class 3"
    if definition_pct < 75: return "Class 2"
    return "Class 1"


def _pert(rng, lo, mode, hi, n, lam=4.0):
    if hi <= lo:
        return np.full(n, mode)
    mode = min(max(mode, lo), hi)
    a = 1 + lam * (mode - lo) / (hi - lo)
    b = 1 + lam * (hi - mode) / (hi - lo)
    return lo + rng.beta(a, b, n) * (hi - lo)


def monte_carlo(a: ProjectAssumptions, n: int = 3000, estimate_class: str = "Class 3",
                revenue_range=(-0.15, 0.10), opex_range=(-0.08, 0.15),
                rate_range=(-0.01, 0.015), seed: int = 42,
                risk_register: pd.DataFrame | None = None) -> Dict:
    """Vectorised Monte Carlo. Returns sample DataFrame + summary percentiles."""
    rng = np.random.default_rng(seed)
    c_lo, c_hi = AACE_RANGE.get(estimate_class, (-0.15, 0.20))
    capex_m = _pert(rng, 1 + c_lo, 1.0, 1 + c_hi, n)
    rev_m = _pert(rng, 1 + revenue_range[0], 1.0, 1 + revenue_range[1], n)
    opex_m = _pert(rng, 1 + opex_range[0], 1.0, 1 + opex_range[1], n)
    rate_d = _pert(rng, rate_range[0], 0.0, rate_range[1], n)

    # discrete risk events from register (probability x impact on capex)
    risk_cost = np.zeros(n)
    if risk_register is not None and len(risk_register):
        for _, r in clean_register(risk_register).iterrows():
            p = float(r.get("probability", 0)); imp = float(r.get("cost_impact", 0))
            hit = rng.random(n) < p
            risk_cost += hit * imp * _pert(rng, 0.7, 1.0, 1.5, n)

    base_df = build_cashflow(a)
    years = base_df["year"].values
    cap = base_df["capex"].values
    rev = base_df["revenue"].values
    opx = base_df["opex"].values
    dep = base_df["depreciation"].values
    term = base_df["terminal"].values
    build_mask = cap > 0
    first_build = np.argmax(build_mask) if build_mask.any() else 0

    capex_s = np.outer(capex_m, cap)
    capex_s[:, first_build] += risk_cost
    rev_s = np.outer(rev_m, rev)
    opex_s = np.outer(opex_m, opx)
    dep_s = np.outer(capex_m, dep)
    ebitda = rev_s - opex_s
    tax = np.maximum(ebitda - dep_s, 0) * a.tax_rate
    fcf = ebitda - tax - capex_s + np.outer(capex_m, term)
    rates = a.discount_rate + rate_d
    disc = 1 / (1 + rates[:, None]) ** years[None, :]
    npvs = (fcf * disc).sum(axis=1)
    total_capex = capex_s.sum(axis=1)

    # IRR for a subsample (expensive)
    k = min(n, 400)
    irrs = np.array([irr(fcf[i]) if irr(fcf[i]) is not None else np.nan for i in range(k)])

    samples = pd.DataFrame(dict(npv=npvs, total_capex=total_capex, capex_mult=capex_m,
                                revenue_mult=rev_m, opex_mult=opex_m, rate=rates, risk_cost=risk_cost))
    pct = lambda x, q: float(np.nanpercentile(x, q))
    base_capex = float(cap.sum())
    summary = dict(
        npv_p10=pct(npvs, 10), npv_p50=pct(npvs, 50), npv_p90=pct(npvs, 90),
        npv_mean=float(npvs.mean()), prob_npv_positive=float((npvs > 0).mean()),
        capex_p50=pct(total_capex, 50), capex_p80=pct(total_capex, 80), capex_p90=pct(total_capex, 90),
        contingency_p80=pct(total_capex, 80) - base_capex,
        contingency_p80_pct=(pct(total_capex, 80) - base_capex) / base_capex if base_capex else None,
        irr_p50=pct(irrs, 50) if np.isfinite(irrs).any() else None,
        irr_p10=pct(irrs, 10) if np.isfinite(irrs).any() else None,
        irr_p90=pct(irrs, 90) if np.isfinite(irrs).any() else None,
        value_at_risk_5=pct(npvs, 5),
    )
    # driver importance: Spearman rank correlation with NPV
    drivers = samples[["capex_mult", "revenue_mult", "opex_mult", "rate", "risk_cost"]]
    corr = drivers.rank().corrwith(samples["npv"].rank()).fillna(0).rename("spearman_with_npv")
    return dict(samples=samples, summary=summary, drivers=corr.sort_values(key=np.abs, ascending=False))


# --------------------------------------------------------------------------- #
# Risk register
# --------------------------------------------------------------------------- #
def clean_register(reg: pd.DataFrame) -> pd.DataFrame:
    df = reg.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    if "risk" not in df:
        df["risk"] = [f"Risk {i+1}" for i in range(len(df))]
    for c, dflt in (("probability", 0.3), ("cost_impact", 0.0), ("schedule_impact_weeks", 0.0)):
        df[c] = pd.to_numeric(df[c], errors="coerce") if c in df else dflt
        df[c] = df[c].fillna(dflt)
    df["probability"] = df["probability"].where(df["probability"] <= 1, df["probability"] / 100).clip(0, 1)
    return df.dropna(subset=["risk"])


def score_register(reg: pd.DataFrame) -> pd.DataFrame:
    """ISO 31000 5x5 heat-map scoring + EMV."""
    df = clean_register(reg)
    if df.empty:
        return df.assign(emv=[], likelihood_score=[], impact_score=[], risk_score=[], rating=[])
    df["emv"] = df["probability"] * df["cost_impact"]
    p_bins = [0, 0.1, 0.3, 0.5, 0.7, 1.01]
    df["likelihood_score"] = pd.cut(df["probability"], p_bins, labels=[1, 2, 3, 4, 5], right=False).astype(int)
    mx = max(df["cost_impact"].max(), 1)
    df["impact_score"] = np.clip(np.ceil(df["cost_impact"] / mx * 5), 1, 5).astype(int)
    df["risk_score"] = df["likelihood_score"] * df["impact_score"]
    df["rating"] = pd.cut(df["risk_score"], [0, 4, 9, 15, 26], labels=["Low", "Medium", "High", "Critical"])
    return df.sort_values("emv", ascending=False).reset_index(drop=True)
