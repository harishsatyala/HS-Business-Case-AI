"""
Earned Value Management - ANSI/EIA-748, ISO 21508:2018, PMI Standard for EVM.

Input: period table with columns period, pv, ev, ac (cumulative or incremental),
plus total BAC.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

REQUIRED = ["period", "pv", "ev", "ac"]


def normalise(df: pd.DataFrame, cumulative: bool = True) -> pd.DataFrame:
    d = df.copy()
    d.columns = [str(c).strip().lower().replace(" ", "_") for c in d.columns]
    alias = {"planned_value": "pv", "earned_value": "ev", "actual_cost": "ac", "bcws": "pv",
             "bcwp": "ev", "acwp": "ac", "month": "period", "date": "period"}
    d = d.rename(columns={k: v for k, v in alias.items() if k in d.columns})
    missing = [c for c in REQUIRED if c not in d.columns]
    if missing:
        raise ValueError(f"EVM data missing columns: {missing}")
    for c in ["pv", "ev", "ac"]:
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0.0)
        if not cumulative:
            d[c] = d[c].cumsum()
    return d[REQUIRED].reset_index(drop=True)


def compute(df: pd.DataFrame, bac: float) -> pd.DataFrame:
    d = df.copy()
    safe = lambda a, b: np.where(b != 0, a / np.where(b == 0, 1, b), np.nan)
    d["cv"] = d["ev"] - d["ac"]
    d["sv"] = d["ev"] - d["pv"]
    d["cpi"] = safe(d["ev"], d["ac"])
    d["spi"] = safe(d["ev"], d["pv"])
    d["pct_complete"] = d["ev"] / bac if bac else np.nan
    d["eac_cpi"] = safe(bac, d["cpi"])                                  # BAC / CPI
    d["eac_cpi_spi"] = d["ac"] + safe(bac - d["ev"], d["cpi"] * d["spi"])  # composite
    d["eac_budget_rate"] = d["ac"] + (bac - d["ev"])                    # atypical variance
    d["etc"] = d["eac_cpi"] - d["ac"]
    d["vac"] = bac - d["eac_cpi"]
    # TCPI vs BAC is only meaningful while BAC - AC > 0; afterwards use TCPI vs EAC
    d["tcpi_bac"] = np.where(bac - d["ac"] > 0, safe(bac - d["ev"], bac - d["ac"]), np.nan)
    d["tcpi_eac"] = safe(bac - d["ev"], d["eac_cpi"] - d["ac"])
    # Earned schedule (Lipke) - ES in periods
    pv = d["pv"].values
    es = []
    for ev in d["ev"].values:
        idx = np.searchsorted(pv, ev, side="right") - 1
        if idx < 0:
            es.append(ev / pv[0] if pv[0] else 0.0)
        elif idx >= len(pv) - 1:
            es.append(float(len(pv)))
        else:
            span = pv[idx + 1] - pv[idx]
            es.append(idx + 1 + ((ev - pv[idx]) / span if span else 0))
    d["earned_schedule"] = es
    d["at"] = np.arange(1, len(d) + 1)
    d["spi_t"] = d["earned_schedule"] / d["at"]
    return d


def status(d: pd.DataFrame, bac: float, planned_duration: int) -> Dict:
    last = d.iloc[-1]
    spi_t = last["spi_t"] if last["spi_t"] else np.nan
    ieac_t = planned_duration / spi_t if spi_t and np.isfinite(spi_t) else np.nan

    def rag(cpi):
        if not np.isfinite(cpi): return "Grey"
        return "Green" if cpi >= 0.98 else ("Amber" if cpi >= 0.90 else "Red")

    return dict(
        bac=bac, pv=last["pv"], ev=last["ev"], ac=last["ac"],
        cv=last["cv"], sv=last["sv"], cpi=last["cpi"], spi=last["spi"], spi_t=spi_t,
        eac=last["eac_cpi"], eac_composite=last["eac_cpi_spi"], etc=last["etc"], vac=last["vac"],
        tcpi=last["tcpi_bac"] if np.isfinite(last["tcpi_bac"]) else last["tcpi_eac"],
        tcpi_basis="BAC" if np.isfinite(last["tcpi_bac"]) else "EAC (BAC already exceeded)",
        pct_complete=last["pct_complete"],
        forecast_duration=ieac_t, planned_duration=planned_duration,
        cost_rag=rag(last["cpi"]), schedule_rag=rag(spi_t),
    )


def sample_evm(periods: int = 14, bac: float = 55_000_000, total_periods: int = 24, seed: int = 7) -> pd.DataFrame:
    """Synthetic S-curve with a mild overrun - used for the demo project."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, total_periods + 1)[1:]
    s = 1 / (1 + np.exp(-10 * (x - 0.5)))
    s = (s - s.min()) / (s.max() - s.min())
    pv = bac * s
    ev = pv * (0.97 - 0.06 * x + rng.normal(0, 0.008, total_periods))
    ac = ev * (1.04 + 0.05 * x + rng.normal(0, 0.01, total_periods))
    df = pd.DataFrame(dict(period=[f"M{i+1:02d}" for i in range(total_periods)], pv=pv, ev=np.maximum.accumulate(ev), ac=np.maximum.accumulate(ac)))
    return df.iloc[:periods].reset_index(drop=True)
