"""Export: Excel workbook (all tables) and a standalone HTML business-case report."""
from __future__ import annotations

import html
import io
from datetime import date
from typing import Dict

import pandas as pd


def to_excel(sheets: Dict[str, pd.DataFrame]) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for name, df in sheets.items():
            if df is None or not isinstance(df, pd.DataFrame) or df.empty:
                continue
            df.to_excel(xw, sheet_name=name[:31], index=False)
    return buf.getvalue()


def _fmt(v, kind="money", cur="EUR"):
    if v is None or (isinstance(v, float) and v != v):
        return "n/a"
    if kind == "pct":
        return f"{v*100:.1f}%"
    if kind == "num":
        return f"{v:,.2f}"
    if kind == "yrs":
        return f"{v:.1f} yrs"
    return f"{cur} {v/1e6:,.2f} m"


def html_report(project: str, cur: str, metrics: Dict, mc: Dict, evm: Dict, fc: Dict,
                five_case: pd.DataFrame, risks: pd.DataFrame, narrative: str = "") -> str:
    def row(k, v): return f"<tr><td>{html.escape(k)}</td><td><b>{html.escape(v)}</b></td></tr>"
    fin = "".join([
        row("NPV", _fmt(metrics.get("npv"), cur=cur)), row("IRR", _fmt(metrics.get("irr"), "pct")),
        row("MIRR", _fmt(metrics.get("mirr"), "pct")), row("Payback", _fmt(metrics.get("payback"), "yrs")),
        row("Discounted payback", _fmt(metrics.get("discounted_payback"), "yrs")),
        row("Benefit-cost ratio", _fmt(metrics.get("bcr"), "num")),
        row("Levelised cost per unit", _fmt(metrics.get("lcoe"), "num") if metrics.get("lcoe") else "n/a"),
        row("Peak funding", _fmt(metrics.get("peak_funding"), cur=cur))])
    risk_s = "".join([
        row("NPV P10 / P50 / P90", " / ".join(_fmt(mc.get(k), cur=cur) for k in ("npv_p10", "npv_p50", "npv_p90"))),
        row("Probability NPV > 0", _fmt(mc.get("prob_npv_positive"), "pct")),
        row("CAPEX P80", _fmt(mc.get("capex_p80"), cur=cur)),
        row("Contingency (P80)", _fmt(mc.get("contingency_p80"), cur=cur))]) if mc else ""
    evm_s = "".join([
        row("CPI / SPI", f"{evm.get('cpi', 0):.2f} / {evm.get('spi', 0):.2f}"),
        row("EAC (BAC/CPI)", _fmt(evm.get("eac"), cur=cur)),
        row("AI ensemble EAC", _fmt(fc.get("eac_ensemble"), cur=cur) if fc else "n/a"),
        row("AI EAC P10-P90", f"{_fmt(fc.get('eac_p10'), cur=cur)} - {_fmt(fc.get('eac_p90'), cur=cur)}" if fc else "n/a"),
        row("Probability of >10% overrun", _fmt(fc.get("prob_overrun_10pct"), "pct") if fc else "n/a")]) if evm else ""
    fc_tbl = five_case.to_html(index=False, classes="t") if five_case is not None and len(five_case) else ""
    rk = risks.head(15)[[c for c in ["risk", "category", "probability", "cost_impact", "emv", "rating"] if c in risks]].to_html(index=False, classes="t") if risks is not None and len(risks) else ""
    narr = "".join(f"<p>{html.escape(p)}</p>" for p in narrative.split("\n") if p.strip())
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Business Case - {html.escape(project)}</title>
<style>body{{font-family:Inter,Segoe UI,Arial,sans-serif;max-width:960px;margin:40px auto;color:#1b2430;line-height:1.5}}
h1{{color:#0b3d5c}}h2{{border-bottom:2px solid #13a89e;padding-bottom:4px;margin-top:36px}}
table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{border:1px solid #dde3ea;padding:6px 10px;text-align:left}}
th{{background:#f1f5f9}}.muted{{color:#64748b;font-size:13px}}</style></head><body>
<h1>Business Case &amp; Financial Status - {html.escape(project)}</h1>
<p class="muted">Generated {date.today().isoformat()} - HS Business Case AI. Methods: HM Treasury Green Book Five Case Model, EU CBA Guide, AACE 18R-97/41R-08, ANSI/EIA-748 &amp; ISO 21508 EVM.</p>
<h2>1. Financial appraisal</h2><table>{fin}</table>
<h2>2. Risk-adjusted outcome (Monte Carlo)</h2><table>{risk_s}</table>
<h2>3. Delivery status &amp; AI forecast</h2><table>{evm_s}</table>
<h2>4. Five Case evidence coverage</h2>{fc_tbl}
<h2>5. Top risks</h2>{rk}
<h2>6. Narrative</h2>{narr or '<p class="muted">Enable the AI analyst (Claude API key) to generate a narrative.</p>'}
</body></html>"""
