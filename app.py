"""
HS Business Case AI - project business case, financial status, modelling & prediction.

Run:  streamlit run app.py
"""
from __future__ import annotations

import io
import json
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from core import documents as D
from core import evm as E
from core import finance as F
from core import llm as L
from core import ml as M
from core import report as R
from core import risk as RK
from core.sample_data import DEMO, DEMO_BENEFITS, DEMO_OPTIONS, DEMO_RISKS

st.set_page_config(page_title="HS Business Case AI", page_icon="📊", layout="wide",
                   initial_sidebar_state="expanded")

# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #
ACCENT, ACCENT2, GOOD, WARN, BAD = "#13a89e", "#3b82f6", "#22c55e", "#f59e0b", "#ef4444"
PALETTE = [ACCENT, ACCENT2, "#a855f7", "#f59e0b", "#ef4444", "#64748b"]
st.markdown(f"""
<style>
.block-container {{padding-top: 1.4rem; padding-bottom: 2rem;}}
.kpi {{background: linear-gradient(135deg, rgba(19,168,158,.10), rgba(59,130,246,.06));
      border: 1px solid rgba(148,163,184,.25); border-radius: 14px; padding: 14px 16px; height: 100%;}}
.kpi .lbl {{font-size: .78rem; text-transform: uppercase; letter-spacing: .06em; opacity: .7;}}
.kpi .val {{font-size: 1.55rem; font-weight: 700; margin-top: 2px;}}
.kpi .sub {{font-size: .80rem; opacity: .75;}}
.pill {{display:inline-block; padding:2px 10px; border-radius:999px; font-size:.75rem; font-weight:600; color:white;}}
.hero {{background: linear-gradient(120deg, #0b3d5c 0%, #13a89e 100%); color: white; border-radius: 16px;
       padding: 18px 22px; margin-bottom: 14px;}}
.hero h2 {{margin: 0; color: white;}} .hero p {{margin: 4px 0 0 0; opacity: .9;}}
</style>""", unsafe_allow_html=True)

SYM = {"EUR": "€", "USD": "$", "GBP": "£", "INR": "₹"}


def money(v, cur=None, unit="M"):
    cur = cur or st.session_state.get("currency", "EUR")
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "n/a"
    s = SYM.get(cur, cur + " ")
    return f"{s}{v/1e6:,.2f}M" if unit == "M" else f"{s}{v:,.0f}"


def pct(v, d=1):
    return "n/a" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v*100:.{d}f}%"


def rag_color(r):
    return {"Green": GOOD, "Amber": WARN, "Red": BAD}.get(r, "#64748b")


def kpi(col, label, value, sub="", color=None):
    border = f"border-left: 5px solid {color};" if color else ""
    col.markdown(f'<div class="kpi" style="{border}"><div class="lbl">{label}</div>'
                 f'<div class="val">{value}</div><div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def chart(fig, h=None):
    fig.update_layout(template="plotly_white", margin=dict(l=10, r=10, t=40, b=10),
                      colorway=PALETTE, font=dict(family="Inter, Segoe UI, sans-serif"),
                      legend=dict(orientation="h", y=-0.15))
    if h:
        fig.update_layout(height=h)
    st.plotly_chart(fig, use_container_width=True)


def table(df, **kw):
    st.dataframe(df, use_container_width=True, hide_index=True, **kw)


def gauge(value, title, lo=0.6, hi=1.4, good=1.0):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=value, number=dict(valueformat=".2f"), title=dict(text=title),
        gauge=dict(axis=dict(range=[lo, hi]), bar=dict(color="#0b3d5c"),
                   steps=[dict(range=[lo, 0.9], color="rgba(239,68,68,.35)"),
                          dict(range=[0.9, 0.98], color="rgba(245,158,11,.35)"),
                          dict(range=[0.98, hi], color="rgba(34,197,94,.30)")],
                   threshold=dict(line=dict(color="black", width=2), value=good))))
    return fig


# --------------------------------------------------------------------------- #
# State
# --------------------------------------------------------------------------- #
def init_state():
    ss = st.session_state
    if "assumptions" in ss:
        return
    ss.assumptions = DEMO.to_dict()
    ss.currency = DEMO.currency
    ss.risks = DEMO_RISKS.copy()
    ss.benefits = DEMO_BENEFITS.copy()
    ss.options = DEMO_OPTIONS.copy()
    bac = F.build_cashflow(DEMO)["capex"].sum()
    ss.bac = float(bac)
    ss.evm_raw = E.sample_evm(bac=bac)
    ss.planned_duration = 24
    ss.history = None
    ss.docs = []
    ss.estimate_class = "Class 3"
    ss.complexity = 3.0
    ss.contract_type = list(M.CONTRACT_TYPES)[0]
    ss.stage = "Outline Business Case (OBC)"
    ss.narrative = ""
    ss.chat = []


init_state()
ss = st.session_state


def A() -> F.ProjectAssumptions:
    return F.ProjectAssumptions(**ss.assumptions)


@st.cache_resource(show_spinner="Training AI reference-class models…")
def get_model(history_json: str | None):
    hist = pd.read_json(io.StringIO(history_json)) if history_json else None
    return M.train_reference_model(hist)


@st.cache_data(show_spinner=False)
def run_appraisal(a_json: str):
    return F.appraisal(F.ProjectAssumptions(**json.loads(a_json)))


@st.cache_data(show_spinner="Running Monte Carlo simulation…")
def run_mc(a_json: str, reg_json: str, n: int, cls: str, rev_rng, opex_rng, rate_rng):
    reg = pd.read_json(io.StringIO(reg_json)) if reg_json else None
    return RK.monte_carlo(F.ProjectAssumptions(**json.loads(a_json)), n=n, estimate_class=cls,
                          revenue_range=rev_rng, opex_range=opex_rng, rate_range=rate_rng, risk_register=reg)


def a_json():
    return json.dumps(ss.assumptions, sort_keys=True, default=float)


def evm_frame():
    df = E.normalise(ss.evm_raw)
    return E.compute(df, ss.bac)


def corpus() -> str:
    return "\n\n".join(f"### {d.name}\n{d.text}" for d in ss.docs if d.text)


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("## 📊 HS Business Case AI")
    st.caption("Business case · Financial model · Risk · EVM · AI prediction")
    page = st.radio("Navigate", [
        "🏠 Executive Dashboard", "📂 Documents & AI Extraction", "🧭 Business Case (Five Cases)",
        "💶 Financial Model", "🎲 Risk & Monte Carlo", "📈 Delivery Status (EVM)",
        "🤖 AI Forecast & Prediction", "🎯 Benefits Realisation", "💬 AI Analyst", "📑 Report & Export"],
        label_visibility="collapsed")
    st.divider()
    ss.stage = st.selectbox("Lifecycle stage", [
        "Strategic Outline Case (SOC)", "Outline Business Case (OBC)", "Full Business Case (FBC)",
        "Execution / Delivery", "Closure & Benefits Review"],
        index=["Strategic Outline Case (SOC)", "Outline Business Case (OBC)", "Full Business Case (FBC)",
               "Execution / Delivery", "Closure & Benefits Review"].index(ss.stage))
    ss.estimate_class = st.selectbox("AACE estimate class", list(RK.AACE_RANGE),
                                     index=list(RK.AACE_RANGE).index(ss.estimate_class),
                                     help="AACE RP 18R-97 - drives CAPEX uncertainty range")
    ss.contract_type = st.selectbox("Contract model", list(M.CONTRACT_TYPES),
                                    index=list(M.CONTRACT_TYPES).index(ss.contract_type))
    ss.complexity = st.slider("Project complexity", 1.0, 5.0, float(ss.complexity), 0.5)
    st.divider()
    key_default = ""
    try:
        key_default = st.secrets.get("ANTHROPIC_API_KEY", "")
    except Exception:
        pass
    api_key = st.text_input("Claude API key (optional)", value=key_default, type="password",
                            help="Enables AI narrative, LLM extraction and the AI Analyst chat.")
    st.caption(("🟢 Generative AI enabled" if L.available(api_key) else "⚪ Generative AI off - ML models still active"))
    if st.button("↺ Reset to demo project"):
        for k in list(ss.keys()):
            del ss[k]
        st.rerun()

a = A()
cur = ss.currency
res = run_appraisal(a_json())
met, cf = res["metrics"], res["cashflow"]
model = get_model(ss.history.to_json() if isinstance(ss.history, pd.DataFrame) else None)

# =========================================================================== #
# 1. EXECUTIVE DASHBOARD
# =========================================================================== #
if page.startswith("🏠"):
    st.markdown(f'<div class="hero"><h2>{a.name}</h2><p>{a.sector} · Stage: {ss.stage} · '
                f'{ss.estimate_class} estimate · {ss.contract_type}</p></div>', unsafe_allow_html=True)
    ev = evm_frame(); st_ = E.status(ev, ss.bac, ss.planned_duration)
    fc = M.ensemble_forecast(ev, ss.bac, model, estimate_class=ss.estimate_class,
                             complexity=ss.complexity, contract_type=ss.contract_type)
    mc = run_mc(a_json(), ss.risks.to_json(), 2000, ss.estimate_class, (-0.15, 0.10), (-0.08, 0.15), (-0.01, 0.015))["summary"]

    c = st.columns(6)
    kpi(c[0], "NPV", money(met["npv"]), f"@ {pct(a.discount_rate)} discount", GOOD if met["npv"] > 0 else BAD)
    kpi(c[1], "IRR", pct(met["irr"]), f"hurdle {pct(a.discount_rate)}",
        GOOD if (met["irr"] or 0) > a.discount_rate else BAD)
    kpi(c[2], "Payback", f"{met['payback']:.1f} yrs" if met["payback"] else "n/a",
        f"discounted {met['discounted_payback']:.1f} yrs" if met["discounted_payback"] else "")
    kpi(c[3], "P(NPV > 0)", pct(mc["prob_npv_positive"], 0), f"P50 NPV {money(mc['npv_p50'])}",
        GOOD if mc["prob_npv_positive"] > 0.8 else (WARN if mc["prob_npv_positive"] > 0.6 else BAD))
    kpi(c[4], "Cost status", f"CPI {st_['cpi']:.2f}", f"SPI(t) {st_['spi_t']:.2f}", rag_color(st_["cost_rag"]))
    kpi(c[5], "AI EAC", money(fc["eac_ensemble"]), f"vs BAC {money(ss.bac)} · P(>10% overrun) {pct(fc['prob_overrun_10pct'],0)}",
        GOOD if fc["eac_ensemble"] <= ss.bac * 1.02 else (WARN if fc["eac_ensemble"] <= ss.bac * 1.10 else BAD))
    st.write("")

    l, r = st.columns([3, 2])
    with l:
        fig = go.Figure()
        fig.add_bar(x=cf["year"], y=cf["free_cash_flow"], name="Free cash flow",
                    marker_color=np.where(cf["free_cash_flow"] >= 0, ACCENT, BAD))
        fig.add_scatter(x=cf["year"], y=cf["cumulative_fcf"], name="Cumulative", mode="lines", line=dict(width=3, color="#0b3d5c"))
        fig.add_scatter(x=cf["year"], y=cf["cumulative_dcf"], name="Cumulative discounted", mode="lines", line=dict(dash="dot", color=ACCENT2))
        fig.update_layout(title="Life-cycle cash flow")
        chart(fig, 380)
    with r:
        fb = go.Figure()
        fb.add_scatter(x=ev["period"], y=ev["pv"], name="PV (plan)", line=dict(color="#94a3b8"))
        fb.add_scatter(x=ev["period"], y=ev["ev"], name="EV (earned)", line=dict(color=ACCENT, width=3))
        fb.add_scatter(x=ev["period"], y=ev["ac"], name="AC (actual)", line=dict(color=BAD, width=3))
        bf = M.burn_forecast(ev, fc["eac_ensemble"], ss.planned_duration)
        fb.add_scatter(x=bf["period"], y=bf["ac_forecast"], name="AI forecast AC", line=dict(color=BAD, dash="dash"))
        fb.add_hline(y=ss.bac, line_dash="dot", annotation_text="BAC")
        fb.update_layout(title="Delivery S-curve & AI forecast")
        chart(fb, 380)

    l, m_, r = st.columns(3)
    with l:
        g = RK.score_register(ss.risks)
        fig = px.scatter(g, x="probability", y="cost_impact", size="emv", color="rating",
                         hover_name="risk", color_discrete_map={"Low": GOOD, "Medium": WARN, "High": "#f97316", "Critical": BAD},
                         title="Risk heat map (bubble = EMV)")
        chart(fig, 330)
    with m_:
        sc = F.scenarios(a)
        fig = px.bar(sc, x="scenario", y="npv", color="scenario", title="Scenario NPV",
                     color_discrete_sequence=[BAD, ACCENT2, GOOD])
        fig.update_layout(showlegend=False)
        chart(fig, 330)
    with r:
        st.plotly_chart(gauge(float(st_["cpi"]), "Cost Performance Index"), use_container_width=True)

    st.subheader("AI insights")
    ins = []
    if met["npv"] > 0:
        ins.append(f"✅ Base case creates value: NPV {money(met['npv'])}, IRR {pct(met['irr'])} vs hurdle {pct(a.discount_rate)}.")
    else:
        ins.append(f"⛔ Base case destroys value: NPV {money(met['npv'])}. Revisit scope, CAPEX or benefits.")
    be = F.breakeven(a, "annual_revenue")
    if be:
        ins.append(f"📉 Revenue/benefit can fall to {money(be)} p.a. ({(be/a.annual_revenue-1)*100:+.0f}%) before NPV hits zero.")
    ins.append(f"🎲 Risk-adjusted: {pct(mc['prob_npv_positive'],0)} probability of positive NPV; recommended P80 contingency {money(mc['contingency_p80'])} ({pct(mc['contingency_p80_pct'])} of base CAPEX).")
    ins.append(f"🤖 AI forecast at {pct(st_['pct_complete'],0)} complete: EAC {money(fc['eac_ensemble'])} (P10 {money(fc['eac_p10'])} – P90 {money(fc['eac_p90'])}); schedule P50 ×{fc['sched_p50']:.2f} of plan.")
    if st_["tcpi"] and st_["tcpi"] > 1.10:
        ins.append(f"⚠️ TCPI {st_['tcpi']:.2f}: the remaining work must be done {(st_['tcpi']-1)*100:.0f}% more efficiently to hit BAC - unlikely; re-baseline or release contingency.")
    top = RK.score_register(ss.risks).head(1)
    if len(top):
        ins.append(f"🔥 Top risk by EMV: “{top.iloc[0]['risk']}” ({money(top.iloc[0]['emv'])}).")
    for i in ins:
        st.markdown(i)

# =========================================================================== #
# 2. DOCUMENTS
# =========================================================================== #
elif page.startswith("📂"):
    st.title("📂 Documents & AI extraction")
    st.caption("Upload business cases, feasibility studies, cost reports, contracts, risk registers, EVM exports, "
               "historical project data. PDF · Word · Excel · CSV · TXT · JSON - multiple files at once.")
    files = st.file_uploader("Upload documents", accept_multiple_files=True,
                             type=["pdf", "docx", "xlsx", "xlsm", "xls", "csv", "txt", "md", "json"])
    if files and st.button(f"⚙️ Process {len(files)} document(s)", type="primary"):
        parsed = []
        prog = st.progress(0.0)
        for i, f in enumerate(files):
            parsed.append(D.parse_file(f.name, f.getvalue()))
            prog.progress((i + 1) / len(files))
        known = {d.name for d in ss.docs}
        ss.docs += [p for p in parsed if p.name not in known]
        routed = []
        for p in parsed:
            for t in p.tables:
                role = D.detect_table_role(t)
                if role == "evm":
                    ss.evm_raw = t; routed.append(f"{p.name} → EVM progress data")
                elif role == "risk_register":
                    t2 = t.copy(); t2.columns = [str(c).strip().lower().replace(" ", "_") for c in t2.columns]
                    ss.risks = t2; routed.append(f"{p.name} → Risk register")
                elif role == "history":
                    ss.history = t; routed.append(f"{p.name} → AI training portfolio ({len(t)} projects)")
                elif role == "benefits":
                    ss.benefits = t; routed.append(f"{p.name} → Benefits register")
        st.success(f"Processed {len(parsed)} document(s).")
        for r_ in routed:
            st.info("Auto-routed: " + r_)

    if not ss.docs:
        st.info("No documents yet. Try the files in `sample_inputs/` from the repository.")
    else:
        inv = pd.DataFrame([dict(document=d.name, type=d.kind, pages_or_sheets=d.pages, words=d.words,
                                 tables=len(d.tables), status="⚠️ " + d.error if d.error else "✓") for d in ss.docs])
        table(inv)
        text = corpus()
        t1, t2, t3, t4, t5 = st.tabs(["💡 Suggested inputs", "⚠️ Risks found", "🧭 Five-Case coverage", "💶 Money mentions", "📄 Text"])
        with t1:
            sug = D.suggest_assumptions(text)
            if L.available(api_key) and st.button("✨ Deep extraction with Claude"):
                with st.spinner("Claude is reading the documents…"):
                    llm = L.extract_assumptions(text, api_key)
                ev_ = llm.pop("evidence", {}) or {}
                for k, v in llm.items():
                    if isinstance(v, (int, float)) and k in ss.assumptions:
                        sug[k] = dict(value=float(v), evidence="Claude: " + str(ev_.get(k, "")))
                    elif k == "project_name" and v:
                        sug["name"] = dict(value=v, evidence="Claude")
            if sug:
                df = pd.DataFrame([dict(apply=k in ss.assumptions, field=k, value=v["value"], evidence=v["evidence"][:160]) for k, v in sug.items()])
                ed = st.data_editor(df, hide_index=True, use_container_width=True, disabled=["field", "evidence"])
                if st.button("Apply selected to financial model", type="primary"):
                    n = 0
                    for _, r_ in ed.iterrows():
                        if r_["apply"] and r_["field"] in ss.assumptions:
                            cast = int if r_["field"] in ("life_years", "depreciation_years") else type(ss.assumptions[r_["field"]])
                            ss.assumptions[r_["field"]] = cast(r_["value"]); n += 1
                    st.success(f"Applied {n} value(s). Open 💶 Financial Model to review.")
            else:
                st.write("No model inputs detected.")
        with t2:
            rk = D.mine_risks(text)
            if len(rk):
                rk["cost_impact"] = rk["cost_impact"].fillna(0.0)
                rk_ed = st.data_editor(rk.assign(add=True), hide_index=True, use_container_width=True)
                if st.button("Add selected to risk register"):
                    add = rk_ed[rk_ed["add"]].drop(columns=["add", "confidence"])
                    add["schedule_impact_weeks"] = 0; add["owner"] = "TBD"
                    ss.risks = pd.concat([ss.risks, add], ignore_index=True).drop_duplicates("risk")
                    st.success(f"Risk register now has {len(ss.risks)} risks.")
            else:
                st.write("No risk statements detected.")
        with t3:
            tg = D.tag_five_cases(text); cov = D.coverage(tg)
            fig = go.Figure(go.Scatterpolar(r=cov["coverage_pct"], theta=cov["case"], fill="toself", line_color=ACCENT))
            fig.update_layout(polar=dict(radialaxis=dict(range=[0, 100])), title="Evidence coverage by Five Case")
            c1, c2 = st.columns([1, 1])
            with c1: chart(fig, 380)
            with c2:
                weak = cov[cov["coverage_pct"] < 40]["case"].tolist()
                st.markdown("**Gaps to strengthen:** " + (", ".join(weak) if weak else "none - all cases evidenced"))
                table(cov)
            with st.expander("Paragraph tagging"):
                table(tg)
        with t4:
            mny = D.extract_money(text)
            table(mny if len(mny) else pd.DataFrame({"info": ["No amounts found"]}))
        with t5:
            sel = st.selectbox("Document", [d.name for d in ss.docs])
            d = next(x for x in ss.docs if x.name == sel)
            st.text_area("Extracted text", d.text[:50000], height=400)
            for i, t in enumerate(d.tables[:10]):
                st.caption(f"Table {i+1} - detected role: {D.detect_table_role(t)}"); table(t.head(50))
        if st.button("🗑️ Clear documents"):
            ss.docs = []; st.rerun()

# =========================================================================== #
# 3. BUSINESS CASE
# =========================================================================== #
elif page.startswith("🧭"):
    st.title("🧭 Business Case - Five Case Model")
    st.caption("HM Treasury Green Book structure · PRINCE2 continued business justification · ISO 21502 governance")
    GATES = {
        "Strategic Outline Case (SOC)": ["Case for change & SMART objectives", "Long-list of options", "Indicative cost range (Class 5)", "Initial risk & benefit identification"],
        "Outline Business Case (OBC)": ["Short-list appraised (NPV/IRR/BCR)", "Preferred option identified", "Class 4/3 estimate with contingency", "Procurement strategy", "Funding route & affordability"],
        "Full Business Case (FBC)": ["Tendered prices (Class 2/1)", "Contract terms & risk allocation agreed", "Final affordability & funding approval", "Delivery plan, governance, benefits plan"],
        "Execution / Delivery": ["Business case re-validated at each gate", "EVM baseline & monthly reporting", "Change control with cost impact", "Contingency drawdown tracking"],
        "Closure & Benefits Review": ["Final account reconciled", "Benefits measured vs baseline", "Post-investment review", "Lessons learned / estimate accuracy feedback"],
    }
    with st.expander(f"✅ Stage-gate checklist - {ss.stage}", expanded=True):
        cols = st.columns(2)
        for i, item in enumerate(GATES[ss.stage]):
            cols[i % 2].checkbox(item, key=f"gate_{ss.stage}_{i}")

    tabs = st.tabs(["1 Strategic", "2 Economic (options)", "3 Commercial", "4 Financial", "5 Management"])
    with tabs[0]:
        c1, c2 = st.columns(2)
        ss.assumptions["name"] = c1.text_input("Project name", ss.assumptions["name"])
        ss.assumptions["sector"] = c2.text_input("Sector", ss.assumptions["sector"])
        st.text_area("Case for change / business need", key="bc_need", height=110,
                     placeholder="Why act now? Drivers, problem statement, policy/strategy alignment…")
        st.text_area("SMART investment objectives", key="bc_obj", height=110)
        st.text_area("Scope (in / out) & constraints / dependencies", key="bc_scope", height=90)
    with tabs[1]:
        st.markdown("**Options appraisal** - each option scales CAPEX / benefits / OPEX of the base model; "
                    "multi-criteria score = 50% NPV + 25% strategic fit + 25% deliverability.")
        ss.options = st.data_editor(ss.options, num_rows="dynamic", hide_index=True, use_container_width=True)
        rows = []
        for _, o in ss.options.iterrows():
            d = a.to_dict()
            d["capex"] *= float(o["capex_mult"])
            d["annual_revenue"] *= float(o["revenue_mult"]); d["annual_opex"] *= float(o["opex_mult"])
            m_ = F.appraisal(F.ProjectAssumptions(**d))["metrics"]
            rows.append(dict(option=o["option"], npv=m_["npv"], irr=m_["irr"], bcr=m_["bcr"],
                             strategic_fit=o["strategic_fit"], deliverability=o["deliverability"]))
        op = pd.DataFrame(rows)
        rng = (op["npv"].max() - op["npv"].min()) or 1
        op["mca_score"] = (50 * (op["npv"] - op["npv"].min()) / rng + 25 * op["strategic_fit"] / 5 + 25 * op["deliverability"] / 5).round(1)
        op = op.sort_values("mca_score", ascending=False)
        c1, c2 = st.columns(2)
        with c1:
            chart(px.bar(op, x="option", y="npv", color="npv", color_continuous_scale="Tealgrn", title="NPV by option"), 360)
        with c2:
            chart(px.bar(op, x="option", y="mca_score", title="Multi-criteria score", color_discrete_sequence=[ACCENT2]), 360)
        table(op.assign(npv=op["npv"].map(money), irr=op["irr"].map(pct), bcr=op["bcr"].round(2)))
        st.success(f"Preferred option (highest MCA): **{op.iloc[0]['option']}**")
    with tabs[2]:
        st.markdown(f"**Contract model:** {ss.contract_type}")
        st.text_area("Procurement strategy & route to market", key="bc_proc", height=90)
        st.text_area("Risk allocation (FIDIC clauses, LDs, caps, warranties)", key="bc_alloc", height=90)
        st.text_area("Payment mechanism & key commercial terms", key="bc_pay", height=80)
        st.markdown("**Commercial risks in register**")
        if "category" in ss.risks:
            table(ss.risks[ss.risks["category"].astype(str).str.contains("Commercial|Supply", na=False)])
    with tabs[3]:
        c = st.columns(4)
        kpi(c[0], "Total CAPEX (incl. contingency)", money(met["total_capex"]))
        kpi(c[1], "Peak funding requirement", money(met["peak_funding"]))
        kpi(c[2], "PV benefits / PV costs", f"{met['bcr']:.2f}" if met["bcr"] else "n/a")
        kpi(c[3], "Profitability index", f"{met['profitability_index']:.2f}" if met["profitability_index"] else "n/a")
        st.write("")
        yearly = cf[["year", "phase", "capex", "revenue", "opex", "tax", "free_cash_flow"]].copy()
        fig = go.Figure()
        fig.add_bar(x=yearly["year"], y=-yearly["capex"], name="CAPEX")
        fig.add_bar(x=yearly["year"], y=-yearly["opex"], name="OPEX")
        fig.add_bar(x=yearly["year"], y=-yearly["tax"], name="Tax")
        fig.add_bar(x=yearly["year"], y=yearly["revenue"], name="Revenue / benefits")
        fig.update_layout(barmode="relative", title="Affordability profile")
        chart(fig, 380)
        st.text_area("Funding sources & budget cover", key="bc_fund", height=80)
    with tabs[4]:
        st.text_area("Governance & assurance (SteerCo, stage gates, reporting cadence)", key="bc_gov", height=90)
        st.text_area("Key milestones", key="bc_ms", height=80)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Top risks (EMV)**"); table(RK.score_register(ss.risks)[["risk", "emv", "rating"]].head(8))
        with c2:
            st.markdown("**Benefits owners**"); table(ss.benefits[[c for c in ["benefit", "owner", "year"] if c in ss.benefits]])

# =========================================================================== #
# 4. FINANCIAL MODEL
# =========================================================================== #
elif page.startswith("💶"):
    st.title("💶 Financial model")
    st.caption("DCF (NPV · IRR · MIRR · payback · PI · BCR) · life-cycle costing · Green Book optimism bias · sensitivity & break-even")
    with st.form("assumptions"):
        x = ss.assumptions
        c = st.columns(4)
        x["currency"] = c[0].selectbox("Currency", ["EUR", "USD", "GBP", "INR"], index=["EUR", "USD", "GBP", "INR"].index(x["currency"]) if x["currency"] in SYM else 0)
        x["capex"] = c[1].number_input("CAPEX (base)", value=float(x["capex"]), step=1e6, format="%.0f")
        ph = c[2].text_input("CAPEX phasing by year", ",".join(str(p) for p in x["capex_phasing"]))
        x["contingency_pct"] = c[3].number_input("Contingency %", value=float(x["contingency_pct"]) * 100, step=1.0) / 100
        c = st.columns(4)
        x["annual_revenue"] = c[0].number_input("Revenue / benefits yr 1", value=float(x["annual_revenue"]), step=1e5, format="%.0f")
        x["revenue_growth"] = c[1].number_input("Revenue growth %", value=float(x["revenue_growth"]) * 100, step=0.1) / 100
        x["annual_opex"] = c[2].number_input("OPEX yr 1", value=float(x["annual_opex"]), step=1e5, format="%.0f")
        x["opex_escalation"] = c[3].number_input("OPEX escalation %", value=float(x["opex_escalation"]) * 100, step=0.1) / 100
        c = st.columns(4)
        x["discount_rate"] = c[0].number_input("Discount rate / WACC %", value=float(x["discount_rate"]) * 100, step=0.25) / 100
        x["tax_rate"] = c[1].number_input("Tax rate %", value=float(x["tax_rate"]) * 100, step=1.0) / 100
        x["life_years"] = int(c[2].number_input("Operating life (yrs)", value=int(x["life_years"]), step=1))
        x["depreciation_years"] = int(c[3].number_input("Depreciation (yrs)", value=int(x["depreciation_years"]), step=1))
        c = st.columns(4)
        x["annual_energy_mwh"] = c[0].number_input("Output units/yr (optional)", value=float(x["annual_energy_mwh"]), step=1000.0, format="%.0f")
        x["degradation"] = c[1].number_input("Output decline %/yr", value=float(x["degradation"]) * 100, step=0.1) / 100
        x["optimism_bias_capex"] = c[2].number_input("Optimism bias CAPEX %", value=float(x["optimism_bias_capex"]) * 100, step=1.0,
                                                      help="HM Treasury Green Book supplementary guidance") / 100
        x["optimism_bias_benefits"] = c[3].number_input("Optimism bias benefits %", value=float(x["optimism_bias_benefits"]) * 100, step=1.0) / 100
        c = st.columns(4)
        x["residual_value_pct"] = c[0].number_input("Residual value % CAPEX", value=float(x["residual_value_pct"]) * 100, step=1.0) / 100
        x["decommissioning_pct"] = c[1].number_input("Decommissioning % CAPEX", value=float(x["decommissioning_pct"]) * 100, step=1.0) / 100
        if st.form_submit_button("Recalculate", type="primary"):
            try:
                x["capex_phasing"] = [float(p) for p in ph.split(",") if p.strip()]
            except ValueError:
                st.error("Phasing must be comma-separated numbers")
            ss.currency = x["currency"]
            st.rerun()

    c = st.columns(6)
    kpi(c[0], "NPV", money(met["npv"]), color=GOOD if met["npv"] > 0 else BAD)
    kpi(c[1], "IRR", pct(met["irr"])); kpi(c[2], "MIRR", pct(met["mirr"]))
    kpi(c[3], "Payback", f"{met['payback']:.1f} y" if met["payback"] else "n/a", f"disc. {met['discounted_payback']:.1f} y" if met["discounted_payback"] else "never (discounted)")
    kpi(c[4], "Profitability index", f"{met['profitability_index']:.2f}" if met["profitability_index"] else "n/a")
    kpi(c[5], "Benefit-cost ratio", f"{met['bcr']:.2f}" if met["bcr"] else "n/a")
    st.write("")
    t1, t2, t3, t4 = st.tabs(["Cash-flow table", "Sensitivity (tornado)", "Scenarios", "Two-way NPV grid"])
    with t1:
        show = cf.copy()
        table(show.style.format({c_: "{:,.0f}" for c_ in show.columns if c_ not in ("year", "phase", "discount_factor")} | {"discount_factor": "{:.3f}"}))
    with t2:
        swing = st.slider("Swing ±%", 5, 50, 20) / 100
        metric = st.radio("Metric", ["npv", "irr"], horizontal=True)
        td = F.tornado(a, swing, metric)
        fig = go.Figure()
        fig.add_bar(y=td["variable"], x=td["low"] - td["base"], base=td["base"], orientation="h", name=f"-{int(swing*100)}%", marker_color=BAD)
        fig.add_bar(y=td["variable"], x=td["high"] - td["base"], base=td["base"], orientation="h", name=f"+{int(swing*100)}%", marker_color=GOOD)
        fig.update_layout(barmode="overlay", title=f"Tornado - {metric.upper()} sensitivity")
        chart(fig, 420)
        c1, c2, c3 = st.columns(3)
        for col, v, lbl in [(c1, "annual_revenue", "Break-even revenue"), (c2, "capex", "Break-even CAPEX"), (c3, "discount_rate", "Break-even discount rate (=IRR)")]:
            b = F.breakeven(a, v)
            kpi(col, lbl, (pct(b) if v == "discount_rate" else money(b)) if b else "n/a",
                f"{(b/getattr(a, v)-1)*100:+.0f}% vs base" if b else "")
    with t3:
        sc = F.scenarios(a)
        table(sc.drop(columns=["lcoe"]).assign(npv=sc["npv"].map(money), irr=sc["irr"].map(pct), bcr=sc["bcr"].round(2), payback=sc["payback"].round(1)))
    with t4:
        caps = np.linspace(0.8, 1.3, 6); revs = np.linspace(0.8, 1.2, 5)
        grid = np.zeros((len(revs), len(caps)))
        for i, rv in enumerate(revs):
            for j, cp in enumerate(caps):
                d = a.to_dict(); d["capex"] *= cp; d["annual_revenue"] *= rv
                grid[i, j] = F.appraisal(F.ProjectAssumptions(**d))["metrics"]["npv"] / 1e6
        fig = px.imshow(grid, x=[f"CAPEX ×{c_:.2f}" for c_ in caps], y=[f"Rev ×{r_:.2f}" for r_ in revs],
                        color_continuous_scale="RdYlGn", text_auto=".1f", aspect="auto",
                        title=f"NPV ({cur} m) - CAPEX vs revenue")
        chart(fig, 420)

# =========================================================================== #
# 5. RISK & MONTE CARLO
# =========================================================================== #
elif page.startswith("🎲"):
    st.title("🎲 Risk & Monte Carlo")
    st.caption("ISO 31000 register · AACE RP 41R-08 range estimating · RP 40R-08 contingency · P-values")
    with st.expander("AACE RP 18R-97 estimate classification", expanded=False):
        table(RK.AACE_CLASSES)
    st.subheader("Risk register")
    reg = st.data_editor(ss.risks, num_rows="dynamic", hide_index=True, use_container_width=True)
    ss.risks = reg
    sreg = RK.score_register(reg)
    c1, c2 = st.columns([2, 3])
    with c1:
        hm = sreg.groupby(["likelihood_score", "impact_score"]).size().reset_index(name="n")
        mat = np.zeros((5, 5))
        for _, r_ in hm.iterrows():
            mat[int(r_["likelihood_score"]) - 1, int(r_["impact_score"]) - 1] = r_["n"]
        base = np.add.outer(np.arange(1, 6), np.arange(1, 6))
        fig = px.imshow(base, x=[1, 2, 3, 4, 5], y=[1, 2, 3, 4, 5], origin="lower", color_continuous_scale="RdYlGn_r",
                        labels=dict(x="Impact", y="Likelihood"), title="5×5 heat map (count of risks)")
        fig.update_traces(text=mat.astype(int).astype(str), texttemplate="%{text}")
        fig.update_coloraxes(showscale=False)
        chart(fig, 360)
    with c2:
        chart(px.bar(sreg.head(10), x="emv", y="risk", orientation="h", color="rating", title="Top risks by EMV",
                     color_discrete_map={"Low": GOOD, "Medium": WARN, "High": "#f97316", "Critical": BAD}), 360)
    st.metric("Total risk exposure (EMV)", money(sreg["emv"].sum()))

    st.subheader("Monte Carlo simulation")
    c = st.columns(4)
    n = c[0].select_slider("Iterations", [1000, 2000, 5000, 10000], 5000)
    rv = c[1].slider("Revenue range %", -40, 30, (-15, 10))
    ox = c[2].slider("OPEX range %", -30, 40, (-8, 15))
    rt = c[3].slider("Discount-rate shift (pp)", -3.0, 4.0, (-1.0, 1.5), 0.25)
    mc = run_mc(a_json(), reg.to_json(), n, ss.estimate_class, (rv[0]/100, rv[1]/100), (ox[0]/100, ox[1]/100), (rt[0]/100, rt[1]/100))
    s, smp = mc["summary"], mc["samples"]
    c = st.columns(5)
    kpi(c[0], "NPV P10 / P50 / P90", money(s["npv_p50"]), f"{money(s['npv_p10'])} … {money(s['npv_p90'])}")
    kpi(c[1], "P(NPV > 0)", pct(s["prob_npv_positive"], 0), color=GOOD if s["prob_npv_positive"] > .8 else WARN)
    kpi(c[2], "IRR P50", pct(s["irr_p50"]), f"P10 {pct(s['irr_p10'])} · P90 {pct(s['irr_p90'])}")
    kpi(c[3], "CAPEX P80", money(s["capex_p80"]), f"P50 {money(s['capex_p50'])} · P90 {money(s['capex_p90'])}")
    kpi(c[4], "P80 contingency", money(s["contingency_p80"]), f"{pct(s['contingency_p80_pct'])} of base CAPEX")
    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(smp, x="npv", nbins=60, title="NPV distribution", color_discrete_sequence=[ACCENT])
        for q, lbl in [("npv_p10", "P10"), ("npv_p50", "P50"), ("npv_p90", "P90")]:
            fig.add_vline(x=s[q], line_dash="dash", annotation_text=lbl)
        fig.add_vline(x=0, line_color=BAD)
        chart(fig, 380)
    with c2:
        srt = np.sort(smp["total_capex"].values)
        fig = go.Figure(go.Scatter(x=srt, y=np.linspace(0, 1, len(srt)), mode="lines", line=dict(color=ACCENT2, width=3)))
        fig.add_hline(y=0.8, line_dash="dot", annotation_text="P80")
        fig.update_layout(title="CAPEX S-curve (cumulative probability)", xaxis_title="Total CAPEX", yaxis_tickformat=".0%")
        chart(fig, 380)
    dr = mc["drivers"].reset_index(); dr.columns = ["driver", "rank_correlation"]
    chart(px.bar(dr, x="rank_correlation", y="driver", orientation="h", title="What drives NPV uncertainty (Spearman)",
                 color="rank_correlation", color_continuous_scale="RdBu"), 300)

# =========================================================================== #
# 6. EVM
# =========================================================================== #
elif page.startswith("📈"):
    st.title("📈 Delivery status - Earned Value")
    st.caption("ANSI/EIA-748 · ISO 21508:2018 · Earned Schedule (Lipke). Upload EVM data on the Documents page or edit below (cumulative values).")
    c1, c2 = st.columns(2)
    ss.bac = c1.number_input("Budget at completion (BAC)", value=float(ss.bac), step=1e6, format="%.0f")
    ss.planned_duration = int(c2.number_input("Planned duration (periods)", value=int(ss.planned_duration), step=1))
    with st.expander("Edit EVM data"):
        ss.evm_raw = st.data_editor(ss.evm_raw, num_rows="dynamic", hide_index=True, use_container_width=True)
    try:
        ev = evm_frame()
    except ValueError as e:
        st.error(str(e)); st.stop()
    s = E.status(ev, ss.bac, ss.planned_duration)
    c = st.columns(6)
    kpi(c[0], "% complete", pct(s["pct_complete"], 0), f"{len(ev)} of {ss.planned_duration} periods")
    kpi(c[1], "CPI", f"{s['cpi']:.2f}", f"CV {money(s['cv'])}", rag_color(s["cost_rag"]))
    kpi(c[2], "SPI / SPI(t)", f"{s['spi']:.2f} / {s['spi_t']:.2f}", f"SV {money(s['sv'])}", rag_color(s["schedule_rag"]))
    kpi(c[3], "EAC (BAC/CPI)", money(s["eac"]), f"composite {money(s['eac_composite'])}")
    kpi(c[4], "VAC", money(s["vac"]), color=GOOD if s["vac"] >= 0 else BAD)
    kpi(c[5], f"TCPI ({s['tcpi_basis'].split()[0]})", f"{s['tcpi']:.2f}", f"forecast duration {s['forecast_duration']:.1f}")
    st.write("")
    c1, c2 = st.columns([3, 2])
    with c1:
        fig = go.Figure()
        for col_, nm, colr in [("pv", "PV", "#94a3b8"), ("ev", "EV", ACCENT), ("ac", "AC", BAD)]:
            fig.add_scatter(x=ev["period"], y=ev[col_], name=nm, line=dict(color=colr, width=3))
        fig.add_hline(y=ss.bac, line_dash="dot", annotation_text="BAC")
        fig.update_layout(title="S-curve")
        chart(fig, 400)
    with c2:
        fig = go.Figure()
        fig.add_scatter(x=ev["period"], y=ev["cpi"], name="CPI", line=dict(color=ACCENT, width=3))
        fig.add_scatter(x=ev["period"], y=ev["spi_t"], name="SPI(t)", line=dict(color=ACCENT2, width=3))
        fig.add_hrect(y0=0.98, y1=1.2, fillcolor=GOOD, opacity=0.08, line_width=0)
        fig.add_hrect(y0=0.9, y1=0.98, fillcolor=WARN, opacity=0.10, line_width=0)
        fig.add_hrect(y0=0.6, y1=0.9, fillcolor=BAD, opacity=0.08, line_width=0)
        fig.update_layout(title="Performance indices trend", yaxis_range=[0.7, 1.2])
        chart(fig, 400)
    table(ev.round(3))

# =========================================================================== #
# 7. AI FORECAST
# =========================================================================== #
elif page.startswith("🤖"):
    st.title("🤖 AI forecast & prediction")
    st.caption(f"Gradient-boosted quantile models trained on: **{model.source}** ({model.n_train:,} projects, CV MAE {model.cv_mae:.3f} on cost ratio). "
               "Upload your own historical portfolio CSV on the Documents page to retrain.")
    ev = evm_frame()
    fc = M.ensemble_forecast(ev, ss.bac, model, estimate_class=ss.estimate_class, complexity=ss.complexity, contract_type=ss.contract_type)
    c = st.columns(5)
    kpi(c[0], "Ensemble EAC", money(fc["eac_ensemble"]), f"{(fc['eac_ensemble']/ss.bac-1)*100:+.1f}% vs BAC",
        GOOD if fc["eac_ensemble"] <= ss.bac * 1.02 else (WARN if fc["eac_ensemble"] <= ss.bac * 1.1 else BAD))
    kpi(c[1], "EAC P10 – P90", f"{money(fc['eac_p10'])}", f"to {money(fc['eac_p90'])}")
    kpi(c[2], "P(overrun > 10%)", pct(fc["prob_overrun_10pct"], 0), "Random-forest classifier")
    kpi(c[3], "Schedule forecast (P50)", f"{ss.planned_duration*fc['sched_p50']:.1f} periods", f"×{fc['sched_p50']:.2f} of plan (P90 ×{fc['sched_p90']:.2f})")
    kpi(c[4], "Recommended reserve", money(max(fc["eac_p90"] - ss.bac, 0)), "P90 EAC − BAC")
    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        comp = pd.DataFrame(dict(method=list(fc["components"]), eac=list(fc["components"].values()), weight=list(fc["weights"].values())))
        fig = px.bar(comp, x="eac", y="method", orientation="h", text=comp["weight"].map(lambda w: f"w={w:.2f}"),
                     title="Forecast components (ensemble)", color_discrete_sequence=[ACCENT2])
        fig.add_vline(x=ss.bac, line_dash="dot", annotation_text="BAC")
        fig.add_vline(x=fc["eac_ensemble"], line_color=BAD, annotation_text="Ensemble")
        chart(fig, 360)
    with c2:
        fi = model.feature_importance().reset_index(); fi.columns = ["feature", "importance"]
        chart(px.bar(fi, x="importance", y="feature", orientation="h", title="Model explainability - feature importance",
                     color_discrete_sequence=[ACCENT]), 360)
    bf = M.burn_forecast(ev, fc["eac_ensemble"], ss.planned_duration)
    lo = M.burn_forecast(ev, fc["eac_p10"], ss.planned_duration); hi = M.burn_forecast(ev, fc["eac_p90"], ss.planned_duration)
    fig = go.Figure()
    fig.add_scatter(x=ev["period"], y=ev["ac"], name="Actual cost", line=dict(color="#0b3d5c", width=3))
    fig.add_scatter(x=hi["period"], y=hi["ac_forecast"], name="P90", line=dict(width=0), showlegend=False)
    fig.add_scatter(x=lo["period"], y=lo["ac_forecast"], name="P10–P90 band", fill="tonexty", line=dict(width=0), fillcolor="rgba(239,68,68,.15)")
    fig.add_scatter(x=bf["period"], y=bf["ac_forecast"], name="AI forecast (ensemble)", line=dict(color=BAD, dash="dash", width=3))
    fig.add_hline(y=ss.bac, line_dash="dot", annotation_text="BAC")
    fig.update_layout(title="Cost-to-complete forecast with uncertainty band")
    chart(fig, 420)
    st.subheader("Anomaly detection on monthly cost burn (Isolation Forest)")
    an = M.detect_anomalies(ev)
    fig = px.bar(an, x="period", y="ac_inc", color=an["anomaly"].map({True: "Anomaly", False: "Normal"}),
                 color_discrete_map={"Anomaly": BAD, "Normal": ACCENT}, title="Period actual cost - flagged anomalies")
    chart(fig, 320)
    flagged = an[an["anomaly"]]
    if len(flagged):
        st.warning("Investigate periods: " + ", ".join(flagged["period"].astype(str)) + " - unusual cost-to-earned ratio.")
    with st.expander("Model input features (current project)"):
        st.json({k: round(float(v), 4) for k, v in fc["features"].items()})
    with st.expander("Historical training portfolio format"):
        st.code(",".join(M.HISTORY_COLUMNS))

# =========================================================================== #
# 8. BENEFITS
# =========================================================================== #
elif page.startswith("🎯"):
    st.title("🎯 Benefits realisation")
    st.caption("PRINCE2 Benefits Management Approach · MSP benefits map · Green Book post-evaluation")
    ss.benefits = st.data_editor(ss.benefits, num_rows="dynamic", hide_index=True, use_container_width=True)
    b = ss.benefits.copy()
    if "actual" not in b:
        b["actual"] = np.nan
    if {"baseline", "target"} <= set(b.columns):
        b["progress_%"] = np.where(b["actual"].notna(),
                                   (b["actual"] - b["baseline"]) / (b["target"] - b["baseline"]).replace(0, np.nan) * 100, 0)
        chart(px.bar(b, x="benefit", y=["baseline", "target"], barmode="group", title="Baseline vs target"), 360)
    if "value" in b:
        c = st.columns(3)
        kpi(c[0], "Annual monetised benefits", money(pd.to_numeric(b["value"], errors="coerce").sum()))
        kpi(c[1], "Benefits in model (yr 1)", money(a.annual_revenue))
        kpi(c[2], "Benefits registered", str(len(b)))
    st.info("Add an `actual` column when benefits are measured (closure stage) to track realisation %.")

# =========================================================================== #
# 9. AI ANALYST
# =========================================================================== #
elif page.startswith("💬"):
    st.title("💬 AI Analyst")
    st.caption("Ask questions over your uploaded documents and the live model results (Claude).")
    if not L.available(api_key):
        st.warning("Add a Claude API key in the sidebar (or `.streamlit/secrets.toml`) to enable the analyst.")
    ev = evm_frame()
    ctx = dict(project=a.to_dict(), metrics=met, evm=E.status(ev, ss.bac, ss.planned_duration),
               risks=RK.score_register(ss.risks).head(10).to_dict("records"))
    for role, msg in ss.chat:
        st.chat_message(role).markdown(msg)
    q = st.chat_input("e.g. What contingency should we request at FBC and why?")
    if q:
        ss.chat.append(("user", q)); st.chat_message("user").markdown(q)
        with st.spinner("Analysing…"):
            ans = L.chat(q, ctx, corpus(), api_key)
        ss.chat.append(("assistant", ans)); st.chat_message("assistant").markdown(ans)

# =========================================================================== #
# 10. REPORT
# =========================================================================== #
elif page.startswith("📑"):
    st.title("📑 Report & export")
    ev = evm_frame(); s = E.status(ev, ss.bac, ss.planned_duration)
    fc = M.ensemble_forecast(ev, ss.bac, model, estimate_class=ss.estimate_class, complexity=ss.complexity, contract_type=ss.contract_type)
    mc = run_mc(a_json(), ss.risks.to_json(), 3000, ss.estimate_class, (-0.15, 0.10), (-0.08, 0.15), (-0.01, 0.015))["summary"]
    cov = D.coverage(D.tag_five_cases(corpus())) if ss.docs else pd.DataFrame()
    if L.available(api_key) and st.button("✨ Generate executive narrative with Claude"):
        with st.spinner("Writing…"):
            ss.narrative = L.business_case_narrative(dict(project=a.to_dict(), metrics=met, monte_carlo=mc, evm=s,
                                                          ai_forecast={k: v for k, v in fc.items() if k != "features"}), corpus(), api_key)
    if ss.narrative:
        st.markdown(ss.narrative)
    html_doc = R.html_report(a.name, cur, met, mc, s, fc, cov, RK.score_register(ss.risks), ss.narrative)
    xls = R.to_excel({"Assumptions": pd.DataFrame([a.to_dict()]).astype(str), "CashFlow": cf,
                      "Scenarios": F.scenarios(a), "Tornado": F.tornado(a), "RiskRegister": RK.score_register(ss.risks),
                      "EVM": ev, "Benefits": ss.benefits, "Options": ss.options})
    c1, c2, c3 = st.columns(3)
    c1.download_button("⬇️ HTML business case report", html_doc, file_name="business_case_report.html", mime="text/html", type="primary")
    c2.download_button("⬇️ Excel model & data", xls, file_name="business_case_model.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    c3.download_button("⬇️ Assumptions (JSON)", json.dumps(a.to_dict(), indent=2), file_name="assumptions.json")
    with st.expander("Preview report"):
        components.html(html_doc, height=900, scrolling=True)
