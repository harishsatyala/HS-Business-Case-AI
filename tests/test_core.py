import numpy as np
import pandas as pd
import pytest

from core import documents as D
from core import evm as E
from core import finance as F
from core import ml as M
from core import risk as RK
from core.sample_data import DEMO, DEMO_RISKS


def test_npv_irr_textbook():
    cf = [-1000, 300, 400, 500]
    assert F.npv(0.10, cf) == pytest.approx(-1000 + 300 / 1.1 + 400 / 1.21 + 500 / 1.331)
    r = F.irr(cf)
    assert F.npv(r, cf) == pytest.approx(0, abs=1e-6)
    assert F.irr([100, 200]) is None


def test_payback():
    assert F.payback_period([-100, 40, 40, 40]) == pytest.approx(2.5)
    assert F.payback_period([-100, 10, 10]) is None


def test_mirr_known():
    # Excel MIRR({-120000,39000,30000,21000,37000,46000},10%,12%) = 12.61%
    assert F.mirr([-120000, 39000, 30000, 21000, 37000, 46000], 0.10, 0.12) == pytest.approx(0.1261, abs=1e-4)


def test_appraisal_and_breakeven():
    res = F.appraisal(DEMO)
    m = res["metrics"]
    assert m["npv"] > 0 and m["irr"] > DEMO.discount_rate
    d = DEMO.to_dict(); d["annual_energy_mwh"] = 100_000
    lc = F.appraisal(F.ProjectAssumptions(**d))["metrics"]["lcoe"]
    assert lc and lc > 0
    be = F.breakeven(DEMO, "annual_revenue")
    d = DEMO.to_dict(); d["annual_revenue"] = be
    assert F.appraisal(F.ProjectAssumptions(**d))["metrics"]["npv"] == pytest.approx(0, abs=1e3)
    # IRR is the break-even discount rate
    assert F.breakeven(DEMO, "discount_rate") == pytest.approx(m["irr"], abs=1e-4)


def test_monte_carlo_and_register():
    mc = RK.monte_carlo(DEMO, n=1500, risk_register=DEMO_RISKS)
    s = mc["summary"]
    assert s["npv_p10"] < s["npv_p50"] < s["npv_p90"]
    assert s["capex_p80"] > F.build_cashflow(DEMO)["capex"].sum()
    reg = RK.score_register(DEMO_RISKS)
    assert reg["emv"].iloc[0] == reg["emv"].max()
    assert RK.aace_class_from_maturity(25) == "Class 3"


def test_evm_indices():
    df = pd.DataFrame(dict(period=["M1", "M2"], pv=[100, 200], ev=[90, 180], ac=[100, 200]))
    d = E.compute(E.normalise(df), bac=1000)
    s = E.status(d, 1000, 10)
    assert s["cpi"] == pytest.approx(0.9) and s["spi"] == pytest.approx(0.9)
    assert s["eac"] == pytest.approx(1000 / 0.9)
    assert s["tcpi"] == pytest.approx(820 / 800)


def test_ml_forecast():
    model = M.train_reference_model()
    ev = E.compute(E.normalise(E.sample_evm(bac=1e8)), 1e8)
    fc = M.ensemble_forecast(ev, 1e8, model)
    assert fc["eac_p10"] <= fc["eac_ensemble"] * 1.05 and fc["eac_p90"] >= fc["eac_p10"]
    assert 0 <= fc["prob_overrun_10pct"] <= 1


def test_document_extraction():
    txt = ("Total capital expenditure (CAPEX) is EUR 78 million. Annual revenue is expected at EUR 13.5 million "
           "and annual operating cost (O&M) of EUR 3.1 million. The discount rate (WACC) is 6.5%. "
           "There is a risk that supplier lead times could delay delivery by 10 weeks.")
    s = D.suggest_assumptions(txt)
    assert s["capex"]["value"] == 78e6 and s["annual_revenue"]["value"] == 13.5e6
    assert s["annual_opex"]["value"] == 3.1e6 and s["discount_rate"]["value"] == pytest.approx(0.065)
    assert len(D.mine_risks(txt)) >= 1
    assert D.extract_money("1.200.000 € and 12,5 Mio EUR")["amount"].tolist() == [1.2e6, 12.5e6]
