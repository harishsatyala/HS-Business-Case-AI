"""
AI / ML prediction layer.

1. Reference-class cost-outcome model (Flyvbjerg reference-class forecasting idea)
   - Gradient-boosted quantile regressors (P10/P50/P90) predict final cost ratio (EAC/BAC)
     and final schedule ratio from in-flight EVM features.
   - Trained on a synthetic reference class by default; retrain on your own historical
     project portfolio by uploading a CSV (see HISTORY_COLUMNS).
2. Ensemble EAC = weighted blend of ML P50, CPI-EAC, CPI*SPI-EAC and CPI-trend regression.
3. Anomaly detection on period cost increments (Isolation Forest).
4. Cost burn forecast for remaining periods (S-curve projection scaled to ML EAC).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, IsolationForest, RandomForestClassifier
from sklearn.linear_model import HuberRegressor
from sklearn.model_selection import cross_val_score

FEATURES = ["pct_complete", "cpi", "spi", "cpi_trend", "spi_trend", "cpi_volatility",
            "estimate_class_num", "complexity", "contract_type_num"]
HISTORY_COLUMNS = FEATURES + ["final_cost_ratio", "final_schedule_ratio"]
CONTRACT_TYPES = {"Lump-sum / EPC (FIDIC Silver)": 0, "Remeasurement (FIDIC Red)": 1,
                  "Design-Build (FIDIC Yellow)": 2, "Cost-plus / Alliance": 3}


def synthetic_reference_class(n: int = 2500, seed: int = 11) -> pd.DataFrame:
    """Synthetic but realistic portfolio: overruns are right-skewed, worse for early
    estimate classes, complex projects and cost-plus contracts; CPI stabilises after ~20%."""
    rng = np.random.default_rng(seed)
    ec = rng.integers(1, 6, n)                       # 1..5 (AACE class)
    cx = rng.uniform(1, 5, n)                        # complexity 1..5
    ct = rng.integers(0, 4, n)
    latent = rng.lognormal(mean=0.04 + 0.03 * ec + 0.02 * cx + 0.025 * (ct == 3), sigma=0.12 + 0.02 * ec, size=n)
    final_cost = np.clip(latent, 0.75, 3.0)
    final_sched = np.clip(1 + (final_cost - 1) * rng.uniform(0.6, 1.4, n) + rng.normal(0.03, 0.06, n), 0.8, 3.0)
    pc = rng.uniform(0.05, 0.95, n)
    noise_scale = 0.12 * (1 - pc) + 0.02            # CPI noisier early
    cpi = np.clip(1 / final_cost + rng.normal(0, noise_scale), 0.3, 1.6)
    spi = np.clip(1 / final_sched + rng.normal(0, noise_scale * 1.2), 0.3, 1.6)
    df = pd.DataFrame(dict(
        pct_complete=pc, cpi=cpi, spi=spi,
        cpi_trend=rng.normal(-(final_cost - 1) * 0.05, 0.02, n),
        spi_trend=rng.normal(-(final_sched - 1) * 0.05, 0.02, n),
        cpi_volatility=np.abs(rng.normal(noise_scale / 2, 0.01, n)),
        estimate_class_num=ec, complexity=cx, contract_type_num=ct,
        final_cost_ratio=final_cost, final_schedule_ratio=final_sched))
    return df


@dataclass
class ReferenceClassModel:
    cost_models: Dict[float, GradientBoostingRegressor]
    sched_models: Dict[float, GradientBoostingRegressor]
    overrun_clf: RandomForestClassifier
    cv_mae: float
    n_train: int
    source: str

    def predict(self, x: pd.DataFrame) -> Dict:
        x = x[FEATURES]
        out = {f"cost_p{int(q*100)}": float(m.predict(x)[0]) for q, m in self.cost_models.items()}
        out.update({f"sched_p{int(q*100)}": float(m.predict(x)[0]) for q, m in self.sched_models.items()})
        out["prob_overrun_10pct"] = float(self.overrun_clf.predict_proba(x)[0, 1])
        # enforce monotone quantiles
        for k in ("cost", "sched"):
            v = sorted([out[f"{k}_p10"], out[f"{k}_p50"], out[f"{k}_p90"]])
            out[f"{k}_p10"], out[f"{k}_p50"], out[f"{k}_p90"] = v
        return out

    def feature_importance(self) -> pd.Series:
        return pd.Series(self.cost_models[0.5].feature_importances_, index=FEATURES).sort_values(ascending=False)


def train_reference_model(history: Optional[pd.DataFrame] = None, seed: int = 0) -> ReferenceClassModel:
    source = "uploaded portfolio"
    if history is None or len(history) < 30 or not set(HISTORY_COLUMNS).issubset(history.columns):
        history, source = synthetic_reference_class(), "synthetic reference class"
    X, yc, ys = history[FEATURES], history["final_cost_ratio"], history["final_schedule_ratio"]
    params = dict(n_estimators=250, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=seed)
    cost_models, sched_models = {}, {}
    for q in (0.1, 0.5, 0.9):
        cost_models[q] = GradientBoostingRegressor(loss="quantile", alpha=q, **params).fit(X, yc)
        sched_models[q] = GradientBoostingRegressor(loss="quantile", alpha=q, **params).fit(X, ys)
    clf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=seed).fit(X, (yc > 1.10).astype(int))
    mae = -cross_val_score(GradientBoostingRegressor(**params), X, yc, cv=3, scoring="neg_mean_absolute_error").mean()
    return ReferenceClassModel(cost_models, sched_models, clf, float(mae), len(history), source)


def features_from_evm(evm: pd.DataFrame, estimate_class: str = "Class 3", complexity: float = 3.0,
                      contract_type: str = "Lump-sum / EPC (FIDIC Silver)") -> pd.DataFrame:
    d = evm.dropna(subset=["cpi", "spi"])
    tail = d.tail(4)
    trend = lambda s: float(np.polyfit(np.arange(len(s)), s.values, 1)[0]) if len(s) >= 2 else 0.0
    last = d.iloc[-1]
    return pd.DataFrame([dict(
        pct_complete=float(last["pct_complete"]), cpi=float(last["cpi"]), spi=float(last["spi"]),
        cpi_trend=trend(tail["cpi"]), spi_trend=trend(tail["spi"]),
        cpi_volatility=float(d["cpi"].tail(6).std() if len(d) > 2 else 0.0),
        estimate_class_num=int(estimate_class.split()[-1]), complexity=complexity,
        contract_type_num=CONTRACT_TYPES.get(contract_type, 0))])


def cpi_trend_eac(evm: pd.DataFrame, bac: float) -> float:
    """Robust regression of CPI vs % complete, extrapolated to 100% (cumulative CPI at completion)."""
    d = evm.dropna(subset=["cpi"])
    d = d[d["pct_complete"] > 0.05]
    if len(d) < 3:
        return float(bac / evm["cpi"].iloc[-1])
    m = HuberRegressor().fit(d[["pct_complete"]], d["cpi"])
    cpi_final = float(np.clip(m.predict(pd.DataFrame({"pct_complete": [1.0]}))[0], 0.4, 1.6))
    return bac / cpi_final


def ensemble_forecast(evm: pd.DataFrame, bac: float, model: ReferenceClassModel, **feat_kw) -> Dict:
    x = features_from_evm(evm, **feat_kw)
    p = model.predict(x)
    last = evm.iloc[-1]
    pc = float(last["pct_complete"])
    components = {
        "ML reference-class (P50)": bac * p["cost_p50"],
        "EAC = BAC / CPI": float(last["eac_cpi"]),
        "EAC = AC + (BAC-EV)/(CPI*SPI)": float(last["eac_cpi_spi"]),
        "CPI trend regression": cpi_trend_eac(evm, bac),
    }
    # ML gets more weight early (index methods unreliable < 20% complete)
    w_ml = 0.55 if pc < 0.3 else 0.40
    w_rest = (1 - w_ml) / 3
    weights = {k: (w_ml if k.startswith("ML") else w_rest) for k in components}
    eac = sum(components[k] * weights[k] for k in components)
    return dict(eac_ensemble=eac, eac_p10=bac * p["cost_p10"], eac_p90=bac * p["cost_p90"],
                components=components, weights=weights, features=x.iloc[0].to_dict(), **p)


def detect_anomalies(evm: pd.DataFrame, contamination: float = 0.12) -> pd.DataFrame:
    d = evm.copy()
    d["ac_inc"] = d["ac"].diff().fillna(d["ac"])
    d["ev_inc"] = d["ev"].diff().fillna(d["ev"])
    d["burn_ratio"] = d["ac_inc"] / d["ev_inc"].replace(0, np.nan)
    feats = d[["ac_inc", "ev_inc", "burn_ratio"]].fillna(1.0)
    if len(d) < 6:
        d["anomaly"] = False
        return d
    iso = IsolationForest(contamination=contamination, random_state=0).fit(feats)
    d["anomaly_score"] = -iso.score_samples(feats)
    d["anomaly"] = iso.predict(feats) == -1
    return d


def burn_forecast(evm: pd.DataFrame, eac: float, total_periods: int) -> pd.DataFrame:
    """Project cumulative AC for remaining periods along a logistic S-curve ending at EAC."""
    n = len(evm)
    remaining = max(total_periods - n, 1)
    ac_now = float(evm["ac"].iloc[-1])
    x = np.linspace(0, 1, remaining + 1)[1:]
    shape = 1 - (1 - x) ** 2                       # front-loaded remaining burn (decelerating tail)
    fut = ac_now + (eac - ac_now) * shape
    return pd.DataFrame(dict(period=[f"F{i+1:02d}" for i in range(remaining)], ac_forecast=fut,
                             idx=np.arange(n + 1, n + remaining + 1)))
