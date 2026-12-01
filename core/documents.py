"""
Multi-document ingestion and NLP extraction.

Supported: PDF, DOCX, XLSX/XLS, CSV, TXT, MD, JSON.
Outputs per document: full text, tables, monetary figures with context, candidate
model assumptions, risk sentences (-> draft risk register), and Five-Case tagging.
"""
from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class ParsedDoc:
    name: str
    kind: str
    text: str = ""
    tables: List[pd.DataFrame] = field(default_factory=list)
    pages: int = 0
    error: Optional[str] = None

    @property
    def words(self) -> int:
        return len(self.text.split())


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def parse_file(name: str, data: bytes) -> ParsedDoc:
    ext = name.lower().rsplit(".", 1)[-1] if "." in name else ""
    try:
        if ext == "pdf":
            import pdfplumber
            text, tables, pages = [], [], 0
            with pdfplumber.open(io.BytesIO(data)) as pdf:
                pages = len(pdf.pages)
                for p in pdf.pages[:300]:
                    text.append(p.extract_text() or "")
                    for t in p.extract_tables() or []:
                        if t and len(t) > 1:
                            df = pd.DataFrame(t[1:], columns=[str(c) for c in t[0]])
                            tables.append(df)
            return ParsedDoc(name, "PDF", "\n".join(text), tables, pages)
        if ext == "docx":
            import docx
            d = docx.Document(io.BytesIO(data))
            text = "\n".join(p.text for p in d.paragraphs)
            tables = []
            for t in d.tables:
                rows = [[c.text for c in r.cells] for r in t.rows]
                if len(rows) > 1:
                    tables.append(pd.DataFrame(rows[1:], columns=rows[0]))
            return ParsedDoc(name, "Word", text, tables)
        if ext in ("xlsx", "xlsm", "xls"):
            sheets = pd.read_excel(io.BytesIO(data), sheet_name=None)
            tables = list(sheets.values())
            text = "\n".join(f"[{s}]\n" + df.head(200).to_string() for s, df in sheets.items())
            return ParsedDoc(name, "Excel", text, tables, len(sheets))
        if ext == "csv":
            df = pd.read_csv(io.BytesIO(data))
            return ParsedDoc(name, "CSV", df.head(200).to_string(), [df])
        if ext == "json":
            obj = json.loads(data.decode("utf-8", "ignore"))
            return ParsedDoc(name, "JSON", json.dumps(obj, indent=1)[:200000])
        return ParsedDoc(name, "Text", data.decode("utf-8", "ignore"))
    except Exception as e:  # keep going with other files
        return ParsedDoc(name, ext.upper() or "?", error=str(e))


# --------------------------------------------------------------------------- #
# Money / numbers
# --------------------------------------------------------------------------- #
_SCALE = {"k": 1e3, "thousand": 1e3, "m": 1e6, "mn": 1e6, "mio": 1e6, "million": 1e6,
          "bn": 1e9, "b": 1e9, "billion": 1e9, "mrd": 1e9, "cr": 1e7, "crore": 1e7, "lakh": 1e5}
MONEY_RE = re.compile(
    r"(?P<cur>€|EUR|USD|\$|£|GBP|INR|₹|Rs\.?)\s?(?P<num>\d{1,3}(?:[.,\s]\d{3})*(?:[.,]\d+)?|\d+(?:[.,]\d+)?)\s?"
    r"(?P<scale>billion|million|thousand|mio|mrd|mn|bn|crore|lakh|cr|[kmb])?\b"
    r"|(?P<num2>\d{1,3}(?:[.,\s]\d{3})*(?:[.,]\d+)?|\d+(?:[.,]\d+)?)\s?(?P<scale2>billion|million|thousand|mio|mrd|mn|bn|crore|lakh|cr|[kmb])?\s?(?P<cur2>€|EUR|USD|GBP|INR)(?!\w)",
    re.IGNORECASE)
PCT_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s?%")


def _to_float(s: str) -> float:
    s = s.replace(" ", "")
    if "," in s and "." in s:
        s = s.replace(",", "") if s.rfind(".") > s.rfind(",") else s.replace(".", "").replace(",", ".")
    elif "," in s:
        parts = s.split(",")
        s = s.replace(",", "") if len(parts[-1]) == 3 else s.replace(",", ".")
    elif s.count(".") > 1:          # 1.200.000 (German thousands)
        s = s.replace(".", "")
    return float(s)


def extract_money(text: str, window: int = 70) -> pd.DataFrame:
    rows = []
    for m in MONEY_RE.finditer(text):
        num = m.group("num") or m.group("num2")
        scale = (m.group("scale") or m.group("scale2") or "").lower()
        cur = (m.group("cur") or m.group("cur2") or "").upper().replace("€", "EUR").replace("$", "USD").replace("₹", "INR").replace("RS.", "INR").replace("RS", "INR")
        try:
            v = _to_float(num) * _SCALE.get(scale, 1)
        except ValueError:
            continue
        if v < 100:  # ignore tiny noise
            continue
        ctx = text[max(0, m.start() - window): m.end() + window].replace("\n", " ")
        rows.append(dict(amount=v, currency=cur, raw=m.group(0).strip(), context=ctx))
    return pd.DataFrame(rows)


ASSUMPTION_KEYS = {
    "capex": ["capex", "capital expenditure", "investment cost", "total investment", "project cost", "construction cost", "budget"],
    "annual_opex": ["opex", "operating cost", "o&m", "operation and maintenance", "maintenance cost", "annual cost"],
    "annual_revenue": ["revenue", "annual income", "sales", "benefit", "savings", "turnover"],
}
PCT_KEYS = {
    "discount_rate": ["discount rate", "wacc", "hurdle rate", "cost of capital"],
    "tax_rate": ["tax rate", "corporate tax", "income tax"],
    "contingency_pct": ["contingency"],
}
OTHER_KEYS = {
    "life_years": (re.compile(r"(\d{1,2})\s?(?:-|\s)?(?:year|yr)s?\s?(?:life|lifetime|operation|operating|design life)", re.I), 1),
    "annual_energy_mwh": (re.compile(r"(\d{1,3}(?:[.,]\d{3})*(?:[.,]\d+)?)\s?(GWh|MWh)\s?(?:/\s?(?:yr|year|a)|per year|annually|p\.a\.)", re.I), None),
    "capacity_mw": (re.compile(r"(\d+(?:[.,]\d+)?)\s?MW\b", re.I), 1),
}


def suggest_assumptions(text: str) -> Dict[str, Dict]:
    """Keyword-proximity extraction -> {field: {value, evidence}}."""
    found: Dict[str, Dict] = {}
    low = text.lower()
    # anchor on the keyword, take the nearest monetary amount that FOLLOWS it (same sentence)
    for fld, keys in ASSUMPTION_KEYS.items():
        best = None
        for k in keys:
            for km in re.finditer(r"\b" + re.escape(k) + r"\b", low):
                seg = text[km.end(): km.end() + 110]
                seg = re.split(r"(?<=[.;])\s|\n", seg)[0]
                mm = MONEY_RE.search(seg)
                if not mm:
                    continue
                dist = mm.start()
                money = extract_money(seg[mm.start(): mm.end() + 2] + " ", window=0)
                if not len(money):
                    continue
                before = low[max(0, km.start() - 45): km.start()]
                # prefer annual / per-year figures; penalise present-value or total figures
                score = dist
                if re.search(r"annual|per year|p\.a\.|yearly|each year", before + seg.lower()):
                    score -= 200
                if re.search(r"present value|\bpv\b|npv|total|whole[- ]life", before + seg.lower()):
                    score += 200
                if best is None or score < best[0]:
                    best = (score, float(money["amount"].iloc[0]), text[km.start(): km.end() + mm.end() + 10])
        if best:
            found[fld] = dict(value=best[1], evidence=best[2].replace("\n", " ").strip())
    for fld, keys in PCT_KEYS.items():
        for k in keys:
            for m in re.finditer(re.escape(k), low):
                seg = text[m.start(): m.start() + 80]
                pm = PCT_RE.search(seg)
                if pm:
                    found[fld] = dict(value=_to_float(pm.group(1)) / 100, evidence=seg.replace("\n", " "))
                    break
            if fld in found:
                break
    for fld, (rx, mult) in OTHER_KEYS.items():
        m = rx.search(text)
        if m:
            v = _to_float(m.group(1))
            if fld == "annual_energy_mwh" and m.group(2).lower() == "gwh":
                v *= 1000
            found[fld] = dict(value=v * (mult or 1), evidence=text[max(0, m.start() - 40): m.end() + 40].replace("\n", " "))
    return found


# --------------------------------------------------------------------------- #
# Risk sentence mining -> draft register
# --------------------------------------------------------------------------- #
RISK_TAXONOMY = {
    "Technical / Design": "design change failure defect prototype test certification specification quality performance technology maturity integration",
    "Supply chain / Procurement": "supplier supply chain lead time shortage delivery vendor procurement materials components logistics equipment",
    "Schedule": "delay late slippage schedule milestone critical path postponed timeline extension of time",
    "Commercial / Contract": "claim variation liquidated damages penalty dispute contract fidic warranty termination change order",
    "Financial / Market": "price inflation currency exchange interest rate funding cash flow tariff subsidy commodity cost increase",
    "Regulatory / Permitting": "permit approval regulation compliance grid connection licence environmental authority law",
    "HSE / Weather": "safety accident weather storm environmental incident injury site conditions",
    "Resources / Organisation": "resource staff skill shortage key personnel turnover stakeholder governance",
}
RISK_CUES = re.compile(r"\b(risk|may|might|could|potential|uncertain|delay|exposure|threat|concern|issue|failure|penalt|overrun|shortage|claim)\w*", re.I)


def split_sentences(text: str) -> List[str]:
    s = re.split(r"(?<=[.!?;])\s+|\n{1,}", text)
    return [x.strip() for x in s if 25 <= len(x.strip()) <= 400]


def mine_risks(text: str, max_items: int = 40) -> pd.DataFrame:
    sents = [s for s in split_sentences(text) if RISK_CUES.search(s)]
    if not sents:
        return pd.DataFrame(columns=["risk", "category", "confidence", "probability", "cost_impact"])
    cats = list(RISK_TAXONOMY)
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    M = vec.fit_transform(sents + list(RISK_TAXONOMY.values()))
    sim = cosine_similarity(M[: len(sents)], M[len(sents):])
    rows = []
    for i, s in enumerate(sents):
        j = int(np.argmax(sim[i]))
        conf = float(sim[i, j])
        cue_n = len(RISK_CUES.findall(s))
        prob = float(np.clip(0.15 + 0.08 * cue_n + (0.15 if re.search(r"\b(likely|high|significant|major)\b", s, re.I) else 0), 0.05, 0.85))
        money = extract_money(s)
        impact = float(money["amount"].max()) if len(money) else np.nan
        rows.append(dict(risk=s, category=cats[j] if conf > 0.02 else "General", confidence=round(conf, 3),
                         probability=round(prob, 2), cost_impact=impact))
    df = pd.DataFrame(rows).sort_values(["confidence"], ascending=False).drop_duplicates("risk").head(max_items)
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Five Case tagging (HM Treasury Green Book)
# --------------------------------------------------------------------------- #
FIVE_CASES = {
    "Strategic": "strategy strategic objectives need case for change scope business need drivers alignment policy vision goals problem",
    "Economic": "options appraisal long list short list cost benefit npv value for money preferred option social value alternatives",
    "Commercial": "procurement contract supplier fidic tender sourcing risk allocation payment mechanism market commercial terms",
    "Financial": "budget funding affordability capex opex cash flow financing balance sheet accounting revenue cost",
    "Management": "governance project plan milestone resources risk management benefits realisation stakeholder reporting assurance change control",
}


def tag_five_cases(text: str) -> pd.DataFrame:
    paras = [p.strip() for p in re.split(r"\n\s*\n|\n(?=[A-Z0-9])", text) if len(p.strip()) > 80][:600]
    if not paras:
        return pd.DataFrame(columns=["case", "paragraph", "score"])
    vec = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    M = vec.fit_transform(paras + list(FIVE_CASES.values()))
    sim = cosine_similarity(M[: len(paras)], M[len(paras):])
    cases = list(FIVE_CASES)
    rows = [dict(case=cases[int(np.argmax(r))], paragraph=paras[i][:600], score=float(r.max()))
            for i, r in enumerate(sim) if r.max() > 0.03]
    return pd.DataFrame(rows)


def coverage(tagged: pd.DataFrame) -> pd.DataFrame:
    cov = tagged.groupby("case")["score"].agg(["count", "sum"]) if len(tagged) else pd.DataFrame()
    out = pd.DataFrame(index=list(FIVE_CASES))
    out["paragraphs"] = cov["count"] if len(cov) else 0
    out["evidence_strength"] = cov["sum"] if len(cov) else 0.0
    out = out.fillna(0)
    mx = out["evidence_strength"].max() or 1
    out["coverage_pct"] = (out["evidence_strength"] / mx * 100).round(0)
    return out.reset_index(names="case")


# --------------------------------------------------------------------------- #
# Table routing
# --------------------------------------------------------------------------- #
def detect_table_role(df: pd.DataFrame) -> str:
    cols = {str(c).strip().lower().replace(" ", "_") for c in df.columns}
    if {"pv", "ev", "ac"} <= cols or {"bcws", "bcwp", "acwp"} <= cols or {"planned_value", "earned_value", "actual_cost"} <= cols:
        return "evm"
    if {"final_cost_ratio", "cpi"} <= cols:
        return "history"
    if {"probability", "cost_impact"} <= cols or ("risk" in cols and "probability" in cols):
        return "risk_register"
    if {"benefit", "value"} & cols and ("year" in cols or "owner" in cols):
        return "benefits"
    return "other"
