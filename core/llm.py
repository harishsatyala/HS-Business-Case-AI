"""
Optional generative-AI layer (Claude API).

Enabled when ANTHROPIC_API_KEY is set (env var or Streamlit secrets). Everything in the app
works without it; the LLM adds narrative summaries, structured assumption extraction from
unstructured documents, and a Q&A "analyst" over the uploaded corpus + model results.
"""
from __future__ import annotations

import json
import os
import re
from typing import Dict, Optional

DEFAULT_MODEL = os.environ.get("BC_LLM_MODEL", "claude-sonnet-5-5")


def _client(api_key: Optional[str]):
    key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return None
    try:
        import anthropic
        return anthropic.Anthropic(api_key=key)
    except Exception:
        return None


def available(api_key: Optional[str] = None) -> bool:
    return _client(api_key) is not None


def ask(prompt: str, system: str, api_key: Optional[str] = None, max_tokens: int = 1500,
        model: str = DEFAULT_MODEL) -> str:
    c = _client(api_key)
    if c is None:
        return "LLM not configured - add ANTHROPIC_API_KEY in .streamlit/secrets.toml or the sidebar."
    msg = c.messages.create(model=model, max_tokens=max_tokens, system=system,
                            messages=[{"role": "user", "content": prompt}])
    return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")


SYSTEM_ANALYST = (
    "You are a senior project finance analyst and PMO lead. You apply the HM Treasury Green Book "
    "Five Case Model, PRINCE2 business case practice, AACE cost estimating and ANSI/EIA-748 earned value. "
    "Be precise, quantitative, and flag assumptions and data gaps. Use short headed sections.")


def extract_assumptions(corpus: str, api_key: Optional[str] = None) -> Dict:
    prompt = (
        "From the project documents below, extract financial model inputs. Return ONLY JSON with keys "
        "capex, annual_revenue, annual_opex, discount_rate, tax_rate, life_years, annual_energy_mwh, "
        "contingency_pct, currency, project_name, and evidence (object mapping key -> short quote). "
        "Use numbers in base units (EUR not millions; rates as decimals). Use null when not stated.\n\n"
        f"<documents>\n{corpus[:150000]}\n</documents>")
    raw = ask(prompt, SYSTEM_ANALYST, api_key, max_tokens=1200)
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except Exception:
        return {}


def business_case_narrative(context: Dict, corpus: str = "", api_key: Optional[str] = None) -> str:
    prompt = (
        "Write an executive business case summary structured by the Five Case Model (Strategic, Economic, "
        "Commercial, Financial, Management), followed by a Recommendation and Key Risks. Base it on these "
        f"model results (JSON):\n{json.dumps(context, default=str)[:20000]}\n\n"
        f"Supporting document extracts:\n{corpus[:60000]}")
    return ask(prompt, SYSTEM_ANALYST, api_key, max_tokens=2500)


def chat(question: str, context: Dict, corpus: str = "", api_key: Optional[str] = None) -> str:
    prompt = (f"Model results (JSON):\n{json.dumps(context, default=str)[:20000]}\n\n"
              f"Documents:\n{corpus[:80000]}\n\nQuestion: {question}")
    return ask(prompt, SYSTEM_ANALYST, api_key)
