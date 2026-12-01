# HS Business Case AI

An AI-assisted tool for **project business cases, financial modelling, risk analysis, delivery status and cost/schedule prediction**. It covers the full project lifecycle, from Strategic Outline Case to closure and benefits review.

Built with Streamlit · scikit-learn · Plotly · optional Claude (Anthropic) generative AI.

## What it does

| Module | Capability | Standards / methods |
|---|---|---|
| 📂 **Documents & AI Extraction** | Upload many PDF / Word / Excel / CSV / TXT / JSON files at once. Extracts text and tables, money amounts (EUR/USD/GBP/INR, "Mio", "bn", "crore"), and model inputs (CAPEX, OPEX, revenue, WACC, tax, contingency, asset life). Mines risk statements into a draft register (TF-IDF classifier) and maps evidence to the Five Cases. Auto-routes EVM exports, risk registers, benefits registers and historical portfolios. | NLP + optional Claude deep extraction |
| 🧭 **Business Case** | Five Case Model, stage-gate checklists (SOC → OBC → FBC → Delivery → Closure), options appraisal with multi-criteria scoring | HM Treasury Green Book, PRINCE2, ISO 21502 |
| 💶 **Financial Model** | Life-cycle DCF: NPV, IRR, MIRR, payback, discounted payback, PI, BCR, levelised cost (optional), peak funding, optimism bias, tornado, break-even, scenarios, two-way NPV grid | Green Book, EU CBA Guide (DG REGIO), IEC 60300-3-3 life-cycle costing |
| 🎲 **Risk & Monte Carlo** | ISO 31000 5×5 register with EMV. PERT Monte Carlo on CAPEX / revenue / OPEX / rate plus discrete risk events. Outputs NPV & IRR P10/P50/P90, CAPEX S-curve, P80 contingency and driver ranking. | AACE 18R-97, 41R-08, 40R-08, 57R-09 |
| 📈 **Delivery Status (EVM)** | CPI, SPI, SPI(t), CV, SV, EAC (3 methods), ETC, VAC, TCPI, Earned Schedule, RAG status | ANSI/EIA-748, ISO 21508, PMI EVM standard |
| 🤖 **AI Forecast** | Gradient-boosted **quantile** models (P10/P50/P90) for final cost and schedule. Random-forest probability of a >10% overrun. Ensemble EAC, cost-to-complete band, Isolation-Forest anomaly detection, feature importance. Retrains on **your** historical project portfolio. | Reference-class forecasting |
| 🎯 **Benefits** | Benefits register, baseline vs target, realisation tracking | PRINCE2 / MSP |
| 💬 **AI Analyst** | Chat with Claude over your documents plus the live model results | optional |
| 📑 **Report & Export** | HTML business case report, Excel workbook (all tables), JSON assumptions, AI narrative | |

## Quick start

```bash
git clone https://github.com/harishsatyala/HS-Business-Case-AI.git
cd HS-Business-Case-AI
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens with a generic demo project business case. To see auto-routing and extraction, upload the files in `sample_inputs/` on the **Documents** page.

### Real-project test pack
`test_data/crossrail/` contains an end-to-end backtest built from published UK data on Crossrail (Elizabeth line): business case, funding, annual spend 2010–2021, risks, benefits and final outcome. See `test_data/crossrail/README_TEST_GUIDE.md`.

### Generative AI (optional)
Create `.streamlit/secrets.toml` (see `secrets.toml.example`):
```toml
ANTHROPIC_API_KEY = "sk-ant-..."
```
You can also paste the key in the sidebar. Without a key, all financial, statistical and ML features still work.

### Train the AI on your own projects
Upload a CSV with these columns (one row per completed project, observed at some % complete):
```
pct_complete,cpi,spi,cpi_trend,spi_trend,cpi_volatility,estimate_class_num,complexity,contract_type_num,final_cost_ratio,final_schedule_ratio
```
The app detects the file and retrains the forecasting models automatically. Without one, it uses a synthetic reference class.

### Input file conventions (auto-detected)
- **EVM progress**: columns `period, pv, ev, ac` (or `BCWS/BCWP/ACWP`), cumulative values
- **Risk register**: `risk, category, probability (0-1 or %), cost_impact, schedule_impact_weeks, owner`
- **Benefits**: `benefit, measure, baseline, target, owner, year, value`

## Project structure
```
app.py               Streamlit dashboard (10 pages)
core/finance.py      DCF, life-cycle costing, sensitivity, scenarios, break-even
core/risk.py         Monte Carlo, AACE classes, risk register scoring
core/evm.py          Earned value & earned schedule
core/ml.py           Quantile GBM, RF classifier, ensemble EAC, anomaly detection
core/documents.py    Multi-format ingestion, NLP extraction, Five-Case tagging
core/llm.py          Optional Claude integration
core/report.py       HTML / Excel export
tests/               pytest suite for the financial maths
sample_inputs/       Demo documents to upload
```

## Deploy
- **Streamlit Community Cloud**: connect this repo, set `app.py` as the entry point, and add the API key under *Secrets*.
- **Internal server / Azure App Service / Docker**: `streamlit run app.py --server.port 8501`

## Disclaimer
The demo figures are illustrative. The ML reference class is synthetic until you train it on real portfolio data. Validate outputs before you rely on them for investment decisions.
