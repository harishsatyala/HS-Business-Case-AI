# End-to-end test: Crossrail (Elizabeth line, London)

This is a real public project with published data across its whole lifecycle: business case (2003–2011), funding approval (2010), annual spend reported to Parliament (2010–2021), NAO audits (2014, 2019, 2021), opening (May 2022) and closure (May 2023).

The test is a **backtest**. You load the data as it stood in **May 2018**, when Crossrail Ltd reported the project as "93% complete" and within budget. You then compare what the tool predicts with what actually happened.

## Files

| # | File | Where to load it | What it holds |
|---|---|---|---|
| 01 | `01_Crossrail_Business_Case_2011.docx` | Documents | Five Case business case summary: BCR history, PV benefits and costs, £14.8bn funding, governance, schedule baseline |
| 02 | `02_Crossrail_Cost_Funding_History.xlsx` | Documents (reference) | Actual cumulative spend 2010–2021, cost estimate history (£15.9bn → £18.9bn), Dec-2010 cost breakdown, risk allowance, funding sources, intervention points |
| 03 | `03_Crossrail_EVM_May2010-May2018.csv` | Documents (auto-routed to EVM) | PV / EV / AC at each 29 May, 2010–2018 |
| 04 | `04_Crossrail_Risk_Register.xlsx` | Documents (auto-routed to Risk) | Nine published risks with cost and schedule impacts |
| 05 | `05_Crossrail_Benefits.xlsx` | Documents (auto-routed to Benefits) | 2011 benefits register (PV, 2002 prices), BCR history 1989–2020 |
| 06 | `06_Crossrail_Outcome_and_Closure.docx` | Documents | What actually happened: final cost, opening date, causes, lessons |

## How the data was built (be aware when you interpret results)

- **AC (actual cost):** taken exactly from the DfT Written Statements to Parliament. It is Crossrail Ltd's cumulative expenditure to 29 May each year and **excludes** Network Rail.
- **EV (earned value):** % complete as stated in each annual statement × BAC. The % values are 40%, 50%, 65%, 75%, 85% and 93% for 2013–2018. No % was published for 2010–2012, so for those years EV is set equal to AC.
- **PV (planned value):** this is a **modelled baseline**, not published data. It assumes 2010–2012 were on plan, then runs in a straight line from the NAO target of 45.2% at Sep-2013 to 100% at the planned December 2018 opening.
- **BAC:** £12,467m, Crossrail Ltd's December 2010 anticipated cost (construction 8,694 + risk allowance 2,959 + Canary Wharf 401 + other 413).
- **Financial model:** the published present values (2002 prices) are converted to annual equivalents over 60 years at 3.5%. That gives £1,181m a year of benefits plus revenue and £245m a year of operating cost. The tool's BCR is defined as PV(benefits) ÷ PV(capex + opex), which differs from the DfT definition, so expect ~1.26 rather than 1.97.
- **Risk probabilities:** these are **tester assumptions**. The NAO publishes impacts, not probabilities.

## Steps in the app

1. **Sidebar:** set Lifecycle stage to *Execution / Delivery*, AACE class to *Class 3*, Contract model to *Remeasurement (FIDIC Red)*, and Complexity to *5*.
2. **📂 Documents:** upload all six files and click **Process**. The EVM, risk register and benefits files are routed automatically.
3. **💡 Suggested inputs:** apply the values. Expected: CAPEX £14.8bn, revenue £1,181m, OPEX £245m, discount rate 3.5%, life 60 years.
4. **💶 Financial Model:** set Currency to GBP, Tax 0%, Contingency 0%, Depreciation 60, Residual/Decommissioning 0, and CAPEX phasing `0.06,0.07,0.10,0.12,0.13,0.13,0.13,0.13,0.08,0.05`. Then click **Recalculate**.
5. **📈 Delivery Status:** set BAC to `12467000000` and Planned duration to `10`.
6. Review **🎲 Risk**, **🤖 AI Forecast**, **🏠 Dashboard** and **📑 Report**.

## Expected results (checked with the tool's engine)

| Check | Tool result | What actually happened |
|---|---|---|
| NPV / IRR (base case) | £4.4bn / 4.8% | 2011 BCR 1.97 → March-2020 BCR 1.37 |
| Monte Carlo CAPEX P50 / P80 / P90 | ≈ £16.3bn / £17.4bn / £17.9bn | Final forecast **£18.9bn**, beyond P90. The 2010 estimate was optimistic. |
| P(NPV > 0) | ≈ 86% | Benefits still positive (BCR 1.37) |
| EVM May-2018: CPI / SPI | **0.93** (Amber) / 0.99 | Officially "within funding" in July 2018 |
| EAC (BAC/CPI) May-2018 | **£13.45bn** (+£1.0bn over BAC) | Crossrail Ltd spend reached **£15.79bn by May 2021**, and the work was still not finished |
| AI ensemble EAC (P10–P90) | ≈ £13.3bn (£12.7bn–£14.5bn), P(>10% overrun) ≈ 42–44% | Actual is above P90 |
| Schedule forecast | ×1.15 of plan | Opened May 2022: ×1.35 (3.5 years late) |

**How to read it:** in May 2018 the official message was "on budget, on schedule". The tool's cost indices were already flagging a £1bn overrun and a material overrun probability. It still **under-predicted** the real outcome. The reason is that the reported "93% complete" was overstated: the NAO found the programme was much further from completion than understood. A forecast built on inflated progress data will itself be optimistic. That is the key lesson from this test, and it shows why the AI models should be retrained on your own historical portfolio.

## Download the original sources

- NAO, *Crossrail* (Jan 2014): https://www.nao.org.uk/wp-content/uploads/2014/01/Crossrail.pdf
- NAO, *Completing Crossrail* (May 2019): https://www.nao.org.uk/reports/completing-crossrail
- NAO, *Crossrail – a progress update* (Jul 2021): https://www.nao.org.uk/reports/crossrail-progress-update/
- NAO, *Lessons from major rail infrastructure programmes* (2014): https://www.nao.org.uk/wp-content/uploads/2014/10/Lessons-from-major-rail-infrastructure-programmes.pdf
- DfT annual statements to Parliament (spend data):
  [2010](https://www.gov.uk/government/speeches/crossrail-annual-update--7) ·
  [2011](https://www.gov.uk/government/speeches/crossrail-annual-update--8) ·
  [2012](https://www.gov.uk/government/speeches/annual-update-on-crossrail) ·
  [2013](https://www.gov.uk/government/speeches/annual-update-on-crossrail-2013) ·
  [2014](https://www.gov.uk/government/speeches/annual-update-on-crossrail-2014) ·
  [2015](https://www.gov.uk/government/speeches/annual-update-on-crossrail-2015) ·
  [2016](https://www.gov.uk/government/speeches/annual-update-on-crossrail-2016) ·
  [2017](https://www.gov.uk/government/speeches/annual-update-on-crossrail-2017) ·
  [2018](https://www.gov.uk/government/speeches/annual-update-on-crossrail-2018) ·
  [2019](https://www.gov.uk/government/speeches/annual-update-on-crossrail-2019) ·
  [2020](https://www.gov.uk/government/speeches/crossrail-annual-update-2020) ·
  [2021](https://www.gov.uk/government/speeches/crossrail-annual-update-2021)
- Crossrail Business Case (July 2003): https://foi.tfl.gov.uk/FOI-3433-1920/Case%20for%20Crossrail%20Final%20Proof%20100703.pdf
- Crossrail Learning Legacy, business case: https://learninglegacy.crossrail.co.uk/documents/crossrail-business-case/
- TfL Board, Elizabeth line closure update (June 2023): https://board.tfl.gov.uk/documents/s20118/board-20230607-item06-elizabeth-line-update.pdf
- UK Government Major Projects Portfolio data (for portfolio-level testing): https://www.gov.uk/government/collections/major-projects-data

You can also upload the original NAO PDFs directly on the Documents page to test PDF extraction and risk mining on unedited source documents.
