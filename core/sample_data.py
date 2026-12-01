"""Demo project: 60 MW onshore wind repowering (illustrative numbers only)."""
import pandas as pd

from .finance import ProjectAssumptions

DEMO = ProjectAssumptions(
    name="Demo - 60 MW Onshore Wind Repowering", currency="EUR", sector="Wind Energy",
    capex=78_000_000, capex_phasing=[0.35, 0.65], life_years=25,
    annual_revenue=13_500_000, revenue_growth=0.01, annual_opex=3_100_000, opex_escalation=0.02,
    discount_rate=0.065, tax_rate=0.30, depreciation_years=16, residual_value_pct=0.04,
    decommissioning_pct=0.03, annual_energy_mwh=168_000, degradation=0.004, contingency_pct=0.08)

DEMO_RISKS = pd.DataFrame([
    dict(risk="Gearbox/blade supplier lead time extends beyond 40 weeks", category="Supply chain / Procurement", probability=0.45, cost_impact=2_400_000, schedule_impact_weeks=10, owner="Procurement"),
    dict(risk="Grid connection approval delayed by TSO", category="Regulatory / Permitting", probability=0.30, cost_impact=1_800_000, schedule_impact_weeks=16, owner="Project Director"),
    dict(risk="Steel and component price inflation above index", category="Financial / Market", probability=0.50, cost_impact=3_100_000, schedule_impact_weeks=0, owner="Finance"),
    dict(risk="Crane availability / weather windows during installation", category="HSE / Weather", probability=0.35, cost_impact=900_000, schedule_impact_weeks=6, owner="Site Manager"),
    dict(risk="FIDIC variation claims from BoP contractor", category="Commercial / Contract", probability=0.40, cost_impact=1_500_000, schedule_impact_weeks=2, owner="Contracts"),
    dict(risk="Type certification test failure on new nacelle", category="Technical / Design", probability=0.15, cost_impact=4_000_000, schedule_impact_weeks=20, owner="Engineering"),
])

DEMO_BENEFITS = pd.DataFrame([
    dict(benefit="Renewable generation", measure="MWh / yr", baseline=95_000, target=168_000, owner="Asset Manager", year=2028, value=13_500_000),
    dict(benefit="CO2 avoided", measure="t CO2 / yr", baseline=38_000, target=67_000, owner="Sustainability", year=2028, value=0),
    dict(benefit="O&M cost per MWh reduction", measure="EUR / MWh", baseline=24.0, target=18.5, owner="O&M Lead", year=2029, value=920_000),
    dict(benefit="Availability improvement", measure="%", baseline=94.0, target=97.5, owner="O&M Lead", year=2029, value=450_000),
])

DEMO_OPTIONS = pd.DataFrame([
    dict(option="0 - Do nothing (run to end-of-life)", capex_mult=0.0, revenue_mult=0.45, opex_mult=0.9, strategic_fit=1, deliverability=5),
    dict(option="1 - Life extension of existing fleet", capex_mult=0.30, revenue_mult=0.62, opex_mult=1.05, strategic_fit=3, deliverability=4),
    dict(option="2 - Full repowering (preferred)", capex_mult=1.0, revenue_mult=1.0, opex_mult=1.0, strategic_fit=5, deliverability=3),
    dict(option="3 - Repowering + battery storage", capex_mult=1.28, revenue_mult=1.16, opex_mult=1.12, strategic_fit=5, deliverability=2),
])
