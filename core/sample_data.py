"""Demo project business case (illustrative numbers only)."""
import pandas as pd

from .finance import ProjectAssumptions

DEMO = ProjectAssumptions(
    name="Demo Project - Business Case", currency="EUR", sector="Capital Investment Project",
    capex=78_000_000, capex_phasing=[0.35, 0.65], life_years=20,
    annual_revenue=14_500_000, revenue_growth=0.015, annual_opex=3_100_000, opex_escalation=0.02,
    discount_rate=0.07, tax_rate=0.30, depreciation_years=15, residual_value_pct=0.05,
    decommissioning_pct=0.02, annual_energy_mwh=0, degradation=0.0, contingency_pct=0.08)

DEMO_RISKS = pd.DataFrame([
    dict(risk="Key supplier lead times extend beyond plan", category="Supply chain / Procurement", probability=0.45, cost_impact=2_400_000, schedule_impact_weeks=10, owner="Procurement"),
    dict(risk="Regulatory / permit approval delayed", category="Regulatory / Permitting", probability=0.30, cost_impact=1_800_000, schedule_impact_weeks=16, owner="Project Director"),
    dict(risk="Material and labour price inflation above index", category="Financial / Market", probability=0.50, cost_impact=3_100_000, schedule_impact_weeks=0, owner="Finance"),
    dict(risk="Scarce specialist resources during peak delivery", category="Resources / Organisation", probability=0.35, cost_impact=900_000, schedule_impact_weeks=6, owner="PMO"),
    dict(risk="Variation claims from main contractor", category="Commercial / Contract", probability=0.40, cost_impact=1_500_000, schedule_impact_weeks=2, owner="Contracts"),
    dict(risk="Technical design does not meet performance requirements", category="Technical / Design", probability=0.15, cost_impact=4_000_000, schedule_impact_weeks=20, owner="Engineering"),
])

DEMO_BENEFITS = pd.DataFrame([
    dict(benefit="Additional revenue", measure="EUR m / yr", baseline=0.0, target=14.5, owner="Business Owner", year=2028, value=14_500_000),
    dict(benefit="Operating cost savings", measure="% of OPEX", baseline=0.0, target=12.0, owner="Operations Lead", year=2029, value=920_000),
    dict(benefit="Productivity improvement", measure="% output / FTE", baseline=100.0, target=115.0, owner="Operations Lead", year=2029, value=450_000),
    dict(benefit="Customer satisfaction", measure="NPS", baseline=32.0, target=45.0, owner="Commercial Lead", year=2029, value=0),
])

DEMO_OPTIONS = pd.DataFrame([
    dict(option="0 - Do nothing (business as usual)", capex_mult=0.0, revenue_mult=0.45, opex_mult=0.9, strategic_fit=1, deliverability=5),
    dict(option="1 - Do minimum (partial upgrade)", capex_mult=0.30, revenue_mult=0.62, opex_mult=1.05, strategic_fit=3, deliverability=4),
    dict(option="2 - Full implementation (preferred)", capex_mult=1.0, revenue_mult=1.0, opex_mult=1.0, strategic_fit=5, deliverability=3),
    dict(option="3 - Full implementation + extended scope", capex_mult=1.28, revenue_mult=1.16, opex_mult=1.12, strategic_fit=5, deliverability=2),
])
