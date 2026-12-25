from typing import Literal

from pydantic import BaseModel, Field

from src.config import HEALTHY_COW_TEMP_C, MILK_PRICE_HOME_RETAIL_KZT

RegionKey = Literal["karnak", "shymkent", "almaty", "kostanay"]
HerdType = Literal["regular", "controlled_10pt"]


class ShapDriver(BaseModel):
    feature: str
    value: float
    shap_value: float


class HealthResponse(BaseModel):
    status: str
    module1_loaded: bool
    module2_loaded: bool
    climate_loaded: bool


class MastitisPredictRequest(BaseModel):
    region: RegionKey = "karnak"
    month: int = Field(default=7, ge=1, le=12)
    ambient_temp_c: float | None = Field(default=None, ge=-45.0, le=55.0)
    ambient_rh_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    breed: str = "Holstein"
    months_since_calving: float = Field(default=2.0, ge=0.0, le=24.0)
    previous_mastitis: int = Field(default=0, ge=0, le=1)
    cow_temp_c: float = Field(default=HEALTHY_COW_TEMP_C, ge=35.0, le=43.0)
    udder_hardness: int = Field(default=0, ge=0, le=1)
    pain_swelling: int = Field(default=0, ge=0, le=1)
    use_presymptom_only: bool = False
    expected_daily_milk_kg: float = Field(default=32.0, gt=1.0, le=80.0)
    milk_price_kzt_per_kg: float = Field(default=MILK_PRICE_HOME_RETAIL_KZT, gt=50.0, le=2000.0)


class MastitisPredictResponse(BaseModel):
    mastitis_probability: float
    model_tier_used: str
    effective_thi: float
    thi_source: str
    risk_tier: Literal["GREEN", "YELLOW", "RED"]
    triage_summary: str
    recommended_actions: list[str]
    estimated_acute_loss_if_untreated_kzt: float
    estimated_blind_quarter_lactation_loss_kzt: float
    top_shap_drivers: list[ShapDriver]


class YieldPredictRequest(BaseModel):
    dim: int = Field(default=75, ge=1, le=600)
    parity: int = Field(default=3, ge=1, le=15)
    month: int = Field(default=7, ge=1, le=12)
    herd_management_type: HerdType = "regular"
    suspected_subclinical_scc: bool = False
    scc_override: float | None = Field(default=None, gt=1000.0, le=10_000_000.0)
    fat_pct: float | None = Field(default=None, gt=0.5, le=10.0)
    protein_pct: float | None = Field(default=None, gt=0.5, le=8.0)
    functional_quarters: int = Field(default=4, ge=1, le=4)
    farm_baseline_yield_l: float | None = Field(default=None, gt=5.0, le=70.0)
    milk_price_kzt_per_kg: float = Field(default=MILK_PRICE_HOME_RETAIL_KZT, gt=50.0, le=2000.0)


class YieldPredictResponse(BaseModel):
    commercial_dhi_predicted_kg: float
    expected_daily_milk_kg: float
    expected_daily_revenue_kzt: float
    functional_quarters: int
    quarter_loss_kg_per_day: float
    quarter_loss_kzt_per_day: float
    quarter_loss_kzt_per_lactation: float
    subclinical_mastitis_probability: float
    estimated_scc_milk_loss_kg: float
    estimated_scc_loss_kzt: float
    hygiene_upgrade_gain_kg: float
    hygiene_upgrade_gain_kzt: float
    model_mode: Literal["full", "lowtech"]
    top_shap_drivers: list[ShapDriver]


class ClimateReadinessResponse(BaseModel):
    region: RegionKey
    region_label: str
    month: int
    has_cooling: bool
    month_mean_thi: float
    month_peak_thi: float
    annual_days_thi_ge_68: float
    annual_days_thi_ge_72: float
    annual_days_mean_thi_ge_72: float
    summer_hours_per_day_thi_ge_72: float
    estimated_daily_heat_loss_pct: float
    estimated_annual_heat_loss_kg: float
    estimated_annual_heat_loss_kzt: float
    cooling_annual_savings_kzt: float
    readiness_verdict: Literal["READY", "UPGRADE_COOLING_FIRST", "HIGH_RISK_FOR_HOLSTEIN"]
    verdict_explanation: str
    mitigation_checklist: list[str]
