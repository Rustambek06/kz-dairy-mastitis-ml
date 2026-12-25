from contextlib import asynccontextmanager
import json

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query

from api.schemas import (
    ClimateReadinessResponse,
    HealthResponse,
    MastitisPredictRequest,
    MastitisPredictResponse,
    RegionKey,
    ShapDriver,
    YieldPredictRequest,
    YieldPredictResponse,
)
from src.config import DATA_PROCESSED_DIR, METRICS_DIR, MILK_PRICE_HOME_RETAIL_KZT, MODELS_DIR
from src.data.fetch_weather import calculate_thi
from src.decision.triage import (
    classify_mastitis_triage,
    compute_quarter_loss,
    evaluate_climate_readiness,
)
from src.features.holstein_features import build_holstein_inference_row
from src.features.mastitis_features import build_mastitis_inference_row


class ModelStore:
    def __init__(self) -> None:
        self.m1_yield_full = None
        self.m1_yield_lowtech = None
        self.m1_subclinical = None
        self.m1_explainer = None
        self.m1_meta = None

        self.m2_homefarm = None
        self.m2_presymptom = None
        self.m2_explainer = None
        self.m2_meta = None

        self.climate_summary_df = None
        self.climate_metrics = None

    @property
    def module1_loaded(self) -> bool:
        return all(
            x is not None
            for x in (self.m1_yield_full, self.m1_yield_lowtech, self.m1_subclinical, self.m1_meta)
        )

    @property
    def module2_loaded(self) -> bool:
        return all(x is not None for x in (self.m2_homefarm, self.m2_presymptom, self.m2_meta))

    @property
    def climate_loaded(self) -> bool:
        return self.climate_summary_df is not None and self.climate_metrics is not None

    def load_all(self) -> None:
        m1_paths = {
            "full": MODELS_DIR / "module1_yield_full.joblib",
            "low": MODELS_DIR / "module1_yield_lowtech.joblib",
            "sub": MODELS_DIR / "module1_subclinical_clf.joblib",
            "exp": MODELS_DIR / "module1_explainer.joblib",
            "meta": MODELS_DIR / "module1_metadata.json",
        }
        if all(p.is_file() for p in m1_paths.values()):
            self.m1_yield_full = joblib.load(m1_paths["full"])
            self.m1_yield_lowtech = joblib.load(m1_paths["low"])
            self.m1_subclinical = joblib.load(m1_paths["sub"])
            self.m1_explainer = joblib.load(m1_paths["exp"])
            self.m1_meta = json.loads(m1_paths["meta"].read_text(encoding="utf-8"))

        m2_paths = {
            "hf": MODELS_DIR / "module2_mastitis_homefarm.joblib",
            "ps": MODELS_DIR / "module2_mastitis_presymptom.joblib",
            "exp": MODELS_DIR / "module2_explainer.joblib",
            "meta": MODELS_DIR / "module2_metadata.json",
        }
        if all(p.is_file() for p in m2_paths.values()):
            self.m2_homefarm = joblib.load(m2_paths["hf"])
            self.m2_presymptom = joblib.load(m2_paths["ps"])
            self.m2_explainer = joblib.load(m2_paths["exp"])
            self.m2_meta = json.loads(m2_paths["meta"].read_text(encoding="utf-8"))

        climate_csv = DATA_PROCESSED_DIR / "kz_climate_summary.csv"
        climate_json = METRICS_DIR / "module3_climate_summary.json"
        if climate_csv.is_file() and climate_json.is_file():
            self.climate_summary_df = pd.read_csv(climate_csv)
            self.climate_metrics = json.loads(climate_json.read_text(encoding="utf-8"))


store = ModelStore()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    store.load_all()
    yield


app = FastAPI(
    title="Kazakhstan Smallholder Dairy ML API",
    version="1.0.0",
    lifespan=lifespan,
)


def _extract_shap_1d(raw_vals) -> np.ndarray:
    if isinstance(raw_vals, list):
        arr = np.asarray(raw_vals[1], dtype=float)
    else:
        arr = np.asarray(raw_vals, dtype=float)
        if arr.ndim == 3:
            arr = arr[:, :, 1]
    return arr[0] if arr.ndim == 2 else arr


def _format_top_shap(feature_names: list[str], row_df: pd.DataFrame, shap_1d: np.ndarray, top_k: int = 6) -> list[ShapDriver]:
    order = np.argsort(np.abs(shap_1d))[::-1][:top_k]
    return [
        ShapDriver(
            feature=str(feature_names[i]),
            value=round(float(row_df.iloc[0, i]), 3),
            shap_value=round(float(shap_1d[i]), 4),
        )
        for i in order
    ]


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    return HealthResponse(
        status="ok",
        module1_loaded=store.module1_loaded,
        module2_loaded=store.module2_loaded,
        climate_loaded=store.climate_loaded,
    )


@app.post("/predict/mastitis", response_model=MastitisPredictResponse)
def predict_mastitis(req: MastitisPredictRequest) -> MastitisPredictResponse:
    if not store.module2_loaded:
        raise HTTPException(status_code=503, detail="Module 2 mastitis models are not loaded.")

    rows = build_mastitis_inference_row(
        breed=req.breed,
        months_since_calving=req.months_since_calving,
        previous_mastitis=req.previous_mastitis,
        cow_temp_c=req.cow_temp_c,
        udder_hardness=req.udder_hardness,
        pain_swelling=req.pain_swelling,
    )

    if req.use_presymptom_only:
        tier_used = "tier_3_pre_symptom"
        X_row = rows["tier_3_pre_symptom"]
        prob = float(store.m2_presymptom.predict_proba(X_row)[0, 1])
        explainer = store.m2_explainer["explainer_presymptom"]
        feat_names = store.m2_explainer["feature_names_presymptom"]
    else:
        tier_used = "tier_2_home_farm"
        X_row = rows["tier_2_home_farm"]
        prob = float(store.m2_homefarm.predict_proba(X_row)[0, 1])
        explainer = store.m2_explainer["explainer"]
        feat_names = store.m2_explainer["feature_names"]

    if req.ambient_temp_c is not None and req.ambient_rh_pct is not None:
        effective_thi = round(float(calculate_thi(req.ambient_temp_c, req.ambient_rh_pct)), 2)
        thi_source = "custom_ambient_input"
    elif store.climate_loaded:
        sub = store.climate_summary_df[
            (store.climate_summary_df["region_key"] == req.region)
            & (store.climate_summary_df["month"] == req.month)
        ]
        effective_thi = round(float(sub.iloc[0]["peak_thi"]), 2)
        thi_source = f"{req.region}_month_{req.month}_peak_thi"
    else:
        effective_thi = 60.0
        thi_source = "fallback_neutral"

    triage = classify_mastitis_triage(
        mastitis_prob=prob,
        effective_thi=effective_thi,
        expected_daily_milk_kg=req.expected_daily_milk_kg,
        milk_price_kzt=req.milk_price_kzt_per_kg,
    )

    shap_1d = _extract_shap_1d(explainer.shap_values(X_row))
    drivers = _format_top_shap(feat_names, X_row, shap_1d, top_k=len(feat_names))

    return MastitisPredictResponse(
        mastitis_probability=round(prob, 4),
        model_tier_used=tier_used,
        effective_thi=effective_thi,
        thi_source=thi_source,
        risk_tier=triage["risk_tier"],
        triage_summary=triage["triage_summary"],
        recommended_actions=triage["recommended_actions"],
        estimated_acute_loss_if_untreated_kzt=triage["estimated_acute_loss_if_untreated_kzt"],
        estimated_blind_quarter_lactation_loss_kzt=triage["estimated_blind_quarter_lactation_loss_kzt"],
        top_shap_drivers=drivers,
    )


@app.post("/predict/yield", response_model=YieldPredictResponse)
def predict_yield(req: YieldPredictRequest) -> YieldPredictResponse:
    if not store.module1_loaded:
        raise HTTPException(status_code=503, detail="Module 1 Holstein models are not loaded.")

    healthy_scc = float(store.m1_meta["healthy_scc_baseline"])
    elevated_scc = float(store.m1_meta["elevated_scc_benchmark"])
    if req.scc_override is not None:
        active_scc = float(req.scc_override)
    elif req.suspected_subclinical_scc:
        active_scc = elevated_scc
    else:
        active_scc = healthy_scc

    use_full = req.fat_pct is not None and req.protein_pct is not None
    mode = "full" if use_full else "lowtech"
    row_key = "yield_full" if use_full else "yield_lowtech"
    yield_model = store.m1_yield_full if use_full else store.m1_yield_lowtech

    rows = build_holstein_inference_row(
        dim=req.dim,
        parity=req.parity,
        month=req.month,
        herd_management_type=req.herd_management_type,
        scc=active_scc,
        fat_pct=req.fat_pct,
        protein_pct=req.protein_pct,
        defaults=store.m1_meta,
    )
    rows_healthy = build_holstein_inference_row(
        dim=req.dim,
        parity=req.parity,
        month=req.month,
        herd_management_type=req.herd_management_type,
        scc=healthy_scc,
        fat_pct=req.fat_pct,
        protein_pct=req.protein_pct,
        defaults=store.m1_meta,
    )
    rows_elevated = build_holstein_inference_row(
        dim=req.dim,
        parity=req.parity,
        month=req.month,
        herd_management_type=req.herd_management_type,
        scc=elevated_scc,
        fat_pct=req.fat_pct,
        protein_pct=req.protein_pct,
        defaults=store.m1_meta,
    )

    commercial_pred = float(yield_model.predict(rows[row_key])[0])
    healthy_pred = float(yield_model.predict(rows_healthy[row_key])[0])
    elevated_pred = float(yield_model.predict(rows_elevated[row_key])[0])

    scc_loss_kg = max(float(store.m1_meta["estimated_scc_loss_kg_per_day"]), healthy_pred - elevated_pred)
    base_yield = float(req.farm_baseline_yield_l) if req.farm_baseline_yield_l is not None else commercial_pred
    if req.farm_baseline_yield_l is not None and active_scc > 200_000.0:
        base_yield = max(1.0, base_yield - scc_loss_kg)

    quarter_info = compute_quarter_loss(
        base_yield_kg=base_yield,
        functional_quarters=req.functional_quarters,
        milk_price_kzt=req.milk_price_kzt_per_kg,
    )

    sub_prob = float(store.m1_subclinical.predict_proba(rows["subclinical"])[0, 1])
    hygiene_gain_kg = (
        float(store.m1_meta["hygiene_dividend_kg_per_day"])
        if req.herd_management_type == "regular"
        else 0.0
    )

    exp_key = "explainer_full" if use_full else "explainer_lowtech"
    feat_key = "feature_names_full" if use_full else "feature_names_lowtech"
    explainer = store.m1_explainer.get(exp_key, store.m1_explainer["explainer"])
    feat_names = store.m1_explainer.get(feat_key, store.m1_explainer["feature_names"])
    shap_1d = _extract_shap_1d(explainer.shap_values(rows[row_key]))
    drivers = _format_top_shap(feat_names, rows[row_key], shap_1d, top_k=6)

    return YieldPredictResponse(
        commercial_dhi_predicted_kg=round(commercial_pred, 2),
        expected_daily_milk_kg=quarter_info["adjusted_daily_milk_kg"],
        expected_daily_revenue_kzt=round(quarter_info["adjusted_daily_milk_kg"] * req.milk_price_kzt_per_kg, 0),
        functional_quarters=quarter_info["functional_quarters"],
        quarter_loss_kg_per_day=quarter_info["quarter_loss_kg_per_day"],
        quarter_loss_kzt_per_day=quarter_info["quarter_loss_kzt_per_day"],
        quarter_loss_kzt_per_lactation=quarter_info["quarter_loss_kzt_per_lactation"],
        subclinical_mastitis_probability=round(sub_prob, 4),
        estimated_scc_milk_loss_kg=round(scc_loss_kg, 2),
        estimated_scc_loss_kzt=round(scc_loss_kg * req.milk_price_kzt_per_kg, 0),
        hygiene_upgrade_gain_kg=round(hygiene_gain_kg, 2),
        hygiene_upgrade_gain_kzt=round(hygiene_gain_kg * req.milk_price_kzt_per_kg, 0),
        model_mode=mode,
        top_shap_drivers=drivers,
    )


@app.get("/climate/readiness", response_model=ClimateReadinessResponse)
def climate_readiness(
    region: RegionKey = Query(default="karnak"),
    month: int = Query(default=7, ge=1, le=12),
    has_cooling: bool = Query(default=False),
    expected_daily_milk_kg: float = Query(default=32.0, gt=1.0, le=80.0),
    milk_price_kzt_per_kg: float = Query(default=MILK_PRICE_HOME_RETAIL_KZT, gt=50.0, le=2000.0),
) -> ClimateReadinessResponse:
    if not store.climate_loaded:
        raise HTTPException(status_code=503, detail="Module 3 climate tables are not loaded.")

    result = evaluate_climate_readiness(
        region_key=region,
        month=month,
        has_cooling=has_cooling,
        summary_df=store.climate_summary_df,
        metrics_json=store.climate_metrics,
        expected_daily_milk_kg=expected_daily_milk_kg,
        milk_price_kzt=milk_price_kzt_per_kg,
    )
    return ClimateReadinessResponse(**result)
