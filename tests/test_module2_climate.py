import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

from src.config import DATA_PROCESSED_DIR, FIGURES_DIR, METRICS_DIR, MODELS_DIR, N_SPLITS
from src.data.fetch_weather import CLIMATE_DAILY_PATH, CLIMATE_SUMMARY_PATH, calculate_thi
from src.data.load_mastitis import MASTITIS_CLEAN_PATH, audit_mastitis_data, load_clean_mastitis
from src.features.mastitis_features import (
    FORBIDDEN_FEATURE_COLS,
    HARDWARE_TIERS,
    TIER_2_HOME_FARM_FEATURES,
    TIER_3_PRE_SYMPTOM_FEATURES,
    add_mastitis_features,
    build_mastitis_inference_row,
)


def test_nrc_thi_formula_exact_values() -> None:
    thi_hot = calculate_thi(36.0, 25.0)
    thi_mild = calculate_thi(20.0, 50.0)
    assert np.isclose(thi_hot, 80.795, atol=1e-3)
    assert np.isclose(thi_mild, 65.25, atol=1e-3)


def test_kz_climate_tables_and_regional_gradient() -> None:
    assert CLIMATE_DAILY_PATH.is_file()
    assert CLIMATE_SUMMARY_PATH.is_file()
    assert (METRICS_DIR / "module3_climate_summary.json").is_file()
    assert (FIGURES_DIR / "fig5_kz_regional_thi.png").is_file()

    daily = pd.read_csv(CLIMATE_DAILY_PATH)
    summary = pd.read_csv(CLIMATE_SUMMARY_PATH)
    assert len(daily) == 8768
    assert set(daily["region_key"].unique()) == {"karnak", "shymkent", "almaty", "kostanay"}
    assert daily[["avg_temp_c", "max_temp_c", "thi_mean", "thi_max"]].isna().sum().sum() == 0

    required_cols = {
        "region_key", "region_label", "month", "avg_temp_c", "max_temp_c",
        "avg_rh_pct", "mean_thi", "peak_thi", "avg_days_thi_ge_68",
        "avg_days_thi_ge_72", "avg_excess_thi_load", "avg_hours_thi_ge_68", "avg_hours_thi_ge_72",
    }
    assert required_cols.issubset(summary.columns)

    metrics = json.loads((METRICS_DIR / "module3_climate_summary.json").read_text(encoding="utf-8"))
    assert metrics["regions"]["karnak"]["annual_days_mean_thi_ge_72"] > metrics["regions"]["kostanay"]["annual_days_mean_thi_ge_72"]
    assert metrics["regions"]["shymkent"]["annual_days_peak_thi_ge_72"] > metrics["regions"]["kostanay"]["annual_days_peak_thi_ge_72"]


def test_clean_mastitis_dataset_and_leakage_audit_facts() -> None:
    assert MASTITIS_CLEAN_PATH.is_file()
    df = load_clean_mastitis()
    audit = audit_mastitis_data(df)
    assert audit["rows"] == 6600
    assert audit["unique_cows"] == 1100
    assert audit["rows_per_cow"] == [6]
    assert audit["cows_switching_label"] == 0
    assert audit["milk_visibility_target_match_rate"] == 1.0
    assert set(df["breed"].unique()) == {"Jersey", "Holstein"}


def test_hardware_tiers_exclude_forbidden_and_iot_columns() -> None:
    for name, cols in HARDWARE_TIERS.items():
        assert FORBIDDEN_FEATURE_COLS.isdisjoint(cols), f"Leakage column in {name}"
    iot_cols = {"iufl", "eufl", "iufr", "eufr", "iurl", "eurl", "iurr", "eurr", "udder_asymmetry"}
    assert iot_cols.isdisjoint(TIER_2_HOME_FARM_FEATURES)
    assert iot_cols.isdisjoint(TIER_3_PRE_SYMPTOM_FEATURES)


def test_group_kfold_zero_cow_overlap_module2() -> None:
    df = add_mastitis_features(load_clean_mastitis())
    gkf = GroupKFold(n_splits=N_SPLITS)
    for train_idx, val_idx in gkf.split(df[TIER_2_HOME_FARM_FEATURES], df["mastitis"], df["cow_id"]):
        train_cows = set(df.iloc[train_idx]["cow_id"])
        val_cows = set(df.iloc[val_idx]["cow_id"])
        assert train_cows.isdisjoint(val_cows)


def test_mastitis_inference_row_validation_and_serialized_models() -> None:
    with pytest.raises(ValueError):
        build_mastitis_inference_row(cow_temp_c=45.0)
    with pytest.raises(ValueError):
        build_mastitis_inference_row(months_since_calving=-1.0)

    for artifact in (
        MODELS_DIR / "module2_mastitis_homefarm.joblib",
        MODELS_DIR / "module2_mastitis_presymptom.joblib",
        MODELS_DIR / "module2_explainer.joblib",
        MODELS_DIR / "module2_metadata.json",
        METRICS_DIR / "module2_leakage_audit.csv",
        METRICS_DIR / "module2_hardware_ablation.csv",
        METRICS_DIR / "module2_kzt_cost_curve.csv",
        FIGURES_DIR / "fig1_leakage_audit.png",
        FIGURES_DIR / "fig2_hardware_tier_ablation.png",
        FIGURES_DIR / "fig4b_module2_shap.png",
    ):
        assert artifact.is_file() and artifact.stat().st_size > 0

    m_hf = joblib.load(MODELS_DIR / "module2_mastitis_homefarm.joblib")
    m_ps = joblib.load(MODELS_DIR / "module2_mastitis_presymptom.joblib")

    healthy = build_mastitis_inference_row(breed="Holstein", months_since_calving=2.0, previous_mastitis=0, cow_temp_c=38.5, udder_hardness=0, pain_swelling=0)
    mid = build_mastitis_inference_row(breed="Holstein", months_since_calving=2.0, previous_mastitis=1, cow_temp_c=39.8, udder_hardness=1, pain_swelling=0)
    severe = build_mastitis_inference_row(breed="Holstein", months_since_calving=2.0, previous_mastitis=1, cow_temp_c=40.3, udder_hardness=1, pain_swelling=1)

    p_h = float(m_hf.predict_proba(healthy["tier_2_home_farm"])[0, 1])
    p_m = float(m_hf.predict_proba(mid["tier_2_home_farm"])[0, 1])
    p_s = float(m_hf.predict_proba(severe["tier_2_home_farm"])[0, 1])
    assert 0.0 <= p_h < 0.25 <= p_m < 0.60 <= p_s <= 1.0

    p_ps_h = float(m_ps.predict_proba(healthy["tier_3_pre_symptom"])[0, 1])
    p_ps_s = float(m_ps.predict_proba(severe["tier_3_pre_symptom"])[0, 1])
    assert p_ps_h < 0.25 and p_ps_s > 0.60
