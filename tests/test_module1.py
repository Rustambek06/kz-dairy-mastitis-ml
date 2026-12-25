"""Unit and artifact integration tests for Module 1 (Holstein yield & subclinical SCC)."""

from __future__ import annotations

import inspect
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

from src.config import FIGURES_DIR, METRICS_DIR, MODELS_DIR, N_SPLITS
from src.data.load_holstein import HOLSTEIN_CLEAN_PATH, load_clean_holstein
from src.features.holstein_features import (
    FORBIDDEN_SUBCLINICAL_COLS,
    SUBCLINICAL_FEATURES,
    YIELD_FEATURES_FULL,
    YIELD_FEATURES_LOWTECH,
    add_holstein_features,
    build_holstein_inference_row,
    compute_scs,
)
from src.training.train_module1 import evaluate_classifiers_cv


def test_clean_holstein_parquet_schema_and_integrity() -> None:
    assert HOLSTEIN_CLEAN_PATH.is_file()
    df = load_clean_holstein()
    assert len(df) == 20_255
    required_cols = {
        "cow_id",
        "herd_id",
        "herd_management_type",
        "is_controlled_herd",
        "parity",
        "dim",
        "month",
        "season",
        "milk_yield_kg",
        "fat_pct",
        "protein_pct",
        "scc",
        "subclinical_mastitis_flag",
    }
    assert required_cols.issubset(df.columns)
    assert (df["parity"] >= 1).all()
    assert (df["dim"] >= 1.0).all()
    assert (df["scc"] > 0.0).all()
    assert df["month"].between(1, 12).all()
    assert set(df["herd_management_type"].unique()) == {"regular", "controlled_10pt"}
    assert df["cow_id"].nunique() == 2_862


def test_compute_scs_exact_values_and_clipping() -> None:
    assert np.isclose(compute_scs(50_000.0), 2.0)
    assert np.isclose(compute_scs(100_000.0), 3.0)
    assert np.isclose(compute_scs(200_000.0), 4.0)
    assert np.isclose(compute_scs(400_000.0), 5.0)
    # Lower clipping at 1000 cells/mL prevents log2(0) or negative NaNs
    assert np.isfinite(compute_scs(0.0))
    assert np.isclose(compute_scs(0.0), compute_scs(1000.0))


def test_woods_curve_cyclical_month_and_ratio_features() -> None:
    raw = pd.DataFrame([
        {
            "dim": 100.0,
            "parity": 2,
            "month": 12,
            "herd_management_type": "regular",
            "fat_pct": 3.6,
            "protein_pct": 3.0,
            "scc": 200_000.0,
        },
        {
            "dim": 1.0,
            "parity": 1,
            "month": 1,
            "herd_management_type": "controlled_10pt",
            "fat_pct": 3.3,
            "protein_pct": 3.0,
            "scc": 200_001.0,
        },
    ])
    feat = add_holstein_features(raw)

    assert np.isclose(feat.loc[0, "ln_dim"], np.log(100.0))
    assert np.isclose(feat.loc[0, "dim_sq"], 10_000.0)
    assert np.isclose(feat.loc[0, "fat_to_protein_ratio"], 1.2)
    assert feat.loc[0, "subclinical_mastitis_flag"] == 0
    assert feat.loc[1, "subclinical_mastitis_flag"] == 1
    assert feat.loc[1, "is_controlled_herd"] == 1

    unit_circle = feat["month_sin"] ** 2 + feat["month_cos"] ** 2
    assert np.allclose(unit_circle, 1.0)


def test_zero_scc_leakage_in_subclinical_features() -> None:
    assert FORBIDDEN_SUBCLINICAL_COLS.isdisjoint(SUBCLINICAL_FEATURES)

    df_small = add_holstein_features(load_clean_holstein().head(120))
    for leaked_col in ("scc", "scs", "subclinical_mastitis_flag"):
        with pytest.raises(ValueError, match="Target leakage"):
            evaluate_classifiers_cv(
                df_small,
                feature_cols=[*SUBCLINICAL_FEATURES, leaked_col],
                n_splits=3,
            )


def test_group_kfold_zero_cow_overlap() -> None:
    df = load_clean_holstein()
    gkf = GroupKFold(n_splits=N_SPLITS)
    for tr_idx, va_idx in gkf.split(df, df["subclinical_mastitis_flag"], df["cow_id"]):
        train_cows = set(df["cow_id"].iloc[tr_idx])
        val_cows = set(df["cow_id"].iloc[va_idx])
        assert train_cows.isdisjoint(val_cows)


def test_build_holstein_inference_row_contract_and_validation() -> None:
    sig = inspect.signature(build_holstein_inference_row)
    assert list(sig.parameters.keys()) == [
        "dim",
        "parity",
        "month",
        "herd_management_type",
        "scc",
        "fat_pct",
        "protein_pct",
        "defaults",
    ]

    rows = build_holstein_inference_row(dim=75, parity=2, month=7)
    assert set(rows.keys()) == {"yield_full", "yield_lowtech", "subclinical"}
    assert list(rows["yield_full"].columns) == YIELD_FEATURES_FULL
    assert list(rows["yield_lowtech"].columns) == YIELD_FEATURES_LOWTECH
    assert list(rows["subclinical"].columns) == SUBCLINICAL_FEATURES

    for key, frame in rows.items():
        assert frame.shape[0] == 1, f"{key} should have 1 row"
        assert not frame.isna().any().any(), f"{key} contains NaNs"

    assert FORBIDDEN_SUBCLINICAL_COLS.isdisjoint(rows["subclinical"].columns)

    with pytest.raises(ValueError):
        build_holstein_inference_row(dim=0, parity=2, month=7)
    with pytest.raises(ValueError):
        build_holstein_inference_row(dim=50, parity=0, month=7)
    with pytest.raises(ValueError):
        build_holstein_inference_row(dim=50, parity=2, month=13)
    with pytest.raises(ValueError):
        build_holstein_inference_row(dim=50, parity=2, month=7, herd_management_type="unknown")


def test_serialized_artifacts_metadata_and_predictions() -> None:
    meta_path = MODELS_DIR / "module1_metadata.json"
    assert meta_path.is_file()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    guaranteed_keys = {
        "best_yield_full_model",
        "best_yield_lowtech_model",
        "best_subclinical_model",
        "yield_features_full",
        "yield_features_lowtech",
        "subclinical_features",
        "default_fat_pct",
        "default_protein_pct",
        "healthy_scc_baseline",
        "elevated_scc_benchmark",
        "estimated_scc_loss_kg_per_day",
        "hygiene_dividend_kg_per_day",
        "metrics",
    }
    assert guaranteed_keys.issubset(meta.keys())
    assert meta["estimated_scc_loss_kg_per_day"] > 0.0
    assert meta["hygiene_dividend_kg_per_day"] > 0.0

    for artifact in (
        MODELS_DIR / "module1_yield_full.joblib",
        MODELS_DIR / "module1_yield_lowtech.joblib",
        MODELS_DIR / "module1_subclinical_clf.joblib",
        MODELS_DIR / "module1_explainer.joblib",
        METRICS_DIR / "module1_metrics.json",
        METRICS_DIR / "module1_ablation.csv",
        FIGURES_DIR / "fig3_holstein_lactation_scc.png",
        FIGURES_DIR / "fig4a_module1_shap.png",
    ):
        assert artifact.is_file() and artifact.stat().st_size > 0

    yield_full = joblib.load(MODELS_DIR / "module1_yield_full.joblib")
    yield_low = joblib.load(MODELS_DIR / "module1_yield_lowtech.joblib")
    sub_clf = joblib.load(MODELS_DIR / "module1_subclinical_clf.joblib")
    exp_bundle = joblib.load(MODELS_DIR / "module1_explainer.joblib")

    healthy_reg = build_holstein_inference_row(
        dim=75, parity=2, month=7, herd_management_type="regular", scc=100_000.0, defaults=meta
    )
    elevated_ctl = build_holstein_inference_row(
        dim=75, parity=2, month=7, herd_management_type="controlled_10pt", scc=400_000.0, defaults=meta
    )

    pred_full_h = float(yield_full.predict(healthy_reg["yield_full"])[0])
    pred_low_h = float(yield_low.predict(healthy_reg["yield_lowtech"])[0])
    pred_low_e = float(yield_low.predict(elevated_ctl["yield_lowtech"])[0])
    assert 15.0 <= pred_full_h <= 65.0
    assert 15.0 <= pred_low_h <= 65.0
    assert pred_low_h > pred_low_e

    prob_reg = float(sub_clf.predict_proba(healthy_reg["subclinical"])[0, 1])
    prob_ctl = float(sub_clf.predict_proba(elevated_ctl["subclinical"])[0, 1])
    assert 0.0 < prob_ctl < prob_reg < 1.0

    X_exp = healthy_reg["yield_lowtech"][exp_bundle["feature_names"]]
    sv = np.asarray(exp_bundle["explainer"].shap_values(X_exp))
    assert sv.shape == (1, len(YIELD_FEATURES_LOWTECH))
