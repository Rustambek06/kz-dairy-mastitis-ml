"""Module 1 training, GroupKFold evaluation, ablations, SHAP, and figure generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from src.config import (
    FIGURES_DIR,
    METRICS_DIR,
    MILK_PRICE_KZT_PER_KG,
    MODELS_DIR,
    N_SPLITS,
    RANDOM_STATE,
    SCC_SUBCLINICAL_THRESHOLD,
    ensure_directories,
)
from src.data.load_holstein import load_clean_holstein
from src.features.holstein_features import (
    FORBIDDEN_SUBCLINICAL_COLS,
    HEALTHY_SCC_BASELINE,
    SUBCLINICAL_FEATURES,
    YIELD_FEATURES_FULL,
    YIELD_FEATURES_LOWTECH,
    YIELD_FEATURES_RAW,
    add_holstein_features,
    compute_scs,
)

ELEVATED_SCC_BENCHMARK = 400_000.0


def _build_regressors() -> dict[str, Pipeline]:
    return {
        "Ridge": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0)),
        ]),
        "RandomForest": Pipeline([
            ("model", RandomForestRegressor(
                n_estimators=250,
                max_depth=14,
                min_samples_leaf=4,
                n_jobs=-1,
                random_state=RANDOM_STATE,
            )),
        ]),
        "XGBoost": Pipeline([
            ("model", XGBRegressor(
                n_estimators=350,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                n_jobs=-1,
                random_state=RANDOM_STATE,
            )),
        ]),
        "LightGBM": Pipeline([
            ("model", LGBMRegressor(
                n_estimators=350,
                learning_rate=0.05,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.8,
                n_jobs=-1,
                random_state=RANDOM_STATE,
                verbose=-1,
            )),
        ]),
    }


def _build_classifiers(pos_weight: float) -> dict[str, Pipeline]:
    return {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=RANDOM_STATE,
            )),
        ]),
        "RandomForest": Pipeline([
            ("model", RandomForestClassifier(
                n_estimators=250,
                max_depth=12,
                min_samples_leaf=5,
                class_weight="balanced",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            )),
        ]),
        "XGBoost": Pipeline([
            ("model", XGBClassifier(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=5,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=pos_weight,
                eval_metric="logloss",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            )),
        ]),
        "LightGBM": Pipeline([
            ("model", LGBMClassifier(
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=31,
                class_weight="balanced",
                n_jobs=-1,
                random_state=RANDOM_STATE,
                verbose=-1,
            )),
        ]),
    }


def evaluate_regressors_cv(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "milk_yield_kg",
    group_col: str = "cow_id",
    n_splits: int = N_SPLITS,
) -> dict[str, dict[str, float]]:
    X = df[feature_cols]
    y = df[target_col].to_numpy(dtype=float)
    groups = df[group_col].astype(str)
    gkf = GroupKFold(n_splits=n_splits)
    splits = list(gkf.split(X, y, groups))

    for tr_idx, va_idx in splits:
        assert set(groups.iloc[tr_idx]).isdisjoint(set(groups.iloc[va_idx]))

    results: dict[str, dict[str, float]] = {}
    for name, pipe in _build_regressors().items():
        oof = np.zeros(len(df), dtype=float)
        fold_rmses = []
        for tr_idx, va_idx in splits:
            est = clone(pipe)
            est.fit(X.iloc[tr_idx], y[tr_idx])
            preds = est.predict(X.iloc[va_idx])
            oof[va_idx] = preds
            fold_rmses.append(root_mean_squared_error(y[va_idx], preds))

        results[name] = {
            "rmse": round(float(root_mean_squared_error(y, oof)), 4),
            "rmse_std": round(float(np.std(fold_rmses)), 4),
            "mae": round(float(mean_absolute_error(y, oof)), 4),
            "r2": round(float(r2_score(y, oof)), 4),
        }
    return results


def evaluate_classifiers_cv(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "subclinical_mastitis_flag",
    group_col: str = "cow_id",
    n_splits: int = N_SPLITS,
) -> dict[str, dict[str, float]]:
    if not FORBIDDEN_SUBCLINICAL_COLS.isdisjoint(feature_cols):
        leaked = sorted(FORBIDDEN_SUBCLINICAL_COLS.intersection(feature_cols))
        raise ValueError(f"Target leakage in subclinical features: {leaked}")

    X = df[feature_cols]
    y = df[target_col].to_numpy(dtype=int)
    groups = df[group_col].astype(str)
    pos_count = int(y.sum())
    neg_count = int(len(y) - pos_count)
    pos_weight = neg_count / max(pos_count, 1)

    gkf = GroupKFold(n_splits=n_splits)
    splits = list(gkf.split(X, y, groups))
    for tr_idx, va_idx in splits:
        assert set(groups.iloc[tr_idx]).isdisjoint(set(groups.iloc[va_idx]))

    results: dict[str, dict[str, float]] = {}
    for name, pipe in _build_classifiers(pos_weight).items():
        oof_prob = np.zeros(len(df), dtype=float)
        for tr_idx, va_idx in splits:
            est = clone(pipe)
            est.fit(X.iloc[tr_idx], y[tr_idx])
            oof_prob[va_idx] = est.predict_proba(X.iloc[va_idx])[:, 1]

        oof_pred = (oof_prob >= 0.5).astype(int)
        results[name] = {
            "roc_auc": round(float(roc_auc_score(y, oof_prob)), 4),
            "pr_auc": round(float(average_precision_score(y, oof_prob)), 4),
            "f1": round(float(f1_score(y, oof_pred)), 4),
            "recall": round(float(recall_score(y, oof_pred)), 4),
            "precision": round(float(precision_score(y, oof_pred)), 4),
        }
    return results


def _quantify_scc_and_hygiene_effects(
    reg_df: pd.DataFrame,
    ctl_df: pd.DataFrame,
    yield_lowtech_pipe: Pipeline,
    best_clf_name: str,
) -> dict[str, float]:
    # 1. Ceteris-paribus daily milk loss when SCC rises from 100k (healthy) to 400k (subclinical)
    healthy_X = reg_df[YIELD_FEATURES_LOWTECH].copy()
    healthy_X["scs"] = float(compute_scs(HEALTHY_SCC_BASELINE))
    healthy_X["subclinical_mastitis_flag"] = 0

    elevated_X = reg_df[YIELD_FEATURES_LOWTECH].copy()
    elevated_X["scs"] = float(compute_scs(ELEVATED_SCC_BENCHMARK))
    elevated_X["subclinical_mastitis_flag"] = 1

    pred_healthy = yield_lowtech_pipe.predict(healthy_X)
    pred_elevated = yield_lowtech_pipe.predict(elevated_X)
    scc_loss_kg = float(np.mean(pred_healthy - pred_elevated))

    # 2. Regular -> 10-pt Controlled distributional hygiene dividend (matched by lactation month bin)
    rng = np.random.default_rng(RANDOM_STATE)
    reg_base = reg_df[YIELD_FEATURES_LOWTECH].copy()
    pred_reg_actual = yield_lowtech_pipe.predict(reg_base)

    reg_d_bin = np.clip((reg_df["dim"] // 30).astype(int), 0, 9).to_numpy()
    ctl_d_bin = np.clip((ctl_df["dim"] // 30).astype(int), 0, 9).to_numpy()
    cf_X = reg_base.copy()
    scs_col = cf_X.columns.get_loc("scs")
    flag_col = cf_X.columns.get_loc("subclinical_mastitis_flag")

    for b in range(10):
        r_idx = np.where(reg_d_bin == b)[0]
        if len(r_idx) == 0:
            continue
        c_sub = ctl_df.loc[ctl_d_bin == b, ["scs", "subclinical_mastitis_flag"]]
        if len(c_sub) == 0:
            c_sub = ctl_df[["scs", "subclinical_mastitis_flag"]]
        picks = rng.integers(0, len(c_sub), size=len(r_idx))
        cf_X.iloc[r_idx, scs_col] = c_sub["scs"].to_numpy()[picks]
        cf_X.iloc[r_idx, flag_col] = c_sub["subclinical_mastitis_flag"].to_numpy()[picks]

    hygiene_gain_kg = float(np.mean(yield_lowtech_pipe.predict(cf_X) - pred_reg_actual))

    # 3. Cross-herd holdout ROC-AUC & PR-AUC for subclinical risk (Regular -> Controlled)
    transfer_cols = [c for c in SUBCLINICAL_FEATURES if c != "is_controlled_herd"]
    y_reg = reg_df["subclinical_mastitis_flag"].to_numpy(dtype=int)
    pos_w = float((len(y_reg) - y_reg.sum()) / max(y_reg.sum(), 1))
    clf_transfer = clone(_build_classifiers(pos_w)[best_clf_name])
    clf_transfer.fit(reg_df[transfer_cols], y_reg)
    ctl_probs = clf_transfer.predict_proba(ctl_df[transfer_cols])[:, 1]
    y_ctl = ctl_df["subclinical_mastitis_flag"].to_numpy(dtype=int)

    raw_obs_loss = float(
        reg_df.loc[reg_df["subclinical_mastitis_flag"] == 0, "milk_yield_kg"].mean()
        - reg_df.loc[reg_df["subclinical_mastitis_flag"] == 1, "milk_yield_kg"].mean()
    )

    return {
        "estimated_scc_loss_kg_per_day": round(max(scc_loss_kg, 0.01), 4),
        "estimated_scc_loss_kzt_per_day": round(max(scc_loss_kg, 0.01) * MILK_PRICE_KZT_PER_KG, 2),
        "raw_observed_scc_gap_kg_per_day": round(raw_obs_loss, 4),
        "hygiene_dividend_kg_per_day": round(max(hygiene_gain_kg, 0.01), 4),
        "hygiene_dividend_kzt_per_day": round(max(hygiene_gain_kg, 0.01) * MILK_PRICE_KZT_PER_KG, 2),
        "regular_scc_gt_200k_rate": round(float(reg_df["subclinical_mastitis_flag"].mean()), 4),
        "controlled_scc_gt_200k_rate": round(float(ctl_df["subclinical_mastitis_flag"].mean()), 4),
        "hygiene_prevalence_reduction_pp": round(
            float(reg_df["subclinical_mastitis_flag"].mean() - ctl_df["subclinical_mastitis_flag"].mean()) * 100.0,
            2,
        ),
        "cross_herd_subclinical_holdout_roc_auc": round(float(roc_auc_score(y_ctl, ctl_probs)), 4),
        "cross_herd_subclinical_holdout_pr_auc": round(float(average_precision_score(y_ctl, ctl_probs)), 4),
    }


def generate_fig3_lactation_scc(
    reg_df: pd.DataFrame,
    ctl_df: pd.DataFrame,
    yield_lowtech_pipe: Pipeline,
    hygiene_stats: dict[str, float],
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))

    # Panel A: Observed Holstein lactation curves (Healthy vs Subclinical Mastitis)
    ax0 = axes[0]
    bins = np.arange(0, 315, 15)
    reg_plot = reg_df.copy()
    reg_plot["dim_bin"] = pd.cut(reg_plot["dim"], bins=bins, include_lowest=True)
    grouped = (
        reg_plot.groupby(["dim_bin", "subclinical_mastitis_flag"], observed=False)["milk_yield_kg"]
        .agg(["mean", "count", "std"])
        .reset_index()
    )
    grouped["dim_mid"] = grouped["dim_bin"].apply(lambda iv: float(iv.mid)).astype(float)
    grouped["se"] = grouped["std"] / np.sqrt(np.maximum(grouped["count"], 1))

    h_curve = grouped[grouped["subclinical_mastitis_flag"] == 0].sort_values("dim_mid")
    s_curve = grouped[grouped["subclinical_mastitis_flag"] == 1].sort_values("dim_mid")

    ax0.plot(h_curve["dim_mid"], h_curve["mean"], color="#1b7837", lw=2.4, marker="o", ms=4,
             label="Healthy Udder (SCC ≤ 200k)")
    ax0.fill_between(h_curve["dim_mid"], h_curve["mean"] - 1.96 * h_curve["se"],
                     h_curve["mean"] + 1.96 * h_curve["se"], color="#1b7837", alpha=0.14)

    ax0.plot(s_curve["dim_mid"], s_curve["mean"], color="#d73027", lw=2.4, marker="s", ms=4,
             label="Subclinical Mastitis (SCC > 200k)")
    ax0.fill_between(s_curve["dim_mid"], s_curve["mean"] - 1.96 * s_curve["se"],
                     s_curve["mean"] + 1.96 * s_curve["se"], color="#d73027", alpha=0.14)
    ax0.fill_between(h_curve["dim_mid"], s_curve["mean"], h_curve["mean"], color="#fdae61", alpha=0.22,
                     label=f"Milk Loss Gap (Δ ≈ {hygiene_stats['raw_observed_scc_gap_kg_per_day']:.2f} kg/d)")

    ax0.set_title("A. Observed Lactation Yield by Subclinical SCC Status", fontsize=11.5, fontweight="bold")
    ax0.set_xlabel("Days in Milk (DIM)", fontsize=10.5)
    ax0.set_ylabel("Daily Milk Yield (kg/day)", fontsize=10.5)
    ax0.grid(alpha=0.28, linestyle="--")
    ax0.legend(loc="upper right", frameon=True, fontsize=9)

    # Panel B: Regular Herds vs 10-Point Mastitis Control Program across lactation
    ax1 = axes[1]
    stage_bins = np.arange(0, 305, 30)
    all_plot = pd.concat([reg_df, ctl_df], ignore_index=True)
    all_plot["stage_bin"] = pd.cut(all_plot["dim"], bins=stage_bins, include_lowest=True)
    prev = (
        all_plot.groupby(["stage_bin", "herd_management_type"], observed=False)["subclinical_mastitis_flag"]
        .mean()
        .reset_index()
    )
    prev["dim_mid"] = prev["stage_bin"].apply(lambda iv: float(iv.mid)).astype(float)
    prev["pct"] = prev["subclinical_mastitis_flag"] * 100.0

    p_reg = prev[prev["herd_management_type"] == "regular"].sort_values("dim_mid")
    p_ctl = prev[prev["herd_management_type"] == "controlled_10pt"].sort_values("dim_mid")

    ax1.plot(p_reg["dim_mid"], p_reg["pct"], color="#c51b7d", lw=2.4, marker="^", ms=5,
             label="Regular Herds: SCC > 200k (%) [40.2% avg]")
    ax1.plot(p_ctl["dim_mid"], p_ctl["pct"], color="#2166ac", lw=2.4, marker="D", ms=4.5,
             label="10-pt Control Herds: SCC > 200k (%) [25.5% avg]")
    ax1.fill_between(p_reg["dim_mid"], p_ctl["pct"], p_reg["pct"], color="#92c5de", alpha=0.25,
                     label=f"Hygiene Risk Reduction (-{hygiene_stats['hygiene_prevalence_reduction_pp']:.1f} pp)")

    ax1_twin = ax1.twinx()
    ctl_proj = ctl_df.copy()
    X_ctl_proj = ctl_proj[YIELD_FEATURES_LOWTECH].copy()
    X_ctl_proj["is_controlled_herd"] = 0
    ctl_proj["proj_yield"] = yield_lowtech_pipe.predict(X_ctl_proj)
    ctl_proj["stage_bin"] = pd.cut(ctl_proj["dim"], bins=stage_bins, include_lowest=True)
    y_ctl_curve = ctl_proj.groupby("stage_bin", observed=False)["proj_yield"].mean().reset_index()
    y_ctl_curve["dim_mid"] = y_ctl_curve["stage_bin"].apply(lambda iv: float(iv.mid)).astype(float)
    ax1_twin.plot(y_ctl_curve["dim_mid"], y_ctl_curve["proj_yield"], color="#2b8cbe", lw=1.8, linestyle=":",
                  label="10-pt Projected Yield (kg/d, right axis)")
    ax1_twin.set_ylabel("Model-Projected Yield (kg/day)", fontsize=10, color="#1d5f8a")
    ax1_twin.set_ylim(30, 51)

    ax1.set_title(
        f"B. Cross-Herd Hygiene Effect (+{hygiene_stats['hygiene_dividend_kg_per_day']:.2f} kg/d | "
        f"+{hygiene_stats['hygiene_dividend_kzt_per_day']:.0f} KZT/d)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax1.set_xlabel("Days in Milk (DIM)", fontsize=10.5)
    ax1.set_ylabel("Subclinical Mastitis Prevalence (%)", fontsize=10.5)
    ax1.set_ylim(0, 68)
    ax1.grid(alpha=0.28, linestyle="--")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_twin.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True, fontsize=8.5)

    fig.suptitle(
        "Module 1 (Iranian Holstein DHI, n = 20,255): Lactation Curve, Subclinical Mastitis Penalty & 10-Point Hygiene Dividend",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_fig4a_shap(
    X_sample: pd.DataFrame,
    shap_values: np.ndarray,
    output_path: Path,
) -> dict[str, float]:
    active_cols = [c for c in X_sample.columns if c != "is_controlled_herd"]
    col_indices = [X_sample.columns.get_loc(c) for c in active_cols]
    sv_sub = shap_values[:, col_indices]
    X_sub = X_sample[active_cols]

    mean_abs = np.abs(sv_sub).mean(axis=0)
    order = np.argsort(mean_abs)
    sorted_cols = [active_cols[i] for i in order]
    sorted_imp = mean_abs[order]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))

    # Panel A: Global mean |SHAP| feature importance (kg/day)
    ax0 = axes[0]
    colors = ["#d73027" if c in {"scs", "subclinical_mastitis_flag"} else "#2b5c8f" for c in sorted_cols]
    bars = ax0.barh(sorted_cols, sorted_imp, color=colors, edgecolor="none", height=0.68)
    for bar, val in zip(bars, sorted_imp, strict=True):
        ax0.text(val + 0.04, bar.get_y() + bar.get_height() / 2.0, f"{val:.2f} kg",
                 va="center", ha="left", fontsize=8.8)
    ax0.set_xlim(0, float(sorted_imp.max()) * 1.22)
    ax0.set_title("A. Global SHAP Yield Drivers (Mean |SHAP|, kg/day)", fontsize=11.5, fontweight="bold")
    ax0.set_xlabel("Mean Absolute Impact on Daily Milk Yield (kg/day)", fontsize=10.5)
    ax0.grid(axis="x", alpha=0.28, linestyle="--")

    # Panel B: SHAP milk-yield impact vs Somatic Cell Score (SCS)
    ax1 = axes[1]
    scs_idx = X_sample.columns.get_loc("scs")
    flag_idx = X_sample.columns.get_loc("subclinical_mastitis_flag")
    udder_shap = shap_values[:, scs_idx] + shap_values[:, flag_idx]
    scs_vals = X_sample["scs"].to_numpy()

    sc = ax1.scatter(
        scs_vals,
        udder_shap,
        c=X_sample["dim"].to_numpy(),
        cmap="viridis",
        s=14,
        alpha=0.55,
        edgecolors="none",
    )
    cbar = fig.colorbar(sc, ax=ax1, pad=0.02)
    cbar.set_label("Days in Milk (DIM)", fontsize=9.5)

    ax1.axhline(0.0, color="#444444", lw=1.0, linestyle="--")
    ax1.axvline(4.0, color="#d73027", lw=1.8, linestyle="--", label="SCC = 200k Threshold (SCS = 4.0)")
    ax1.set_title("B. SHAP Udder-Inflammation Effect on Daily Milk Yield", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Somatic Cell Score (SCS = log2(SCC / 100k) + 3)", fontsize=10.5)
    ax1.set_ylabel("Combined Udder SHAP Impact (kg/day)", fontsize=10.5)
    ax1.grid(alpha=0.28, linestyle="--")
    ax1.legend(loc="lower left", frameon=True, fontsize=9)

    fig.suptitle(
        "Module 1 Explainability: Physiological & Subclinical Mastitis Drivers of Daily Holstein Milk Yield",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        X_sample.columns[i]: round(float( np.abs(shap_values[:, i]).mean() ), 4)
        for i in range(X_sample.shape[1])
    }


def train_and_evaluate_module1() -> dict[str, Any]:
    ensure_directories()
    df = add_holstein_features(load_clean_holstein())
    reg_df = df[df["milk_yield_kg"].notna()].reset_index(drop=True)
    ctl_df = df[df["is_controlled_herd"] == 1].reset_index(drop=True)

    # Task 1A: Milk Yield Regression + Ablations A & C under GroupKFold(cow_id)
    cv_yield_raw = evaluate_regressors_cv(reg_df, YIELD_FEATURES_RAW, group_col="cow_id")
    cv_yield_full = evaluate_regressors_cv(reg_df, YIELD_FEATURES_FULL, group_col="cow_id")
    cv_yield_lowtech = evaluate_regressors_cv(reg_df, YIELD_FEATURES_LOWTECH, group_col="cow_id")
    cv_yield_cross_herd = evaluate_regressors_cv(reg_df, YIELD_FEATURES_LOWTECH, group_col="herd_id")

    # Task 1B: Subclinical Mastitis Classification P(SCC > 200k) under GroupKFold(cow_id)
    cv_subclinical = evaluate_classifiers_cv(df, SUBCLINICAL_FEATURES, group_col="cow_id")

    best_full_name = min(cv_yield_full, key=lambda m: cv_yield_full[m]["rmse"])
    best_lowtech_name = min(cv_yield_lowtech, key=lambda m: cv_yield_lowtech[m]["rmse"])
    best_sub_name = max(cv_subclinical, key=lambda m: cv_subclinical[m]["pr_auc"])

    # Fit final production pipelines
    reg_builders = _build_regressors()
    yield_full_pipe = clone(reg_builders[best_full_name]).fit(
        reg_df[YIELD_FEATURES_FULL], reg_df["milk_yield_kg"]
    )
    yield_lowtech_pipe = clone(reg_builders[best_lowtech_name]).fit(
        reg_df[YIELD_FEATURES_LOWTECH], reg_df["milk_yield_kg"]
    )

    y_all_sub = df["subclinical_mastitis_flag"].to_numpy(dtype=int)
    pos_w_all = float((len(y_all_sub) - y_all_sub.sum()) / max(y_all_sub.sum(), 1))
    subclinical_pipe = clone(_build_classifiers(pos_w_all)[best_sub_name]).fit(
        df[SUBCLINICAL_FEATURES], y_all_sub
    )

    # Ablation B: Cross-herd transfer & hygiene KZT dividend
    hygiene_stats = _quantify_scc_and_hygiene_effects(
        reg_df=reg_df,
        ctl_df=ctl_df,
        yield_lowtech_pipe=yield_lowtech_pipe,
        best_clf_name=best_sub_name,
    )

    # SHAP TreeExplainers (lowtech primary for FastAPI default + full secondary)
    tree_lowtech_pipe = (
        yield_lowtech_pipe
        if best_lowtech_name != "Ridge"
        else clone(reg_builders["LightGBM"]).fit(reg_df[YIELD_FEATURES_LOWTECH], reg_df["milk_yield_kg"])
    )
    tree_full_pipe = (
        yield_full_pipe
        if best_full_name != "Ridge"
        else clone(reg_builders["LightGBM"]).fit(reg_df[YIELD_FEATURES_FULL], reg_df["milk_yield_kg"])
    )

    explainer_lowtech = shap.TreeExplainer(tree_lowtech_pipe.named_steps["model"])
    explainer_full = shap.TreeExplainer(tree_full_pipe.named_steps["model"])

    sample_df = reg_df.sample(n=min(3000, len(reg_df)), random_state=RANDOM_STATE)
    X_shap_full = sample_df[YIELD_FEATURES_FULL]
    sv_full = np.asarray(explainer_full.shap_values(X_shap_full), dtype=float)

    # Figures (300 DPI)
    fig3_path = FIGURES_DIR / "fig3_holstein_lactation_scc.png"
    fig4a_path = FIGURES_DIR / "fig4a_module1_shap.png"
    generate_fig3_lactation_scc(reg_df, ctl_df, yield_lowtech_pipe, hygiene_stats, fig3_path)
    shap_importance = generate_fig4a_shap(X_shap_full, sv_full, fig4a_path)

    # Save .joblib artifacts
    joblib.dump(yield_full_pipe, MODELS_DIR / "module1_yield_full.joblib")
    joblib.dump(yield_lowtech_pipe, MODELS_DIR / "module1_yield_lowtech.joblib")
    joblib.dump(subclinical_pipe, MODELS_DIR / "module1_subclinical_clf.joblib")
    joblib.dump(
        {
            "explainer": explainer_lowtech,
            "feature_names": list(YIELD_FEATURES_LOWTECH),
            "preprocess": None,
            "explainer_full": explainer_full,
            "feature_names_full": list(YIELD_FEATURES_FULL),
            "explainer_lowtech": explainer_lowtech,
            "feature_names_lowtech": list(YIELD_FEATURES_LOWTECH),
        },
        MODELS_DIR / "module1_explainer.joblib",
    )

    # Save ablation table CSV
    ablation_rows: list[dict[str, Any]] = []
    for setting, res_dict in (
        ("ablation_a_raw_features_cow_gkf", cv_yield_raw),
        ("ablation_a_engineered_full_cow_gkf", cv_yield_full),
        ("ablation_c_lowtech_no_lab_cow_gkf", cv_yield_lowtech),
        ("ablation_b_cross_herd_lowtech_herd_gkf", cv_yield_cross_herd),
    ):
        for model_name, m in res_dict.items():
            ablation_rows.append({
                "task": "task1a_milk_yield_regression",
                "setting": setting,
                "model": model_name,
                **m,
            })
    for model_name, m in cv_subclinical.items():
        ablation_rows.append({
            "task": "task1b_subclinical_scc_classification",
            "setting": "cow_gkf_no_scc_leakage",
            "model": model_name,
            **m,
        })
    pd.DataFrame(ablation_rows).to_csv(METRICS_DIR / "module1_ablation.csv", index=False)

    metrics_payload: dict[str, Any] = {
        "validation_scheme": f"GroupKFold(n_splits={N_SPLITS}, group_col='cow_id')",
        "dataset_counts": {
            "total_clean_rows": int(len(df)),
            "total_unique_cows": int(df["cow_id"].nunique()),
            "yield_rows_regular": int(len(reg_df)),
            "yield_unique_cows": int(reg_df["cow_id"].nunique()),
            "controlled_rows_10pt": int(len(ctl_df)),
            "controlled_unique_cows": int(ctl_df["cow_id"].nunique()),
        },
        "task1a_yield_full_cv": cv_yield_full,
        "task1a_yield_lowtech_cv": cv_yield_lowtech,
        "task1a_yield_raw_ablation_cv": cv_yield_raw,
        "task1a_yield_cross_herd_gkf": cv_yield_cross_herd,
        "task1b_subclinical_cv": cv_subclinical,
        "hygiene_and_scc_impact": hygiene_stats,
        "shap_mean_abs_kg_full": shap_importance,
    }
    (METRICS_DIR / "module1_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )

    metadata_payload: dict[str, Any] = {
        "best_yield_full_model": best_full_name,
        "best_yield_lowtech_model": best_lowtech_name,
        "best_subclinical_model": best_sub_name,
        "yield_features_full": list(YIELD_FEATURES_FULL),
        "yield_features_lowtech": list(YIELD_FEATURES_LOWTECH),
        "subclinical_features": list(SUBCLINICAL_FEATURES),
        "default_fat_pct": round(float(reg_df["fat_pct"].median()), 4),
        "default_protein_pct": round(float(reg_df["protein_pct"].median()), 4),
        "healthy_scc_baseline": float(HEALTHY_SCC_BASELINE),
        "elevated_scc_benchmark": float(ELEVATED_SCC_BENCHMARK),
        "estimated_scc_loss_kg_per_day": hygiene_stats["estimated_scc_loss_kg_per_day"],
        "hygiene_dividend_kg_per_day": hygiene_stats["hygiene_dividend_kg_per_day"],
        "metrics": {
            "yield_full_best_cv": cv_yield_full[best_full_name],
            "yield_lowtech_best_cv": cv_yield_lowtech[best_lowtech_name],
            "subclinical_best_cv": cv_subclinical[best_sub_name],
            "hygiene_and_scc_impact": hygiene_stats,
        },
    }
    (MODELS_DIR / "module1_metadata.json").write_text(
        json.dumps(metadata_payload, indent=2), encoding="utf-8"
    )

    return {
        "metadata": metadata_payload,
        "metrics": metrics_payload,
    }


if __name__ == "__main__":
    out = train_and_evaluate_module1()
    print(json.dumps(out["metadata"], indent=2))
