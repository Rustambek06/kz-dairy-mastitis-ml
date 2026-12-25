import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.config import (
    CMT_TEST_COST_KZT,
    FIGURES_DIR,
    METRICS_DIR,
    MISSED_MASTITIS_ACUTE_KZT,
    MODELS_DIR,
    N_SPLITS,
    RANDOM_STATE,
    ROOT_DIR,
    TRIAGE_RED_THRESHOLD,
    TRIAGE_YELLOW_THRESHOLD,
    VET_TREATMENT_AND_LOSS_KZT,
    ensure_directories,
)
from src.data.load_mastitis import load_clean_mastitis
from src.features.mastitis_features import (
    HARDWARE_TIERS,
    TIER_2_HOME_FARM_FEATURES,
    TIER_3_PRE_SYMPTOM_FEATURES,
    add_mastitis_features,
)

LEAKAGE_AUDIT_PATH = METRICS_DIR / "module2_leakage_audit.csv"
HARDWARE_ABLATION_PATH = METRICS_DIR / "module2_hardware_ablation.csv"
KZT_COST_CURVE_PATH = METRICS_DIR / "module2_kzt_cost_curve.csv"

HOMEFARM_MODEL_PATH = MODELS_DIR / "module2_mastitis_homefarm.joblib"
PRESYMPTOM_MODEL_PATH = MODELS_DIR / "module2_mastitis_presymptom.joblib"
EXPLAINER_PATH = MODELS_DIR / "module2_explainer.joblib"
METADATA_PATH = MODELS_DIR / "module2_metadata.json"

FIG1_LEAKAGE_PATH = FIGURES_DIR / "fig1_leakage_audit.png"
FIG2_ABLATION_PATH = FIGURES_DIR / "fig2_hardware_tier_ablation.png"
FIG4B_SHAP_PATH = FIGURES_DIR / "fig4b_module2_shap.png"


def get_models(scale_pos_weight: float) -> dict:
    return {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
        ]),
        "RandomForest": Pipeline([
            ("clf", RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                min_samples_leaf=3,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ]),
        "XGBoost": Pipeline([
            ("clf", XGBClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ]),
        "LightGBM": Pipeline([
            ("clf", LGBMClassifier(
                n_estimators=200,
                max_depth=6,
                num_leaves=31,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                scale_pos_weight=scale_pos_weight,
                random_state=RANDOM_STATE,
                verbosity=-1,
                n_jobs=-1,
            )),
        ]),
    }


def evaluate_cv(X: pd.DataFrame, y: pd.Series, groups: pd.Series, model, split_type: str) -> tuple[dict, np.ndarray]:
    if split_type == "random":
        splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
        splits = list(splitter.split(X, y))
    elif split_type == "group_cow":
        splitter = GroupKFold(n_splits=N_SPLITS)
        splits = list(splitter.split(X, y, groups))
    else:
        raise ValueError(f"Unknown split_type: {split_type}")

    oof_probs = np.zeros(len(y), dtype=float)
    for train_idx, val_idx in splits:
        if split_type == "group_cow":
            assert set(groups.iloc[train_idx]).isdisjoint(set(groups.iloc[val_idx]))
        est = clone(model)
        est.fit(X.iloc[train_idx], y.iloc[train_idx])
        oof_probs[val_idx] = est.predict_proba(X.iloc[val_idx])[:, 1]

    oof_preds = (oof_probs >= 0.5).astype(int)
    scores = {
        "accuracy": round(float(accuracy_score(y, oof_preds)), 4),
        "f1": round(float(f1_score(y, oof_preds)), 4),
        "recall": round(float(recall_score(y, oof_preds)), 4),
        "precision": round(float(precision_score(y, oof_preds)), 4),
        "roc_auc": round(float(roc_auc_score(y, oof_probs)), 4),
        "pr_auc": round(float(average_precision_score(y, oof_probs)), 4),
        "brier": round(float(brier_score_loss(y, oof_probs)), 5),
    }
    return scores, oof_probs


def compute_oof_calibrated_probs(X: pd.DataFrame, y: pd.Series, groups: pd.Series, base_model) -> np.ndarray:
    outer = GroupKFold(n_splits=N_SPLITS)
    oof_cal = np.zeros(len(y), dtype=float)

    for train_idx, val_idx in outer.split(X, y, groups):
        X_tr, y_tr, g_tr = X.iloc[train_idx], y.iloc[train_idx], groups.iloc[train_idx]
        inner_splits = list(GroupKFold(n_splits=3).split(X_tr, y_tr, g_tr))
        cal = CalibratedClassifierCV(estimator=clone(base_model), method="sigmoid", cv=inner_splits)
        cal.fit(X_tr, y_tr)
        oof_cal[val_idx] = cal.predict_proba(X.iloc[val_idx])[:, 1]

    return oof_cal


def fit_final_calibrated_model(X: pd.DataFrame, y: pd.Series, groups: pd.Series, base_model):
    splits = list(GroupKFold(n_splits=N_SPLITS).split(X, y, groups))
    cal = CalibratedClassifierCV(estimator=clone(base_model), method="sigmoid", cv=splits)
    cal.fit(X, y)
    fitted_base = clone(base_model)
    fitted_base.fit(X, y)
    return cal, fitted_base


def build_kzt_cost_curve(y_true: pd.Series, probs: np.ndarray, tier_name: str) -> pd.DataFrame:
    y_arr = y_true.to_numpy(dtype=int)
    n_samples = len(y_arr)
    rows = []

    for thr in np.round(np.arange(0.05, 0.91, 0.05), 2):
        preds = (probs >= thr).astype(int)
        fp = int(((preds == 1) & (y_arr == 0)).sum())
        fn = int(((preds == 0) & (y_arr == 1)).sum())
        tp = int(((preds == 1) & (y_arr == 1)).sum())
        tn = int(((preds == 0) & (y_arr == 0)).sum())

        total_cost_retail = fp * CMT_TEST_COST_KZT + fn * MISSED_MASTITIS_ACUTE_KZT
        total_cost_wholesale = fp * CMT_TEST_COST_KZT + fn * VET_TREATMENT_AND_LOSS_KZT

        rows.append({
            "tier": tier_name,
            "threshold": float(thr),
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "recall": round(float(recall_score(y_arr, preds, zero_division=0)), 4),
            "precision": round(float(precision_score(y_arr, preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_arr, preds, zero_division=0)), 4),
            "expected_cost_retail_kzt_per_100": round(total_cost_retail / n_samples * 100.0, 1),
            "expected_cost_wholesale_kzt_per_100": round(total_cost_wholesale / n_samples * 100.0, 1),
        })

    return pd.DataFrame(rows)


def extract_positive_shap(shap_vals) -> np.ndarray:
    if isinstance(shap_vals, list):
        return np.asarray(shap_vals[1], dtype=float)
    arr = np.asarray(shap_vals, dtype=float)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


def plot_fig1_leakage_audit(leakage_df: pd.DataFrame, out_path: Path = FIG1_LEAKAGE_PATH) -> None:
    model_order = ["LogisticRegression", "RandomForest", "XGBoost", "LightGBM"]
    tiers_to_plot = [
        ("tier_iot_only", "A. IoT Sensors Only (13 features)"),
        ("tier_3_pre_symptom", "B. Pre-Symptom Low-Tech (5 features)"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=300)
    x = np.arange(len(model_order))
    w = 0.34

    for ax, (tier_key, title) in zip(axes, tiers_to_plot):
        sub = leakage_df[leakage_df["tier"] == tier_key]
        rand_pr = [float(sub[(sub["model"] == m) & (sub["split_type"] == "random")]["pr_auc"].iloc[0]) for m in model_order]
        grp_pr = [float(sub[(sub["model"] == m) & (sub["split_type"] == "group_cow")]["pr_auc"].iloc[0]) for m in model_order]
        rand_f1 = [float(sub[(sub["model"] == m) & (sub["split_type"] == "random")]["f1"].iloc[0]) for m in model_order]
        grp_f1 = [float(sub[(sub["model"] == m) & (sub["split_type"] == "group_cow")]["f1"].iloc[0]) for m in model_order]

        b1 = ax.bar(x - w / 2, rand_pr, width=w, color="#E74C3C", alpha=0.88, label="Naive Random Split (Leaked)")
        b2 = ax.bar(x + w / 2, grp_pr, width=w, color="#1F618D", alpha=0.92, label="Strict GroupKFold(Cow_ID)")

        for bar, f1_val in zip(b1, rand_f1):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.0018, f"{h:.4f}\n(F1 {f1_val:.3f})", ha="center", va="bottom", fontsize=7.3, color="#922B21")
        for bar, f1_val in zip(b2, grp_f1):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.0018, f"{h:.4f}\n(F1 {f1_val:.3f})", ha="center", va="bottom", fontsize=7.3, color="#154360")

        min_val = min(min(rand_pr), min(grp_pr))
        ax.set_ylim(max(0.92, min_val - 0.015), 1.012)
        ax.set_xticks(x)
        ax.set_xticklabels(model_order, fontsize=9)
        ax.set_ylabel("Out-of-Fold PR-AUC (with F1 annotated)")
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(loc="lower right", frameon=True, fontsize=8.5)

    fig.suptitle(
        "Module 2 Leakage Audit (6,600 Rows / 1,100 Cows): Naive Random Split vs. Strict GroupKFold(Cow_ID)",
        fontsize=12.2,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig2_hardware_ablation(
    y_true: pd.Series,
    best_oof_by_tier: dict[str, tuple[str, np.ndarray]],
    cost_df: pd.DataFrame,
    out_path: Path = FIG2_ABLATION_PATH,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.5), dpi=300)

    tier_styles = {
        "tier_1_full_iot": ("Full IoT + Manual (16 feat)", "#1B4F72", "-"),
        "tier_2_home_farm": ("Low-Tech Home-Farm (7 feat — Deployed)", "#27AE60", "-"),
        "tier_iot_only": ("IoT Sensors Only (13 feat)", "#8E44AD", "--"),
        "tier_3_pre_symptom": ("Pre-Symptom Temp + History (5 feat)", "#E67E22", "-."),
    }

    ax1 = axes[0]
    for tier_key, (label, color, ls) in tier_styles.items():
        model_name, probs = best_oof_by_tier[tier_key]
        prec, rec, _ = precision_recall_curve(y_true, probs)
        ap = average_precision_score(y_true, probs)
        lw = 2.6 if tier_key == "tier_2_home_farm" else 1.9
        ax1.plot(rec, prec, color=color, linestyle=ls, linewidth=lw, label=f"{label}\n[{model_name}, PR-AUC={ap:.4f}]")

    ax1.set_xlim(0.75, 1.01)
    ax1.set_ylim(0.75, 1.01)
    ax1.set_xlabel("Mastitis Recall (Sensitivity)")
    ax1.set_ylabel("Precision")
    ax1.set_title("A. 3-Tier Hardware Ablation (GroupKFold Precision–Recall)", fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="lower left", frameon=True, fontsize=7.8)

    ax2 = axes[1]
    hf_cost = cost_df[cost_df["tier"] == "tier_2_home_farm"].sort_values("threshold")
    ps_cost = cost_df[cost_df["tier"] == "tier_3_pre_symptom"].sort_values("threshold")

    ax2.plot(
        hf_cost["threshold"],
        hf_cost["expected_cost_retail_kzt_per_100"] / 1000.0,
        color="#27AE60",
        marker="o",
        linewidth=2.3,
        markersize=4.5,
        label="Home-Farm Tier (500 KZT/L Retail: 100k FN)",
    )
    ax2.plot(
        hf_cost["threshold"],
        hf_cost["expected_cost_wholesale_kzt_per_100"] / 1000.0,
        color="#27AE60",
        linestyle="--",
        linewidth=1.6,
        alpha=0.75,
        label="Home-Farm Tier (280 KZT Wholesale: 45k FN)",
    )
    ax2.plot(
        ps_cost["threshold"],
        ps_cost["expected_cost_retail_kzt_per_100"] / 1000.0,
        color="#E67E22",
        marker="s",
        linewidth=2.0,
        markersize=4.0,
        label="Pre-Symptom Tier (500 KZT/L Retail: 100k FN)",
    )

    ax2.axvline(TRIAGE_YELLOW_THRESHOLD, color="#D4AC0D", linestyle=":", linewidth=2.0, label="Yellow CMT Alert (P = 0.25)")
    ax2.axvline(TRIAGE_RED_THRESHOLD, color="#C0392B", linestyle="-.", linewidth=2.0, label="Red Urgent Alert (P = 0.60)")

    ax2.set_xlabel("Calibrated Probability Threshold")
    ax2.set_ylabel("Expected Financial Cost (Thousand KZT / 100 Checks)")
    ax2.set_title("B. Cost-Sensitive Threshold Curve (CMT 500 KZT vs. Missed Case)", fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="upper left", frameon=True, fontsize=7.8)

    fig.suptitle(
        "Module 2 Hardware-Tier Ablation & Kazakhstan Economic Threshold Optimization",
        fontsize=12.2,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig4b_shap(
    explainer,
    X_homefarm: pd.DataFrame,
    y_true: pd.Series,
    cal_model,
    out_path: Path = FIG4B_SHAP_PATH,
) -> dict[str, float]:
    rng = np.random.default_rng(RANDOM_STATE)
    sample_idx = rng.choice(len(X_homefarm), size=min(1500, len(X_homefarm)), replace=False)
    X_sample = X_homefarm.iloc[sample_idx]
    shap_matrix = extract_positive_shap(explainer.shap_values(X_sample))
    mean_abs = np.mean(np.abs(shap_matrix), axis=0)
    feature_names = list(X_homefarm.columns)

    order = np.argsort(mean_abs)
    sorted_feats = [feature_names[i] for i in order]
    sorted_vals = mean_abs[order]

    pos_mask = (y_true == 1) & (X_homefarm["temp_deviation"] > 0) & (X_homefarm["udder_hardness"] == 1)
    example_pos = X_homefarm[pos_mask].iloc[[0]]
    local_shap = extract_positive_shap(explainer.shap_values(example_pos))[0]
    local_prob = float(cal_model.predict_proba(example_pos)[0, 1])

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.4), dpi=300)

    ax1 = axes[0]
    bar_colors = ["#C0392B" if f in ("temp_deviation", "pain_swelling", "udder_hardness") else "#2E5A88" for f in sorted_feats]
    bars = ax1.barh(sorted_feats, sorted_vals, color=bar_colors, height=0.62)
    max_v = max(float(sorted_vals.max()), 0.05)
    for bar, val in zip(bars, sorted_vals):
        ax1.text(val + 0.025 * max_v, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8.5)
    ax1.set_xlim(0, max_v * 1.24)
    ax1.set_xlabel("Mean |SHAP Value| (Impact on Mastitis Risk)")
    ax1.set_title("A. Global SHAP Drivers (Low-Tech Home-Farm Model)", fontweight="bold")
    ax1.grid(axis="x", linestyle="--", alpha=0.4)

    ax2 = axes[1]
    loc_order = np.argsort(np.abs(local_shap))
    loc_feats = [f"{feature_names[i]} = {example_pos.iloc[0, i]:.1f}" for i in loc_order]
    loc_vals = local_shap[loc_order]
    loc_colors = ["#C0392B" if v > 0 else "#2471A3" for v in loc_vals]

    bars2 = ax2.barh(loc_feats, loc_vals, color=loc_colors, height=0.62)
    ax2.axvline(0.0, color="#2C3E50", linewidth=1.0)
    span = max(abs(float(loc_vals.min())), abs(float(loc_vals.max())), 0.15)
    ax2.set_xlim(-span * 1.32, span * 1.32)
    for bar, val in zip(bars2, loc_vals):
        offset = 0.04 * span if val >= 0 else -0.04 * span
        ha = "left" if val >= 0 else "right"
        ax2.text(val + offset, bar.get_y() + bar.get_height() / 2, f"{val:+.3f}", va="center", ha=ha, fontsize=8.3)
    ax2.set_xlabel("Local SHAP Contribution (Red = Higher Risk, Blue = Lower Risk)")
    ax2.set_title(f"B. Flagged Mastitis Cow (Calibrated P = {local_prob:.2f})", fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.4)

    fig.suptitle(
        "Module 2 Explainability: Low-Tech Clinical Mastitis Screening Drivers (Zero IoT Sensors)",
        fontsize=12.2,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)

    return {feature_names[i]: round(float(mean_abs[i]), 4) for i in reversed(order)}


def log_to_mlflow(leakage_df: pd.DataFrame, metadata: dict) -> None:
    try:
        import mlflow
    except ImportError:
        return

    db_path = (ROOT_DIR / "mlflow.db").as_posix()
    mlflow.set_tracking_uri(f"sqlite:///{db_path}")
    mlflow.set_experiment("module2_clinical_mastitis")

    for _, row in leakage_df.iterrows():
        run_name = f"{row['tier']}_{row['split_type']}_{row['model']}_3B"
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params({
                "tier": row["tier"],
                "split_type": row["split_type"],
                "model": row["model"],
                "n_features": int(row["n_features"]),
                "stage": "3B_full_benchmark",
            })
            mlflow.log_metrics({
                "accuracy": float(row["accuracy"]),
                "f1": float(row["f1"]),
                "recall": float(row["recall"]),
                "precision": float(row["precision"]),
                "roc_auc": float(row["roc_auc"]),
                "pr_auc": float(row["pr_auc"]),
                "brier": float(row["brier"]),
            })

    with mlflow.start_run(run_name="module2_production_summary"):
        mlflow.log_params({
            "best_homefarm_model": metadata["best_homefarm_model"],
            "best_presymptom_model": metadata["best_presymptom_model"],
            "calibration": "sigmoid_groupkfold",
            "triage_yellow": TRIAGE_YELLOW_THRESHOLD,
            "triage_red": TRIAGE_RED_THRESHOLD,
        })
        mlflow.log_metrics({
            "homefarm_brier_raw": metadata["calibration"]["tier_2_home_farm"]["brier_raw"],
            "homefarm_brier_calibrated": metadata["calibration"]["tier_2_home_farm"]["brier_calibrated"],
            "homefarm_opt_cost_retail_per_100": metadata["cost_optimization"]["tier_2_home_farm"]["min_retail_cost_kzt_per_100"],
            "presymptom_opt_cost_retail_per_100": metadata["cost_optimization"]["tier_3_pre_symptom"]["min_retail_cost_kzt_per_100"],
        })
        for fig_path in (FIG1_LEAKAGE_PATH, FIG2_ABLATION_PATH, FIG4B_SHAP_PATH):
            if fig_path.is_file():
                mlflow.log_artifact(str(fig_path), artifact_path="figures")

    m1_ablation_path = METRICS_DIR / "module1_ablation.csv"
    if m1_ablation_path.is_file():
        mlflow.set_experiment("module1_holstein_ablations")
        exp = mlflow.get_experiment_by_name("module1_holstein_ablations")
        existing = mlflow.search_runs(experiment_ids=[exp.experiment_id]) if exp else pd.DataFrame()
        if existing.empty:
            m1_df = pd.read_csv(m1_ablation_path)
            for _, r in m1_df.iterrows():
                with mlflow.start_run(run_name=f"{r['setting']}_{r['model']}"):
                    mlflow.log_params({"task": r["task"], "setting": r["setting"], "model": r["model"]})
                    metrics = {
                        col: float(r[col])
                        for col in ("rmse", "mae", "r2", "roc_auc", "pr_auc", "f1", "recall", "precision")
                        if col in r and pd.notna(r[col])
                    }
                    mlflow.log_metrics(metrics)


def run_module2_pipeline(use_mlflow: bool = False) -> dict:
    ensure_directories()
    df = add_mastitis_features(load_clean_mastitis())
    y = df["mastitis"]
    groups = df["cow_id"]
    scale_pos_weight = float((y == 0).sum() / (y == 1).sum())

    leakage_rows = []
    group_oof_probs: dict[tuple[str, str], np.ndarray] = {}

    for tier_name, feat_cols in HARDWARE_TIERS.items():
        X = df[feat_cols]
        for split_type in ("random", "group_cow"):
            for model_name, model in get_models(scale_pos_weight).items():
                scores, oof_probs = evaluate_cv(X, y, groups, model, split_type)
                leakage_rows.append({
                    "tier": tier_name,
                    "split_type": split_type,
                    "model": model_name,
                    "n_features": len(feat_cols),
                    **scores,
                })
                if split_type == "group_cow":
                    group_oof_probs[(tier_name, model_name)] = oof_probs

    leakage_df = pd.DataFrame(leakage_rows)
    leakage_df.to_csv(LEAKAGE_AUDIT_PATH, index=False)

    ablation_df = (
        leakage_df[leakage_df["split_type"] == "group_cow"]
        .drop(columns=["split_type"])
        .reset_index(drop=True)
    )

    best_by_tier = {}
    best_oof_by_tier = {}
    for tier_name in HARDWARE_TIERS:
        sub = ablation_df[ablation_df["tier"] == tier_name].sort_values(
            ["pr_auc", "recall", "f1"], ascending=False
        )
        best_model_name = str(sub.iloc[0]["model"])
        best_by_tier[tier_name] = best_model_name
        best_oof_by_tier[tier_name] = (best_model_name, group_oof_probs[(tier_name, best_model_name)])

    tree_candidates = ["XGBoost", "LightGBM", "RandomForest"]
    hf_sub = ablation_df[
        (ablation_df["tier"] == "tier_2_home_farm") & (ablation_df["model"].isin(tree_candidates))
    ].sort_values(["pr_auc", "recall", "f1"], ascending=False)
    best_hf_name = str(hf_sub.iloc[0]["model"])

    ps_sub = ablation_df[
        (ablation_df["tier"] == "tier_3_pre_symptom") & (ablation_df["model"].isin(tree_candidates))
    ].sort_values(["pr_auc", "recall", "f1"], ascending=False)
    best_ps_name = str(ps_sub.iloc[0]["model"])

    models_proto = get_models(scale_pos_weight)
    X_hf = df[TIER_2_HOME_FARM_FEATURES]
    X_ps = df[TIER_3_PRE_SYMPTOM_FEATURES]

    oof_hf_raw = group_oof_probs[("tier_2_home_farm", best_hf_name)]
    oof_ps_raw = group_oof_probs[("tier_3_pre_symptom", best_ps_name)]
    oof_hf_cal = compute_oof_calibrated_probs(X_hf, y, groups, models_proto[best_hf_name])
    oof_ps_cal = compute_oof_calibrated_probs(X_ps, y, groups, models_proto[best_ps_name])

    cost_hf = build_kzt_cost_curve(y, oof_hf_cal, "tier_2_home_farm")
    cost_ps = build_kzt_cost_curve(y, oof_ps_cal, "tier_3_pre_symptom")
    cost_df = pd.concat([cost_hf, cost_ps], ignore_index=True)
    cost_df.to_csv(KZT_COST_CURVE_PATH, index=False)

    opt_hf_row = cost_hf.sort_values(["expected_cost_retail_kzt_per_100", "threshold"]).iloc[0]
    opt_ps_row = cost_ps.sort_values(["expected_cost_retail_kzt_per_100", "threshold"]).iloc[0]

    ablation_costs = []
    for _, r in ablation_df.iterrows():
        probs = group_oof_probs[(r["tier"], r["model"])]
        preds = (probs >= 0.5).astype(int)
        fp = int(((preds == 1) & (y.to_numpy() == 0)).sum())
        fn = int(((preds == 0) & (y.to_numpy() == 1)).sum())
        ablation_costs.append(round((fp * CMT_TEST_COST_KZT + fn * MISSED_MASTITIS_ACUTE_KZT) / len(y) * 100.0, 1))
    ablation_df["expected_cost_retail_kzt_per_100"] = ablation_costs
    ablation_df.to_csv(HARDWARE_ABLATION_PATH, index=False)

    cal_hf, base_hf = fit_final_calibrated_model(X_hf, y, groups, models_proto[best_hf_name])
    cal_ps, base_ps = fit_final_calibrated_model(X_ps, y, groups, models_proto[best_ps_name])

    exp_hf = shap.TreeExplainer(base_hf.named_steps["clf"])
    exp_ps = shap.TreeExplainer(base_ps.named_steps["clf"])

    joblib.dump(cal_hf, HOMEFARM_MODEL_PATH)
    joblib.dump(cal_ps, PRESYMPTOM_MODEL_PATH)
    joblib.dump({
        "explainer": exp_hf,
        "feature_names": TIER_2_HOME_FARM_FEATURES,
        "explainer_presymptom": exp_ps,
        "feature_names_presymptom": TIER_3_PRE_SYMPTOM_FEATURES,
    }, EXPLAINER_PATH)

    plot_fig1_leakage_audit(leakage_df, FIG1_LEAKAGE_PATH)
    plot_fig2_hardware_ablation(y, best_oof_by_tier, cost_df, FIG2_ABLATION_PATH)
    shap_importance = plot_fig4b_shap(exp_hf, X_hf, y, cal_hf, FIG4B_SHAP_PATH)

    metadata = {
        "validation_scheme": f"GroupKFold(n_splits={N_SPLITS}, group_col='cow_id')",
        "dataset_rows": int(len(df)),
        "unique_cows": int(groups.nunique()),
        "scale_pos_weight": round(scale_pos_weight, 4),
        "best_homefarm_model": best_hf_name,
        "best_presymptom_model": best_ps_name,
        "best_model_by_tier": best_by_tier,
        "features": {
            "tier_2_home_farm": TIER_2_HOME_FARM_FEATURES,
            "tier_3_pre_symptom": TIER_3_PRE_SYMPTOM_FEATURES,
            "tier_1_full_iot": HARDWARE_TIERS["tier_1_full_iot"],
            "tier_iot_only": HARDWARE_TIERS["tier_iot_only"],
        },
        "calibration": {
            "tier_2_home_farm": {
                "brier_raw": round(float(brier_score_loss(y, oof_hf_raw)), 5),
                "brier_calibrated": round(float(brier_score_loss(y, oof_hf_cal)), 5),
                "pr_auc_calibrated": round(float(average_precision_score(y, oof_hf_cal)), 4),
            },
            "tier_3_pre_symptom": {
                "brier_raw": round(float(brier_score_loss(y, oof_ps_raw)), 5),
                "brier_calibrated": round(float(brier_score_loss(y, oof_ps_cal)), 5),
                "pr_auc_calibrated": round(float(average_precision_score(y, oof_ps_cal)), 4),
            },
        },
        "cost_optimization": {
            "cmt_cost_kzt": CMT_TEST_COST_KZT,
            "missed_acute_retail_kzt": MISSED_MASTITIS_ACUTE_KZT,
            "missed_acute_wholesale_kzt": VET_TREATMENT_AND_LOSS_KZT,
            "triage_yellow_threshold": TRIAGE_YELLOW_THRESHOLD,
            "triage_red_threshold": TRIAGE_RED_THRESHOLD,
            "tier_2_home_farm": {
                "optimal_threshold": float(opt_hf_row["threshold"]),
                "recall_at_opt": float(opt_hf_row["recall"]),
                "precision_at_opt": float(opt_hf_row["precision"]),
                "min_retail_cost_kzt_per_100": float(opt_hf_row["expected_cost_retail_kzt_per_100"]),
                "min_wholesale_cost_kzt_per_100": float(opt_hf_row["expected_cost_wholesale_kzt_per_100"]),
            },
            "tier_3_pre_symptom": {
                "optimal_threshold": float(opt_ps_row["threshold"]),
                "recall_at_opt": float(opt_ps_row["recall"]),
                "precision_at_opt": float(opt_ps_row["precision"]),
                "min_retail_cost_kzt_per_100": float(opt_ps_row["expected_cost_retail_kzt_per_100"]),
                "min_wholesale_cost_kzt_per_100": float(opt_ps_row["expected_cost_wholesale_kzt_per_100"]),
            },
        },
        "shap_mean_abs_homefarm": shap_importance,
    }

    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    if use_mlflow:
        log_to_mlflow(leakage_df, metadata)

    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mlflow", action="store_true")
    args = parser.parse_args()

    meta = run_module2_pipeline(use_mlflow=args.mlflow)
    print(json.dumps(meta, indent=2))
