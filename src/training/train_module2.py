import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import METRICS_DIR, N_SPLITS, RANDOM_STATE, ROOT_DIR, ensure_directories
from src.data.load_mastitis import load_clean_mastitis
from src.features.mastitis_features import HARDWARE_TIERS, add_mastitis_features

LEAKAGE_AUDIT_PATH = METRICS_DIR / "module2_leakage_audit.csv"
HARDWARE_ABLATION_PATH = METRICS_DIR / "module2_hardware_ablation.csv"


def get_baseline_models() -> dict:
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
    }


def evaluate_cv(X: pd.DataFrame, y: pd.Series, groups: pd.Series, model, split_type: str) -> dict:
    if split_type == "random":
        splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
        splits = list(splitter.split(X, y))
    elif split_type == "group_cow":
        splitter = GroupKFold(n_splits=N_SPLITS)
        splits = list(splitter.split(X, y, groups))
    else:
        raise ValueError(f"Unknown split_type: {split_type}")

    oof_probs = np.zeros(len(y), dtype=float)
    oof_preds = np.zeros(len(y), dtype=int)

    for train_idx, val_idx in splits:
        if split_type == "group_cow":
            train_cows = set(groups.iloc[train_idx])
            val_cows = set(groups.iloc[val_idx])
            assert train_cows.isdisjoint(val_cows)

        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        probs = model.predict_proba(X.iloc[val_idx])[:, 1]
        oof_probs[val_idx] = probs
        oof_preds[val_idx] = (probs >= 0.5).astype(int)

    return {
        "accuracy": round(float(accuracy_score(y, oof_preds)), 4),
        "f1": round(float(f1_score(y, oof_preds)), 4),
        "recall": round(float(recall_score(y, oof_preds)), 4),
        "precision": round(float(precision_score(y, oof_preds)), 4),
        "roc_auc": round(float(roc_auc_score(y, oof_probs)), 4),
        "pr_auc": round(float(average_precision_score(y, oof_probs)), 4),
    }


def log_runs_to_mlflow(results_df: pd.DataFrame, experiment_name: str = "module2_clinical_mastitis") -> None:
    try:
        import mlflow
    except ImportError:
        return

    db_path = (ROOT_DIR / "mlflow.db").as_posix()
    mlflow.set_tracking_uri(f"sqlite:///{db_path}")
    mlflow.set_experiment(experiment_name)

    for _, row in results_df.iterrows():
        run_name = f"{row['tier']}_{row['split_type']}_{row['model']}"
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params({
                "tier": row["tier"],
                "split_type": row["split_type"],
                "model": row["model"],
                "n_features": int(row["n_features"]),
                "stage": "3A_baselines",
            })
            mlflow.log_metrics({
                "accuracy": float(row["accuracy"]),
                "f1": float(row["f1"]),
                "recall": float(row["recall"]),
                "precision": float(row["precision"]),
                "roc_auc": float(row["roc_auc"]),
                "pr_auc": float(row["pr_auc"]),
            })


def run_baseline_experiments(use_mlflow: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    ensure_directories()
    df = add_mastitis_features(load_clean_mastitis())
    y = df["mastitis"]
    groups = df["cow_id"]

    leakage_rows = []
    for tier_name, feat_cols in HARDWARE_TIERS.items():
        X = df[feat_cols]
        for split_type in ("random", "group_cow"):
            for model_name, model in get_baseline_models().items():
                scores = evaluate_cv(X, y, groups, model, split_type)
                leakage_rows.append({
                    "tier": tier_name,
                    "split_type": split_type,
                    "model": model_name,
                    "n_features": len(feat_cols),
                    **scores,
                })

    leakage_df = pd.DataFrame(leakage_rows)
    leakage_df.to_csv(LEAKAGE_AUDIT_PATH, index=False)

    ablation_df = leakage_df[leakage_df["split_type"] == "group_cow"].drop(columns=["split_type"]).reset_index(drop=True)
    ablation_df.to_csv(HARDWARE_ABLATION_PATH, index=False)

    if use_mlflow:
        log_runs_to_mlflow(leakage_df)

    return leakage_df, ablation_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mlflow", action="store_true")
    args = parser.parse_args()

    leakage, ablation = run_baseline_experiments(use_mlflow=args.mlflow)
    print("=== Ablation 1: Cow-Level Leakage Audit (Random vs GroupKFold) ===")
    print(leakage.to_string(index=False))
    print("\n=== Baseline Hardware Tiers (GroupKFold only) ===")
    print(ablation.to_string(index=False))
