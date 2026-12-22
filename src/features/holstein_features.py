"""Feature engineering and FastAPI inference builder for Module 1 (Holstein)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import MODELS_DIR, SCC_SUBCLINICAL_THRESHOLD

HEALTHY_SCC_BASELINE = 100_000.0
DEFAULT_FAT_PCT = 2.98
DEFAULT_PROTEIN_PCT = 2.90

VALID_HERD_TYPES = {"regular": 0, "controlled_10pt": 1}

YIELD_FEATURES_RAW = [
    "dim",
    "parity",
    "month",
    "fat_pct",
    "protein_pct",
    "scc",
    "is_controlled_herd",
]

YIELD_FEATURES_FULL = [
    "dim",
    "ln_dim",
    "dim_sq",
    "parity",
    "month_sin",
    "month_cos",
    "fat_pct",
    "protein_pct",
    "fat_to_protein_ratio",
    "scs",
    "subclinical_mastitis_flag",
    "is_controlled_herd",
]

YIELD_FEATURES_LOWTECH = [
    "dim",
    "ln_dim",
    "dim_sq",
    "parity",
    "month_sin",
    "month_cos",
    "scs",
    "subclinical_mastitis_flag",
    "is_controlled_herd",
]

SUBCLINICAL_FEATURES = [
    "dim",
    "ln_dim",
    "dim_sq",
    "parity",
    "month_sin",
    "month_cos",
    "is_controlled_herd",
]

FORBIDDEN_SUBCLINICAL_COLS = {"scc", "scs", "subclinical_mastitis_flag"}

GREGORIAN_SEASON_MAP = {
    12: "winter", 1: "winter", 2: "winter",
    3: "spring", 4: "spring", 5: "spring",
    6: "summer", 7: "summer", 8: "summer",
    9: "fall", 10: "fall", 11: "fall",
}


def compute_scs(scc: pd.Series | np.ndarray | float) -> pd.Series | np.ndarray | float:
    clipped = np.clip(scc, 1000.0, None)
    return np.log2(clipped / 100_000.0) + 3.0


def add_holstein_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    if "is_controlled_herd" not in out.columns:
        out["is_controlled_herd"] = (
            out["herd_management_type"].map(VALID_HERD_TYPES).astype("int64")
        )
    else:
        out["is_controlled_herd"] = out["is_controlled_herd"].astype("int64")

    out["dim"] = out["dim"].astype("float64")
    out["parity"] = out["parity"].astype("int64")
    out["month"] = out["month"].astype("int64")

    if "season" not in out.columns:
        out["season"] = out["month"].map(GREGORIAN_SEASON_MAP).astype("string")
    else:
        fallback_season = out["month"].map(GREGORIAN_SEASON_MAP)
        out["season"] = out["season"].fillna(fallback_season).astype("string")

    angle = 2.0 * np.pi * out["month"].astype("float64") / 12.0
    out["month_sin"] = np.sin(angle)
    out["month_cos"] = np.cos(angle)

    out["ln_dim"] = np.log(np.clip(out["dim"], 1.0, None))
    out["dim_sq"] = out["dim"] ** 2

    if "fat_pct" in out.columns and "protein_pct" in out.columns:
        fat = out["fat_pct"].astype("float64")
        prot = out["protein_pct"].astype("float64")
        out["fat_pct"] = fat
        out["protein_pct"] = prot
        out["fat_to_protein_ratio"] = np.where(prot > 0, fat / prot, np.nan)
    else:
        out["fat_to_protein_ratio"] = np.nan

    out["scc"] = out["scc"].astype("float64")
    out["scs"] = compute_scs(out["scc"]).astype("float64")
    out["subclinical_mastitis_flag"] = (
        out["scc"] > SCC_SUBCLINICAL_THRESHOLD
    ).astype("int64")

    return out


def _resolve_defaults(defaults: dict | None, metadata_path: Path | None = None) -> dict[str, float]:
    source = dict(defaults) if defaults else {}
    if not source:
        meta_file = metadata_path or (MODELS_DIR / "module1_metadata.json")
        if meta_file.is_file():
            source = json.loads(meta_file.read_text(encoding="utf-8"))

    return {
        "scc": float(source.get("healthy_scc_baseline", source.get("scc", HEALTHY_SCC_BASELINE))),
        "fat_pct": float(source.get("default_fat_pct", source.get("fat_pct", DEFAULT_FAT_PCT))),
        "protein_pct": float(source.get("default_protein_pct", source.get("protein_pct", DEFAULT_PROTEIN_PCT))),
    }


def build_holstein_inference_row(
    dim: int,
    parity: int,
    month: int,
    herd_management_type: str = "regular",
    scc: float | None = None,
    fat_pct: float | None = None,
    protein_pct: float | None = None,
    defaults: dict | None = None,
) -> dict[str, pd.DataFrame]:
    """Build 1-row feature DataFrames for `yield_full`, `yield_lowtech`, and `subclinical`."""
    if herd_management_type not in VALID_HERD_TYPES:
        raise ValueError(f"Unsupported herd_management_type: {herd_management_type!r}")
    if int(dim) < 1:
        raise ValueError(f"dim must be >= 1, got {dim}")
    if int(parity) < 1:
        raise ValueError(f"parity must be >= 1, got {parity}")
    if not 1 <= int(month) <= 12:
        raise ValueError(f"month must be in 1..12, got {month}")

    resolved = _resolve_defaults(defaults)
    scc_val = resolved["scc"] if scc is None else float(scc)
    fat_val = resolved["fat_pct"] if fat_pct is None else float(fat_pct)
    prot_val = resolved["protein_pct"] if protein_pct is None else float(protein_pct)

    if scc_val <= 0:
        raise ValueError(f"scc must be > 0, got {scc_val}")
    if fat_val <= 0 or prot_val <= 0:
        raise ValueError("fat_pct and protein_pct must be > 0")

    base_row = pd.DataFrame([{
        "dim": float(dim),
        "parity": int(parity),
        "month": int(month),
        "herd_management_type": herd_management_type,
        "is_controlled_herd": VALID_HERD_TYPES[herd_management_type],
        "scc": scc_val,
        "fat_pct": fat_val,
        "protein_pct": prot_val,
    }])
    feat_row = add_holstein_features(base_row)

    return {
        "yield_full": feat_row[YIELD_FEATURES_FULL].copy(),
        "yield_lowtech": feat_row[YIELD_FEATURES_LOWTECH].copy(),
        "subclinical": feat_row[SUBCLINICAL_FEATURES].copy(),
    }


if __name__ == "__main__":
    from src.data.load_holstein import load_clean_holstein

    df_feat = add_holstein_features(load_clean_holstein())
    sample = build_holstein_inference_row(dim=75, parity=2, month=7, herd_management_type="regular")
    print(json.dumps({
        "dataset_shape": list(df_feat.shape),
        "scs_range": [round(float(df_feat["scs"].min()), 3), round(float(df_feat["scs"].max()), 3)],
        "fat_to_protein_median": round(float(df_feat["fat_to_protein_ratio"].median()), 4),
        "inference_keys": list(sample.keys()),
        "yield_full_cols": list(sample["yield_full"].columns),
        "yield_lowtech_cols": list(sample["yield_lowtech"].columns),
        "subclinical_cols": list(sample["subclinical"].columns),
        "subclinical_leakage_overlap": sorted(FORBIDDEN_SUBCLINICAL_COLS.intersection(sample["subclinical"].columns)),
    }, indent=2))
