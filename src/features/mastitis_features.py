import json

import numpy as np
import pandas as pd

from src.config import HEALTHY_COW_TEMP_C

DATASET_HEALTHY_TEMP_BASELINE = 43.0

IOT_SENSOR_COLS = ["iufl", "eufl", "iufr", "eufr", "iurl", "eurl", "iurr", "eurr"]

# milk_visibility matches class1 100% in raw data and cow_id/day are grouping metadata only
FORBIDDEN_FEATURE_COLS = {
    "cow_id",
    "day",
    "mastitis",
    "milk_visibility",
    "raw_temp",
    "temp_sensor_fault",
}

TIER_3_PRE_SYMPTOM_FEATURES = [
    "is_holstein",
    "months_since_calving",
    "previous_mastitis",
    "temp_deviation",
    "early_postpartum_risk",
]

TIER_2_HOME_FARM_FEATURES = TIER_3_PRE_SYMPTOM_FEATURES + [
    "udder_hardness",
    "pain_swelling",
]

TIER_IOT_ONLY_FEATURES = [
    "is_holstein",
    "months_since_calving",
    "previous_mastitis",
    "early_postpartum_risk",
] + IOT_SENSOR_COLS + ["udder_asymmetry"]

TIER_1_FULL_IOT_FEATURES = TIER_2_HOME_FARM_FEATURES + IOT_SENSOR_COLS + ["udder_asymmetry"]

HARDWARE_TIERS = {
    "tier_1_full_iot": TIER_1_FULL_IOT_FEATURES,
    "tier_2_home_farm": TIER_2_HOME_FARM_FEATURES,
    "tier_3_pre_symptom": TIER_3_PRE_SYMPTOM_FEATURES,
    "tier_iot_only": TIER_IOT_ONLY_FEATURES,
}


def compute_udder_asymmetry(df: pd.DataFrame) -> pd.Series:
    q_fl = 0.5 * (df["iufl"].astype(float) + df["eufl"].astype(float))
    q_fr = 0.5 * (df["iufr"].astype(float) + df["eufr"].astype(float))
    q_rl = 0.5 * (df["iurl"].astype(float) + df["eurl"].astype(float))
    q_rr = 0.5 * (df["iurr"].astype(float) + df["eurr"].astype(float))
    quarters = np.column_stack([q_fl, q_fr, q_rl, q_rr])
    return pd.Series(np.var(quarters, axis=1), index=df.index, dtype="float64")


def add_mastitis_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["is_holstein"] = (out["breed"].astype(str).str.lower() == "holstein").astype("int64")
    out["months_since_calving"] = out["months_since_calving"].astype("float64")
    out["previous_mastitis"] = out["previous_mastitis"].astype("int64")
    out["udder_hardness"] = out["udder_hardness"].astype("int64")
    out["pain_swelling"] = out["pain_swelling"].astype("int64")

    raw_temp = out["raw_temp"].astype("float64")
    out["temp_deviation"] = np.where(
        raw_temp < 35.0,
        0.0,
        raw_temp - DATASET_HEALTHY_TEMP_BASELINE,
    ).astype("float64")

    out["early_postpartum_risk"] = (
        (out["months_since_calving"] <= 2.0) & (out["previous_mastitis"] == 1)
    ).astype("int64")

    if all(c in out.columns for c in IOT_SENSOR_COLS):
        out["udder_asymmetry"] = compute_udder_asymmetry(out)

    return out


def build_mastitis_inference_row(
    breed: str = "Holstein",
    months_since_calving: float = 2.0,
    previous_mastitis: int = 0,
    cow_temp_c: float = HEALTHY_COW_TEMP_C,
    udder_hardness: int = 0,
    pain_swelling: int = 0,
) -> dict[str, pd.DataFrame]:
    if not 35.0 <= float(cow_temp_c) <= 43.0:
        raise ValueError(f"cow_temp_c must be in [35.0, 43.0], got {cow_temp_c}")
    if float(months_since_calving) < 0.0:
        raise ValueError(f"months_since_calving must be >= 0, got {months_since_calving}")

    is_holstein = int(str(breed).strip().lower() == "holstein")
    prev = int(bool(previous_mastitis))
    months = float(months_since_calving)
    temp_dev = round(float(np.clip(float(cow_temp_c) - HEALTHY_COW_TEMP_C, -2.0, 15.0)), 3)
    postpartum = int(months <= 2.0 and prev == 1)

    row = pd.DataFrame([{
        "is_holstein": is_holstein,
        "months_since_calving": months,
        "previous_mastitis": prev,
        "temp_deviation": temp_dev,
        "early_postpartum_risk": postpartum,
        "udder_hardness": int(bool(udder_hardness)),
        "pain_swelling": int(bool(pain_swelling)),
    }])

    return {
        "tier_2_home_farm": row[TIER_2_HOME_FARM_FEATURES].copy(),
        "tier_3_pre_symptom": row[TIER_3_PRE_SYMPTOM_FEATURES].copy(),
    }


if __name__ == "__main__":
    from src.data.load_mastitis import load_clean_mastitis

    feat_df = add_mastitis_features(load_clean_mastitis())
    sample = build_mastitis_inference_row(
        breed="Holstein",
        months_since_calving=2.0,
        previous_mastitis=1,
        cow_temp_c=39.6,
        udder_hardness=1,
        pain_swelling=0,
    )
    overlaps = {
        name: sorted(FORBIDDEN_FEATURE_COLS.intersection(cols))
        for name, cols in HARDWARE_TIERS.items()
    }
    print(json.dumps({
        "dataset_shape": list(feat_df.shape),
        "temp_deviation_range": [float(feat_df["temp_deviation"].min()), float(feat_df["temp_deviation"].max())],
        "udder_asymmetry_median_by_class": feat_df.groupby("mastitis")["udder_asymmetry"].median().round(2).to_dict(),
        "tier_feature_counts": {k: len(v) for k, v in HARDWARE_TIERS.items()},
        "forbidden_overlaps": overlaps,
        "inference_tier2_row": sample["tier_2_home_farm"].to_dict(orient="records")[0],
    }, indent=2))
