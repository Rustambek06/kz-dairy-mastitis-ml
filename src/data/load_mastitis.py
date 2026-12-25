import io
import json
import zipfile
from pathlib import Path

import pandas as pd
import requests

from src.config import DATA_PROCESSED_DIR, DATA_RAW_DIR, ensure_directories

MASTITIS_RAW_DIR = DATA_RAW_DIR / "mastitis"
MASTITIS_RAW_FILENAME = "clinical_mastitis_cows_version1.csv"
MASTITIS_CLEAN_PATH = DATA_PROCESSED_DIR / "mastitis_clean.parquet"

MENDELEY_V1_ZIP_URL = "https://data.mendeley.com/public-api/zip/kbvcdw5b4m/download/1"

COLUMN_RENAME_MAP = {
    "Cow_ID": "cow_id",
    "Day": "day",
    "Breed": "breed",
    "Months after giving birth": "months_since_calving",
    "Previous_Mastits_status": "previous_mastitis",
    "IUFL": "iufl",
    "EUFL": "eufl",
    "IUFR": "iufr",
    "EUFR": "eufr",
    "IURL": "iurl",
    "EURL": "eurl",
    "IURR": "iurr",
    "EURR": "eurr",
    "Temperature": "raw_temp",
    "Hardness": "udder_hardness",
    "Pain": "pain_swelling",
    "Milk_visibility": "milk_visibility",
    "class1": "mastitis",
}

BREED_NORMALIZATION = {
    "jersey": "Jersey",
    "hostlene": "Holstein",
    "holstein": "Holstein",
}


def download_mastitis_dataset(raw_dir: Path = MASTITIS_RAW_DIR) -> Path:
    ensure_directories()
    csv_path = raw_dir / MASTITIS_RAW_FILENAME
    if csv_path.is_file() and csv_path.stat().st_size > 0:
        return csv_path

    try:
        resp = requests.get(MENDELEY_V1_ZIP_URL, timeout=60)
        resp.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            for member in zf.namelist():
                if Path(member).name == MASTITIS_RAW_FILENAME:
                    csv_path.write_bytes(zf.read(member))
                    break
    except Exception as exc:
        raise FileNotFoundError(
            "Could not auto-download Mendeley kbvcdw5b4m dataset. Download "
            f"{MASTITIS_RAW_FILENAME} from https://data.mendeley.com/datasets/kbvcdw5b4m/1 into {raw_dir}"
        ) from exc

    if not csv_path.is_file():
        raise FileNotFoundError(f"{MASTITIS_RAW_FILENAME} not found inside downloaded archive.")
    return csv_path


def load_raw_mastitis(raw_dir: Path = MASTITIS_RAW_DIR) -> pd.DataFrame:
    csv_path = download_mastitis_dataset(raw_dir)
    return pd.read_csv(csv_path)


def clean_mastitis_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.rename(columns=COLUMN_RENAME_MAP).copy()

    df["cow_id"] = df["cow_id"].astype(str).str.strip()
    df["day"] = pd.to_numeric(df["day"], errors="raise").astype("int64")
    df["breed"] = (
        df["breed"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(BREED_NORMALIZATION)
        .fillna("Other")
    )

    int_cols = [
        "months_since_calving",
        "previous_mastitis",
        "iufl",
        "eufl",
        "iufr",
        "eufr",
        "iurl",
        "eurl",
        "iurr",
        "eurr",
        "udder_hardness",
        "pain_swelling",
        "milk_visibility",
        "mastitis",
    ]
    for col in int_cols:
        df[col] = pd.to_numeric(df[col], errors="raise").astype("int64")

    df["raw_temp"] = pd.to_numeric(df["raw_temp"], errors="raise").astype("float64")
    df["temp_sensor_fault"] = (df["raw_temp"] < 35.0).astype("int64")
    return df.reset_index(drop=True)


def audit_mastitis_data(df: pd.DataFrame) -> dict:
    cow_label_nunique = df.groupby("cow_id")["mastitis"].nunique()
    milk_match = float((df["milk_visibility"] == df["mastitis"]).mean())
    return {
        "rows": int(len(df)),
        "unique_cows": int(df["cow_id"].nunique()),
        "rows_per_cow": sorted(df.groupby("cow_id").size().unique().tolist()),
        "cows_switching_label": int((cow_label_nunique > 1).sum()),
        "healthy_rows": int((df["mastitis"] == 0).sum()),
        "mastitis_rows": int((df["mastitis"] == 1).sum()),
        "positive_rate": round(float(df["mastitis"].mean()), 4),
        "breed_counts": df["breed"].value_counts().to_dict(),
        "temp_sensor_fault_rows": int(df["temp_sensor_fault"].sum()),
        "milk_visibility_target_match_rate": round(milk_match, 4),
    }


def load_clean_mastitis(force_rebuild: bool = False) -> pd.DataFrame:
    ensure_directories()
    if MASTITIS_CLEAN_PATH.is_file() and not force_rebuild:
        return pd.read_parquet(MASTITIS_CLEAN_PATH)

    raw_df = load_raw_mastitis()
    clean_df = clean_mastitis_data(raw_df)
    clean_df.to_parquet(MASTITIS_CLEAN_PATH, index=False)
    return clean_df


if __name__ == "__main__":
    clean = load_clean_mastitis(force_rebuild=True)
    print(f"Saved {len(clean)} rows to {MASTITIS_CLEAN_PATH}")
    print(json.dumps(audit_mastitis_data(clean), indent=2))
