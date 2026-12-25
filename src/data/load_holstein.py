"""Module 1 data loader and cleaning pipeline for Mendeley vhds87r252 (.sav)."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from src.config import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    SCC_SUBCLINICAL_THRESHOLD,
    ensure_directories,
)

HOLSTEIN_RAW_DIR = DATA_RAW_DIR / "holstein"
HOLSTEIN_CLEAN_PATH = DATA_PROCESSED_DIR / "holstein_clean.parquet"

REGULAR_SAV_FILENAME = "data set for 10 regular herds.sav"
CONTROLLED_SAV_FILENAME = "data set for 2 mastitis controlled herds.sav"

MENDELEY_FILES_API = "https://data.mendeley.com/public-api/datasets/vhds87r252/files"
MENDELEY_ZIP_URL = "https://data.mendeley.com/public-api/zip/vhds87r252/download/2"

SEASON_BY_SH_MONTH = {
    1: "spring", 2: "spring", 3: "spring",
    4: "summer", 5: "summer", 6: "summer",
    7: "fall", 8: "fall", 9: "fall",
    10: "winter", 11: "winter", 12: "winter",
}


def download_holstein_dataset(raw_dir: Path = HOLSTEIN_RAW_DIR) -> dict[str, Path]:
    ensure_directories()
    paths = {
        REGULAR_SAV_FILENAME: raw_dir / REGULAR_SAV_FILENAME,
        CONTROLLED_SAV_FILENAME: raw_dir / CONTROLLED_SAV_FILENAME,
    }
    if all(p.is_file() and p.stat().st_size > 0 for p in paths.values()):
        return paths

    try:
        requests.get(MENDELEY_FILES_API, params={"folder_id": "root", "version": 2}, timeout=30)
        resp = requests.get(MENDELEY_ZIP_URL, timeout=120)
        resp.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            for member in zf.namelist():
                name = Path(member).name
                if name in paths:
                    paths[name].write_bytes(zf.read(member))
    except Exception as exc:
        raise FileNotFoundError(
            "Could not auto-download Mendeley vhds87r252. Download both .sav files manually "
            f"from https://data.mendeley.com/datasets/vhds87r252 into {raw_dir}"
        ) from exc

    return paths


def load_raw_holstein_files(raw_dir: Path = HOLSTEIN_RAW_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    paths = download_holstein_dataset(raw_dir)
    df_reg = pd.read_spss(paths[REGULAR_SAV_FILENAME], convert_categoricals=False)
    df_ctl = pd.read_spss(paths[CONTROLLED_SAV_FILENAME], convert_categoricals=False)
    return df_reg, df_ctl


def _sh_to_gregorian_month(sh_month: pd.Series) -> pd.Series:
    # Solar Hijri month 1 (late Mar-Apr) -> 4 (Apr); month 4 (late Jun-Jul) -> 7 (Jul)
    return (((sh_month.astype(int) + 2) % 12) + 1).astype("int64")


def _estimate_controlled_sh_date(
    par_year: pd.Series, par_month: pd.Series, dim: pd.Series
) -> tuple[pd.Series, pd.Series]:
    m = par_month.astype(int).to_numpy()
    calving_doy = np.where(m <= 6, (m - 1) * 31 + 15, 186 + (m - 7) * 30 + 15)
    elapsed = calving_doy + np.rint(dim.to_numpy(dtype=float)).astype(int) - 1
    rec_doy = np.mod(elapsed - 1, 365) + 1
    sh_month = np.where(rec_doy <= 186, (rec_doy - 1) // 31 + 1, np.minimum(12, 6 + (rec_doy - 187) // 30 + 1))
    sh_year = 1300 + par_year.astype(int).to_numpy() + np.floor_divide(elapsed - 1, 365)
    return pd.Series(sh_month, index=par_month.index, dtype="int64"), pd.Series(sh_year, index=par_year.index, dtype="int64")


def clean_holstein_data(
    df_regular_raw: pd.DataFrame,
    df_controlled_raw: pd.DataFrame,
    deduplicate: bool = True,
) -> pd.DataFrame:
    reg = df_regular_raw[
        (df_regular_raw["parity"] > 0)
        & (df_regular_raw["lactatio"] > 0)
        & (df_regular_raw["milk_yie"] > 0)
        & (df_regular_raw["SCC1000"] > 0)
    ].copy()
    if deduplicate:
        reg = reg.drop_duplicates(
            subset=["herd_cod", "body_cod", "parity", "lactatio", "milk_yie", "fat", "protein", "SCC1000"]
        ).copy()

    reg_h = reg["herd_cod"].astype("int64")
    reg_c = reg["body_cod"].astype("int64")
    reg_sh_m = reg["month_rec2"].astype("int64")

    reg_df = pd.DataFrame({
        "cow_id": "REG_H" + reg_h.astype(str) + "_C" + reg_c.astype(str),
        "herd_id": "REG_H" + reg_h.astype(str),
        "raw_herd_code": reg_h,
        "raw_cow_code": reg_c,
        "herd_management_type": "regular",
        "is_controlled_herd": 0,
        "parity": reg["parity"].astype("int64"),
        "dim": reg["lactatio"].astype("float64"),
        "dim_raw": reg["lactatio"].astype("float64"),
        "dim_is_estimated": 0,
        "test_record_num": reg["record_num"].astype("int64"),
        "sh_recording_year": (1300 + reg["year_rec"].astype("int64")),
        "sh_recording_month": reg_sh_m,
        "month": _sh_to_gregorian_month(reg_sh_m),
        "season": reg_sh_m.map(SEASON_BY_SH_MONTH),
        "milk_yield_kg": reg["milk_yie"].astype("float64"),
        "fat_pct": reg["fat"].astype("float64"),
        "protein_pct": reg["protein"].astype("float64"),
        "scc": reg["SCC1000"].astype("float64"),
    })

    ctl = df_controlled_raw[
        (df_controlled_raw["parity"] > 0)
        & (df_controlled_raw["rec_num"] > 0)
        & (df_controlled_raw["scc_rec1"] > 0)
        & (df_controlled_raw["dimtorec"].isna() | (df_controlled_raw["dimtorec"] > 0))
    ].copy()
    if deduplicate:
        ctl = ctl.drop_duplicates(subset=["herd", "cow", "parity", "rec_num", "scc_rec1"]).copy()

    dim_medians = ctl.dropna(subset=["dimtorec"]).groupby("rec_num")["dimtorec"].median().round()
    ctl_dim = ctl["dimtorec"].fillna(ctl["rec_num"].map(dim_medians)).astype("float64")
    ctl_h = ctl["herd"].astype("int64")
    ctl_c = ctl["cow"].astype("int64")
    ctl_sh_m, ctl_sh_y = _estimate_controlled_sh_date(ctl["par_year"], ctl["par_mont"], ctl_dim)

    ctl_df = pd.DataFrame({
        "cow_id": "CTL_H" + ctl_h.astype(str) + "_C" + ctl_c.astype(str),
        "herd_id": "CTL_H" + ctl_h.astype(str),
        "raw_herd_code": ctl_h,
        "raw_cow_code": ctl_c,
        "herd_management_type": "controlled_10pt",
        "is_controlled_herd": 1,
        "parity": ctl["parity"].astype("int64"),
        "dim": ctl_dim,
        "dim_raw": ctl["dimtorec"].astype("float64"),
        "dim_is_estimated": ctl["dimtorec"].isna().astype("int64"),
        "test_record_num": ctl["rec_num"].astype("int64"),
        "sh_recording_year": ctl_sh_y,
        "sh_recording_month": ctl_sh_m,
        "month": _sh_to_gregorian_month(ctl_sh_m),
        "season": ctl_sh_m.map(SEASON_BY_SH_MONTH),
        "milk_yield_kg": np.nan,
        "fat_pct": np.nan,
        "protein_pct": np.nan,
        "scc": ctl["scc_rec1"].astype("float64") * 1000.0,
    })

    df = pd.concat([reg_df, ctl_df], ignore_index=True)
    for col in ("cow_id", "herd_id", "herd_management_type", "season"):
        df[col] = df[col].astype("string")
    df["subclinical_mastitis_flag"] = (df["scc"] > SCC_SUBCLINICAL_THRESHOLD).astype("int64")
    return df


def build_holstein_clean_dataset(
    raw_dir: Path = HOLSTEIN_RAW_DIR,
    output_path: Path = HOLSTEIN_CLEAN_PATH,
) -> tuple[pd.DataFrame, dict]:
    df_reg_raw, df_ctl_raw = load_raw_holstein_files(raw_dir)
    df_clean = clean_holstein_data(df_reg_raw, df_ctl_raw)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_parquet(output_path, index=False, engine="pyarrow")

    summary = {
        "raw_rows": int(len(df_reg_raw) + len(df_ctl_raw)),
        "clean_rows": int(len(df_clean)),
        "columns": int(df_clean.shape[1]),
        "unique_herds": int(df_clean["herd_id"].nunique()),
        "unique_cows": int(df_clean["cow_id"].nunique()),
        "scc_gt_200k_rate": round(float(df_clean["subclinical_mastitis_flag"].mean()), 4),
        "by_group": {
            mgmt: {
                "rows": int(len(g)),
                "cows": int(g["cow_id"].nunique()),
                "scc_gt_200k_rate": round(float(g["subclinical_mastitis_flag"].mean()), 4),
            }
            for mgmt, g in df_clean.groupby("herd_management_type", sort=False)
        },
    }
    return df_clean, summary


def load_clean_holstein(path: Path = HOLSTEIN_CLEAN_PATH) -> pd.DataFrame:
    if not path.is_file():
        df, _ = build_holstein_clean_dataset(output_path=path)
        return df
    return pd.read_parquet(path, engine="pyarrow")


if __name__ == "__main__":
    _, report = build_holstein_clean_dataset()
    print(json.dumps(report, indent=2))
