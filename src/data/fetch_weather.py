import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

from src.config import (
    COOLED_HEAT_DROP,
    DATA_PROCESSED_DIR,
    FIGURES_DIR,
    KZ_REGIONS,
    METRICS_DIR,
    MILK_PRICE_HOME_RETAIL_KZT,
    MILK_PRICE_KZT_PER_KG,
    THI_MODERATE_THRESHOLD,
    THI_SEVERE_THRESHOLD,
    UNCOOLED_HEAT_DROP_MAX,
    UNCOOLED_HEAT_DROP_MIN,
    ensure_directories,
)

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
START_DATE = "2020-01-01"
END_DATE = "2025-12-31"
REFERENCE_HOLSTEIN_YIELD_KG = 32.0

CLIMATE_DAILY_PATH = DATA_PROCESSED_DIR / "kz_climate_daily.csv"
CLIMATE_SUMMARY_PATH = DATA_PROCESSED_DIR / "kz_climate_summary.csv"
CLIMATE_METRICS_PATH = METRICS_DIR / "module3_climate_summary.json"
CLIMATE_FIGURE_PATH = FIGURES_DIR / "fig5_kz_regional_thi.png"


def calculate_thi(temp_c, rh_pct):
    return (1.8 * temp_c + 32.0) - (0.55 - 0.0055 * rh_pct) * (1.8 * temp_c - 26.0)


def fetch_region_hourly(region_key: str, start_date: str = START_DATE, end_date: str = END_DATE) -> pd.DataFrame:
    meta = KZ_REGIONS[region_key]
    params = {
        "latitude": meta["lat"],
        "longitude": meta["lon"],
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "temperature_2m,relative_humidity_2m",
        "timezone": "Asia/Almaty",
    }
    resp = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=60)
    resp.raise_for_status()
    payload = resp.json()["hourly"]

    df = pd.DataFrame({
        "timestamp": pd.to_datetime(payload["time"]),
        "temp_c": pd.to_numeric(payload["temperature_2m"], errors="coerce"),
        "rh_pct": pd.to_numeric(payload["relative_humidity_2m"], errors="coerce"),
    }).dropna()

    df["thi"] = calculate_thi(df["temp_c"], df["rh_pct"])
    df["date"] = df["timestamp"].dt.date
    df["year"] = df["timestamp"].dt.year
    df["month"] = df["timestamp"].dt.month
    df["region_key"] = region_key
    df["region_label"] = meta["label"]
    return df


def aggregate_daily_climate(hourly_df: pd.DataFrame) -> pd.DataFrame:
    hourly = hourly_df.copy()
    hourly["h_ge_68"] = (hourly["thi"] >= THI_MODERATE_THRESHOLD).astype(int)
    hourly["h_ge_72"] = (hourly["thi"] >= THI_SEVERE_THRESHOLD).astype(int)

    daily = (
        hourly.groupby(["region_key", "region_label", "date", "year", "month"], as_index=False)
        .agg(
            avg_temp_c=("temp_c", "mean"),
            max_temp_c=("temp_c", "max"),
            avg_rh_pct=("rh_pct", "mean"),
            thi_mean=("thi", "mean"),
            thi_max=("thi", "max"),
            hours_thi_ge_68=("h_ge_68", "sum"),
            hours_thi_ge_72=("h_ge_72", "sum"),
        )
    )

    daily["excess_thi_load"] = np.maximum(0.0, daily["thi_max"] - THI_MODERATE_THRESHOLD)
    daily["is_stress_day_68"] = (daily["thi_max"] >= THI_MODERATE_THRESHOLD).astype(int)
    daily["is_severe_day_72"] = (daily["thi_max"] >= THI_SEVERE_THRESHOLD).astype(int)
    daily["is_mean_stress_day_68"] = (daily["thi_mean"] >= THI_MODERATE_THRESHOLD).astype(int)
    daily["is_mean_severe_day_72"] = (daily["thi_mean"] >= THI_SEVERE_THRESHOLD).astype(int)

    num_cols = ["avg_temp_c", "max_temp_c", "avg_rh_pct", "thi_mean", "thi_max", "excess_thi_load"]
    daily[num_cols] = daily[num_cols].round(3)
    return daily


def build_climate_summary(daily_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    per_year_month = (
        daily_df.groupby(["region_key", "region_label", "year", "month"], as_index=False)
        .agg(
            avg_temp_c=("avg_temp_c", "mean"),
            max_temp_c=("max_temp_c", "mean"),
            avg_rh_pct=("avg_rh_pct", "mean"),
            mean_thi=("thi_mean", "mean"),
            peak_thi=("thi_max", "mean"),
            days_thi_ge_68=("is_stress_day_68", "sum"),
            days_thi_ge_72=("is_severe_day_72", "sum"),
            days_mean_thi_ge_68=("is_mean_stress_day_68", "sum"),
            days_mean_thi_ge_72=("is_mean_severe_day_72", "sum"),
            avg_excess_thi_load=("excess_thi_load", "mean"),
            avg_hours_thi_ge_68=("hours_thi_ge_68", "mean"),
            avg_hours_thi_ge_72=("hours_thi_ge_72", "mean"),
        )
    )

    monthly = (
        per_year_month.groupby(["region_key", "region_label", "month"], as_index=False)
        .agg(
            avg_temp_c=("avg_temp_c", "mean"),
            max_temp_c=("max_temp_c", "mean"),
            avg_rh_pct=("avg_rh_pct", "mean"),
            mean_thi=("mean_thi", "mean"),
            peak_thi=("peak_thi", "mean"),
            avg_days_thi_ge_68=("days_thi_ge_68", "mean"),
            avg_days_thi_ge_72=("days_thi_ge_72", "mean"),
            avg_excess_thi_load=("avg_excess_thi_load", "mean"),
            avg_hours_thi_ge_68=("avg_hours_thi_ge_68", "mean"),
            avg_hours_thi_ge_72=("avg_hours_thi_ge_72", "mean"),
        )
    )

    per_year = (
        daily_df.groupby(["region_key", "region_label", "year"], as_index=False)
        .agg(
            avg_temp_c=("avg_temp_c", "mean"),
            max_temp_c=("max_temp_c", "mean"),
            avg_rh_pct=("avg_rh_pct", "mean"),
            mean_thi=("thi_mean", "mean"),
            peak_thi=("thi_max", "mean"),
            days_thi_ge_68=("is_stress_day_68", "sum"),
            days_thi_ge_72=("is_severe_day_72", "sum"),
            days_mean_thi_ge_68=("is_mean_stress_day_68", "sum"),
            days_mean_thi_ge_72=("is_mean_severe_day_72", "sum"),
            avg_excess_thi_load=("excess_thi_load", "mean"),
            avg_hours_thi_ge_68=("hours_thi_ge_68", "mean"),
            avg_hours_thi_ge_72=("hours_thi_ge_72", "mean"),
        )
    )

    annual = (
        per_year.groupby(["region_key", "region_label"], as_index=False)
        .agg(
            avg_temp_c=("avg_temp_c", "mean"),
            max_temp_c=("max_temp_c", "mean"),
            avg_rh_pct=("avg_rh_pct", "mean"),
            mean_thi=("mean_thi", "mean"),
            peak_thi=("peak_thi", "mean"),
            avg_days_thi_ge_68=("days_thi_ge_68", "mean"),
            avg_days_thi_ge_72=("days_thi_ge_72", "mean"),
            avg_excess_thi_load=("avg_excess_thi_load", "mean"),
            avg_hours_thi_ge_68=("avg_hours_thi_ge_68", "mean"),
            avg_hours_thi_ge_72=("avg_hours_thi_ge_72", "mean"),
        )
    )
    annual["month"] = 0

    summary_cols = [
        "region_key",
        "region_label",
        "month",
        "avg_temp_c",
        "max_temp_c",
        "avg_rh_pct",
        "mean_thi",
        "peak_thi",
        "avg_days_thi_ge_68",
        "avg_days_thi_ge_72",
        "avg_excess_thi_load",
        "avg_hours_thi_ge_68",
        "avg_hours_thi_ge_72",
    ]
    summary_df = pd.concat([monthly[summary_cols], annual[summary_cols]], ignore_index=True)
    summary_df = summary_df.sort_values(["region_key", "month"]).reset_index(drop=True)
    summary_df[summary_cols[3:]] = summary_df[summary_cols[3:]].round(2)

    mid_uncooled_drop = 0.5 * (UNCOOLED_HEAT_DROP_MIN + UNCOOLED_HEAT_DROP_MAX)
    metrics_json = {
        "period": f"{START_DATE} to {END_DATE}",
        "reference_holstein_yield_kg_per_day": REFERENCE_HOLSTEIN_YIELD_KG,
        "milk_price_wholesale_kzt_per_kg": MILK_PRICE_KZT_PER_KG,
        "milk_price_home_retail_kzt_per_l": MILK_PRICE_HOME_RETAIL_KZT,
        "regions": {},
    }

    for region_key in KZ_REGIONS:
        r_annual = per_year[per_year["region_key"] == region_key]
        r_summer = daily_df[(daily_df["region_key"] == region_key) & (daily_df["month"].isin([6, 7, 8]))]
        days_68 = float(r_annual["days_thi_ge_68"].mean())
        days_72 = float(r_annual["days_thi_ge_72"].mean())
        mean_days_68 = float(r_annual["days_mean_thi_ge_68"].mean())
        mean_days_72 = float(r_annual["days_mean_thi_ge_72"].mean())

        uncooled_loss_kg_min = days_68 * REFERENCE_HOLSTEIN_YIELD_KG * UNCOOLED_HEAT_DROP_MIN
        uncooled_loss_kg_mid = days_68 * REFERENCE_HOLSTEIN_YIELD_KG * mid_uncooled_drop
        uncooled_loss_kg_max = days_68 * REFERENCE_HOLSTEIN_YIELD_KG * UNCOOLED_HEAT_DROP_MAX
        cooled_loss_kg = days_68 * REFERENCE_HOLSTEIN_YIELD_KG * COOLED_HEAT_DROP

        metrics_json["regions"][region_key] = {
            "region_label": KZ_REGIONS[region_key]["label"],
            "annual_days_peak_thi_ge_68": round(days_68, 2),
            "annual_days_peak_thi_ge_72": round(days_72, 2),
            "annual_days_mean_thi_ge_68": round(mean_days_68, 2),
            "annual_days_mean_thi_ge_72": round(mean_days_72, 2),
            "summer_mean_thi": round(float(r_summer["thi_mean"].mean()), 2),
            "summer_peak_thi": round(float(r_summer["thi_max"].mean()), 2),
            "summer_max_temp_c": round(float(r_summer["max_temp_c"].mean()), 2),
            "summer_hours_per_day_thi_ge_68": round(float(r_summer["hours_thi_ge_68"].mean()), 2),
            "summer_hours_per_day_thi_ge_72": round(float(r_summer["hours_thi_ge_72"].mean()), 2),
            "uncooled_annual_milk_loss_kg_range": [round(uncooled_loss_kg_min, 1), round(uncooled_loss_kg_max, 1)],
            "uncooled_annual_loss_kzt_wholesale": round(uncooled_loss_kg_mid * MILK_PRICE_KZT_PER_KG, 0),
            "uncooled_annual_loss_kzt_retail": round(uncooled_loss_kg_mid * MILK_PRICE_HOME_RETAIL_KZT, 0),
            "cooled_annual_milk_loss_kg": round(cooled_loss_kg, 1),
            "cooled_annual_loss_kzt_retail": round(cooled_loss_kg * MILK_PRICE_HOME_RETAIL_KZT, 0),
            "cooling_annual_savings_kzt_retail": round((uncooled_loss_kg_mid - cooled_loss_kg) * MILK_PRICE_HOME_RETAIL_KZT, 0),
        }

    return summary_df, metrics_json


def plot_regional_thi_profile(summary_df: pd.DataFrame, metrics_json: dict, out_path: Path = CLIMATE_FIGURE_PATH) -> None:
    monthly = summary_df[summary_df["month"] > 0].copy()
    months = np.arange(1, 13)
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    order = ["karnak", "shymkent", "almaty", "kostanay"]
    colors = {
        "karnak": "#7B241C",
        "shymkent": "#E74C3C",
        "almaty": "#E67E22",
        "kostanay": "#2471A3",
    }
    labels = {
        "karnak": "Karnak Village, Turkistan (Case Study)",
        "shymkent": "Shymkent (South KZ)",
        "almaty": "Almaty Oblast (Southeast KZ)",
        "kostanay": "Kostanay (North KZ)",
    }

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.8), dpi=300)

    ax1 = axes[0]
    width = 0.20
    offsets = {"karnak": -1.5 * width, "shymkent": -0.5 * width, "almaty": 0.5 * width, "kostanay": 1.5 * width}

    for key in order:
        sub = monthly[monthly["region_key"] == key].sort_values("month")
        x = months + offsets[key]
        d68 = sub["avg_days_thi_ge_68"].to_numpy()
        d72 = sub["avg_days_thi_ge_72"].to_numpy()

        ax1.bar(x, d68, width=width, color=colors[key], alpha=0.32, edgecolor=colors[key], linewidth=0.6)
        ax1.bar(x, d72, width=width, color=colors[key], alpha=0.92, label=labels[key])

    ax1.set_xticks(months)
    ax1.set_xticklabels(month_labels)
    ax1.set_ylabel("Average Stress Days per Month (2020–2025)")
    ax1.set_xlabel("Month")
    ax1.set_title("A. Heat-Stress Days (Light: THI ≥ 68 | Solid: Severe THI ≥ 72)", fontweight="bold")
    ax1.set_ylim(0, 35)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", frameon=True, fontsize=8.0)

    ax2 = axes[1]
    for key in order:
        sub = monthly[monthly["region_key"] == key].sort_values("month")
        reg_m = metrics_json["regions"][key]
        lbl = f"{labels[key]} ({reg_m['summer_hours_per_day_thi_ge_72']:.1f}h/d ≥72)"
        lw = 2.5 if key == "karnak" else 1.9
        ax2.plot(months, sub["peak_thi"], color=colors[key], marker="o", linewidth=lw, markersize=4.2, label=lbl)
        ax2.plot(months, sub["mean_thi"], color=colors[key], linestyle="--", linewidth=1.2, alpha=0.6)

    ax2.axhline(THI_MODERATE_THRESHOLD, color="#D4AC0D", linestyle=":", linewidth=1.6, label="Moderate Stress (THI = 68)")
    ax2.axhline(THI_SEVERE_THRESHOLD, color="#922B21", linestyle="-.", linewidth=1.6, label="Severe Stress (THI = 72)")

    karnak_m = metrics_json["regions"]["karnak"]
    kost_m = metrics_json["regions"]["kostanay"]
    note = (
        f"Uncooled Holstein Heat Loss (32 L/d @ 500 KZT/L):\n"
        f"• Karnak (South KZ): ~{karnak_m['uncooled_annual_loss_kzt_retail']:,.0f} KZT/yr ({karnak_m['annual_days_mean_thi_ge_72']:.0f} full-day severe d/yr)\n"
        f"• Kostanay (North KZ): ~{kost_m['uncooled_annual_loss_kzt_retail']:,.0f} KZT/yr ({kost_m['annual_days_mean_thi_ge_72']:.0f} full-day severe d/yr)\n"
        f"(Solid = Daily Peak THI, Dashed = Daily Mean THI)"
    )
    ax2.text(
        0.50, 0.03, note,
        transform=ax2.transAxes,
        fontsize=7.6,
        ha="center",
        verticalalignment="bottom",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#FDFEFE", "edgecolor": "#BDC3C7", "alpha": 0.94},
    )

    ax2.set_xticks(months)
    ax2.set_xticklabels(month_labels)
    ax2.set_ylabel("Temperature-Humidity Index (NRC 1971)")
    ax2.set_xlabel("Month")
    ax2.set_ylim(10, 102)
    ax2.set_title("B. Monthly Daily Peak vs. Mean THI Across Dairy Zones", fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="upper left", ncol=1, frameon=True, fontsize=7.5)

    fig.suptitle(
        "Module 3 (Kazakhstan Regional Climate Layer, 2020–2025): Dairy Heat-Stress Exposure",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def run_weather_pipeline(force_refresh: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    ensure_directories()

    if CLIMATE_DAILY_PATH.is_file() and not force_refresh:
        daily_df = pd.read_csv(CLIMATE_DAILY_PATH)
        missing_regions = [k for k in KZ_REGIONS if k not in set(daily_df["region_key"].unique())]
        if missing_regions:
            extra = [aggregate_daily_climate(fetch_region_hourly(key)) for key in missing_regions]
            daily_df = pd.concat([daily_df, *extra], ignore_index=True)
            daily_df.to_csv(CLIMATE_DAILY_PATH, index=False)
    else:
        frames = [aggregate_daily_climate(fetch_region_hourly(key)) for key in KZ_REGIONS]
        daily_df = pd.concat(frames, ignore_index=True)
        daily_df.to_csv(CLIMATE_DAILY_PATH, index=False)

    summary_df, metrics_json = build_climate_summary(daily_df)
    summary_df.to_csv(CLIMATE_SUMMARY_PATH, index=False)
    CLIMATE_METRICS_PATH.write_text(json.dumps(metrics_json, indent=2), encoding="utf-8")
    plot_regional_thi_profile(summary_df, metrics_json, CLIMATE_FIGURE_PATH)
    return daily_df, summary_df, metrics_json


if __name__ == "__main__":
    daily, summary, metrics = run_weather_pipeline(force_refresh=False)
    print(f"Saved {len(daily)} daily rows to {CLIMATE_DAILY_PATH}")
    print(json.dumps(metrics, indent=2))
