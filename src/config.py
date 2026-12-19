"""Shared project configuration, paths, biological thresholds, and economic constants."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
FIGURES_DIR = ROOT_DIR / "reports" / "figures"
METRICS_DIR = ROOT_DIR / "reports" / "metrics"

RANDOM_STATE = 42
N_SPLITS = 5

# Biological & Climate Thresholds
SCC_SUBCLINICAL_THRESHOLD = 200_000.0   # cells/mL
HEALTHY_COW_TEMP_C = 38.5               # deg C
THI_MODERATE_THRESHOLD = 68.0
THI_SEVERE_THRESHOLD = 72.0

# Cost-Sensitive Triage Thresholds (Calibrated Probability)
TRIAGE_YELLOW_THRESHOLD = 0.25
TRIAGE_RED_THRESHOLD = 0.60

# Kazakhstan Economic Parameters (Configurable & Transparent)
MILK_PRICE_KZT_PER_KG = 280.0           # Average KZ farm-gate raw milk price (KZT/kg)
CMT_TEST_COST_KZT = 500.0               # California Mastitis Test strip + manual check
VET_TREATMENT_AND_LOSS_KZT = 45_000.0   # Missed clinical mastitis (discarded milk + vet/meds)
UNCOOLED_HEAT_DROP_MIN = 0.025          # 2.5% single-day milk drop (small uncooled barn)
UNCOOLED_HEAT_DROP_MAX = 0.039          # 3.9% single-day milk drop (small uncooled barn)
COOLED_HEAT_DROP = 0.010                # 1.0% single-day milk drop (industrial cooled barn)

# Kazakhstan Dairy Regions (Open-Meteo 2020-2025)
KZ_REGIONS = {
    "shymkent": {
        "label": "Shymkent / Turkistan (South KZ)",
        "lat": 42.3417,
        "lon": 69.5901,
    },
    "almaty": {
        "label": "Almaty Oblast (Southeast KZ)",
        "lat": 43.2389,
        "lon": 76.8897,
    },
    "kostanay": {
        "label": "Kostanay (North KZ)",
        "lat": 53.2198,
        "lon": 63.6354,
    },
}


def ensure_directories() -> None:
    """Create standard project directories if they do not already exist."""
    for path in (
        DATA_RAW_DIR / "holstein",
        DATA_RAW_DIR / "mastitis",
        DATA_PROCESSED_DIR,
        MODELS_DIR,
        FIGURES_DIR,
        METRICS_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)
