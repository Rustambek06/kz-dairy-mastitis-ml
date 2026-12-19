# Climate-Aware Mastitis Risk Screening & Milk Productivity Prediction System

A classic tabular Machine Learning System Design project built for smallholder and family dairy farms in Kazakhstan that operate without automated cooling or industrial IoT barn sensors.

**Team:**
- Abdrakhmanov Elmurad (`24B030966`)
- Rustamkhanov Rustambek (`24B031090`)

## System Overview

The system combines three independent domain modules behind a unified FastAPI inference backend and a lightweight Streamlit farmer dashboard:

1. **Module 1 — Holstein Milk Yield & Subclinical Mastitis (`vhds87r252`):** Daily milk yield regression (kg/day), subclinical mastitis risk screening (`SCC > 200,000 cells/mL`), Wood's lactation curve engineering, and cross-herd hygiene dividend analysis.
2. **Module 2 — Clinical Mastitis Early Detection (`kbvcdw5b4m/2`):** Cow-level leakage audit (`GroupKFold(Cow_ID)` vs. naive random split), 3-tier hardware ablation (Full IoT vs. Low-Tech Home-Farm vs. Pre-Symptom), probability calibration, cost-sensitive thresholding (KZT), and SHAP explainability.
3. **Module 3 — Kazakhstan Regional Climate Layer (Open-Meteo 2020–2025):** NRC (1971) Temperature-Humidity Index (THI) heat-stress profiling across Shymkent/Turkistan (South KZ), Almaty Oblast, and Kostanay (North KZ) with uncooled barn readiness assessment.

## Setup

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Project Structure

```text
kz-dairy-mastitis-ml/
├── src/
│   ├── config.py        # Shared paths, biological/THI thresholds & KZT economic parameters
│   ├── data/            # Dataset loaders & Open-Meteo weather fetcher
│   ├── features/        # Lactation, SCC & low-tech mastitis feature builders
│   ├── training/        # Model training, leakage audit & ablation scripts
│   └── decision/        # Cost-sensitive Green/Yellow/Red triage & readiness engine
├── api/                 # FastAPI REST backend & Pydantic schemas
├── app/                 # Streamlit smallholder farm dashboard
├── notebooks/           # Reproducible EDA, modeling & climate analysis notebooks
├── models/              # Serialized .joblib pipelines, SHAP explainers & metadata
├── reports/             # Generated figures (300 DPI) & evaluation metrics
└── tests/               # Unit and API integration tests
```
