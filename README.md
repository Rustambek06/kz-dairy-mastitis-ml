# Climate-Aware Mastitis Risk Screening & Milk Productivity Prediction System

A classic tabular Machine Learning System Design project built for **smallholder and family dairy farms in Kazakhstan** operating without automated cooling or industrial IoT barn sensors.

**Motivation:** Grounded in a real smallholder Holstein farming case in **Karnak Village, Turkistan Region (South Kazakhstan)**, where extreme summer heat stress in an uncooled home barn led to recurring clinical mastitis and permanent loss of 1 of 4 udder quarters (dropping daily output from >30 L/day to ~20 L/day — roughly **4,800–5,000 KZT/day** lost at the local **500 KZT/L** home-milk market price).

**Team:**
- **Abdrakhmanov Elmurad** (`24B030966`) — Module 1 (Holstein Productivity & Subclinical SCC)
- **Rustamkhanov Rustambek** (`24B031090`) — Module 2 (Clinical Mastitis & Ablations), Module 3 (KZ Climate Layer), FastAPI Backend, Streamlit Dashboard & Docker

---

## Open End-to-End Walkthrough in Google Colab

- **Full Project Master Notebook (Modules 1–3 + Karnak Case Study):**  
  [Open `05_end_to_end_project_colab.ipynb` in Google Colab](https://colab.research.google.com/github/Rustambek06/kz-dairy-mastitis-ml/blob/main/notebooks/05_end_to_end_project_colab.ipynb)
- **Modular Notebooks:**
  - [01 — Holstein Raw SPSS Data Audit & EDA](https://colab.research.google.com/github/Rustambek06/kz-dairy-mastitis-ml/blob/main/notebooks/01_eda_and_data_audit.ipynb)
  - [02 — Module 1: Holstein Yield Regression, Subclinical SCC & SHAP](https://colab.research.google.com/github/Rustambek06/kz-dairy-mastitis-ml/blob/main/notebooks/02_module1_holstein_yield_scc.ipynb)
  - [03 — Module 2: Clinical Mastitis Leakage Audit, Hardware Ablation & KZT Cost](https://colab.research.google.com/github/Rustambek06/kz-dairy-mastitis-ml/blob/main/notebooks/03_module2_mastitis_ablations.ipynb)
  - [04 — Module 3: Kazakhstan Regional Heat-Stress & Readiness Analysis](https://colab.research.google.com/github/Rustambek06/kz-dairy-mastitis-ml/blob/main/notebooks/04_module3_kz_climate_analysis.ipynb)

---

## System Architecture

Because the Holstein DHI cohort (Module 1) and Clinical Mastitis cohort (Module 2) come from distinct cow populations, they are intentionally **not merged row-by-row**. Each module is trained and validated independently with cow-level `GroupKFold` and combined at the **FastAPI Decision Engine**:

```text
[Mendeley vhds87r252 .sav] ──► Module 1 (LightGBM Yield + LogReg Subclinical SCC) ──┐
[Mendeley kbvcdw5b4m CSV]  ──► Module 2 (Calibrated Zero-IoT Mastitis Screener)   ──┼──► FastAPI (/predict/*, /climate/readiness)
[Open-Meteo 2020–2025 API] ──► Module 3 (NRC 1971 THI Regional Climate Tables)    ──┘            │
                                                                                                 ▼
                                                                                 Streamlit Smallholder Dashboard
                                                                          (Green/Yellow/Red Triage, KZT Loss, SHAP, Readiness)
```

### Operational 3-Tier Decision Logic (Cost-Sensitive Triage)
Missing a clinical mastitis case (~**100,000 KZT** acute milk/vet loss at 500 KZT/L, or up to **~1.5M KZT/lactation** if a quarter becomes permanently blind) costs vastly more than a **500 KZT** California Mastitis Test (CMT) strip:
- **GREEN** (`P < 0.25` and `THI < 68`): Normal milking and feeding schedule.
- **YELLOW** (`0.25 <= P < 0.60` or `THI >= 68`): Preventive alert — run ~500 KZT CMT strip, shift feeding to cooler night hours, add shade/fans/bedding.
- **RED** (`P >= 0.60`): Urgent veterinary & isolation action — isolate milk immediately and contact veterinarian (`100%` precision on out-of-fold validation).

---

## Key Experimental Results

### Module 1 — Holstein Milk Yield & Subclinical Mastitis (`20,255` clean records / `2,862` cows, `GroupKFold(cow_id)`)
| Task / Setting | Best Model | Primary Metrics | Practical Takeaway |
| :--- | :--- | :--- | :--- |
| Daily Milk Yield (Full DHI, 12 feat) | **LightGBM** | RMSE `8.57 kg`, MAE `6.70 kg`, $R^2 = 0.273$ | Engineered Wood's curve + SCS beats raw features across baselines |
| Daily Milk Yield (Low-Tech, no lab Fat/Protein) | **LightGBM** | RMSE `8.77 kg`, MAE `6.87 kg`, $R^2 = 0.239$ | Only `+0.20 kg` RMSE loss without laboratory milk tests |
| Subclinical Mastitis `P(SCC > 200k)` (zero SCC leakage) | **LogisticRegression** | ROC-AUC `0.650`, PR-AUC `0.520`, F1 `0.536` | Flags Parity-3 summer Holsteins at ~50–60% hidden risk |
| 10-Point Hygiene Control vs. Regular Herds | Cross-Herd Audit | `40.2%` → `25.5%` elevated SCC (`-14.7 pp`) | `+0.64 kg/d` hygiene dividend (`+319 KZT/d` @ 500 KZT/L); `-0.95 kg/d` modeled SCC loss |

### Module 2 — Clinical Mastitis Leakage Audit & 3-Tier Hardware Ablation (`6,600` rows / `1,100` cows)
- **Data Audit Catches:** Raw `Milk_visibility` matched the target `class1` on **100.0%** of rows (strictly dropped), and each cow appeared across **6 identical-label days** (within-cow IoT std `~3.5` vs. across-cow std `~50`).
- **Leakage Audit (`Random Split` vs. `GroupKFold(cow_id)`):** Naive random splitting inflated `RandomForest` IoT precision to `1.0000` and pre-symptom PR-AUC by `+1.29 pp` (`0.9941` → `0.9812`).
- **Hardware Ablation (Strict `GroupKFold(cow_id)`):**

| Hardware Tier | Best Model | F1 | Recall | Precision | PR-AUC | Retail Cost / 100 Checks |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `tier_1_full_iot` (16 feat — Industrial Benchmark) | XGBoost / RF | 0.9919 | 0.9892 | 0.9946 | 0.9911 | 18,227 KZT |
| **`tier_2_home_farm` (7 feat — Deployed, Zero IoT)** | **RandomForest** | **0.9891** | **0.9838** | **0.9945** | **0.9915** *(0.9925 cal.)* | **27,318 KZT** |
| **`tier_3_pre_symptom` (5 feat — Temp + History)** | **XGBoost** | **0.9838** | **0.9838** | **0.9838** | **0.9862** | **27,409 KZT** |
| `tier_iot_only` (13 feat — Pure Sensors) | XGBoost / RF | 0.9919 | 0.9892 | 0.9946 | 0.9911 | 18,227 KZT |

Lowering the screening threshold from default `0.50` (`45,455 KZT / 100 checks`) to Yellow `0.25` (`27,318 KZT / 100 checks`) reduces expected smallholder financial loss by **40%**, while Red `0.60` maintains **100% precision**.

### Module 3 — Kazakhstan Regional Climate Exposure (Open-Meteo Hourly, 2020–2025)
| Location | Peak THI ≥ 68 (d/yr) | Peak THI ≥ 72 (d/yr) | Mean THI ≥ 72 (d/yr) | Summer Hrs/d ≥ 72 | Uncooled Loss (32 L/d @ 500 KZT/L) | Cooling Savings/yr |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Karnak Village, Turkistan (Case Study)** | 154.0 | 114.3 | **58.8** | **13.5 hrs** | ~78,848 KZT | ~54,208 KZT |
| **Shymkent (South KZ)** | 156.2 | 117.8 | 42.0 | 11.6 hrs | ~79,957 KZT | ~54,971 KZT |
| **Almaty Oblast (Southeast KZ)** | 121.8 | 83.8 | 18.7 | 7.6 hrs | ~62,379 KZT | ~42,885 KZT |
| **Kostanay (North KZ)** | 83.8 | 48.8 | 8.8 | 4.3 hrs | ~42,923 KZT | ~29,509 KZT |

---

## Quickstart

### Option 1: Local Python (Fastest for Live Demo)
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Terminal 1 — FastAPI Backend (http://127.0.0.1:8000/docs):
uvicorn api.main:app --port 8000

# Terminal 2 — Streamlit Dashboard (http://localhost:8501):
streamlit run app/streamlit_app.py
```

### Option 2: Docker Compose
```bash
docker compose up --build
```
- FastAPI Swagger UI: `http://localhost:8000/docs`
- Streamlit Dashboard: `http://localhost:8501`

### Reproducing Pipelines, Tests & Optional MLflow UI
```bash
# Run full unit & API integration test suite (17 tests):
pytest -v

# Re-run individual training/data pipelines:
python -m src.data.fetch_weather
python -m src.training.train_module1
python -m src.training.train_module2 --mlflow

# View experiment tracking locally (optional):
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

---

## Repository Structure

```text
kz-dairy-mastitis-ml/
├── api/                 # FastAPI service (main.py, schemas.py)
├── app/                 # Streamlit 3-tab smallholder farm dashboard
├── data/
│   ├── raw/             # Open-access Mendeley datasets (vhds87r252, kbvcdw5b4m)
│   └── processed/       # Clean parquets & cached 2020–2025 KZ climate tables
├── models/              # Serialized .joblib pipelines, SHAP explainers & metadata
├── notebooks/           # Reproducible, Colab-ready executed notebooks (01–05)
├── reports/
│   ├── figures/         # 300-DPI publication figures (fig1–fig5)
│   └── metrics/         # Ablation, leakage audit, KZT cost & climate tables
├── src/
│   ├── config.py        # Shared paths, THI/triage thresholds & KZT constants
│   ├── data/            # Dataset loaders & Open-Meteo weather pipeline
│   ├── features/        # Holstein lactation/SCC & low-tech mastitis feature builders
│   ├── training/        # Module 1 & Module 2 training, ablations & SHAP scripts
│   └── decision/        # Cost-sensitive triage, quarter-loss & readiness logic
├── tests/               # 17 unit & FastAPI integration tests
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```
