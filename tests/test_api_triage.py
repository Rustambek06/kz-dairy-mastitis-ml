import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
from fastapi.testclient import TestClient

from api.main import app
from src.config import DATA_PROCESSED_DIR, METRICS_DIR
from src.decision.triage import (
    classify_mastitis_triage,
    compute_quarter_loss,
    evaluate_climate_readiness,
)


def test_triage_decision_boundaries() -> None:
    g = classify_mastitis_triage(mastitis_prob=0.24, effective_thi=67.9)
    assert g["risk_tier"] == "GREEN"

    y_prob = classify_mastitis_triage(mastitis_prob=0.25, effective_thi=60.0)
    assert y_prob["risk_tier"] == "YELLOW"

    y_heat = classify_mastitis_triage(mastitis_prob=0.05, effective_thi=68.0)
    assert y_heat["risk_tier"] == "YELLOW"

    r = classify_mastitis_triage(mastitis_prob=0.60, effective_thi=55.0)
    assert r["risk_tier"] == "RED"
    assert r["estimated_acute_loss_if_untreated_kzt"] > 0
    assert r["estimated_blind_quarter_lactation_loss_kzt"] > r["estimated_acute_loss_if_untreated_kzt"]


def test_quarter_loss_karnak_case() -> None:
    q4 = compute_quarter_loss(base_yield_kg=32.0, functional_quarters=4, milk_price_kzt=500.0)
    assert q4["adjusted_daily_milk_kg"] == 32.0
    assert q4["quarter_loss_kzt_per_day"] == 0.0

    q3 = compute_quarter_loss(base_yield_kg=32.0, functional_quarters=3, milk_price_kzt=500.0)
    assert q3["adjusted_daily_milk_kg"] == 22.4
    assert q3["quarter_loss_kg_per_day"] == 9.6
    assert q3["quarter_loss_kzt_per_day"] == 4800.0
    assert q3["quarter_loss_kzt_per_lactation"] == 1_464_000.0


def test_climate_readiness_verdicts() -> None:
    summary_df = pd.read_csv(DATA_PROCESSED_DIR / "kz_climate_summary.csv")
    metrics_json = json.loads((METRICS_DIR / "module3_climate_summary.json").read_text(encoding="utf-8"))

    k = evaluate_climate_readiness("karnak", 7, False, summary_df, metrics_json)
    a = evaluate_climate_readiness("almaty", 7, False, summary_df, metrics_json)
    n = evaluate_climate_readiness("kostanay", 7, False, summary_df, metrics_json)
    a_cooled = evaluate_climate_readiness("almaty", 7, True, summary_df, metrics_json)

    assert k["readiness_verdict"] == "HIGH_RISK_FOR_HOLSTEIN"
    assert a["readiness_verdict"] == "UPGRADE_COOLING_FIRST"
    assert n["readiness_verdict"] == "READY"
    assert a_cooled["readiness_verdict"] == "READY"


def test_fastapi_endpoints_end_to_end() -> None:
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        hdata = health.json()
        assert hdata["module1_loaded"] is True
        assert hdata["module2_loaded"] is True
        assert hdata["climate_loaded"] is True

        m_res = client.post("/predict/mastitis", json={
            "region": "karnak",
            "month": 7,
            "breed": "Holstein",
            "months_since_calving": 4.0,
            "previous_mastitis": 1,
            "cow_temp_c": 39.8,
            "udder_hardness": 1,
            "pain_swelling": 0,
            "milk_price_kzt_per_kg": 500.0,
        })
        assert m_res.status_code == 200
        mdata = m_res.json()
        assert mdata["risk_tier"] == "YELLOW"
        assert mdata["model_tier_used"] == "tier_2_home_farm"
        assert len(mdata["top_shap_drivers"]) == 7

        ps_res = client.post("/predict/mastitis", json={
            "region": "kostanay",
            "month": 5,
            "ambient_temp_c": 36.0,
            "ambient_rh_pct": 25.0,
            "cow_temp_c": 38.5,
            "use_presymptom_only": True,
        })
        assert ps_res.status_code == 200
        psdata = ps_res.json()
        assert psdata["model_tier_used"] == "tier_3_pre_symptom"
        assert psdata["thi_source"] == "custom_ambient_input"
        assert psdata["risk_tier"] == "YELLOW"

        y_low = client.post("/predict/yield", json={
            "dim": 120,
            "parity": 3,
            "month": 7,
            "herd_management_type": "regular",
            "functional_quarters": 3,
            "farm_baseline_yield_l": 32.0,
            "milk_price_kzt_per_kg": 500.0,
        })
        assert y_low.status_code == 200
        yl = y_low.json()
        assert yl["model_mode"] == "lowtech"
        assert yl["expected_daily_milk_kg"] == 22.4
        assert yl["quarter_loss_kzt_per_day"] == 4800.0
        assert 0.0 < yl["subclinical_mastitis_probability"] < 1.0

        y_full = client.post("/predict/yield", json={
            "dim": 75,
            "parity": 2,
            "month": 6,
            "herd_management_type": "controlled_10pt",
            "fat_pct": 3.4,
            "protein_pct": 3.1,
            "milk_price_kzt_per_kg": 500.0,
        })
        assert y_full.status_code == 200
        yf = y_full.json()
        assert yf["model_mode"] == "full"
        assert yf["hygiene_upgrade_gain_kg"] == 0.0

        c_res = client.get("/climate/readiness", params={"region": "karnak", "month": 7, "has_cooling": False})
        assert c_res.status_code == 200
        assert c_res.json()["readiness_verdict"] == "HIGH_RISK_FOR_HOLSTEIN"

        bad = client.post("/predict/mastitis", json={"cow_temp_c": 99.0})
        assert bad.status_code == 422
