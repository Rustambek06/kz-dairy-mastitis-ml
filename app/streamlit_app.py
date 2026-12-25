import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import (
    FIGURES_DIR,
    KZ_REGIONS,
    METRICS_DIR,
    MILK_PRICE_HOME_RETAIL_KZT,
    MILK_PRICE_KZT_PER_KG,
)

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

MONTH_NAMES = {
    1: "January", 2: "February", 3: "March", 4: "April",
    5: "May", 6: "June", 7: "July", 8: "August",
    9: "September", 10: "October", 11: "November", 12: "December",
}

PRESETS = {
    "karnak": {
        "region": "karnak",
        "month": 7,
        "breed": "Holstein",
        "parity": 3,
        "dim": 120,
        "months_since_calving": 4.0,
        "previous_mastitis": 1,
        "cow_temp_c": 39.8,
        "udder_hardness": 1,
        "pain_swelling": 0,
        "functional_quarters": 3,
        "use_farm_baseline": True,
        "farm_baseline_yield_l": 32.0,
        "milk_price": float(MILK_PRICE_HOME_RETAIL_KZT),
        "has_cooling": False,
        "herd_type": "regular",
    },
    "urgent_red": {
        "region": "shymkent",
        "month": 7,
        "breed": "Holstein",
        "parity": 3,
        "dim": 75,
        "months_since_calving": 2.0,
        "previous_mastitis": 1,
        "cow_temp_c": 40.3,
        "udder_hardness": 1,
        "pain_swelling": 1,
        "functional_quarters": 4,
        "use_farm_baseline": True,
        "farm_baseline_yield_l": 32.0,
        "milk_price": float(MILK_PRICE_HOME_RETAIL_KZT),
        "has_cooling": False,
        "herd_type": "regular",
    },
    "healthy_kostanay": {
        "region": "kostanay",
        "month": 5,
        "breed": "Holstein",
        "parity": 2,
        "dim": 90,
        "months_since_calving": 3.0,
        "previous_mastitis": 0,
        "cow_temp_c": 38.5,
        "udder_hardness": 0,
        "pain_swelling": 0,
        "functional_quarters": 4,
        "use_farm_baseline": False,
        "farm_baseline_yield_l": 32.0,
        "milk_price": float(MILK_PRICE_HOME_RETAIL_KZT),
        "has_cooling": False,
        "herd_type": "controlled_10pt",
    },
}


def init_state() -> None:
    defaults = PRESETS["karnak"]
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def apply_preset(name: str) -> None:
    for key, val in PRESETS[name].items():
        st.session_state[key] = val


def check_api_health() -> dict | None:
    try:
        r = requests.get(f"{API_BASE_URL}/health", timeout=3)
        if r.ok:
            return r.json()
    except Exception:
        return None
    return None


def plot_shap_bars(drivers: list[dict], title: str, positive_is_bad: bool = True):
    ordered = list(reversed(drivers))
    labels = [f"{d['feature']} ({d['value']:.2f})" for d in ordered]
    vals = [float(d["shap_value"]) for d in ordered]

    if positive_is_bad:
        colors = ["#C0392B" if v > 0 else "#2471A3" for v in vals]
    else:
        colors = ["#27AE60" if v > 0 else "#C0392B" for v in vals]

    fig, ax = plt.subplots(figsize=(6.0, 3.6), dpi=160)
    bars = ax.barh(labels, vals, color=colors, height=0.6)
    ax.axvline(0.0, color="#2C3E50", linewidth=1.0)
    span = max(max((abs(v) for v in vals), default=0.1), 0.05)
    ax.set_xlim(-span * 1.32, span * 1.32)
    for bar, val in zip(bars, vals):
        offset = 0.04 * span if val >= 0 else -0.04 * span
        ha = "left" if val >= 0 else "right"
        ax.text(val + offset, bar.get_y() + bar.get_height() / 2, f"{val:+.3f}", va="center", ha=ha, fontsize=8)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    return fig


def render_triage_banner(tier: str, summary: str, prob: float, thi: float) -> None:
    styles = {
        "RED": ("#FADBD8", "#922B21", "RED — URGENT VETERINARY & ISOLATION ACTION"),
        "YELLOW": ("#FCF3CF", "#9A7D0A", "YELLOW — PREVENTIVE ALERT (CMT & COOLING)"),
        "GREEN": ("#D4EFDF", "#1E8449", "GREEN — NORMAL MONITORING"),
    }
    bg, fg, heading = styles[tier]
    st.markdown(
        f"""
        <div style="background-color:{bg}; border-left:6px solid {fg}; padding:14px 18px; border-radius:6px; margin-bottom:14px;">
            <div style="color:{fg}; font-weight:700; font-size:1.05rem;">{heading}</div>
            <div style="color:#1C2833; margin-top:6px;">{summary}</div>
            <div style="color:#566573; font-size:0.88rem; margin-top:4px;">
                Clinical Mastitis Risk: <b>{prob:.1%}</b> &nbsp;|&nbsp; Effective THI: <b>{thi:.1f}</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_readiness_banner(verdict: str, explanation: str) -> None:
    styles = {
        "HIGH_RISK_FOR_HOLSTEIN": ("#FADBD8", "#922B21", "HIGH RISK FOR HOLSTEIN (UNCOOLED BARN)"),
        "UPGRADE_COOLING_FIRST": ("#FCF3CF", "#9A7D0A", "UPGRADE COOLING & VENTILATION FIRST"),
        "READY": ("#D4EFDF", "#1E8449", "READY FOR HOLSTEIN DAIRY OPERATION"),
    }
    bg, fg, heading = styles[verdict]
    st.markdown(
        f"""
        <div style="background-color:{bg}; border-left:6px solid {fg}; padding:14px 18px; border-radius:6px; margin-bottom:14px;">
            <div style="color:{fg}; font-weight:700; font-size:1.05rem;">{heading}</div>
            <div style="color:#1C2833; margin-top:6px;">{explanation}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.set_page_config(
    page_title="KZ Smallholder Dairy ML Decision Support",
    layout="wide",
)
init_state()

st.title("Climate-Aware Mastitis Risk & Holstein Milk Productivity System")
st.caption("Low-Tech Decision Support for Smallholder Dairy Farms in Kazakhstan — Zero IoT Sensors Required")

with st.sidebar:
    st.subheader("Backend Status")
    health = check_api_health()
    if health:
        st.success("FastAPI Connected")
        st.caption(
            f"M1 Yield: {'OK' if health['module1_loaded'] else 'OFF'} | "
            f"M2 Mastitis: {'OK' if health['module2_loaded'] else 'OFF'} | "
            f"M3 Climate: {'OK' if health['climate_loaded'] else 'OFF'}"
        )
    else:
        st.error("FastAPI Offline")
        st.code("uvicorn api.main:app --port 8000", language="bash")

    st.divider()
    st.subheader("Quick Demo Presets")
    if st.button("Karnak Farm Case (Parity 3, 3Q, 500 KZT)", use_container_width=True):
        apply_preset("karnak")
        st.rerun()
    if st.button("Urgent Clinical Mastitis (RED)", use_container_width=True):
        apply_preset("urgent_red")
        st.rerun()
    if st.button("Healthy Kostanay Cow (GREEN)", use_container_width=True):
        apply_preset("healthy_kostanay")
        st.rerun()

    st.divider()
    st.subheader("Kazakhstan Milk Price")
    price_preset = st.radio(
        "Pricing benchmark",
        options=["Home-Farm Market (500 KZT/L)", "Wholesale Farm-Gate (280 KZT/kg)", "Custom"],
        index=0,
    )
    if price_preset.startswith("Home-Farm"):
        st.session_state["milk_price"] = float(MILK_PRICE_HOME_RETAIL_KZT)
    elif price_preset.startswith("Wholesale"):
        st.session_state["milk_price"] = float(MILK_PRICE_KZT_PER_KG)
    else:
        st.session_state["milk_price"] = st.number_input(
            "Custom milk price (KZT/L)",
            min_value=100.0,
            max_value=1500.0,
            value=float(st.session_state["milk_price"]),
            step=10.0,
        )

tab1, tab2, tab3 = st.tabs([
    "Daily Cow Triage & Milk Loss",
    "Kazakhstan Regional Readiness",
    "ML Evidence & Ablations",
])

with tab1:
    c_left, c_right = st.columns([1.05, 1.35], gap="large")

    with c_left:
        st.subheader("Low-Tech Barn Check Inputs")
        r_keys = list(KZ_REGIONS.keys())
        region = st.selectbox(
            "Kazakhstan Location",
            options=r_keys,
            index=r_keys.index(st.session_state["region"]),
            format_func=lambda k: KZ_REGIONS[k]["label"],
        )
        month = st.selectbox(
            "Calendar Month",
            options=list(MONTH_NAMES.keys()),
            index=int(st.session_state["month"]) - 1,
            format_func=lambda m: MONTH_NAMES[m],
        )

        col_a, col_b = st.columns(2)
        with col_a:
            breed = st.selectbox("Breed", ["Holstein", "Jersey", "Other"], index=0 if st.session_state["breed"] == "Holstein" else 1)
            cow_temp_c = st.number_input(
                "Cow Rectal Temp (°C)",
                min_value=35.0,
                max_value=43.0,
                value=float(st.session_state["cow_temp_c"]),
                step=0.1,
            )
            months_since_calving = st.number_input(
                "Months Since Calving",
                min_value=0.0,
                max_value=24.0,
                value=float(st.session_state["months_since_calving"]),
                step=0.5,
            )
            previous_mastitis = int(st.checkbox("Previous Mastitis History", value=bool(st.session_state["previous_mastitis"])))
        with col_b:
            parity = st.number_input("Parity (Calving #)", min_value=1, max_value=15, value=int(st.session_state["parity"]), step=1)
            dim = st.number_input("Days in Milk (DIM)", min_value=1, max_value=600, value=int(st.session_state["dim"]), step=5)
            functional_quarters = st.selectbox("Functional Udder Quarters", [4, 3, 2, 1], index=[4, 3, 2, 1].index(int(st.session_state["functional_quarters"])))
            herd_type = st.selectbox(
                "Barn Hygiene Program",
                options=["regular", "controlled_10pt"],
                index=0 if st.session_state["herd_type"] == "regular" else 1,
                format_func=lambda h: "Regular Home Barn" if h == "regular" else "10-Point Mastitis Control",
            )

        st.markdown("**Manual Udder Palpation (Zero Electronics)**")
        m_c1, m_c2, m_c3 = st.columns(3)
        udder_hardness = int(m_c1.checkbox("Udder Hardness", value=bool(st.session_state["udder_hardness"])))
        pain_swelling = int(m_c2.checkbox("Pain / Swelling", value=bool(st.session_state["pain_swelling"])))
        use_presymptom = m_c3.checkbox("Pre-Symptom Only", value=False)

        with st.expander("Optional: Custom Weather, Farm Baseline & Lab DHI"):
            use_custom_weather = st.checkbox("Override with today's barn Temp & Humidity", value=False)
            ambient_temp = st.number_input("Ambient Temp (°C)", min_value=-30.0, max_value=50.0, value=35.0, step=1.0) if use_custom_weather else None
            ambient_rh = st.number_input("Relative Humidity (%)", min_value=5.0, max_value=100.0, value=30.0, step=5.0) if use_custom_weather else None

            use_farm_base = st.checkbox(
                "Calibrate to your home-farm healthy baseline yield (L/day)",
                value=bool(st.session_state["use_farm_baseline"]),
            )
            farm_base = (
                st.number_input("Healthy 4-Quarter Farm Yield (L/day)", min_value=10.0, max_value=60.0, value=float(st.session_state["farm_baseline_yield_l"]), step=1.0)
                if use_farm_base
                else None
            )

            suspected_scc = st.checkbox("Suspected Subclinical Mastitis (SCC > 200k)", value=False)
            use_lab_dhi = st.checkbox("Enter Lab DHI Milk Fat % & Protein %", value=False)
            fat_pct = st.number_input("Fat (%)", min_value=1.5, max_value=7.0, value=3.2, step=0.1) if use_lab_dhi else None
            protein_pct = st.number_input("Protein (%)", min_value=1.5, max_value=6.0, value=3.0, step=0.1) if use_lab_dhi else None

        run_btn = st.button("Run Cow Risk & Milk Assessment", type="primary", use_container_width=True)

    with c_right:
        st.subheader("Decision Engine Output")
        if not health:
            st.warning("Start the FastAPI backend (`uvicorn api.main:app --port 8000`) to run live predictions.")
        else:
            milk_price = float(st.session_state["milk_price"])
            yield_payload = {
                "dim": int(dim),
                "parity": int(parity),
                "month": int(month),
                "herd_management_type": herd_type,
                "suspected_subclinical_scc": suspected_scc,
                "fat_pct": fat_pct,
                "protein_pct": protein_pct,
                "functional_quarters": int(functional_quarters),
                "farm_baseline_yield_l": farm_base,
                "milk_price_kzt_per_kg": milk_price,
            }
            try:
                y_resp = requests.post(f"{API_BASE_URL}/predict/yield", json=yield_payload, timeout=10)
                y_resp.raise_for_status()
                y_data = y_resp.json()

                m_payload = {
                    "region": region,
                    "month": int(month),
                    "ambient_temp_c": ambient_temp,
                    "ambient_rh_pct": ambient_rh,
                    "breed": breed,
                    "months_since_calving": float(months_since_calving),
                    "previous_mastitis": previous_mastitis,
                    "cow_temp_c": float(cow_temp_c),
                    "udder_hardness": udder_hardness,
                    "pain_swelling": pain_swelling,
                    "use_presymptom_only": use_presymptom,
                    "expected_daily_milk_kg": float(y_data["expected_daily_milk_kg"]),
                    "milk_price_kzt_per_kg": milk_price,
                }
                m_resp = requests.post(f"{API_BASE_URL}/predict/mastitis", json=m_payload, timeout=10)
                m_resp.raise_for_status()
                m_data = m_resp.json()

                render_triage_banner(
                    m_data["risk_tier"],
                    m_data["triage_summary"],
                    m_data["mastitis_probability"],
                    m_data["effective_thi"],
                )

                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Clinical Mastitis Risk", f"{m_data['mastitis_probability']:.1%}", m_data["model_tier_used"])
                k2.metric(
                    f"Expected Yield ({y_data['functional_quarters']}Q)",
                    f"{y_data['expected_daily_milk_kg']:.1f} L/d",
                    f"{y_data['expected_daily_revenue_kzt']:,.0f} KZT/d",
                )
                k3.metric("Subclinical SCC Risk", f"{y_data['subclinical_mastitis_probability']:.1%}", f"SCC loss: {y_data['estimated_scc_loss_kzt']:,.0f} KZT/d")
                k4.metric("Acute Untreated Risk", f"{m_data['estimated_acute_loss_if_untreated_kzt']:,.0f} KZT", "vs. 500 KZT CMT")

                if y_data["quarter_loss_kg_per_day"] > 0:
                    st.error(
                        f"**Permanent Damaged-Quarter Impact ({y_data['functional_quarters']}/4 functional quarters):** "
                        f"Losing **{y_data['quarter_loss_kg_per_day']:.1f} L/day** "
                        f"(**{y_data['quarter_loss_kzt_per_day']:,.0f} KZT/day** ≈ "
                        f"**{y_data['quarter_loss_kzt_per_lactation']:,.0f} KZT per 305-day lactation**)."
                    )

                if y_data["hygiene_upgrade_gain_kg"] > 0:
                    st.info(
                        f"Adopting a structured 10-point mastitis hygiene routine recovers an estimated "
                        f"**+{y_data['hygiene_upgrade_gain_kg']:.2f} kg/day** "
                        f"(**+{y_data['hygiene_upgrade_gain_kzt']:,.0f} KZT/day** at {milk_price:.0f} KZT/L) "
                        f"| Commercial DHI reference: {y_data['commercial_dhi_predicted_kg']:.1f} kg/day."
                    )

                st.markdown("**Recommended Farm Actions**")
                for action in m_data["recommended_actions"]:
                    st.markdown(f"- {action}")

                s1, s2 = st.columns(2)
                with s1:
                    st.pyplot(plot_shap_bars(m_data["top_shap_drivers"], "Mastitis Risk SHAP Drivers", positive_is_bad=True))
                with s2:
                    st.pyplot(plot_shap_bars(y_data["top_shap_drivers"], f"Milk Yield SHAP Drivers ({y_data['model_mode']})", positive_is_bad=False))
            except Exception as exc:
                st.error(f"API request failed: {exc}")

with tab2:
    st.subheader("Kazakhstan Regional Holstein Facility Readiness (Open-Meteo 2020–2025)")
    rc1, rc2, rc3, rc4 = st.columns(4)
    r_keys = list(KZ_REGIONS.keys())
    reg_sel = rc1.selectbox(
        "Region",
        options=r_keys,
        index=r_keys.index(st.session_state["region"]),
        format_func=lambda k: KZ_REGIONS[k]["label"],
        key="tab2_region",
    )
    mon_sel = rc2.selectbox(
        "Target Month",
        options=list(MONTH_NAMES.keys()),
        index=6,
        format_func=lambda m: MONTH_NAMES[m],
        key="tab2_month",
    )
    has_cooling = rc3.checkbox("Barn Has Active Fans / Misting Cooling", value=bool(st.session_state["has_cooling"]))
    ref_yield = rc4.number_input("Reference Yield (L/day)", min_value=15.0, max_value=55.0, value=32.0, step=1.0)

    if health:
        try:
            c_resp = requests.get(
                f"{API_BASE_URL}/climate/readiness",
                params={
                    "region": reg_sel,
                    "month": int(mon_sel),
                    "has_cooling": has_cooling,
                    "expected_daily_milk_kg": float(ref_yield),
                    "milk_price_kzt_per_kg": float(st.session_state["milk_price"]),
                },
                timeout=10,
            )
            c_resp.raise_for_status()
            cdata = c_resp.json()

            render_readiness_banner(cdata["readiness_verdict"], cdata["verdict_explanation"])

            m1, m2, m3, m4 = st.columns(4)
            m1.metric(f"{MONTH_NAMES[mon_sel]} Peak THI", f"{cdata['month_peak_thi']:.1f}", f"Mean THI: {cdata['month_mean_thi']:.1f}")
            m2.metric("Severe Days/Yr (Peak ≥ 72)", f"{cdata['annual_days_thi_ge_72']:.0f} d/yr", f"Full-day ≥ 72: {cdata['annual_days_mean_thi_ge_72']:.0f} d/yr")
            m3.metric("Summer Hrs/Day ≥ 72", f"{cdata['summer_hours_per_day_thi_ge_72']:.1f} hrs/d", f"Daily drop: {cdata['estimated_daily_heat_loss_pct']:.1f}%")
            m4.metric("Est. Annual Heat Loss", f"{cdata['estimated_annual_heat_loss_kzt']:,.0f} KZT", f"Cooling saves: {cdata['cooling_annual_savings_kzt']:,.0f} KZT")

            st.markdown("**Facility Readiness Checklist**")
            for item in cdata["mitigation_checklist"]:
                st.markdown(f"- {item}")
        except Exception as exc:
            st.error(f"Could not fetch readiness verdict: {exc}")

    fig5 = FIGURES_DIR / "fig5_kz_regional_thi.png"
    if fig5.is_file():
        st.image(str(fig5), use_container_width=True)

    c_json = METRICS_DIR / "module3_climate_summary.json"
    if c_json.is_file():
        summary_data = json.loads(c_json.read_text(encoding="utf-8"))["regions"]
        rows = []
        for k, v in summary_data.items():
            rows.append({
                "Location": v["region_label"],
                "Peak THI >= 68 (d/yr)": v["annual_days_peak_thi_ge_68"],
                "Peak THI >= 72 (d/yr)": v["annual_days_peak_thi_ge_72"],
                "Mean THI >= 72 (d/yr)": v["annual_days_mean_thi_ge_72"],
                "Summer Hrs/Day >= 72": v["summer_hours_per_day_thi_ge_72"],
                "Uncooled Loss (500 KZT/L)": f"{v['uncooled_annual_loss_kzt_retail']:,.0f} KZT",
                "Cooling Savings/Yr": f"{v['cooling_annual_savings_kzt_retail']:,.0f} KZT",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

with tab3:
    st.subheader("Offline Evaluation, Leakage Audit & Hardware Ablations")

    ab_c1, ab_c2 = st.columns(2)
    with ab_c1:
        st.markdown("**Module 2 — Hardware-Tier Ablation (Strict GroupKFold)**")
        p_hw = METRICS_DIR / "module2_hardware_ablation.csv"
        if p_hw.is_file():
            st.dataframe(pd.read_csv(p_hw), use_container_width=True, hide_index=True)
    with ab_c2:
        st.markdown("**Module 1 — Holstein Yield & Subclinical Ablation**")
        p_m1 = METRICS_DIR / "module1_ablation.csv"
        if p_m1.is_file():
            st.dataframe(pd.read_csv(p_m1), use_container_width=True, hide_index=True)

    st.divider()
    for fname, caption in [
        ("fig1_leakage_audit.png", "Figure 1 — Cow-Level Leakage Audit (Random Split vs. GroupKFold)"),
        ("fig2_hardware_tier_ablation.png", "Figure 2 — 3-Tier Hardware Ablation & KZT Threshold Cost Curve"),
        ("fig3_holstein_lactation_scc.png", "Figure 3 — Module 1 Holstein Lactation Curve & 10-Point Hygiene Dividend"),
        ("fig4a_module1_shap.png", "Figure 4A — Module 1 Global & Udder-Inflammation SHAP Analysis"),
        ("fig4b_module2_shap.png", "Figure 4B — Module 2 Low-Tech Clinical Mastitis SHAP Explainability"),
    ]:
        fpath = FIGURES_DIR / fname
        if fpath.is_file():
            st.markdown(f"**{caption}**")
            st.image(str(fpath), use_container_width=True)
