from src.config import (
    BLIND_QUARTER_LOSS_FRACTION,
    CMT_TEST_COST_KZT,
    COOLED_HEAT_DROP,
    KZ_REGIONS,
    MILK_PRICE_HOME_RETAIL_KZT,
    THI_MODERATE_THRESHOLD,
    TRIAGE_RED_THRESHOLD,
    TRIAGE_YELLOW_THRESHOLD,
    UNCOOLED_HEAT_DROP_MAX,
    UNCOOLED_HEAT_DROP_MIN,
)

LACTATION_DAYS = 305
VET_AND_ANTIBIOTIC_BASE_KZT = 20_000.0
WITHDRAWAL_DAYS = 6


def compute_quarter_loss(
    base_yield_kg: float,
    functional_quarters: int = 4,
    milk_price_kzt: float = MILK_PRICE_HOME_RETAIL_KZT,
) -> dict:
    quarters = max(1, min(4, int(functional_quarters)))
    lost_quarters = 4 - quarters
    loss_fraction = min(0.75, lost_quarters * BLIND_QUARTER_LOSS_FRACTION)
    adjusted_yield = max(0.0, base_yield_kg * (1.0 - loss_fraction))
    daily_loss_kg = max(0.0, base_yield_kg - adjusted_yield)
    daily_loss_kzt = daily_loss_kg * milk_price_kzt

    return {
        "functional_quarters": quarters,
        "adjusted_daily_milk_kg": round(adjusted_yield, 2),
        "quarter_loss_kg_per_day": round(daily_loss_kg, 2),
        "quarter_loss_kzt_per_day": round(daily_loss_kzt, 0),
        "quarter_loss_kzt_per_lactation": round(daily_loss_kzt * LACTATION_DAYS, 0),
    }


def classify_mastitis_triage(
    mastitis_prob: float,
    effective_thi: float,
    expected_daily_milk_kg: float = 32.0,
    milk_price_kzt: float = MILK_PRICE_HOME_RETAIL_KZT,
) -> dict:
    acute_loss_kzt = round(
        expected_daily_milk_kg * WITHDRAWAL_DAYS * milk_price_kzt + VET_AND_ANTIBIOTIC_BASE_KZT,
        0,
    )
    blind_quarter_lactation_kzt = round(
        expected_daily_milk_kg * BLIND_QUARTER_LOSS_FRACTION * milk_price_kzt * LACTATION_DAYS,
        0,
    )

    if mastitis_prob >= TRIAGE_RED_THRESHOLD:
        risk_tier = "RED"
        actions = [
            "Isolate milk from affected cow immediately; do not mix with saleable milk.",
            "Call a local veterinarian today for clinical mastitis examination and treatment.",
            "Perform California Mastitis Test (CMT) on all four quarters to isolate infected quarters.",
            "Move cow to shaded, clean dry bedding and provide fresh cool water with electrolytes.",
        ]
        summary = (
            f"Urgent clinical mastitis risk (P={mastitis_prob:.0%}). "
            f"Untreated episodes risk ~{acute_loss_kzt:,.0f} KZT in immediate milk/vet losses "
            f"and up to ~{blind_quarter_lactation_kzt:,.0f} KZT/lactation if a quarter becomes permanently blind."
        )
    elif mastitis_prob >= TRIAGE_YELLOW_THRESHOLD or effective_thi >= THI_MODERATE_THRESHOLD:
        risk_tier = "YELLOW"
        actions = []
        if mastitis_prob >= TRIAGE_YELLOW_THRESHOLD:
            actions.append(
                f"Run a low-cost California Mastitis Test (CMT, ~{CMT_TEST_COST_KZT:.0f} KZT) before the next milking."
            )
            actions.append("Recheck rectal temperature and udder quarters every 12 hours.")
        if effective_thi >= THI_MODERATE_THRESHOLD:
            actions.append(
                f"Heat stress active (THI={effective_thi:.1f} >= 68): shift main feeding to cooler night hours."
            )
            actions.append("Add shade netting, cross-ventilation fans, cool water access, and dry clean bedding.")
        if not actions:
            actions.append("Monitor cow closely and repeat temperature check.")
        summary = (
            f"Preventive alert triggered (P={mastitis_prob:.0%}, THI={effective_thi:.1f}). "
            f"Early ~{CMT_TEST_COST_KZT:.0f} KZT CMT screening and cooling steps are vastly cheaper than acute treatment."
        )
    else:
        risk_tier = "GREEN"
        actions = [
            "Maintain normal milking hygiene (pre/post-milking teat dip and clean dry bedding).",
            "Continue standard feeding and daily visual stripping routine.",
        ]
        summary = (
            f"Low immediate risk (P={mastitis_prob:.0%}, THI={effective_thi:.1f}). "
            "Standard smallholder milking routine is sufficient."
        )

    return {
        "risk_tier": risk_tier,
        "triage_summary": summary,
        "recommended_actions": actions,
        "estimated_acute_loss_if_untreated_kzt": acute_loss_kzt,
        "estimated_blind_quarter_lactation_loss_kzt": blind_quarter_lactation_kzt,
    }


def evaluate_climate_readiness(
    region_key: str,
    month: int,
    has_cooling: bool,
    summary_df,
    metrics_json: dict,
    expected_daily_milk_kg: float = 32.0,
    milk_price_kzt: float = MILK_PRICE_HOME_RETAIL_KZT,
) -> dict:
    if region_key not in KZ_REGIONS:
        raise ValueError(f"Unsupported region: {region_key}")

    month_row = summary_df[
        (summary_df["region_key"] == region_key) & (summary_df["month"] == int(month))
    ].iloc[0]
    reg_metrics = metrics_json["regions"][region_key]

    annual_peak_68 = float(reg_metrics["annual_days_peak_thi_ge_68"])
    annual_peak_72 = float(reg_metrics["annual_days_peak_thi_ge_72"])
    annual_mean_72 = float(reg_metrics["annual_days_mean_thi_ge_72"])
    summer_hrs_72 = float(reg_metrics["summer_hours_per_day_thi_ge_72"])

    uncooled_drop = 0.5 * (UNCOOLED_HEAT_DROP_MIN + UNCOOLED_HEAT_DROP_MAX)
    effective_drop = COOLED_HEAT_DROP if has_cooling else uncooled_drop

    annual_loss_kg = annual_peak_68 * expected_daily_milk_kg * effective_drop
    annual_loss_kzt = round(annual_loss_kg * milk_price_kzt, 0)
    cooled_loss_kzt = round(annual_peak_68 * expected_daily_milk_kg * COOLED_HEAT_DROP * milk_price_kzt, 0)
    uncooled_loss_kzt = round(annual_peak_68 * expected_daily_milk_kg * uncooled_drop * milk_price_kzt, 0)
    potential_savings_kzt = round(max(0.0, uncooled_loss_kzt - cooled_loss_kzt), 0)

    if (not has_cooling) and (annual_mean_72 >= 35.0 or annual_peak_72 >= 100.0):
        verdict = "HIGH_RISK_FOR_HOLSTEIN"
        explanation = (
            f"Uncooled barns in {reg_metrics['region_label']} face {annual_peak_72:.0f} peak severe days/yr "
            f"({annual_mean_72:.0f} full-day severe days/yr, {summer_hrs_72:.1f} hrs/day >= 72 in summer). "
            "High-yielding Holsteins face chronic thermal stress and elevated mastitis recurrence without cooling."
        )
        checklist = [
            "Install shade netting + high-airflow barn fans and evaporative misting before May.",
            "Keep clean, dry sand/straw bedding to block summer bacterial growth in udder contact areas.",
            "Shift 60%+ of feed intake to cool night hours and add electrolyte/bicarbonate water access.",
            "Consider heat-tolerant dual-purpose/crossbred cattle if active barn cooling cannot be installed.",
        ]
    elif ((not has_cooling) and annual_mean_72 >= 12.0) or (has_cooling and annual_mean_72 >= 45.0):
        verdict = "UPGRADE_COOLING_FIRST"
        explanation = (
            f"{reg_metrics['region_label']} experiences {annual_peak_72:.0f} peak severe days/yr "
            f"({summer_hrs_72:.1f} hrs/day >= 72 in summer). "
            "Keeping Holsteins profitably requires reliable summer ventilation, shade, and strict udder hygiene."
        )
        checklist = [
            "Ensure cross-ventilation fans and daytime shade cover are operating from June through August.",
            "Monitor rectal temperature and run preventive CMT checks during heatwaves (THI >= 72).",
            "Maintain pre/post-milking teat dipping to capture the 10-point hygiene dividend.",
        ]
    else:
        verdict = "READY"
        explanation = (
            f"{reg_metrics['region_label']} has manageable thermal load for Holsteins "
            f"({annual_mean_72:.0f} full-day severe days/yr, {summer_hrs_72:.1f} summer hrs/day >= 72) "
            "under the selected barn setup."
        )
        checklist = [
            "Maintain standard ventilation and fresh water access during peak July–August afternoons.",
            "Keep routine milking hygiene and early-lactation mastitis checks active.",
        ]

    return {
        "region": region_key,
        "region_label": reg_metrics["region_label"],
        "month": int(month),
        "has_cooling": bool(has_cooling),
        "month_mean_thi": float(month_row["mean_thi"]),
        "month_peak_thi": float(month_row["peak_thi"]),
        "annual_days_thi_ge_68": round(annual_peak_68, 1),
        "annual_days_thi_ge_72": round(annual_peak_72, 1),
        "annual_days_mean_thi_ge_72": round(annual_mean_72, 1),
        "summer_hours_per_day_thi_ge_72": round(summer_hrs_72, 1),
        "estimated_daily_heat_loss_pct": round(effective_drop * 100.0, 2),
        "estimated_annual_heat_loss_kg": round(annual_loss_kg, 1),
        "estimated_annual_heat_loss_kzt": annual_loss_kzt,
        "cooling_annual_savings_kzt": potential_savings_kzt,
        "readiness_verdict": verdict,
        "verdict_explanation": explanation,
        "mitigation_checklist": checklist,
    }
