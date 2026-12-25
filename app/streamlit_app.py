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

TEXT = {
    "en": {
        "title": "Climate-Aware Mastitis Risk & Holstein Milk Productivity System",
        "caption": "Low-Tech Decision Support for Smallholder Dairy Farms in Kazakhstan — Zero IoT Sensors Required",
        "backend_status": "Backend Status",
        "api_ok": "FastAPI Connected",
        "api_off": "FastAPI Offline",
        "presets": "Quick Demo Presets",
        "preset_karnak": "Karnak Farm Case (Parity 3, 3Q, 500 KZT)",
        "preset_red": "Urgent Clinical Mastitis (RED)",
        "preset_green": "Healthy Kostanay Cow (GREEN)",
        "milk_price_hdr": "Kazakhstan Milk Price",
        "price_bench": "Pricing benchmark",
        "price_retail": "Home-Farm Market (500 KZT/L)",
        "price_wholesale": "Wholesale Farm-Gate (280 KZT/kg)",
        "price_custom": "Custom",
        "custom_price_lbl": "Custom milk price (KZT/L)",
        "tabs": [
            "Daily Cow Triage & Milk Loss",
            "Kazakhstan Regional Readiness",
            "ML Evidence & Ablations",
        ],
        "inputs_hdr": "Low-Tech Barn Check Inputs",
        "location": "Kazakhstan Location",
        "month": "Calendar Month",
        "breed": "Breed",
        "cow_temp": "Cow Rectal Temp (°C)",
        "months_calving": "Months Since Calving",
        "prev_mastitis": "Previous Mastitis History",
        "parity": "Parity (Calving #)",
        "dim": "Days in Milk (DIM)",
        "quarters": "Functional Udder Quarters",
        "hygiene": "Barn Hygiene Program",
        "hygiene_regular": "Regular Home Barn",
        "hygiene_control": "10-Point Mastitis Control",
        "palpation_hdr": "**Manual Udder Palpation (Zero Electronics)**",
        "hardness": "Udder Hardness",
        "pain": "Pain / Swelling",
        "presymptom": "Pre-Symptom Only",
        "opt_expander": "Optional: Custom Weather, Farm Baseline & Lab DHI",
        "custom_weather": "Override with today's barn Temp & Humidity",
        "amb_temp": "Ambient Temp (°C)",
        "amb_rh": "Relative Humidity (%)",
        "use_base": "Calibrate to your home-farm healthy baseline yield (L/day)",
        "base_yield": "Healthy 4-Quarter Farm Yield (L/day)",
        "suspected_scc": "Suspected Subclinical Mastitis (SCC > 200k)",
        "use_dhi": "Enter Lab DHI Milk Fat % & Protein %",
        "fat_pct": "Fat (%)",
        "protein_pct": "Protein (%)",
        "run_btn": "Run Cow Risk & Milk Assessment",
        "output_hdr": "Decision Engine Output",
        "api_warn": "Start the FastAPI backend (`uvicorn api.main:app --port 8000`) to run live predictions.",
        "kpi_risk": "Clinical Mastitis Risk",
        "kpi_yield": "Expected Yield",
        "kpi_subcl": "Subclinical SCC Risk",
        "kpi_acute": "Acute Untreated Risk",
        "vs_cmt": "vs. 500 KZT CMT",
        "actions_hdr": "**Recommended Farm Actions**",
        "shap_mastitis": "Mastitis Risk SHAP Drivers",
        "shap_yield": "Milk Yield SHAP Drivers",
        "tab2_hdr": "Kazakhstan Regional Holstein Facility Readiness (Open-Meteo 2020–2025)",
        "region": "Region",
        "target_month": "Target Month",
        "has_cooling": "Barn Has Active Fans / Misting Cooling",
        "ref_yield": "Reference Yield (L/day)",
        "peak_thi": "Peak THI",
        "severe_days": "Severe Days/Yr (Peak ≥ 72)",
        "summer_hrs": "Summer Hrs/Day ≥ 72",
        "annual_heat_loss": "Est. Annual Heat Loss",
        "checklist_hdr": "**Facility Readiness Checklist**",
        "tab3_hdr": "Offline Evaluation, Leakage Audit & Hardware Ablations",
        "m2_ablation_hdr": "**Module 2 — Hardware-Tier Ablation (Strict GroupKFold)**",
        "m1_ablation_hdr": "**Module 1 — Holstein Yield & Subclinical Ablation**",
        "triage_titles": {
            "RED": "RED — URGENT VETERINARY & ISOLATION ACTION",
            "YELLOW": "YELLOW — PREVENTIVE ALERT (CMT & COOLING)",
            "GREEN": "GREEN — NORMAL MONITORING",
        },
        "readiness_titles": {
            "HIGH_RISK_FOR_HOLSTEIN": "HIGH RISK FOR HOLSTEIN (UNCOOLED BARN)",
            "UPGRADE_COOLING_FIRST": "UPGRADE COOLING & VENTILATION FIRST",
            "READY": "READY FOR HOLSTEIN DAIRY OPERATION",
        },
        "triage_meta": "Clinical Mastitis Risk: <b>{p:.1%}</b> &nbsp;|&nbsp; Effective THI: <b>{thi:.1f}</b>",
        "quarter_banner": (
            "**Permanent Damaged-Quarter Impact ({q}/4 functional quarters):** "
            "Losing **{kg:.1f} L/day** (**{kzt_d:,.0f} KZT/day** ≈ **{kzt_l:,.0f} KZT per 305-day lactation**)."
        ),
        "hygiene_banner": (
            "Adopting a 10-point mastitis hygiene routine recovers an estimated **+{kg:.2f} kg/day** "
            "(**+{kzt:,.0f} KZT/day** at {price:.0f} KZT/L) | Commercial DHI reference: {comm:.1f} kg/day."
        ),
        "months": {
            1: "January", 2: "February", 3: "March", 4: "April",
            5: "May", 6: "June", 7: "July", 8: "August",
            9: "September", 10: "October", 11: "November", 12: "December",
        },
        "regions": {
            "karnak": "Karnak Village, Turkistan (Case Study)",
            "shymkent": "Shymkent / Turkistan (South KZ)",
            "almaty": "Almaty Oblast (Southeast KZ)",
            "kostanay": "Kostanay (North KZ)",
        },
        "localized_actions": None,
    },
    "ru": {
        "title": "Система оценки риска мастита и молочной продуктивности для малых ферм Казахстана",
        "caption": "Поддержка решений для домашних и крестьянских хозяйств без дорогих IoT-датчиков",
        "backend_status": "Статус сервера",
        "api_ok": "FastAPI подключен",
        "api_off": "FastAPI не запущен",
        "presets": "Готовые сценарии (демо)",
        "preset_karnak": "Кейс с. Карнак (3-й отел, 3 доли, 500 тг)",
        "preset_red": "Острый клинический мастит (RED)",
        "preset_green": "Здоровая корова, Костанай (GREEN)",
        "milk_price_hdr": "Цена молока в Казахстане",
        "price_bench": "Ценовой ориентир",
        "price_retail": "Домашний рынок (500 тг/л)",
        "price_wholesale": "Оптовая сдача (280 тг/кг)",
        "price_custom": "Своя цена",
        "custom_price_lbl": "Цена молока (тг/л)",
        "tabs": [
            "Ежедневная диагностика и потери молока",
            "Климатическая готовность регионов РК",
            "Метрики ML и абляции",
        ],
        "inputs_hdr": "Данные простого осмотра в коровнике",
        "location": "Локация в Казахстане",
        "month": "Месяц",
        "breed": "Порода",
        "cow_temp": "Температура коровы (°C)",
        "months_calving": "Месяцев после отела",
        "prev_mastitis": "Был ли мастит ранее",
        "parity": "Номер лактации (отел)",
        "dim": "Дней доения (DIM)",
        "quarters": "Рабочих долей вымени",
        "hygiene": "Гигиена доения",
        "hygiene_regular": "Обычный домашний сарай",
        "hygiene_control": "10-шаговый контроль мастита",
        "palpation_hdr": "**Ручной осмотр вымени (без электроники)**",
        "hardness": "Твердость вымени",
        "pain": "Боль / отек",
        "presymptom": "Только досимптомный режим",
        "opt_expander": "Дополнительно: своя погода, базовый удой фермы и DHI",
        "custom_weather": "Указать текущую температуру и влажность",
        "amb_temp": "Температура воздуха (°C)",
        "amb_rh": "Относительная влажность (%)",
        "use_base": "Калибровать под базовый удой вашей фермы (л/день)",
        "base_yield": "Здоровый удой на 4 долях (л/день)",
        "suspected_scc": "Подозрение на субклинический мастит (SCC > 200k)",
        "use_dhi": "Ввести лабораторные Жир % и Белок %",
        "fat_pct": "Жир (%)",
        "protein_pct": "Белок (%)",
        "run_btn": "Рассчитать риск мастита и потери молока",
        "output_hdr": "Результат системы принятия решений",
        "api_warn": "Запустите FastAPI (`uvicorn api.main:app --port 8000`) для расчетов.",
        "kpi_risk": "Риск клинического мастита",
        "kpi_yield": "Ожидаемый удой",
        "kpi_subcl": "Риск субклинического SCC",
        "kpi_acute": "Риск потерь без лечения",
        "vs_cmt": "против 500 тг за КМТ",
        "actions_hdr": "**Рекомендуемые действия фермера**",
        "shap_mastitis": "Вклад признаков (SHAP) — Мастит",
        "shap_yield": "Вклад признаков (SHAP) — Удой",
        "tab2_hdr": "Климатическая готовность регионов Казахстана для голштинов (2020–2025)",
        "region": "Регион",
        "target_month": "Месяц",
        "has_cooling": "В коровнике есть вентиляторы / охлаждение",
        "ref_yield": "Базовый удой (л/день)",
        "peak_thi": "Пиковый THI",
        "severe_days": "Жарких дней/год (Пик ≥ 72)",
        "summer_hrs": "Летних часов/день ≥ 72",
        "annual_heat_loss": "Годовые потери от жары",
        "checklist_hdr": "**Чек-лист подготовки коровника**",
        "tab3_hdr": "Офлайн-валидация, аудит утечек и аппаратные абляции",
        "m2_ablation_hdr": "**Модуль 2 — Аппаратная абляция (строгий GroupKFold)**",
        "m1_ablation_hdr": "**Модуль 1 — Прогноз удоя и субклинический SCC**",
        "triage_titles": {
            "RED": "КРАСНЫЙ — СРОЧНАЯ ИЗОЛЯЦИЯ МОЛОКА И ВЕТЕРИНАР",
            "YELLOW": "ЖЕЛТЫЙ — ПРОФИЛАКТИКА (КМТ-ТЕСТ И ОХЛАЖДЕНИЕ)",
            "GREEN": "ЗЕЛЕНЫЙ — ШТАТНЫЙ РЕЖИМ НАБЛЮДЕНИЯ",
        },
        "readiness_titles": {
            "HIGH_RISK_FOR_HOLSTEIN": "ВЫСОКИЙ РИСК ДЛЯ ГОЛШТИНОВ (БЕЗ ОХЛАЖДЕНИЯ)",
            "UPGRADE_COOLING_FIRST": "СНАЧАЛА УСТАНОВИТЕ ВЕНТИЛЯЦИЮ И ОХЛАЖДЕНИЕ",
            "READY": "ПОДХОДИТ ДЛЯ СОДЕРЖАНИЯ ГОЛШТИНОВ",
        },
        "triage_meta": "Риск клинического мастита: <b>{p:.1%}</b> &nbsp;|&nbsp; Индекс жары THI: <b>{thi:.1f}</b>",
        "quarter_banner": (
            "**Постоянные потери из-за нерабочей доли ({q}/4 рабочих долей):** "
            "Потеря **{kg:.1f} л/день** (**{kzt_d:,.0f} тг/день** ≈ **{kzt_l:,.0f} тг за 305 дней лактации**)."
        ),
        "hygiene_banner": (
            "Внедрение 10-шаговой гигиены доения возвращает около **+{kg:.2f} кг/день** "
            "(**+{kzt:,.0f} тг/день** при {price:.0f} тг/л) | Ориентир DHI: {comm:.1f} кг/день."
        ),
        "months": {
            1: "Январь", 2: "Февраль", 3: "Март", 4: "Апрель",
            5: "Май", 6: "Июнь", 7: "Июль", 8: "Август",
            9: "Сентябрь", 10: "Октябрь", 11: "Ноябрь", 12: "Декабрь",
        },
        "regions": {
            "karnak": "с. Карнак, Туркестанская обл. (кейс)",
            "shymkent": "Шымкент / Туркестан (Юг РК)",
            "almaty": "Алматинская область (Юго-Восток)",
            "kostanay": "Костанай (Север РК)",
        },
        "localized_actions": {
            "RED": [
                "Немедленно отделите молоко от этой коровы, не смешивайте с общим удоем.",
                "Срочно вызовите местного ветеринара для осмотра и назначения лечения.",
                "Проведите Калифорнийский тест на мастит (КМТ) по всем 4 долям вымени.",
                "Переведите корову в тень на сухую чистую подстилку, дайте прохладную воду с электролитами.",
            ],
            "YELLOW": [
                "Проведите недорогой КМТ-тест (~500 тг) перед следующим доением.",
                "Перенесите основное кормление на прохладные ночные часы, обеспечьте тень и обдув.",
                "Повторяйте замер температуры и осмотр вымени каждые 12 часов; держите подстилку сухой.",
            ],
            "GREEN": [
                "Соблюдайте стандартную гигиену доения (обработка сосков до и после доения, сухая подстилка).",
                "Продолжайте обычный рацион кормления и визуальный контроль первых струек молока.",
            ],
        },
    },
    "kk": {
        "title": "Қазақстанның шағын фермаларына арналған мастит қаупін және сүт өнімділігін болжау жүйесі",
        "caption": "Қымбат IoT-датчиктерсіз үй және шаруа қожалықтарына арналған шешім қабылдау жүйесі",
        "backend_status": "Сервер күйі",
        "api_ok": "FastAPI қосылған",
        "api_off": "FastAPI өшірулі",
        "presets": "Дайын демо сценарийлер",
        "preset_karnak": "Қарнақ ауылы кейсі (3-бұзау, 3 емшек, 500 тг)",
        "preset_red": "Жедел клиникалық мастит (ҚЫЗЫЛ)",
        "preset_green": "Сау сиыр, Қостанай (ЖАСЫЛ)",
        "milk_price_hdr": "Қазақстандағы сүт бағасы",
        "price_bench": "Баға нұсқасы",
        "price_retail": "Үй сүті нарығы (500 тг/л)",
        "price_wholesale": "Көтерме баға (280 тг/кг)",
        "price_custom": "Өз бағаңыз",
        "custom_price_lbl": "Сүт бағасы (тг/л)",
        "tabs": [
            "Күнделікті тексеру және сүт шығыны",
            "Қазақстан өңірлерінің дайындығы",
            "ML нәтижелері және абляция",
        ],
        "inputs_hdr": "Қорадағы қарапайым тексеру деректері",
        "location": "Қазақстан аймағы",
        "month": "Ай",
        "breed": "Тұқымы",
        "cow_temp": "Сиырдың дене қызуы (°C)",
        "months_calving": "Бұзаулағаннан кейінгі ай саны",
        "prev_mastitis": "Бұрын мастит болған ба",
        "parity": "Бұзаулау саны (лактация)",
        "dim": "Сауу күндері (DIM)",
        "quarters": "Жұмыс істейтін желін бөліктері",
        "hygiene": "Қора тазалығы бағдарламасы",
        "hygiene_regular": "Қарапайым үй қорасы",
        "hygiene_control": "10 қадамдық мастит бақылауы",
        "palpation_hdr": "**Желінді қолмен тексеру (электроникасыз)**",
        "hardness": "Желіннің қаттылығы",
        "pain": "Ісіну / ауырсыну",
        "presymptom": "Тек алдын ала режим",
        "opt_expander": "Қосымша: ауа райы, ферманың базалық сауымы және зертхана",
        "custom_weather": "Бүгінгі қора температурасы мен ылғалдылығын енгізу",
        "amb_temp": "Ауа температурасы (°C)",
        "amb_rh": "Салыстырмалы ылғалдылық (%)",
        "use_base": "Өз фермаңыздың сау кездегі сауымына бейімдеу (л/күн)",
        "base_yield": "4 емшекпен сау кездегі сүт (л/күн)",
        "suspected_scc": "Жасырын (субклиникалық) мастит күдігі (SCC > 200k)",
        "use_dhi": "Зертханалық Май % және Ақуыз % енгізу",
        "fat_pct": "Май (%)",
        "protein_pct": "Ақуыз (%)",
        "run_btn": "Мастит қаупі мен сүт шығынын есептеу",
        "output_hdr": "Шешім қабылдау жүйесінің нәтижесі",
        "api_warn": "Есептеу үшін FastAPI серверін (`uvicorn api.main:app --port 8000`) іске қосыңыз.",
        "kpi_risk": "Клиникалық мастит қаупі",
        "kpi_yield": "Күтілетін сүт көлемі",
        "kpi_subcl": "Жасырын SCC қаупі",
        "kpi_acute": "Емдемесе шығын қаупі",
        "vs_cmt": "500 тг КМТ тестімен салыстырғанда",
        "actions_hdr": "**Фермерге арналған ұсынылатын әрекеттер**",
        "shap_mastitis": "Белгілер үлесі (SHAP) — Мастит",
        "shap_yield": "Белгілер үлесі (SHAP) — Сүт көлемі",
        "tab2_hdr": "Голштин сиырына арналған Қазақстан өңірлерінің климаттық дайындығы (2020–2025)",
        "region": "Өңір",
        "target_month": "Ай",
        "has_cooling": "Қорада желдеткіш / салқындату бар",
        "ref_yield": "Базалық сауым (л/күн)",
        "peak_thi": "Ең жоғары THI",
        "severe_days": "Қатты ыстық күндер/жыл (Пик ≥ 72)",
        "summer_hrs": "Жазғы сағат/күн ≥ 72",
        "annual_heat_loss": "Жылдық ыстықтан сүт шығыны",
        "checklist_hdr": "**Қора дайындығы тізімі**",
        "tab3_hdr": "Офлайн тексеру, деректер утечкасы аудиті және абляциялар",
        "m2_ablation_hdr": "**Модуль 2 — Жабдық деңгейлері абляциясы (GroupKFold)**",
        "m1_ablation_hdr": "**Модуль 1 — Голштин сүт өнімділігі және SCC**",
        "triage_titles": {
            "RED": "ҚЫЗЫЛ — СҮТТІ БӨЛЕКТЕП, ШҰҒЫЛ ВЕТЕРИНАР ШАҚЫРЫҢЫЗ",
            "YELLOW": "САРЫ — АЛДЫН АЛУ ЕСКЕРТУІ (КМТ ТЕСТ ЖӘНЕ САЛҚЫНДАТУ)",
            "GREEN": "ЖАСЫЛ — ҚАЛЫПТЫ БАҚЫЛАУ РЕЖИМІ",
        },
        "readiness_titles": {
            "HIGH_RISK_FOR_HOLSTEIN": "ГОЛШТИН ҮШІН ЖОҒАРЫ ҚАУІП (САЛҚЫНДАТУСЫЗ ҚОРА)",
            "UPGRADE_COOLING_FIRST": "АЛДЫМЕН ЖЕЛДЕТУ МЕН САЛҚЫНДАТУ ОРНАТЫҢЫЗ",
            "READY": "ГОЛШТИН СИЫРЫН ҰСТАУҒА ҚОЛАЙЛЫ",
        },
        "triage_meta": "Клиникалық мастит қаупі: <b>{p:.1%}</b> &nbsp;|&nbsp; Ыстық индексі THI: <b>{thi:.1f}</b>",
        "quarter_banner": (
            "**Зақымданған емшек әсері ({q}/4 жұмыс істейтін бөлік):** "
            "Күн сайын **{kg:.1f} л/күн** (**{kzt_d:,.0f} тг/күн** ≈ **305 күнде {kzt_l:,.0f} тг**) жоғалтасыз."
        ),
        "hygiene_banner": (
            "10 қадамдық тазалық тәртібін енгізу орташа **+{kg:.2f} кг/күн** "
            "(**+{kzt:,.0f} тг/күн**, {price:.0f} тг/л) қайтарады | Өнеркәсіптік DHI бағамы: {comm:.1f} кг/күн."
        ),
        "months": {
            1: "Қаңтар", 2: "Ақпан", 3: "Наурыз", 4: "Сәуір",
            5: "Мамыр", 6: "Маусым", 7: "Шілде", 8: "Тамыз",
            9: "Қыркүйек", 10: "Қазан", 11: "Қараша", 12: "Желтоқсан",
        },
        "regions": {
            "karnak": "Қарнақ ауылы, Түркістан обл. (кейс)",
            "shymkent": "Шымкент / Түркістан (Оңтүстік ҚЗ)",
            "almaty": "Алматы облысы (Оңтүстік-Шығыс)",
            "kostanay": "Қостанай (Солтүстік ҚЗ)",
        },
        "localized_actions": {
            "RED": [
                "Бұл сиырдың сүтін дереу бөлектеңіз, сатылатын сүтке қоспаңыз.",
                "Клиникалық тексеру мен ем тағайындау үшін бүгін жергілікті ветеринар шақырыңыз.",
                "Желіннің барлық 4 бөлігіне Калифорния мастит тестін (КМТ) жасаңыз.",
                "Сиырды көлеңкелі, құрғақ таза төсенішке ауыстырып, салқын су мен электролит беріңіз.",
            ],
            "YELLOW": [
                "Келесі сауу алдында арзан КМТ тестін (~500 тг) өткізіңіз.",
                "Негізгі жем беруді түнгі салқын уақытқа ауыстырып, көлеңке мен желдетуді күшейтіңіз.",
                "Дене қызуы мен желін күйін әр 12 сағат сайын тексеріңіз, төсенішті құрғақ ұстаңыз.",
            ],
            "GREEN": [
                "Қалыпты сауу тазалығын сақтаңыз (сауу алдында және кейін емшекті өңдеу, құрғақ төсеніш).",
                "Әдеттегі жемдеу кестесін және сүттің алғашқы ағынын визуалды тексеруді жалғастырыңыз.",
            ],
        },
    },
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
    if "lang" not in st.session_state:
        st.session_state["lang"] = "en"
    for key, val in PRESETS["karnak"].items():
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


def render_triage_banner(tier: str, summary: str, prob: float, thi: float, t: dict) -> None:
    styles = {
        "RED": ("#FADBD8", "#922B21"),
        "YELLOW": ("#FCF3CF", "#9A7D0A"),
        "GREEN": ("#D4EFDF", "#1E8449"),
    }
    bg, fg = styles[tier]
    heading = t["triage_titles"][tier]
    meta_html = t["triage_meta"].format(p=prob, thi=thi)
    st.markdown(
        f"""
        <div style="background-color:{bg}; border-left:6px solid {fg}; padding:14px 18px; border-radius:6px; margin-bottom:14px;">
            <div style="color:{fg}; font-weight:700; font-size:1.05rem;">{heading}</div>
            <div style="color:#1C2833; margin-top:6px;">{summary}</div>
            <div style="color:#566573; font-size:0.88rem; margin-top:4px;">{meta_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_readiness_banner(verdict: str, explanation: str, t: dict) -> None:
    styles = {
        "HIGH_RISK_FOR_HOLSTEIN": ("#FADBD8", "#922B21"),
        "UPGRADE_COOLING_FIRST": ("#FCF3CF", "#9A7D0A"),
        "READY": ("#D4EFDF", "#1E8449"),
    }
    bg, fg = styles[verdict]
    heading = t["readiness_titles"][verdict]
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

with st.sidebar:
    lang_map = {"English": "en", "Русский": "ru", "Қазақша": "kk"}
    lang_choice = st.selectbox(
        "Language / Язык / Тіл",
        options=list(lang_map.keys()),
        index=list(lang_map.values()).index(st.session_state["lang"]),
    )
    st.session_state["lang"] = lang_map[lang_choice]
    t = TEXT[st.session_state["lang"]]

    st.divider()
    st.subheader(t["backend_status"])
    health = check_api_health()
    if health:
        st.success(t["api_ok"])
        st.caption(
            f"M1: {'OK' if health['module1_loaded'] else 'OFF'} | "
            f"M2: {'OK' if health['module2_loaded'] else 'OFF'} | "
            f"M3: {'OK' if health['climate_loaded'] else 'OFF'}"
        )
    else:
        st.error(t["api_off"])
        st.code("uvicorn api.main:app --port 8000", language="bash")

    st.divider()
    st.subheader(t["presets"])
    if st.button(t["preset_karnak"], use_container_width=True):
        apply_preset("karnak")
        st.rerun()
    if st.button(t["preset_red"], use_container_width=True):
        apply_preset("urgent_red")
        st.rerun()
    if st.button(t["preset_green"], use_container_width=True):
        apply_preset("healthy_kostanay")
        st.rerun()

    st.divider()
    st.subheader(t["milk_price_hdr"])
    price_opts = [t["price_retail"], t["price_wholesale"], t["price_custom"]]
    price_preset = st.radio(t["price_bench"], options=price_opts, index=0)
    if price_preset == t["price_retail"]:
        st.session_state["milk_price"] = float(MILK_PRICE_HOME_RETAIL_KZT)
    elif price_preset == t["price_wholesale"]:
        st.session_state["milk_price"] = float(MILK_PRICE_KZT_PER_KG)
    else:
        st.session_state["milk_price"] = st.number_input(
            t["custom_price_lbl"],
            min_value=100.0,
            max_value=1500.0,
            value=float(st.session_state["milk_price"]),
            step=10.0,
        )

st.title(t["title"])
st.caption(t["caption"])

tab1, tab2, tab3 = st.tabs(t["tabs"])

with tab1:
    c_left, c_right = st.columns([1.05, 1.35], gap="large")

    with c_left:
        st.subheader(t["inputs_hdr"])
        r_keys = list(KZ_REGIONS.keys())
        region = st.selectbox(
            t["location"],
            options=r_keys,
            index=r_keys.index(st.session_state["region"]),
            format_func=lambda k: t["regions"][k],
        )
        month = st.selectbox(
            t["month"],
            options=list(t["months"].keys()),
            index=int(st.session_state["month"]) - 1,
            format_func=lambda m: t["months"][m],
        )

        col_a, col_b = st.columns(2)
        with col_a:
            breed = st.selectbox(t["breed"], ["Holstein", "Jersey", "Other"], index=0 if st.session_state["breed"] == "Holstein" else 1)
            cow_temp_c = st.number_input(
                t["cow_temp"],
                min_value=35.0,
                max_value=43.0,
                value=float(st.session_state["cow_temp_c"]),
                step=0.1,
            )
            months_since_calving = st.number_input(
                t["months_calving"],
                min_value=0.0,
                max_value=24.0,
                value=float(st.session_state["months_since_calving"]),
                step=0.5,
            )
            previous_mastitis = int(st.checkbox(t["prev_mastitis"], value=bool(st.session_state["previous_mastitis"])))
        with col_b:
            parity = st.number_input(t["parity"], min_value=1, max_value=15, value=int(st.session_state["parity"]), step=1)
            dim = st.number_input(t["dim"], min_value=1, max_value=600, value=int(st.session_state["dim"]), step=5)
            functional_quarters = st.selectbox(t["quarters"], [4, 3, 2, 1], index=[4, 3, 2, 1].index(int(st.session_state["functional_quarters"])))
            herd_type = st.selectbox(
                t["hygiene"],
                options=["regular", "controlled_10pt"],
                index=0 if st.session_state["herd_type"] == "regular" else 1,
                format_func=lambda h: t["hygiene_regular"] if h == "regular" else t["hygiene_control"],
            )

        st.markdown(t["palpation_hdr"])
        m_c1, m_c2, m_c3 = st.columns(3)
        udder_hardness = int(m_c1.checkbox(t["hardness"], value=bool(st.session_state["udder_hardness"])))
        pain_swelling = int(m_c2.checkbox(t["pain"], value=bool(st.session_state["pain_swelling"])))
        use_presymptom = m_c3.checkbox(t["presymptom"], value=False)

        with st.expander(t["opt_expander"]):
            use_custom_weather = st.checkbox(t["custom_weather"], value=False)
            ambient_temp = st.number_input(t["amb_temp"], min_value=-30.0, max_value=50.0, value=35.0, step=1.0) if use_custom_weather else None
            ambient_rh = st.number_input(t["amb_rh"], min_value=5.0, max_value=100.0, value=30.0, step=5.0) if use_custom_weather else None

            use_farm_base = st.checkbox(t["use_base"], value=bool(st.session_state["use_farm_baseline"]))
            farm_base = (
                st.number_input(t["base_yield"], min_value=10.0, max_value=60.0, value=float(st.session_state["farm_baseline_yield_l"]), step=1.0)
                if use_farm_base
                else None
            )

            suspected_scc = st.checkbox(t["suspected_scc"], value=False)
            use_lab_dhi = st.checkbox(t["use_dhi"], value=False)
            fat_pct = st.number_input(t["fat_pct"], min_value=1.5, max_value=7.0, value=3.2, step=0.1) if use_lab_dhi else None
            protein_pct = st.number_input(t["protein_pct"], min_value=1.5, max_value=6.0, value=3.0, step=0.1) if use_lab_dhi else None

        st.button(t["run_btn"], type="primary", use_container_width=True)

    with c_right:
        st.subheader(t["output_hdr"])
        if not health:
            st.warning(t["api_warn"])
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
                    t,
                )

                k1, k2, k3, k4 = st.columns(4)
                k1.metric(t["kpi_risk"], f"{m_data['mastitis_probability']:.1%}", m_data["model_tier_used"])
                k2.metric(
                    f"{t['kpi_yield']} ({y_data['functional_quarters']}Q)",
                    f"{y_data['expected_daily_milk_kg']:.1f} L/d",
                    f"{y_data['expected_daily_revenue_kzt']:,.0f} KZT/d",
                )
                k3.metric(t["kpi_subcl"], f"{y_data['subclinical_mastitis_probability']:.1%}", f"SCC: -{y_data['estimated_scc_loss_kzt']:,.0f} KZT/d")
                k4.metric(t["kpi_acute"], f"{m_data['estimated_acute_loss_if_untreated_kzt']:,.0f} KZT", t["vs_cmt"])

                if y_data["quarter_loss_kg_per_day"] > 0:
                    st.error(
                        t["quarter_banner"].format(
                            q=y_data["functional_quarters"],
                            kg=y_data["quarter_loss_kg_per_day"],
                            kzt_d=y_data["quarter_loss_kzt_per_day"],
                            kzt_l=y_data["quarter_loss_kzt_per_lactation"],
                        )
                    )

                if y_data["hygiene_upgrade_gain_kg"] > 0:
                    st.info(
                        t["hygiene_banner"].format(
                            kg=y_data["hygiene_upgrade_gain_kg"],
                            kzt=y_data["hygiene_upgrade_gain_kzt"],
                            price=milk_price,
                            comm=y_data["commercial_dhi_predicted_kg"],
                        )
                    )

                st.markdown(t["actions_hdr"])
                actions_list = (
                    t["localized_actions"][m_data["risk_tier"]]
                    if t["localized_actions"] is not None
                    else m_data["recommended_actions"]
                )
                for action in actions_list:
                    st.markdown(f"- {action}")

                s1, s2 = st.columns(2)
                with s1:
                    st.pyplot(plot_shap_bars(m_data["top_shap_drivers"], t["shap_mastitis"], positive_is_bad=True))
                with s2:
                    st.pyplot(plot_shap_bars(y_data["top_shap_drivers"], f"{t['shap_yield']} ({y_data['model_mode']})", positive_is_bad=False))
            except Exception as exc:
                st.error(f"API request failed: {exc}")

with tab2:
    st.subheader(t["tab2_hdr"])
    rc1, rc2, rc3, rc4 = st.columns(4)
    r_keys = list(KZ_REGIONS.keys())
    reg_sel = rc1.selectbox(
        t["region"],
        options=r_keys,
        index=r_keys.index(st.session_state["region"]),
        format_func=lambda k: t["regions"][k],
        key="tab2_region",
    )
    mon_sel = rc2.selectbox(
        t["target_month"],
        options=list(t["months"].keys()),
        index=6,
        format_func=lambda m: t["months"][m],
        key="tab2_month",
    )
    has_cooling = rc3.checkbox(t["has_cooling"], value=bool(st.session_state["has_cooling"]))
    ref_yield = rc4.number_input(t["ref_yield"], min_value=15.0, max_value=55.0, value=32.0, step=1.0)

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

            render_readiness_banner(cdata["readiness_verdict"], cdata["verdict_explanation"], t)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric(f"{t['months'][mon_sel]} {t['peak_thi']}", f"{cdata['month_peak_thi']:.1f}", f"Mean THI: {cdata['month_mean_thi']:.1f}")
            m2.metric(t["severe_days"], f"{cdata['annual_days_thi_ge_72']:.0f} d/yr", f"Mean ≥ 72: {cdata['annual_days_mean_thi_ge_72']:.0f} d/yr")
            m3.metric(t["summer_hrs"], f"{cdata['summer_hours_per_day_thi_ge_72']:.1f} hrs/d", f"-{cdata['estimated_daily_heat_loss_pct']:.1f}%/d")
            m4.metric(t["annual_heat_loss"], f"{cdata['estimated_annual_heat_loss_kzt']:,.0f} KZT", f"-{cdata['cooling_annual_savings_kzt']:,.0f} KZT w/ cooling")

            st.markdown(t["checklist_hdr"])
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
                "Location": t["regions"].get(k, v["region_label"]),
                "Peak THI >= 68 (d/yr)": v["annual_days_peak_thi_ge_68"],
                "Peak THI >= 72 (d/yr)": v["annual_days_peak_thi_ge_72"],
                "Mean THI >= 72 (d/yr)": v["annual_days_mean_thi_ge_72"],
                "Summer Hrs/Day >= 72": v["summer_hours_per_day_thi_ge_72"],
                "Uncooled Loss (500 KZT/L)": f"{v['uncooled_annual_loss_kzt_retail']:,.0f} KZT",
                "Cooling Savings/Yr": f"{v['cooling_annual_savings_kzt_retail']:,.0f} KZT",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

with tab3:
    st.subheader(t["tab3_hdr"])

    ab_c1, ab_c2 = st.columns(2)
    with ab_c1:
        st.markdown(t["m2_ablation_hdr"])
        p_hw = METRICS_DIR / "module2_hardware_ablation.csv"
        if p_hw.is_file():
            st.dataframe(pd.read_csv(p_hw), use_container_width=True, hide_index=True)
    with ab_c2:
        st.markdown(t["m1_ablation_hdr"])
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
