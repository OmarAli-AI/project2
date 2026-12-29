from datetime import datetime
import os
import re
import altair as alt
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="مُنجِد | تحليل شكاوى العملاء",
    page_icon="📊",
    layout="wide",
)

# تنسيق RTL + تكبير الخط + إصلاح قصّ الأرقام والبطاقات
st.markdown(
    """
    <style>
        html, body, [data-testid="stAppViewContainer"], .main, .block-container {
            direction: rtl;
            text-align: right;
            font-size: 21px;
            line-height: 1.75;
            background: radial-gradient(circle at top right, #131c31 0%, #0b0f19 55%);
        }
        h1 { font-size: 2.8rem !important; font-weight: 800 !important; letter-spacing: -0.3px; }
        h2 { font-size: 2.1rem !important; font-weight: 700 !important; }
        h3 { font-size: 1.65rem !important; font-weight: 700 !important; }
        p, label, li, .stMarkdown, .stTextArea textarea, .stTextInput input {
            font-size: 1.32rem !important;
            text-align: right;
            line-height: 1.7;
        }
        [data-testid="stMetric"] {
            background: linear-gradient(145deg, #162033 0%, #0f172a 100%);
            border: 1px solid #293855;
            border-top: 4px solid #38bdf8;
            border-radius: 16px;
            padding: 18px 20px;
            box-shadow: 0 10px 25px rgba(0, 0, 0, 0.28);
        }
        [data-testid="stMetricLabel"] {
            font-size: 1.25rem !important;
            color: #94a3b8 !important;
        }
        [data-testid="stMetricValue"] {
            font-size: 2.5rem !important;
            font-weight: 800 !important;
            color: #f8fafc !important;
        }
        div[data-testid="stRadio"] > div {
            flex-direction: row;
            flex-wrap: wrap;
            gap: 18px;
        }
        .stButton button {
            font-size: 1.25rem !important;
            font-weight: 600 !important;
            padding: 0.75rem 1.15rem !important;
            border-radius: 12px !important;
            border: 1px solid #334155 !important;
            transition: transform 0.15s ease, border-color 0.15s ease;
        }
        .stButton button:hover {
            transform: translateY(-1px);
            border-color: #38bdf8 !important;
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            border-radius: 18px !important;
            background: rgba(15, 23, 42, 0.85) !important;
            border-color: #26344d !important;
            box-shadow: 0 12px 30px rgba(0, 0, 0, 0.25);
            overflow: visible !important;
        }
        .chart-heading {
            font-size: 1.22rem;
            font-weight: 700;
            color: #f8fafc;
            padding-top: 22px;
            margin-bottom: 12px;
        }
        .hbar-list {
            display: flex;
            flex-direction: column;
            gap: 14px;
            padding: 4px 2px 8px 2px;
            width: 100%;
            box-sizing: border-box;
        }
        .hbar-row {
            background: rgba(30, 41, 59, 0.62);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 14px;
            padding: 13px 16px;
            width: 100%;
            box-sizing: border-box;
        }
        .hbar-header {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 10px 14px;
            margin-bottom: 10px;
            font-size: 1.05rem;
        }
        .hbar-name {
            color: #f8fafc;
            font-weight: 700;
            min-width: 0;
            flex: 1 1 220px;
            white-space: normal;
            overflow-wrap: anywhere;
        }
        .hbar-val {
            color: #e2e8f0;
            font-weight: 700;
            flex-shrink: 0;
            white-space: nowrap;
            direction: ltr;
            background: rgba(15, 23, 42, 0.65);
            padding: 3px 10px;
            border-radius: 8px;
            font-size: 0.98rem;
        }
        .hbar-track {
            width: 100%;
            height: 12px;
            background: rgba(15, 23, 42, 0.95);
            border-radius: 999px;
            overflow: hidden;
            direction: ltr;
        }
        .hbar-fill {
            height: 100%;
            border-radius: 999px;
        }
        .legend-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
            gap: 10px;
            margin-top: 12px;
        }
        .legend-item {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            background: rgba(30, 41, 59, 0.62);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 12px;
            padding: 10px 14px;
            font-size: 1rem;
        }
        .legend-left {
            display: flex;
            align-items: center;
            gap: 8px;
            color: #f8fafc;
            font-weight: 700;
        }
        .legend-dot {
            width: 13px;
            height: 13px;
            border-radius: 50%;
            flex-shrink: 0;
        }
        .legend-meta {
            color: #e2e8f0;
            font-weight: 700;
            direction: ltr;
            white-space: nowrap;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_CANDIDATES = [
    os.path.join(BASE_DIR, "DS after preprocessing.csv"),
    "DS after preprocessing.csv",
    os.path.join(BASE_DIR, "data", "DS after preprocessing.csv"),
    os.path.join("data", "DS after preprocessing.csv"),
    os.path.join(BASE_DIR, "complaints_dataset.csv"),
    "complaints_dataset.csv",
]


@st.cache_resource
def load_assets():
    model_path = (
        os.path.join(BASE_DIR, "munjid_model.pkl")
        if os.path.exists(os.path.join(BASE_DIR, "munjid_model.pkl"))
        else "munjid_model.pkl"
    )
    vec_path = (
        os.path.join(BASE_DIR, "munjid_vectorizer.pkl")
        if os.path.exists(os.path.join(BASE_DIR, "munjid_vectorizer.pkl"))
        else "munjid_vectorizer.pkl"
    )
    model = joblib.load(model_path)
    vectorizer = joblib.load(vec_path)
    return model, vectorizer


def normalize_for_rules(text):
    t = str(text).lower()
    t = re.sub(r"[أإآ]", "ا", t)
    t = re.sub(r"ة", "ه", t)
    t = re.sub(r"ى", "ي", t)
    t = re.sub(r"(.)\1{2,}", r"\1\1", t)
    return t


URGENT_KEYWORDS = [
    "خصم",
    "سرقه",
    "سيء",
    "سيئ",
    "سيء جدا",
    "سيئ جدا",
    "طعمه سيء",
    "طعمه سيئ",
    "فاشل",
    "تاخير",
    "متاخر",
    "بارد",
    "لم يصل",
    "ما وصل",
    "تسمم",
    "نصب",
    "احتيال",
    "خدمه سيئه",
    "رديئه",
    "مش شغال",
    "مو شغال",
    "لا يعمل",
    "مقطوع",
    "مستعمل",
    "مفتوح",
    "مكسور",
    "خربان",
]

STRONG_COMPLAINT_WORDS = [
    "مستعمل",
    "مفتوح",
    "مكسور",
    "خربان",
    "تسمم",
    "نصب",
    "سرقه",
    "احتيال",
]


def assign_priority(rating, cleaned_text):
    norm_t = normalize_for_rules(cleaned_text)
    rating_str = str(rating).lower()

    if any(w in norm_t for w in STRONG_COMPLAINT_WORDS):
        return "عاجل (High Action Required)"

    if "pos" in rating_str or "ايجابي" in rating_str or "إيجابي" in rating_str:
        return "لا تحتاج للمراجعة (No Action Needed)"

    if (
        "neg" in rating_str
        or "سلبي" in rating_str
        or rating_str != "positive"
    ) and any(w in norm_t for w in URGENT_KEYWORDS):
        return "عاجل (High Action Required)"

    return "منخفض (Low)"


def normalize_sentiment_label(val: str) -> str:
    s = str(val).strip().lower()
    if any(k in s for k in ["pos", "ايجابي", "إيجابي", "positive", "ممتاز"]):
        return "إيجابي"
    if any(k in s for k in ["neg", "سلبي", "negative", "سيء", "سيئ"]):
        return "سلبي"
    return str(val).strip() if str(val).strip() else "غير محدد"


@st.cache_data
def load_dataset(candidates: list[str]):
    existing_path = next((p for p in candidates if os.path.exists(p)), None)
    if not existing_path:
        return None, None, None, candidates[0]

    try:
        if existing_path.lower().endswith((".xlsx", ".xls")):
            df = pd.read_excel(existing_path)
        else:
            df = pd.read_csv(existing_path)
    except Exception:
        return None, None, None, existing_path

    if df is None or df.empty:
        return None, None, None, existing_path

    preferred_cols = [
        "review_description",
        "cleaned_review",
        "text",
        "review",
        "comment",
        "complaint",
        "content",
        "message",
        "النص",
        "التعليق",
        "الشكوى",
    ]
    text_col = next((c for c in preferred_cols if c in df.columns), None)
    if text_col is None:
        obj_cols = [
            c
            for c in df.columns
            if df[c].dtype == "object" or str(df[c].dtype).startswith("string")
        ]
        text_col = obj_cols[0] if obj_cols else None

    if text_col is None:
        return None, None, None, existing_path

    cleaned_series = df[text_col].dropna().astype(str).str.strip()
    cleaned_series = cleaned_series[cleaned_series != ""]
    if cleaned_series.empty:
        return None, None, None, existing_path

    df_clean = df.loc[cleaned_series.index].copy()
    rating_col = next(
        (
            c
            for c in ["rating", "predicted_rating", "sentiment", "التقييم", "التصنيف"]
            if c in df_clean.columns
        ),
        None,
    )
    return df_clean, text_col, rating_col, existing_path


@st.cache_data
def build_base_dashboard_df(
    df: pd.DataFrame | None, text_col: str | None, rating_col: str | None
) -> pd.DataFrame:
    if df is None or df.empty or text_col is None:
        return pd.DataFrame(
            columns=[
                "الوقت",
                "القطاع",
                "الخدمة",
                "التقييم المتوقع",
                "الأولوية",
                "الثقة (%)",
                "النص الأصلي",
                "النص بعد التنظيف",
                "المصدر",
            ]
        )

    sector_col = next(
        (c for c in ["company", "sector", "القطاع", "القسم"] if c in df.columns),
        None,
    )
    priority_col = next(
        (c for c in ["priority", "الأولوية"] if c in df.columns),
        None,
    )

    sectors = (
        df[sector_col].fillna("غير محدد").astype(str).str.strip().replace("", "غير محدد")
        if sector_col
        else pd.Series(["غير محدد"] * len(df), index=df.index)
    )
    sectors = sectors.replace({"مطعم مأكولات شعبية - وسط البلد": "ماكدونالدز"})

    ratings = (
        df[rating_col].fillna("غير محدد").astype(str).apply(normalize_sentiment_label)
        if rating_col
        else pd.Series(["غير محدد"] * len(df), index=df.index)
    )

    texts = df[text_col].fillna("").astype(str).str.strip()

    if priority_col:
        priorities = (
            df[priority_col]
            .fillna("منخفض")
            .astype(str)
            .apply(lambda p: p.split(" (")[0].strip())
        )
    else:
        priorities = pd.Series(
            [assign_priority(r, t).split(" (")[0] for r, t in zip(ratings, texts)],
            index=df.index,
        )

    return pd.DataFrame(
        {
            "الوقت": "داتا سيت أصلية",
            "القطاع": sectors.values,
            "الخدمة": "غير محدد (بيانات أصلية)",
            "التقييم المتوقع": ratings.values,
            "الأولوية": priorities.values,
            "الثقة (%)": None,
            "النص الأصلي": texts.values,
            "النص بعد التنظيف": texts.values,
            "المصدر": "أصلي",
        }
    )


model, vectorizer = load_assets()
dataset_df, dataset_text_col, dataset_rating_col, resolved_dataset_path = load_dataset(
    DATASET_CANDIDATES
)
base_dashboard_df = build_base_dashboard_df(
    dataset_df, dataset_text_col, dataset_rating_col
)

APP_REPLACEMENTS = {
    "توترز": "طلبات",
    "توتيرز": "كريم",
    "مرسول": "طلبات",
    "جاهز": "كريم",
}

SECTOR_SERVICES = {
    "تطبيق توصيل طلبات أردني": [
        "التوصيل والمناديب",
        "حالة الطلب والتأخير",
        "الدفع والخصومات",
        "خدمة العملاء",
    ],
    "شركة اتصالات أردنية": [
        "الإنترنت والتغطية",
        "الرصيد والباقات والفواتير",
        "الخطوط والشرائح",
        "خدمة العملاء",
    ],
    "متجر أجهزة إلكترونية - إربد": [
        "جودة الجهاز وحالته",
        "الكفالة والصيانة",
        "الأسعار والعروض",
        "خدمة العملاء",
    ],
    "فندق 5 نجوم - عمان": [
        "الغرف والمرافق",
        "الحجز والاستقبال",
        "المطعم والإفطار",
        "خدمة الغرف والنظافة",
    ],
    "مول وسوبرماركت تجاري - عمان": [
        "المنتجات والأسعار",
        "الكاشير والممرات",
        "النظافة والمرافق",
        "خدمة العملاء",
    ],
    "ماكدونالدز": [
        "الأكل والوجبات",
        "خدمة العملاء",
        "المكان والنظافة",
        "الطلبات والتوصيل",
    ],
}


def replace_foreign_apps(text):
    t = str(text)
    for old, new in APP_REPLACEMENTS.items():
        t = t.replace(old, new)
    return t


def clean_arabic_text_remove_emojis(text):
    if pd.isna(text) or not text:
        return ""
    t = re.sub(r"[\u064b-\u0652]|http\S+|www\S+", "", str(text))
    t = re.sub(r"[^\w\s\u0600-\u06FF.,!?;:()\-]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def is_unclear_or_gibberish(text):
    words = re.findall(r"[\u0600-\u06FFa-zA-Z]+", str(text))
    if not words:
        return (
            True,
            "النص المدخل لا يحتوي على كلمات واضحة؛ يرجى كتابة تعليق أو شكوى مفهومة.",
        )
    if any(len(w) > 12 for w in words):
        return (
            True,
            "يبدو أن النص يحتوي على كلمة أو سلسلة أحرف طويلة غير واضحة أو عشوائية؛ يرجى إدخال نص مفهوم.",
        )
    return False, ""


def pick_random_dataset_comment(
    df: pd.DataFrame,
    text_col: str,
    rating_col: str | None,
    sector: str | None,
    sentiment_choice: str = "الكل",
):
    pool = df.copy()
    sector_col = next(
        (c for c in ["company", "sector", "القطاع", "القسم"] if c in pool.columns),
        None,
    )
    if sector and sector_col:
        sector_series = (
            pool[sector_col]
            .astype(str)
            .str.strip()
            .replace({"مطعم مأكولات شعبية - وسط البلد": "ماكدونالدز"})
        )
        matched = pool[sector_series == sector]
        if not matched.empty:
            pool = matched

    if sentiment_choice in ("إيجابي", "سلبي") and rating_col:
        norm_ratings = (
            pool[rating_col].fillna("").astype(str).apply(normalize_sentiment_label)
        )
        sentiment_matched = pool[norm_ratings == sentiment_choice]
        if not sentiment_matched.empty:
            pool = sentiment_matched
        else:
            return (
                None,
                f"لا تتوفر تعليقات مصنفة «{sentiment_choice}» لهذا القطاع في الداتا سيت.",
            )

    sampled_row = pool.sample(n=1).iloc[0]
    return str(sampled_row[text_col]).strip(), None


def render_card(title, value, subtext=""):
    sub_html = (
        f'<div style="font-size:19px;color:#cbd5e1;margin-top:8px;">{subtext}</div>'
        if subtext
        else ""
    )
    return (
        '<div style="background:linear-gradient(145deg,#1e293b 0%,#0f172a 100%);'
        'border:1px solid #334155;border-top:4px solid #38bdf8;border-radius:16px;'
        'padding:20px 22px;margin-bottom:14px;white-space:normal;word-wrap:break-word;">'
        f'<div style="font-size:19px;color:#94a3b8;margin-bottom:8px;">{title}</div>'
        f'<div style="font-size:28px;font-weight:800;color:#f8fafc;line-height:1.45;">{value}</div>'
        f"{sub_html}</div>"
    )


def render_hbar_cards(series: pd.Series, color: str = "#38bdf8"):
    if series is None or series.empty:
        st.info("لا توجد بيانات متاحة للعرض.")
        return

    total = float(series.sum()) if float(series.sum()) > 0 else 1.0
    max_val = float(series.max()) if float(series.max()) > 0 else 1.0

    parts = ['<div class="hbar-list">']
    for label, val in series.items():
        val_num = float(val)
        pct_of_max = max(2.0, (val_num / max_val) * 100.0)
        pct_of_total = (val_num / total) * 100.0
        safe_label = str(label).replace("<", "&lt;").replace(">", "&gt;")
        parts.append(
            '<div class="hbar-row">'
            '<div class="hbar-header">'
            f'<span class="hbar-name">{safe_label}</span>'
            f'<span class="hbar-val">{int(val_num):,} ({pct_of_total:.1f}%)</span>'
            "</div>"
            '<div class="hbar-track">'
            f'<div class="hbar-fill" style="width:{pct_of_max:.1f}%;background:{color};"></div>'
            "</div></div>"
        )
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def render_donut_with_legend(series: pd.Series):
    if series is None or series.empty:
        st.info("لا توجد بيانات متاحة للعرض.")
        return

    df_d = series.reset_index()
    df_d.columns = ["التقييم", "العدد"]
    total = float(df_d["العدد"].sum()) if float(df_d["العدد"].sum()) > 0 else 1.0
    df_d["النسبة"] = (df_d["العدد"] / total * 100.0).round(1)

    palette = ["#38bdf8", "#f43f5e", "#a78bfa", "#f59e0b", "#34d399"]
    labels = df_d["التقييم"].astype(str).tolist()
    colors = [palette[i % len(palette)] for i in range(len(labels))]

    chart = (
        alt.Chart(df_d)
        .mark_arc(innerRadius=64, outerRadius=106, stroke="#0f172a", strokeWidth=2.5)
        .encode(
            theta=alt.Theta("العدد:Q"),
            color=alt.Color(
                "التقييم:N",
                scale=alt.Scale(domain=labels, range=colors),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("التقييم:N", title="التقييم"),
                alt.Tooltip("العدد:Q", title="العدد", format=","),
                alt.Tooltip("النسبة:Q", title="النسبة %", format=".1f"),
            ],
        )
        .properties(height=245)
        .configure_view(strokeWidth=0)
    )
    st.altair_chart(chart, use_container_width=True)

    parts = ['<div class="legend-grid">']
    for idx, row in df_d.iterrows():
        lbl = str(row["التقييم"]).replace("<", "&lt;").replace(">", "&gt;")
        cnt = int(row["العدد"])
        pct = float(row["النسبة"])
        dot = colors[idx % len(colors)]
        parts.append(
            '<div class="legend-item">'
            '<div class="legend-left">'
            f'<span class="legend-dot" style="background:{dot};"></span>'
            f"<span>{lbl}</span>"
            "</div>"
            f'<span class="legend-meta">{cnt:,} ({pct:.1f}%)</span>'
            "</div>"
        )
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


# تهيئة حالة التطبيق
if "step" not in st.session_state:
    st.session_state.step = 1
if "selected_sector" not in st.session_state:
    st.session_state.selected_sector = None
if "selected_service" not in st.session_state:
    st.session_state.selected_service = None
if "custom_service_text" not in st.session_state:
    st.session_state.custom_service_text = ""
if "complaints_log" not in st.session_state:
    st.session_state.complaints_log = []
if "session_finished" not in st.session_state:
    st.session_state.session_finished = False
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "comment_draft" not in st.session_state:
    st.session_state.comment_draft = ""
if "input_mode" not in st.session_state:
    st.session_state.input_mode = "كتابة تعليق"
if "random_sentiment" not in st.session_state:
    st.session_state.random_sentiment = "الكل"


def go_home_keep_changes():
    st.session_state.step = 1
    st.session_state.selected_sector = None
    st.session_state.selected_service = None
    st.session_state.custom_service_text = ""
    st.session_state.comment_draft = ""
    st.session_state.session_finished = False


# الشريط العلوي
top_c1, top_c2, top_c3 = st.columns([2.4, 1.1, 1.1])
with top_c1:
    st.title("📊 نظام مُنجِد لتحليل وتصنيف شكاوى العملاء")
with top_c2:
    st.write("")
    if st.button("🏠 الصفحة الرئيسية", key="btn_home", use_container_width=True):
        go_home_keep_changes()
        st.rerun()
with top_c3:
    st.write("")
    current_total = len(st.session_state.complaints_log)
    if current_total > 0 and not st.session_state.session_finished:
        if st.button("⏹️ إنهاء الإدخال", key="btn_finish_top", use_container_width=True):
            st.session_state.session_finished = True
            st.rerun()
    elif current_total > 0:
        if st.button("✍️ إضافة تعليق جديد", key="btn_add_top", use_container_width=True):
            st.session_state.session_finished = False
            go_home_keep_changes()
            st.rerun()

# =========================================================
# القسم الأول: مسار تقديم الشكوى بالأزرار
# =========================================================
if st.session_state.session_finished:
    st.info(
        "تم إنهاء إدخال التعليقات لهذه الجلسة مع حفظ جميع الشكاوى المضافة. "
        "اضغط على **🏠 الصفحة الرئيسية** لإضافة تعليق جديد."
    )
else:
    if st.session_state.step == 1:
        st.subheader("1. اختر القطاع الذي تريد تقديم الشكوى عليه:")
        sector_list = list(SECTOR_SERVICES.keys())
        cols = st.columns(2)
        for i, sector in enumerate(sector_list):
            with cols[i % 2]:
                if st.button(sector, key=f"sec_{i}", use_container_width=True):
                    st.session_state.selected_sector = sector
                    st.session_state.selected_service = None
                    st.session_state.custom_service_text = ""
                    st.session_state.step = 2
                    st.rerun()

    elif st.session_state.step == 2:
        st.info(f"**القطاع المختار:** {st.session_state.selected_sector}")
        st.subheader("2. اختر الخدمة أو القسم المرتبط بالشكوى:")

        services = SECTOR_SERVICES[st.session_state.selected_sector] + ["أخرى"]
        cols = st.columns(2)
        for i, service in enumerate(services):
            with cols[i % 2]:
                if st.button(service, key=f"srv_{i}", use_container_width=True):
                    st.session_state.selected_service = service
                    st.session_state.comment_draft = ""
                    if service == "أخرى":
                        st.session_state.step = "2_other"
                    else:
                        st.session_state.custom_service_text = ""
                        st.session_state.step = 3
                    st.rerun()

        st.write("")
        if st.button("⬅️ رجوع لاختيار القطاع"):
            st.session_state.step = 1
            st.rerun()

    elif st.session_state.step == "2_other":
        st.info(
            f"**القطاع المختار:** {st.session_state.selected_sector}  |  **الخدمة:** أخرى"
        )
        st.subheader("اكتب اسم الخدمة أو القسم المخصص:")
        custom_srv = st.text_input(
            "اسم الخدمة:",
            value=st.session_state.custom_service_text,
            placeholder="مثال: الفواتير، المواعيد، التغليف...",
        )
        c_ok, c_back = st.columns([1.2, 1.2])
        with c_ok:
            if st.button("متابعة إلى التعليق ➡️", use_container_width=True):
                cleaned_srv = custom_srv.strip()
                if not cleaned_srv:
                    st.warning("الرجاء كتابة اسم الخدمة أولاً.")
                else:
                    st.session_state.custom_service_text = cleaned_srv
                    st.session_state.step = 3
                    st.rerun()
        with c_back:
            if st.button("⬅️ رجوع للخدمات", use_container_width=True):
                st.session_state.step = 2
                st.rerun()

    elif st.session_state.step == 3:
        effective_service = (
            f"أخرى: {st.session_state.custom_service_text}"
            if st.session_state.selected_service == "أخرى"
            and st.session_state.custom_service_text
            else st.session_state.selected_service
        )
        st.info(
            f"**القطاع:** {st.session_state.selected_sector}  |  **الخدمة:** {effective_service}"
        )
        st.subheader("3. اختر طريقة إدخال التعليق:")

        chosen_mode = st.radio(
            "طريقة الإدخال:",
            options=["كتابة تعليق", "تعليق عشوائي من الداتا سيت"],
            horizontal=True,
            key="radio_input_mode",
        )
        st.session_state.input_mode = chosen_mode

        if chosen_mode == "تعليق عشوائي من الداتا سيت":
            if dataset_df is not None and dataset_text_col is not None:
                sentiment_choice = st.radio(
                    "نوع التعليق العشوائي المطلوب:",
                    options=["الكل", "إيجابي", "سلبي"],
                    horizontal=True,
                    key="radio_random_sentiment",
                )
                st.session_state.random_sentiment = sentiment_choice

                if st.button("🎲 سحب تعليق عشوائي", use_container_width=False):
                    sampled_text, err_msg = pick_random_dataset_comment(
                        dataset_df,
                        dataset_text_col,
                        dataset_rating_col,
                        st.session_state.selected_sector,
                        sentiment_choice=sentiment_choice,
                    )
                    if err_msg:
                        st.warning(err_msg)
                    else:
                        st.session_state.comment_draft = sampled_text or ""
                        st.rerun()
            else:
                st.warning(
                    f"لم يتم العثور على ملف الداتا سيت ({resolved_dataset_path}) أو لا يحتوي على عمود نصي صالح."
                )

        user_input = st.text_area(
            "نص التعليق:",
            value=st.session_state.comment_draft,
            placeholder="مثال: الطلب تأخر كثير والأكل وصل بارد والخدمة سيئة جدا...",
            height=150,
        )
        st.session_state.comment_draft = user_input

        btn_col1, btn_col2, btn_col3 = st.columns([1.2, 1.2, 1.2])
        with btn_col1:
            analyze_clicked = st.button("تحليل وتسجيل الشكوى", use_container_width=True)
        with btn_col2:
            if st.button("⬅️ رجوع للخدمات", use_container_width=True):
                st.session_state.step = 2
                st.rerun()
        with btn_col3:
            if st.button("🏠 الرئيسية (حفظ)", use_container_width=True):
                go_home_keep_changes()
                st.rerun()

        if analyze_clicked:
            if not user_input.strip():
                st.warning("الرجاء إدخال نص التعليق أولاً.")
            else:
                localized_text = replace_foreign_apps(user_input)
                cleaned_text = clean_arabic_text_remove_emojis(localized_text)

                is_unclear, unclear_msg = is_unclear_or_gibberish(cleaned_text)
                if is_unclear:
                    st.warning(unclear_msg)
                else:
                    features = vectorizer.transform([cleaned_text])
                    pred_rating = normalize_sentiment_label(
                        str(model.predict(features)[0])
                    )
                    priority_full = assign_priority(pred_rating, cleaned_text)
                    priority_short = priority_full.split(" (")[0]

                    confidence_val = None
                    confidence_sub = ""
                    if hasattr(model, "predict_proba"):
                        probs = model.predict_proba(features)[0]
                        confidence_val = round(float(max(probs) * 100), 1)
                        confidence_sub = f"ثقة النموذج: {confidence_val:.1f}%"

                    result_obj = {
                        "الوقت": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "القطاع": st.session_state.selected_sector,
                        "الخدمة": effective_service,
                        "التقييم المتوقع": pred_rating,
                        "الأولوية": priority_short,
                        "الثقة (%)": confidence_val,
                        "النص الأصلي": user_input.strip(),
                        "النص بعد التنظيف": cleaned_text,
                        "المصدر": "مضاف حديثاً",
                    }

                    st.session_state.complaints_log.append(result_obj)
                    st.session_state.last_result = {
                        **result_obj,
                        "confidence_sub": confidence_sub,
                    }
                    st.session_state.comment_draft = ""
                    st.rerun()

# عرض بطاقات آخر شكوى تم تحليلها
if st.session_state.last_result:
    lr = st.session_state.last_result
    st.subheader("نتائج تحليل آخر شكوى مضافة:")
    col1, col2, col3, col4 = st.columns([1.1, 1.4, 1.2, 1])
    with col1:
        st.markdown(
            render_card("التقييم المتوقع", lr["التقييم المتوقع"], lr["confidence_sub"]),
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(render_card("القطاع", lr["القطاع"]), unsafe_allow_html=True)
    with col3:
        st.markdown(
            render_card("الخدمة / القسم", lr["الخدمة"]), unsafe_allow_html=True
        )
    with col4:
        st.markdown(render_card("الأولوية", lr["الأولوية"]), unsafe_allow_html=True)
    st.info(f"**النص بعد التنظيف:** {lr['النص بعد التنظيف']}")

# =========================================================
# القسم الثاني: اللوحة المباشرة (تبدأ بالداتا سيت الأصلية + الإضافات)
# =========================================================
st.divider()
st.header("📈 اللوحة المباشرة للشكاوى (البيانات الأصلية + التعليقات المضافة)")
st.caption(
    "تُعرض هنا السجلات الأصلية من ملف الداتا سيت مدموجة مع أي تعليق تضيفه في هذه الجلسة؛ "
    "ويمكنك استخدام الفلاتر بالأسفل لعزل المصدر أو القطاع أو الأولوية."
)

added_df = (
    pd.DataFrame(st.session_state.complaints_log)
    if st.session_state.complaints_log
    else pd.DataFrame(columns=base_dashboard_df.columns)
)

combined_df = pd.concat([base_dashboard_df, added_df], ignore_index=True)

if combined_df.empty:
    st.info("لا توجد بيانات متاحة للعرض حالياً.")
else:
    total_count = len(combined_df)
    added_count = len(added_df)
    urgent_count = int(
        combined_df["الأولوية"].astype(str).str.contains("عاجل").sum()
    )
    neg_count = int(
        combined_df["التقييم المتوقع"]
        .astype(str)
        .str.lower()
        .str.contains("neg|سلبي")
        .sum()
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("إجمالي السجلات المعروضة", f"{total_count:,}")
    k2.metric("تعليقات مضافة في الجلسة", f"{added_count:,}")
    k3.metric("شكاوى تحتاج تدخلاً عاجلاً", f"{urgent_count:,}")
    k4.metric("تقييمات سلبية", f"{neg_count:,}")

    f1, f2, f3 = st.columns(3)
    with f1:
        sector_opts = sorted(combined_df["القطاع"].unique())
        sector_filter = st.multiselect(
            "تصفية حسب القطاع:", options=sector_opts, default=sector_opts
        )
    with f2:
        priority_opts = sorted(combined_df["الأولوية"].unique())
        priority_filter = st.multiselect(
            "تصفية حسب الأولوية:", options=priority_opts, default=priority_opts
        )
    with f3:
        source_opts = sorted(combined_df["المصدر"].unique())
        source_filter = st.multiselect(
            "تصفية حسب المصدر (أصلي / مضاف حديثاً):",
            options=source_opts,
            default=source_opts,
        )

    filtered_df = combined_df[
        combined_df["القطاع"].isin(sector_filter)
        & combined_df["الأولوية"].isin(priority_filter)
        & combined_df["المصدر"].isin(source_filter)
    ]

    row1_c1, row1_c2 = st.columns(2)
    with row1_c1:
        with st.container(border=True):
            st.markdown(
                '<div class="chart-heading">🏢 عدد السجلات حسب القطاع</div>',
                unsafe_allow_html=True,
            )
            render_hbar_cards(filtered_df["القطاع"].value_counts(), "#38bdf8")
    with row1_c2:
        with st.container(border=True):
            st.markdown(
                '<div class="chart-heading">🛠️ عدد السجلات حسب الخدمة أو القسم</div>',
                unsafe_allow_html=True,
            )
            render_hbar_cards(filtered_df["الخدمة"].value_counts().head(8), "#a78bfa")

    row2_c1, row2_c2 = st.columns(2)
    with row2_c1:
        with st.container(border=True):
            st.markdown(
                '<div class="chart-heading">💬 توزيع التقييمات (إيجابي / سلبي)</div>',
                unsafe_allow_html=True,
            )
            render_donut_with_legend(filtered_df["التقييم المتوقع"].value_counts())
    with row2_c2:
        with st.container(border=True):
            st.markdown(
                '<div class="chart-heading">🚨 توزيع السجلات حسب درجة الأولوية</div>',
                unsafe_allow_html=True,
            )
            render_hbar_cards(filtered_df["الأولوية"].value_counts(), "#f97316")

    with st.expander("📋 عرض سجل الشكاوى المدمج (مخفي افتراضياً)", expanded=False):
        display_df = pd.concat(
            [
                filtered_df[filtered_df["المصدر"] == "مضاف حديثاً"],
                filtered_df[filtered_df["المصدر"] != "مضاف حديثاً"].head(200),
            ],
            ignore_index=True,
        )
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        csv_bytes = filtered_df.to_csv(index=False).encode("utf-8-sig")
        c_dl, c_clr = st.columns([1.5, 1])
        with c_dl:
            st.download_button(
                label="⬇️ تحميل السجل المدمج بصيغة CSV",
                data=csv_bytes,
                file_name="munjid_combined_complaints.csv",
                mime="text/csv",
            )
        with c_clr:
            if st.button("🗑️ مسح التعليقات المضافة فقط"):
                st.session_state.complaints_log = []
                st.session_state.last_result = None
                st.session_state.session_finished = False
                st.session_state.comment_draft = ""
                go_home_keep_changes()
                st.rerun()
