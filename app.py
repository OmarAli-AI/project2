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

# تنسيق RTL وتكبير الخط بشكل مريح
st.markdown(
    """
    <style>
        html, body, [data-testid="stAppViewContainer"], .main, .block-container {
            direction: rtl;
            text-align: right;
            font-size: 17px;
        }
        h1 { font-size: 2.15rem !important; }
        h2 { font-size: 1.55rem !important; }
        h3 { font-size: 1.25rem !important; }
        p, label, li, .stMarkdown, .stTextArea textarea, .stTextInput input {
            font-size: 1.05rem !important;
            text-align: right;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.85rem !important;
        }
        div[data-testid="stRadio"] > div {
            flex-direction: row;
            gap: 14px;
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
            "الخدمة": "غير محدد",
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
    if sector and
