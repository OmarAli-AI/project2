import re
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="مُنجِد | تحليل شكاوى العملاء",
    page_icon="📊",
    layout="centered",
)
@st.cache_resource
def load_assets():
    model = joblib.load("munjid_model.pkl")
    vectorizer = joblib.load("munjid_vectorizer.pkl")
    return model, vectorizer


model, vectorizer = load_assets()

# 1. توطين أسماء التطبيقات
APP_REPLACEMENTS = {
    "توترز": "طلبات",
    "توتيرز": "كريم",
    "مرسول": "طلبات",
    "جاهز": "كريم",
}


def replace_foreign_apps(text):
    t = str(text)
    for old, new in APP_REPLACEMENTS.items():
        t = t.replace(old, new)
    return t


# 2. تنظيف النصوص العربية
def clean_arabic_text_remove_emojis(text):
    if pd.isna(text) or not text:
        return ""
    t = re.sub(r"[\u064b-\u0652]|http\S+|www\S+", "", str(text))
    return re.sub(
        r"\s+", " ", re.sub(r"[^\w\s\u0600-\u06FF.,!?;:()\-]+", " ", t)
    ).strip()


# 3. تصنيف القطاعات
SECTORS = [
    (
        [
            "نت",
            "النت",
            "شبكة",
            "اتصال",
            "رصيد",
            "شريحة",
            "تغطية",
            "سيم",
            "خط",
            "اورنج",
            "زين",
            "ومنية",
        ],
        "شركة اتصالات أردنية",
    ),
    (
        [
            "جهاز",
            "تلفزيون",
            "شاشة",
            "موبايل",
            "هاتف",
            "كفالة",
            "تصليح",
            "سماعة",
            "لابتوب",
        ],
        "متجر أجهزة إلكترونية - إربد",
    ),
    (
        [
            "فندق",
            "غرفة",
            "غرف",
            "جناح",
            "إقامة",
            "مسبح",
            "بحر",
            "حجز",
            "افطار",
            "خدمة الغرف",
            "شاليه",
        ],
        "فندق 5 نجوم - عمان",
    ),
    (
        [
            "سوبرماركت",
            "مول",
            "بقالة",
            "جمعية",
            "سعر",
            "غالي",
            "خصم",
            "اسعار",
            "سلعة",
        ],
        "مول وسوبرماركت تجاري - عمان",
    ),
    (
        [
            "مطعم",
            "مطاعم",
            "ماكدونالدز",
            "أكل",
            "طعام",
            "وجبة",
            "شعبية",
            "فلافل",
            "شاورما",
        ],
        "مطعم مأكولات شعبية - وسط البلد",
    ),
]


def assign_precise_sector(text):
    t = str(text).lower()
    return next(
        (label for keys, label in SECTORS if any(k in t for k in keys)),
        "تطبيق توصيل طلبات أردني",
    )


# 4. تحديد الأولوية
URGENT_KEYWORDS = [
    "خصم","بارد"
    "سرقة",
    "سيء جدا",
    "فاشل",
    "تأخير",
    "بارد",
    "لم يصل",
    "تسمم",
    "نصب",
    "خدمة سيئة",
    "رديئة",
    "مش شغال",
    "لا يعمل",
    "مالح","غالي","مرتفع",
]


def assign_priority(rating, cleaned_text):
    if rating == "positive":
        return "لا تحتاج للمراجعة (No Action Needed)"
    if rating == "negative" and any(w in str(cleaned_text) for w in URGENT_KEYWORDS):
        return "عاجل (High Action Required)"
    return "منخفض (Low)"


# واجهة المستخدم
st.title("📊 نظام مُنجِد لتحليل وتصنيف الشكاوى ")
st.write("أدخل نص التعليق أو الشكوى لتحديد التقييم المتوقع، القطاع، ومستوى الأولوية.")

user_input = st.text_area(
    "نص التعليق:",
    placeholder="مثال: الطلب تأخر كثير والأكل وصل بارد والخدمة سيئة جدا...",
    height=130,
)

if st.button("تحليل التعليق"):
    if not user_input.strip():
        st.warning("الرجاء إدخال نص التعليق أولاً.")
    else:
        localized_text = replace_foreign_apps(user_input)
        cleaned_text = clean_arabic_text_remove_emojis(localized_text)
        sector = assign_precise_sector(cleaned_text)

        features = vectorizer.transform([cleaned_text])
        pred_rating = model.predict(features)[0]
        priority = assign_priority(pred_rating, cleaned_text)

        st.subheader("نتائج التحليل:")
        col1, col2, col3 = st.columns(3)
        col1.metric("التقييم المتوقع", str(pred_rating))
        col2.metric("القطاع    ", sector)
        col3.metric("الأولوية", priority.split(" (")[0])

        st.info(f"**النص بعد التنظيف:** {cleaned_text}")
