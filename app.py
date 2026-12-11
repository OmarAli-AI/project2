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

# 1. توطين أسماء التطبيقات والمنصات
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


# 2. تنظيف النص للنموذج (قريب من تنظيف التدريب)
def clean_arabic_text_remove_emojis(text):
    if pd.isna(text) or not text:
        return ""
    t = re.sub(r"[\u064b-\u0652]|http\S+|www\S+", "", str(text))
    t = re.sub(r"[^\w\s\u0600-\u06FF.,!?;:()\-]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


# تطبيع الحروف الداخلية لتسهيل مطابقة الكلمات والقواعد
def normalize_for_rules(text):
    t = str(text).lower()
    t = re.sub(r"[أإآ]", "ا", t)
    t = re.sub(r"ة", "ه", t)
    t = re.sub(r"ى", "ي", t)
    t = re.sub(r"(.)\1{2,}", r"\1\1", t)  # تقليل تكرار الحروف المبالغ فيه مثل "كثيييير"
    return t


# 3. تصنيف القطاعات
SECTORS = [
    (
        [
            "نت",
            "النت",
            "انترنت",
            "شبكه",
            "اتصال",
            "رصيد",
            "شريحه",
            "تغطيه",
            "سيم",
            "خط",
            "اورنج",
            "زين",
            "امنيه",
            "ومنيه",
            "بيفصل",
            "مقطوع",
        ],
        "شركة اتصالات أردنية",
    ),
    (
        [
            "جهاز",
            "تلفزيون",
            "شاشه",
            "موبايل",
            "هاتف",
            "كفاله",
            "تصليح",
            "سماعه",
            "لابتوب",
            "شاحن",
        ],
        "متجر أجهزة إلكترونية - إربد",
    ),
    (
        [
            "فندق",
            "غرفه",
            "غرف",
            "جناح",
            "اقامه",
            "مسبح",
            "بحر",
            "حجز",
            "افطار",
            "خدمه الغرف",
            "شاليه",
        ],
        "فندق 5 نجوم - عمان",
    ),
    (
        [
            "سوبرماركت",
            "مول",
            "بقاله",
            "جمعيه",
            "سعر",
            "غالي",
            "خصم",
            "اسعار",
            "سلعه",
            "منتج",
        ],
        "مول وسوبرماركت تجاري - عمان",
    ),
    (
        [
            "مطعم",
            "مطاعم",
            "ماكدونالدز",
            "اكل",
            "طعام",
            "وجبه",
            "شعبيه",
            "فلافل",
            "شاورما",
            "بارد",
            "تسمم",
        ],
        "مطعم مأكولات شعبية - وسط البلد",
    ),
]


def assign_precise_sector(text):
    norm_t = normalize_for_rules(text)
    return next(
        (label for keys, label in SECTORS if any(k in norm_t for k in keys)),
        "تطبيق توصيل طلبات أردني",
    )


# 4. تحديد الأولوية
URGENT_KEYWORDS = [
    "خصم",
    "سرقه",
    "سيء جدا",
    "سيئ جدا",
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
]


def assign_priority(rating, cleaned_text):
    norm_t = normalize_for_rules(cleaned_text)
    rating_str = str(rating).lower()

    if "pos" in rating_str or "ايجابي" in rating_str:
        return "لا تحتاج للمراجعة (No Action Needed)"

    if ("neg" in rating_str or "سلبي" in rating_str or rating_str != "positive") and any(
        w in norm_t for w in URGENT_KEYWORDS
    ):
        return "عاجل (High Action Required)"

    return "منخفض (Low)"


# واجهة المستخدم
st.title("📊 نظام مُنجِد لتحليل وتصنيف شكاوى العملاء")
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

        confidence_text = ""
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(features)[0]
            max_prob = max(probs) * 100
            confidence_text = f" (ثقة النموذج: {max_prob:.1f}%)"

        st.subheader("نتائج التحليل:")
        col1, col2, col3 = st.columns(3)
        col1.metric("التقييم المتوقع", f"{pred_rating}{confidence_text}")
        col2.metric("القطاع", sector)
        col3.metric("الأولوية", priority.split(" (")[0])

        st.info(f"**النص بعد التنظيف:** {cleaned_text}")
