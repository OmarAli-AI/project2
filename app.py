import re
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="مُنجِد | تحليل شكاوى العملاء",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource
def load_assets():
    model = joblib.load("munjid_model.pkl")
    vectorizer = joblib.load("munjid_vectorizer.pkl")
    return model, vectorizer


model, vectorizer = load_assets()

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
    "ماكدونالدز الأردن": [
        "الأكل والوجبات",
        "خدمة العملاء",
        "المكان والنظافة",
        "الطلبات والتوصيل",
    ],
}

SECTORS = [
    (
        [
            "توصيل",
            "مندوب",
            "سائق",
            "كابتن",
            "وصل",
            "وصول",
            "تاخر",
            "تأخر",
            "متاخر",
            "متأخر",
            "الطلب",
            "اوردر",
            "طلبات",
            "كريم",
        ],
        "تطبيق توصيل طلبات أردني",
    ),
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
            "تلفون",
            "كفاله",
            "تصليح",
            "سماعه",
            "لابتوب",
            "شاحن",
            "بطاريه",
            "كاميرا",
            "مستعمل",
            "مفتوح",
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
            "ماكدونالدز",
            "ماك",
            "مطعم",
            "مطاعم",
            "اكل",
            "طعام",
            "وجبه",
            "شعبيه",
            "فلافل",
            "شاورما",
            "بارد",
            "تسمم",
        ],
        "ماكدونالدز الأردن",
    ),
]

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


def normalize_for_rules(text):
    t = str(text).lower()
    t = re.sub(r"[أإآ]", "ا", t)
    t = re.sub(r"ة", "ه", t)
    t = re.sub(r"ى", "ي", t)
    t = re.sub(r"(.)\1{2,}", r"\1\1", t)
    return t


def is_unclear_or_gibberish(text):
    words = re.findall(r"[\u0600-\u06FFa-zA-Z]+", str(text))
    if not words:
        return True, "النص المدخل لا يحتوي على كلمات واضحة؛ يرجى كتابة تعليق أو شكوى مفهومة."
    if any(len(w) > 12 for w in words):
        return (
            True,
            "يبدو أن النص يحتوي على كلمة أو سلسلة أحرف طويلة غير واضحة أو عشوائية؛ يرجى إدخال نص مفهوم.",
        )
    return False, ""


def assign_precise_sector(text):
    norm_t = normalize_for_rules(text)
    words = set(norm_t.split())
    if "زين" in words or "شركه زين" in norm_t:
        return "شركة اتصالات أردنية"
    return next(
        (label for keys, label in SECTORS if any(k in norm_t for k in keys)),
        "تطبيق توصيل طلبات أردني",
    )


def assign_priority(rating, cleaned_text):
    norm_t = normalize_for_rules(cleaned_text)
    rating_str = str(rating).lower()

    if any(w in norm_t for w in STRONG_COMPLAINT_WORDS):
        return "عاجل (High Action Required)"

    if "pos" in rating_str or "ايجابي" in rating_str:
        return "لا تحتاج للمراجعة (No Action Needed)"

    if ("neg" in rating_str or "سلبي" in rating_str or rating_str != "positive") and any(
        w in norm_t for w in URGENT_KEYWORDS
    ):
        return "عاجل (High Action Required)"

    return "منخفض (Low)"


def render_card(title, value, subtext=""):
    sub_html = (
        f'<div style="font-size:14px; color:#cbd5e1; margin-top:6px;">{subtext}</div>'
        if subtext
        else ""
    )
    return f"""
    <div style="
        background-color:#1e293b;
        border:1px solid #334155;
        border-radius:12px;
        padding:16px 18px;
        margin-bottom:10px;
        white-space:normal;
        word-wrap:break-word;
        overflow-wrap:break-word;
    ">
        <div style="font-size:14px; color:#94a3b8; margin-bottom:8px;">{title}</div>
        <div style="font-size:21px; font-weight:700; color:#f8fafc; line-height:1.45;">{value}</div>
        {sub_html}
    </div>
    """


# تهيئة حالة التنقل بين الصفحات
if "step" not in st.session_state:
    st.session_state.step = 1
if "selected_sector" not in st.session_state:
    st.session_state.selected_sector = None
if "selected_service" not in st.session_state:
    st.session_state.selected_service = None

st.title("📊 نظام مُنجِد لتحليل وتصنيف شكاوى العملاء")

# ---------------- الصفحة 1: اختيار القطاع ----------------
if st.session_state.step == 1:
    st.subheader("1. اختر القطاع الذي تريد تقديم الشكوى عليه:")
    sector_list = list(SECTOR_SERVICES.keys())
    cols = st.columns(2)
    for i, sector in enumerate(sector_list):
        with cols[i % 2]:
            if st.button(sector, key=f"sec_{i}", use_container_width=True):
                st.session_state.selected_sector = sector
                st.session_state.selected_service = None
                st.session_state.step = 2
                st.rerun()

# ---------------- الصفحة 2: اختيار الخدمة ----------------
elif st.session_state.step == 2:
    st.info(f"**القطاع المختار:** {st.session_state.selected_sector}")
    st.subheader("2. اختر الخدمة أو القسم المرتبط بالشكوى:")

    services = SECTOR_SERVICES[st.session_state.selected_sector]
    cols = st.columns(2)
    for i, service in enumerate(services):
        with cols[i % 2]:
            if st.button(service, key=f"srv_{i}", use_container_width=True):
                st.session_state.selected_service = service
                st.session_state.step = 3
                st.rerun()

    st.write("")
    if st.button("⬅️ رجوع لاختيار القطاع"):
        st.session_state.step = 1
        st.rerun()

# ---------------- الصفحة 3: كتابة الشكوى والتحليل ----------------
elif st.session_state.step == 3:
    st.info(
        f"**القطاع:** {st.session_state.selected_sector}  |  **الخدمة:** {st.session_state.selected_service}"
    )
    st.subheader("3. اكتب نص الشكوى أو التعليق:")

    user_input = st.text_area(
        "نص التعليق:",
        placeholder="مثال: الطلب تأخر كثير والأكل وصل بارد والخدمة سيئة جدا...",
        height=130,
    )

    btn_col1, btn_col2, btn_col3 = st.columns([1.2, 1.2, 1.2])
    with btn_col1:
        analyze_clicked = st.button("تحليل التعليق", use_container_width=True)
    with btn_col2:
        if st.button("⬅️ رجوع للخدمات", use_container_width=True):
            st.session_state.step = 2
            st.rerun()
    with btn_col3:
        if st.button("🔄 شكوى جديدة", use_container_width=True):
            st.session_state.step = 1
            st.session_state.selected_sector = None
            st.session_state.selected_service = None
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
                pred_rating = model.predict(features)[0]
                priority = assign_priority(pred_rating, cleaned_text)

                confidence_sub = ""
                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba(features)[0]
                    max_prob = max(probs) * 100
                    confidence_sub = f"ثقة النموذج: {max_prob:.1f}%"

                st.subheader("نتائج التحليل:")
                col1, col2, col3, col4 = st.columns([1.1, 1.4, 1.2, 1])

                with col1:
                    st.markdown(
                        render_card("التقييم المتوقع", str(pred_rating), confidence_sub),
                        unsafe_allow_html=True,
                    )
                with col2:
                    st.markdown(
                        render_card("القطاع", st.session_state.selected_sector),
                        unsafe_allow_html=True,
                    )
                with col3:
                    st.markdown(
                        render_card("الخدمة / القسم", st.session_state.selected_service),
                        unsafe_allow_html=True,
                    )
                with col4:
                    st.markdown(
                        render_card("الأولوية", priority.split(" (")[0]),
                        unsafe_allow_html=True,
                    )

                st.info(f"**النص بعد التنظيف:** {cleaned_text}")
