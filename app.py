import re
from datetime import datetime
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


# تهيئة حالة التطبيق
if "step" not in st.session_state:
    st.session_state.step = 1
if "selected_sector" not in st.session_state:
    st.session_state.selected_sector = None
if "selected_service" not in st.session_state:
    st.session_state.selected_service = None
if "complaints_log" not in st.session_state:
    st.session_state.complaints_log = []
if "target_count" not in st.session_state:
    st.session_state.target_count = 10
if "session_finished" not in st.session_state:
    st.session_state.session_finished = False
if "last_result" not in st.session_state:
    st.session_state.last_result = None

st.title("📊 نظام مُنجِد لتحليل وتصنيف شكاوى العملاء")

# =========================================================
# شريط التحكم في عدد الشكاوى وإنهاء/استكمال الجلسة
# =========================================================
with st.container(border=True):
    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([1.4, 1.4, 1.2, 1.2])
    with ctrl1:
        use_limit = st.checkbox("تحديد عدد مستهدف للشكاوى", value=True)
    with ctrl2:
        if use_limit:
            st.session_state.target_count = st.number_input(
                "عدد الشكاوى المطلوب:",
                min_value=1,
                max_value=500,
                value=int(st.session_state.target_count),
                step=1,
            )
    with ctrl3:
        current_total = len(st.session_state.complaints_log)
        if use_limit:
            st.metric("التقدم", f"{current_total} / {st.session_state.target_count}")
        else:
            st.metric("عدد الشكاوى المدخلة", current_total)
    with ctrl4:
        st.write("")
        if not st.session_state.session_finished:
            if st.button("⏹️ إنهاء وعرض الملخص", use_container_width=True):
                st.session_state.session_finished = True
                st.rerun()
        else:
            if st.button("▶️ استكمال إضافة شكاوى", use_container_width=True):
                st.session_state.session_finished = False
                st.rerun()

    if use_limit and st.session_state.target_count > 0:
        progress_ratio = min(current_total / st.session_state.target_count, 1.0)
        st.progress(progress_ratio)

# =========================================================
# القسم الأول: مسار تقديم الشكوى بالأزرار (يتوقف عند الإنهاء أو اكتمال العدد)
# =========================================================
reached_limit = use_limit and len(st.session_state.complaints_log) >= st.session_state.target_count

if st.session_state.session_finished:
    st.success("تم إنهاء جلسة إدخال الشكاوى. يمكنك مراجعة الداشبورد والتقسيمة الكاملة بالأسفل، أو الضغط على (استكمال إضافة شكاوى) في أي وقت.")
elif reached_limit:
    st.success(
        f"تم الوصول للعدد المطلوب ({st.session_state.target_count} شكوى). "
        "يمكنك رفع العدد المطلوب من الأعلى إذا أردت إضافة شكاوى أخرى، أو مراجعة الداشبورد بالأسفل."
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
                    st.session_state.step = 2
                    st.rerun()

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
            analyze_clicked = st.button("تحليل وتسجيل الشكوى", use_container_width=True)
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
                    pred_rating = str(model.predict(features)[0])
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
                        "الخدمة": st.session_state.selected_service,
                        "التقييم المتوقع": pred_rating,
                        "الأولوية": priority_short,
                        "الثقة (%)": confidence_val,
                        "النص الأصلي": user_input.strip(),
                        "النص بعد التنظيف": cleaned_text,
                    }

                    st.session_state.complaints_log.append(result_obj)
                    st.session_state.last_result = {
                        **result_obj,
                        "confidence_sub": confidence_sub,
                    }
                    st.rerun()

# عرض بطاقات آخر شكوى تم تحليلها (بنفس الشكل الأول)
if st.session_state.last_result:
    lr = st.session_state.last_result
    st.subheader("نتائج تحليل آخر شكوى (التقسيمة الكاملة):")
    col1, col2, col3, col4 = st.columns([1.1, 1.4, 1.2, 1])
    with col1:
        st.markdown(
            render_card("التقييم المتوقع", lr["التقييم المتوقع"], lr["confidence_sub"]),
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            render_card("القطاع", lr["القطاع"]),
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            render_card("الخدمة / القسم", lr["الخدمة"]),
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            render_card("الأولوية", lr["الأولوية"]),
            unsafe_allow_html=True,
        )
    st.info(f"**النص بعد التنظيف:** {lr['النص بعد التنظيف']}")

# =========================================================
# القسم الثاني: اللوحة المباشرة (Live Dashboard) في نفس الصفحة
# =========================================================
st.divider()
st.header("📈 اللوحة المباشرة للشكاوى")

log_data = st.session_state.complaints_log
if not log_data:
    st.info("لم يتم تسجيل أي شكوى بعد. بمجرد إضافة أول شكوى بالأعلى ستظهر الأرقام والرسوم البيانية هنا مباشرة.")
else:
    df_log = pd.DataFrame(log_data)

    total_count = len(df_log)
    urgent_count = int((df_log["الأولوية"] == "عاجل").sum())
    neg_count = int(
        df_log["التقييم المتوقع"].astype(str).str.lower().str.contains("neg|سلبي").sum()
    )
    active_sectors = int(df_log["القطاع"].nunique())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("إجمالي الشكاوى", total_count)
    k2.metric("شكاوى عاجلة", urgent_count)
    k3.metric("تقييمات سلبية", neg_count)
    k4.metric("القطاعات النشطة", active_sectors)

    st.write("")

    f1, f2 = st.columns(2)
    with f1:
        sector_filter = st.multiselect(
            "تصفية حسب القطاع:",
            options=sorted(df_log["القطاع"].unique()),
            default=sorted(df_log["القطاع"].unique()),
        )
    with f2:
        priority_filter = st.multiselect(
            "تصفية حسب الأولوية:",
            options=sorted(df_log["الأولوية"].unique()),
            default=sorted(df_log["الأولوية"].unique()),
        )

    filtered_df = df_log[
        df_log["القطاع"].isin(sector_filter)
        & df_log["الأولوية"].isin(priority_filter)
    ]

    ch1, ch2, ch3, ch4 = st.columns(4)
    with ch1:
        st.markdown("**حسب القطاع**")
        st.bar_chart(filtered_df["القطاع"].value_counts())

    with ch2:
        st.markdown("**حسب الخدمة / القسم**")
        st.bar_chart(filtered_df["الخدمة"].value_counts())

    with ch3:
        st.markdown("**حسب التقييم المتوقع**")
        st.bar_chart(filtered_df["التقييم المتوقع"].value_counts())

    with ch4:
        st.markdown("**حسب الأولوية**")
        st.bar_chart(filtered_df["الأولوية"].value_counts())

    st.subheader("سجل الشكاوى التفصيلي (التقسيمة الكاملة)")
    st.dataframe(filtered_df, use_container_width=True, hide_index=True)

    csv_bytes = filtered_df.to_csv(index=False).encode("utf-8-sig")
    c_dl, c_clr = st.columns([1.5, 1])
    with c_dl:
        st.download_button(
            label="⬇️ تحميل السجل بصيغة CSV",
            data=csv_bytes,
            file_name="munjid_complaints_log.csv",
            mime="text/csv",
        )
    with c_clr:
        if st.button("🗑️ مسح سجل الشكاوى بالكامل"):
            st.session_state.complaints_log = []
            st.session_state.last_result = None
            st.session_state.session_finished = False
            st.session_state.step = 1
            st.rerun()
