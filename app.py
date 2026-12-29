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

DATASET_CANDIDATES = [
    "DS after preprocessing.csv",
    os.path.join("data", "DS after preprocessing.csv"),
    "complaints_dataset.csv",
]


@st.cache_resource
def load_assets():
    model = joblib.load("munjid_model.pkl")
    vectorizer = joblib.load("munjid_vectorizer.pkl")
    return model, vectorizer


@st.cache_data
def load_dataset(candidates: list[str]):
    existing_path = next((p for p in candidates if os.path.exists(p)), None)
    if not existing_path:
        return None, None, candidates[0]

    try:
        if existing_path.lower().endswith((".xlsx", ".xls")):
            df = pd.read_excel(existing_path)
        else:
            df = pd.read_csv(existing_path)
    except Exception:
        return None, None, existing_path

    if df is None or df.empty:
        return None, None, existing_path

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
        return None, None, existing_path

    cleaned_series = df[text_col].dropna().astype(str).str.strip()
    cleaned_series = cleaned_series[cleaned_series != ""]
    if cleaned_series.empty:
        return None, None, existing_path

    return df.loc[cleaned_series.index].copy(), text_col, existing_path


model, vectorizer = load_assets()
dataset_df, dataset_text_col, resolved_dataset_path = load_dataset(
    DATASET_CANDIDATES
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


def assign_priority(rating, cleaned_text):
    norm_t = normalize_for_rules(cleaned_text)
    rating_str = str(rating).lower()

    if any(w in norm_t for w in STRONG_COMPLAINT_WORDS):
        return "عاجل (High Action Required)"

    if "pos" in rating_str or "ايجابي" in rating_str:
        return "لا تحتاج للمراجعة (No Action Needed)"

    if (
        "neg" in rating_str or "سلبي" in rating_str or rating_str != "positive"
    ) and any(w in norm_t for w in URGENT_KEYWORDS):
        return "عاجل (High Action Required)"

    return "منخفض (Low)"


def pick_random_dataset_comment(df: pd.DataFrame, text_col: str, sector: str | None):
    pool = df
    sector_col = next(
        (c for c in ["sector", "company", "القطاع", "القسم"] if c in df.columns),
        None,
    )
    if sector and sector_col:
        matched = df[df[sector_col].astype(str).str.strip() == sector]
        if not matched.empty:
            pool = matched
    sampled_row = pool.sample(n=1).iloc[0]
    return str(sampled_row[text_col]).strip()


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


def make_hbar(series, x_title, y_title, color="#38bdf8"):
    df_c = series.reset_index()
    df_c.columns = [y_title, x_title]
    max_val = int(df_c[x_title].max()) if not df_c.empty else 1
    tick_max = max(1, max_val)
    return (
        alt.Chart(df_c)
        .mark_bar(cornerRadiusEnd=6, color=color)
        .encode(
            x=alt.X(
                f"{x_title}:Q",
                title=x_title,
                axis=alt.Axis(
                    format="d", tickMinStep=1, values=list(range(0, tick_max + 1))
                ),
                scale=alt.Scale(domain=[0, tick_max]),
            ),
            y=alt.Y(f"{y_title}:N", sort="-x", title=y_title),
            tooltip=[y_title, alt.Tooltip(f"{x_title}:Q", format="d")],
        )
        .properties(height=230)
    )


def make_donut(series, label_col):
    df_d = series.reset_index()
    df_d.columns = [label_col, "العدد"]
    return (
        alt.Chart(df_d)
        .mark_arc(innerRadius=52, outerRadius=92)
        .encode(
            theta=alt.Theta("العدد:Q"),
            color=alt.Color(f"{label_col}:N", legend=alt.Legend(title=label_col)),
            tooltip=[label_col, alt.Tooltip("العدد:Q", format="d")],
        )
        .properties(height=230)
    )


# تهيئة حالة التطبيق
if "step" not in st.session_state:
    st.session_state.step = 1
if "selected_sector" not in st.session_state:
    st.session_state.selected_sector = None
if "selected_service" not in st.session_state:
    st.session_state.selected_service = None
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

st.title("📊 نظام مُنجِد لتحليل وتصنيف شكاوى العملاء")

current_total = len(st.session_state.complaints_log)

# =========================================================
# خيار إنهاء أو متابعة الإدخال (يظهر بعد إضافة تعليق واحد أو أكثر)
# =========================================================
if current_total > 0:
    with st.container(border=True):
        info_col, act_col1, act_col2 = st.columns([2, 1.2, 1.2])
        with info_col:
            label_count = (
                "تعليق واحد" if current_total == 1 else f"{current_total} تعليقات"
            )
            st.markdown(
                f"**تم تسجيل {label_count} حتى الآن.** هل تريد إضافة تعليق آخر أم إنهاء الإدخال؟"
            )
        with act_col1:
            if st.button(
                "✍️ كتابة تعليق آخر",
                key="btn_add_another",
                use_container_width=True,
            ):
                st.session_state.session_finished = False
                st.session_state.step = 1
                st.session_state.selected_sector = None
                st.session_state.selected_service = None
                st.session_state.comment_draft = ""
                st.rerun()
        with act_col2:
            if not st.session_state.session_finished:
                if st.button(
                    "⏹️ إنهاء", key="btn_finish_top", use_container_width=True
                ):
                    st.session_state.session_finished = True
                    st.rerun()
            else:
                st.success("تم الإنهاء")

# =========================================================
# القسم الأول: مسار تقديم الشكوى بالأزرار
# =========================================================
if st.session_state.session_finished:
    st.info(
        "تم إنهاء إدخال التعليقات. يمكنك مراجعة النتائج والداشبورد بالأسفل، "
        "أو الضغط على **كتابة تعليق آخر** بالأعلى إذا رغبت بإضافة تعليق جديد."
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
                    st.session_state.comment_draft = ""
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
                if st.button(
                    "🎲 سحب تعليق عشوائي من الداتا سيت", use_container_width=False
                ):
                    st.session_state.comment_draft = pick_random_dataset_comment(
                        dataset_df,
                        dataset_text_col,
                        st.session_state.selected_sector,
                    )
                    st.rerun()
            else:
                st.warning(
                    f"لم يتم العثور على ملف الداتا سيت ({resolved_dataset_path}) أو لا يحتوي على عمود نصي صالح. "
                    "يمكنك كتابة التعليق يدوياً أو وضع الملف بنفس الاسم بجانب الكود."
                )

        user_input = st.text_area(
            "نص التعليق:",
            value=st.session_state.comment_draft,
            placeholder="مثال: الطلب تأخر كثير والأكل وصل بارد والخدمة سيئة جدا...",
            height=130,
        )
        st.session_state.comment_draft = user_input

        btn_col1, btn_col2, btn_col3 = st.columns([1.2, 1.2, 1.2])
        with btn_col1:
            analyze_clicked = st.button(
                "تحليل وتسجيل الشكوى", use_container_width=True
            )
        with btn_col2:
            if st.button("⬅️ رجوع للخدمات", use_container_width=True):
                st.session_state.step = 2
                st.rerun()
        with btn_col3:
            if st.button("⏹️ إنهاء الآن", use_container_width=True):
                st.session_state.session_finished = True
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
                    st.session_state.comment_draft = ""
                    st.rerun()

# عرض بطاقات آخر شكوى تم تحليلها (التقسيمة الكاملة)
if st.session_state.last_result:
    lr = st.session_state.last_result
    st.subheader("نتائج تحليل آخر شكوى (التقسيمة الكاملة):")
    col1, col2, col3, col4 = st.columns([1.1, 1.4, 1.2, 1])
    with col1:
        st.markdown(
            render_card(
                "التقييم المتوقع", lr["التقييم المتوقع"], lr["confidence_sub"]
            ),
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
# القسم الثاني: اللوحة المباشرة (Live Dashboard) بعناصر متنوعة
# =========================================================
st.divider()
st.header("📈 اللوحة المباشرة للشكاوى")

log_data = st.session_state.complaints_log
if not log_data:
    st.info(
        "لم يتم تسجيل أي شكوى بعد. بمجرد إضافة تعليق بالأعلى ستظهر الأرقام والرسوم البيانية هنا مباشرة."
    )
else:
    df_log = pd.DataFrame(log_data)

    total_count = len(df_log)
    urgent_count = int((df_log["الأولوية"] == "عاجل").sum())
    neg_count = int(
        df_log["التقييم المتوقع"]
        .astype(str)
        .str.lower()
        .str.contains("neg|سلبي")
        .sum()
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

    row1_c1, row1_c2 = st.columns(2)
    with row1_c1:
        with st.container(border=True):
            st.markdown("**🏢 توزيع الشكاوى حسب القطاع (أعمدة أفقية)**")
            st.altair_chart(
                make_hbar(
                    filtered_df["القطاع"].value_counts(),
                    "عدد الشكاوى",
                    "القطاع",
                    "#38bdf8",
                ),
                use_container_width=True,
            )

    with row1_c2:
        with st.container(border=True):
            st.markdown("**🛠️ توزيع الشكاوى حسب الخدمة / القسم (أعمدة أفقية)**")
            st.altair_chart(
                make_hbar(
                    filtered_df["الخدمة"].value_counts(),
                    "عدد الشكاوى",
                    "الخدمة",
                    "#a78bfa",
                ),
                use_container_width=True,
            )

    row2_c1, row2_c2 = st.columns(2)
    with row2_c1:
        with st.container(border=True):
            st.markdown("**💬 نسبة التقييم المتوقع (مخطط حلقي Donut)**")
            st.altair_chart(
                make_donut(
                    filtered_df["التقييم المتوقع"].value_counts(),
                    "التقييم المتوقع",
                ),
                use_container_width=True,
            )

    with row2_c2:
        with st.container(border=True):
            st.markdown("**🚨 توزيع الأولويات (أعمدة أفقية)**")
            st.altair_chart(
                make_hbar(
                    filtered_df["الأولوية"].value_counts(),
                    "عدد الشكاوى",
                    "الأولوية",
                    "#f97316",
                ),
                use_container_width=True,
            )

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
            st.session_state.comment_draft = ""
            st.session_state.step = 1
            st.rerun()
