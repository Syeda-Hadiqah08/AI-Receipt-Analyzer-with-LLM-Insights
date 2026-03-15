"""
app.py
------
Streamlit web interface for the AI-Powered Receipt Analyzer.
Orchestrates the full pipeline: Upload -> OCR -> Parse -> Analyze -> LLM Advice
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image
import io
import numpy as np
import pathlib
import os

# Internal modules
from ocr_processor import run_ocr_pipeline, get_preprocessed_pil_image, load_image_from_upload, preprocess_image
from data_parser import get_structured_data
from expense_analyzer import analyze_spending
from llm_advisor import get_llm_advice
from utils import (
    items_to_dataframe,
    category_totals_to_dataframe,
    format_currency,
    get_top_n_items,
    is_analysis_empty,
)

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="AI Receipt Analyzer",
    page_icon="🧾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom Styling — Light Theme + Fonts
# ---------------------------------------------------------------------------

st.markdown("""
<style>
    /* ── Google Fonts: Space Grotesk (headings) + Inter (body) ── */
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=Inter:wght@400;500;600&display=swap');

    /* ── Apply Inter to all elements globally ── */
    html, body, [class*="css"], .stApp, .stMarkdown, .stText,
    .stDataFrame, label, button, input, textarea, select,
    [data-testid="stSidebar"] * {
        font-family: 'Inter', sans-serif !important;
    }

    /* ── Headings use Space Grotesk ── */
    h1, h2, h3, h4, h5, h6, .main-header, .section-title {
        font-family: 'Space Grotesk', sans-serif !important;
    }

    /* ── Full app white background ── */
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stAppViewBlockContainer"],
    .main, .block-container {
        background-color: #ffffff !important;
    }

    /* ── Kill the black top header bar ── */
    [data-testid="stHeader"],
    header[data-testid="stHeader"] {
        background-color: #ffffff !important;
        border-bottom: 1px solid #e5e7eb !important;
    }

    /* ── Toolbar / deploy button area ── */
    [data-testid="stToolbar"] {
        background-color: #ffffff !important;
    }

    /* ── Sidebar light background ── */
    [data-testid="stSidebar"],
    [data-testid="stSidebarContent"] {
        background-color: #f3f4f6 !important;
    }

    /* ── File uploader — force light style ── */
    [data-testid="stFileUploader"],
    [data-testid="stFileUploadDropzone"] {
        background-color: #f9fafb !important;
        border: 2px dashed #6366f1 !important;
        border-radius: 10px !important;
    }
    [data-testid="stFileUploadDropzone"] *,
    [data-testid="stFileUploader"] * {
        color: #374151 !important;
        font-family: 'Inter', sans-serif !important;
    }

    /* ── General text ── */
    body, p, div, span, li, td, th {
        color: #111827 !important;
    }

    /* ── Main page header ── */
    .main-header {
        font-size: 2.3rem;
        font-weight: 700;
        color: #111827 !important;
        margin-bottom: 0.25rem;
        letter-spacing: -0.5px;
    }

    /* ── Sub-header description ── */
    .sub-header {
        font-size: 1.05rem;
        color: #4b5563 !important;
        margin-bottom: 2rem;
        line-height: 1.6;
        font-family: 'Inter', sans-serif !important;
    }

    /* ── Section titles ── */
    .section-title {
        font-size: 1.15rem;
        font-weight: 600;
        color: #111827 !important;
        border-left: 4px solid #6366f1;
        padding-left: 0.75rem;
        margin-bottom: 1rem;
    }

    /* ── Spending alert box ── */
    .anomaly-box {
        background: #fef3c7;
        border: 1px solid #f59e0b;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        margin-bottom: 0.5rem;
        color: #92400e !important;
        font-size: 0.95rem;
        font-family: 'Inter', sans-serif !important;
    }

    /* ── AI advice box ── */
    .advice-box {
        background: #eff6ff;
        border: 1px solid #bfdbfe;
        border-radius: 10px;
        padding: 1.3rem 1.6rem;
        font-size: 0.97rem;
        color: #1e3a5f !important;
        font-family: 'Inter', sans-serif !important;
    }
    /* Tighten paragraph and heading spacing inside the advice box */
    .advice-box p, .advice-box li {
        margin-top: 0.2rem !important;
        margin-bottom: 0.2rem !important;
        line-height: 1.6 !important;
    }
    .advice-box h1, .advice-box h2, .advice-box h3 {
        margin-top: 0.7rem !important;
        margin-bottom: 0.2rem !important;
    }

    /* ── Dataframe ── */
    .stDataFrame, .stDataFrame * {
        color: #111827 !important;
        font-family: 'Inter', sans-serif !important;
    }

    /* ── Metric labels and values ── */
    [data-testid="stMetricLabel"],
    [data-testid="stMetricValue"] {
        color: #111827 !important;
        font-family: 'Space Grotesk', sans-serif !important;
    }

    /* ── Buttons ── */
    .stButton > button,
    .stDownloadButton > button {
        font-family: 'Inter', sans-serif !important;
        font-weight: 500;
        border-radius: 8px;
    }

    /* ── Code blocks ── */
    code, pre {
        font-family: 'Courier New', monospace !important;
        background-color: #f3f4f6 !important;
        color: #111827 !important;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/receipt.png", width=80)
    st.markdown("---")
    st.markdown("""
**How to use:**
1. Upload a receipt image (JPG, PNG, JPEG).
2. Click **Analyze Receipt**.
3. Review the extracted items and spending breakdown.
4. Read your personalized AI budgeting advice.
5. Download the results as CSV or Excel.
    """)
    st.markdown("---")
    st.markdown("**Supported Formats:** JPG, JPEG, PNG")
    st.markdown("**Pipeline:**")
    st.markdown("📷 OCR → 🗂️ Parse → 📊 Analyze → 🤖 AI Advice")
    st.markdown("---")
    show_preprocessed = st.checkbox("Show preprocessed image", value=False)
    show_raw_ocr = st.checkbox("Show raw OCR text", value=False)

# ---------------------------------------------------------------------------
# Main Content
# ---------------------------------------------------------------------------

st.markdown('<div class="main-header">🤖 AI-Powered Receipt Analyzer with LLM Insights 🧾</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">This application uses Optical Character Recognition (OCR) and Google Gemini AI to automatically extract items from your receipt, categorise your spending, detect anomalies, and deliver personalised budgeting recommendations — all in seconds.</div>', unsafe_allow_html=True)

# File uploader
uploaded_file = st.file_uploader(
    "Upload Receipt Image",
    type=["jpg", "jpeg", "png"],
    help="Upload a clear photo or scan of your receipt."
)

if uploaded_file is not None:
    col_img, col_info = st.columns([1, 2])

    with col_img:
        st.markdown('<div class="section-title">📷 Uploaded Receipt</div>', unsafe_allow_html=True)
        original_image = Image.open(uploaded_file)
        st.image(original_image, caption="Original Receipt", use_container_width=True)

    with col_info:
        st.markdown('<div class="section-title">📋 File Information</div>', unsafe_allow_html=True)
        st.markdown(f"**Filename:** {uploaded_file.name}")
        st.markdown(f"**File Size:** {uploaded_file.size / 1024:.1f} KB")
        st.markdown(f"**Dimensions:** {original_image.width} × {original_image.height} px")

    st.markdown("---")
    analyze_btn = st.button("🔍 Analyze Receipt", type="primary", use_container_width=True)

    if analyze_btn:
        # ----------------------------------------------------------------
        # Step 1: OCR
        # ----------------------------------------------------------------
        with st.spinner("🔬 Preprocessing image and running OCR..."):
            try:
                uploaded_file.seek(0)
                raw_text = run_ocr_pipeline(uploaded_file)
            except Exception as e:
                st.error(f"OCR failed: {e}")
                st.stop()

        if show_preprocessed:
            st.markdown('<div class="section-title">🔧 Preprocessed Image</div>', unsafe_allow_html=True)
            uploaded_file.seek(0)
            pre_img = get_preprocessed_pil_image(uploaded_file)
            st.image(pre_img, caption="After preprocessing (grayscale + threshold)", use_container_width=True)

        if show_raw_ocr:
            st.markdown('<div class="section-title">📝 Raw OCR Output</div>', unsafe_allow_html=True)
            st.code(raw_text, language="text")

        # ----------------------------------------------------------------
        # Step 2: Parse
        # ----------------------------------------------------------------
        with st.spinner("🗂️ Parsing and structuring OCR text..."):
            items = get_structured_data(raw_text)

        if not items:
            st.warning(
                "⚠️ No line items could be extracted from this receipt. "
                "Please ensure the image is clear and well-lit, then try again."
            )
            st.stop()

        # ----------------------------------------------------------------
        # Step 3: Expense Analysis
        # ----------------------------------------------------------------
        with st.spinner("📊 Running expense analysis..."):
            analysis = analyze_spending(items)

        if is_analysis_empty(analysis):
            st.warning("⚠️ The analysis returned no usable data. Please try a clearer image.")
            st.stop()

        st.success(f"✅ Successfully extracted **{len(items)}** line items from the receipt.")
        st.markdown("---")

        # ----------------------------------------------------------------
        # Section: Key Metrics
        # ----------------------------------------------------------------
        st.markdown('<div class="section-title">💰 Spending Summary</div>', unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("Total Spending", format_currency(analysis['grand_total']))
        with m2:
            st.metric("Items Extracted", len(items))
        with m3:
            st.metric("Categories Found", len(analysis['category_totals']))
        with m4:
            top_cat = max(analysis['category_totals'], key=analysis['category_totals'].get) if analysis['category_totals'] else "—"
            st.metric("Top Category", top_cat)

        st.markdown("---")

        # ----------------------------------------------------------------
        # Section: Extracted Items Table + Download
        # ----------------------------------------------------------------
        st.markdown('<div class="section-title">🗃️ Extracted Line Items</div>', unsafe_allow_html=True)
        items_df = items_to_dataframe(analysis['items'])
        st.dataframe(
            items_df.style.format({'Unit Price': '{:.2f}', 'Total': '{:.2f}'}),
            use_container_width=True,
            hide_index=True,
        )

        dl_col1, dl_col2 = st.columns(2)
        with dl_col1:
            csv_items = items_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download Items as CSV",
                data=csv_items,
                file_name="receipt_items.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with dl_col2:
            excel_items_buf = io.BytesIO()
            items_df.to_excel(excel_items_buf, index=False, sheet_name="Items")
            st.download_button(
                label="⬇️ Download Items as Excel",
                data=excel_items_buf.getvalue(),
                file_name="receipt_items.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )

        st.markdown("---")

        # ----------------------------------------------------------------
        # Section: Category Breakdown (Charts + Table + Download)
        # ----------------------------------------------------------------
        st.markdown('<div class="section-title">📊 Spending by Category</div>', unsafe_allow_html=True)

        cat_df = category_totals_to_dataframe(
            analysis['category_totals'],
            analysis['category_percentages']
        )

        chart_col, table_col = st.columns([3, 2])

        with chart_col:
            fig_pie = px.pie(
                cat_df,
                names='Category',
                values='Amount',
                title='Spending Distribution by Category',
                color_discrete_sequence=px.colors.qualitative.Pastel,
                hole=0.35,
            )
            fig_pie.update_traces(textposition='inside', textinfo='percent+label')
            fig_pie.update_layout(
                showlegend=False,
                margin=dict(t=40, b=10, l=10, r=10),
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#111827', family='Inter'),
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        with table_col:
            fig_bar = px.bar(
                cat_df,
                x='Amount',
                y='Category',
                orientation='h',
                title='Amount Spent per Category',
                color='Amount',
                color_continuous_scale='Blues',
                text='Amount',
            )
            fig_bar.update_traces(texttemplate='%{text:.2f}', textposition='outside')
            fig_bar.update_layout(
                showlegend=False,
                coloraxis_showscale=False,
                yaxis={'categoryorder': 'total ascending'},
                margin=dict(t=40, b=10, l=10, r=60),
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#111827', family='Inter'),
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        st.dataframe(
            cat_df.style.format({'Amount': '{:.2f}', 'Percentage (%)': '{:.1f}%'}),
            use_container_width=True,
            hide_index=True,
        )

        dl_col3, dl_col4 = st.columns(2)
        with dl_col3:
            csv_cat = cat_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download Category Summary as CSV",
                data=csv_cat,
                file_name="category_summary.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with dl_col4:
            excel_cat_buf = io.BytesIO()
            with pd.ExcelWriter(excel_cat_buf, engine="openpyxl") as writer:
                items_df.to_excel(writer, index=False, sheet_name="Items")
                cat_df.to_excel(writer, index=False, sheet_name="Category Summary")
            st.download_button(
                label="⬇️ Download Full Report as Excel",
                data=excel_cat_buf.getvalue(),
                file_name="receipt_full_report.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )

        st.markdown("---")

        # ----------------------------------------------------------------
        # Section: Anomalies
        # ----------------------------------------------------------------
        if analysis['anomalies']:
            st.markdown('<div class="section-title">⚠️ Spending Alerts</div>', unsafe_allow_html=True)
            for alert in analysis['anomalies']:
                st.markdown(f'<div class="anomaly-box">{alert}</div>', unsafe_allow_html=True)
            st.markdown("---")

        # ----------------------------------------------------------------
        # Section: Top Items
        # ----------------------------------------------------------------
        st.markdown('<div class="section-title">🏆 Top 5 Most Expensive Items</div>', unsafe_allow_html=True)
        top_items = get_top_n_items(analysis['items'], n=5)
        top_df = items_to_dataframe(top_items)
        st.dataframe(
            top_df.style.format({'Unit Price': '{:.2f}', 'Total': '{:.2f}'}),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("---")

        # ----------------------------------------------------------------
        # Section: AI Budgeting Advice
        # ----------------------------------------------------------------
        st.markdown('<div class="section-title">🤖 AI-Generated Budgeting Advice</div>', unsafe_allow_html=True)

        with st.spinner("🧠 Generating personalized financial advice..."):
            raw_result = get_llm_advice(analysis)

        # Handle both old (str) and new (3-tuple) return formats defensively
        if isinstance(raw_result, tuple):
            advice, advice_status, advice_error = raw_result
        else:
            advice        = raw_result
            advice_status = "fallback" if "Rule-Based" in str(raw_result) else "gemini"
            advice_error  = ""

        # Show status banner
        if advice_status == "gemini":
            st.success(f"✅ {advice_error}")
        else:
            gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
            if not gemini_key:
                st.warning(
                    "⚠️ **GEMINI_API_KEY not found in .env file.** "
                    "Create a `.env` file in your project folder containing exactly:\n\n"
                    "`GEMINI_API_KEY=your_key_here`\n\n"
                    "Get a free key at https://aistudio.google.com/app/apikey"
                )
            else:
                st.error(
                    f"⚠️ **Gemini API call failed** — showing rule-based advice.\n\n"
                    f"**Error:** `{advice_error}`\n\n"
                    "Common causes: invalid API key, no internet, or model unavailable on your plan. "
                    "Check the terminal running Streamlit for detailed logs."
                )

        # Render advice
        with st.container():
            st.markdown('<div class="advice-box">', unsafe_allow_html=True)
            st.markdown(advice)
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("---")
        st.caption("Powered by Google Gemini · Receipt Analyzer v1.0 · SMIT Hackathon Project")

else:
    # Landing state — no file uploaded yet
    st.info("👆 Please upload a receipt image using the uploader above to begin analysis.")

    st.markdown("---")
    st.markdown("### 📌 What This App Does")
    cols = st.columns(4)
    steps = [
        ("📷", "OCR Extraction", "Preprocesses your receipt image and extracts text using Tesseract OCR."),
        ("🗂️", "Data Parsing", "Cleans OCR output and structures it into item names, quantities, and prices."),
        ("📊", "Spending Analysis", "Categorises items and computes spending breakdowns with anomaly detection."),
        ("🤖", "AI Advice", "Sends structured data to Google Gemini and returns personalised budgeting recommendations."),
    ]
    for col, (icon, title, desc) in zip(cols, steps):
        with col:
            st.markdown(f"**{icon} {title}**")
            st.markdown(f"<small>{desc}</small>", unsafe_allow_html=True)