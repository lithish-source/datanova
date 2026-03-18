"""
app.py
------
Streamlit dashboard for the DataNova pipeline.

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

import io
import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import plotly.express as px
import streamlit as st
import yaml
from PIL import Image

# Suppress DecompressionBombError for huge generated charts
Image.MAX_IMAGE_PIXELS = None

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DataNova · Analytics Dashboard",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* Hero banner */
.hero { background: linear-gradient(135deg, #1a1d27 0%, #0f1117 100%);
        border-radius: 16px; padding: 2rem 2.5rem; margin-bottom: 1.5rem;
        border: 1px solid #2a2d3e; }
.hero h1 { color: #4f86c6; font-size: 2.2rem; font-weight: 700; margin: 0; }
.hero p  { color: #8a8fa8; margin: .4rem 0 0; font-size: 1rem; }

/* KPI metric cards */
.kpi-card { background: #1a1d27; border-radius: 12px; padding: 1rem 1.5rem;
            border: 1px solid #2a2d3e; text-align: center; }
.kpi-val  { font-size: 1.8rem; font-weight: 700; color: #4f86c6; }
.kpi-lbl  { color: #8a8fa8; font-size: .8rem; margin-top: .2rem; }

/* Sidebar */
div[data-testid="stSidebar"] { background: #1a1d27; }

/* Badges */
.step-badge { display:inline-block; background:#4f86c6; color:#fff;
              border-radius:6px; padding:.15rem .5rem; font-size:.75rem;
              font-weight:600; margin-right:.5rem; }

/* Hide default file limit text (works across different Streamlit versions) */
[data-testid="stFileUploader"] small,
[data-testid="stFileUploadDropzone"] small,
[data-testid="stFileUploadDropzoneInstructions"] > div > small,
[data-testid="stFileUploadDropzoneInstructions"] > div:nth-child(2),
[data-testid="stFileUploadDropzoneInstructions"] > div + div,
[data-testid="stFileUploadDropzone"] div[data-testid="stMarkdownContainer"] small,
.stFileUploader small {
    display: none !important;
    opacity: 0 !important;
    visibility: hidden !important;
    height: 0px !important;
    margin: 0 !important;
    padding: 0 !important;
}

/* Step cards for welcome page */
.step-card { background: #1a1d27; border: 1px solid #2a2d3e; border-radius: 12px;
             padding: 1.5rem; text-align: center; height: 100%; }
.step-card h4 { color: #4f86c6; margin: 0.5rem 0 0.3rem; font-size: 1rem; }
.step-card p  { color: #8a8fa8; font-size: 0.85rem; margin: 0; }
.step-num { display: inline-block; background: #4f86c6; color: #fff;
            border-radius: 50%; width: 28px; height: 28px; line-height: 28px;
            font-size: 0.85rem; font-weight: 700; }

/* Section separator */
.section-sep { border: none; border-top: 1px solid #2a2d3e; margin: 1.5rem 0; }

/* Insight card */
.insight-card { background: #1a1d27; border: 1px solid #2a2d3e;
                border-radius: 10px; padding: 1rem 1.2rem; margin-bottom: 0.6rem; }
.insight-card strong { color: #4f86c6; }
.insight-card span   { color: #e0e0e0; font-size: 0.9rem; }
</style>
""", unsafe_allow_html=True)


# ── Helpers (backend logic — untouched) ────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_config(path: str = "config.yaml") -> Dict[str, Any]:
    if os.path.isfile(path):
        with open(path, "r") as f:
            return yaml.safe_load(f) or {}
    return {}


@st.cache_data(show_spinner=False)
def run_pipeline_cached(file_bytes: bytes, filename: str) -> Dict[str, Any]:
    """Run the full pipeline on uploaded bytes; cache by content hash."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent))

    from src.data_loader import DataLoader
    from src.preprocess import Preprocessor
    from src.eda import EDAAnalyzer
    from src.visualize import VisualizationEngine
    from src.report_generator import ReportGenerator

    suffix = Path(filename).suffix
    tmp = tempfile.mkdtemp()
    input_path = os.path.join(tmp, filename)
    with open(input_path, "wb") as f:
        f.write(file_bytes)

    cfg = load_config()

    graphs_dir  = os.path.join(tmp, "graphs")
    reports_dir = os.path.join(tmp, "reports")
    os.makedirs(graphs_dir,  exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    loader       = DataLoader(cfg)
    preprocessor = Preprocessor(cfg)
    eda_engine   = EDAAnalyzer(cfg)
    visualizer   = VisualizationEngine(cfg, output_dir=graphs_dir)
    reporter     = ReportGenerator(cfg, output_dir=reports_dir)

    raw_df      = loader.load(input_path)
    clean_df    = preprocessor.run(raw_df)
    eda_results = eda_engine.run(clean_df)
    chart_paths = visualizer.run(clean_df, eda_results)
    report_path = reporter.run(
        clean_df, eda_results, chart_paths,
        preprocess_log=preprocessor.processing_log,
    )

    return {
        "raw_df":      raw_df,
        "clean_df":    clean_df,
        "eda_results": eda_results,
        "chart_paths": chart_paths,
        "report_path": report_path,
        "preprocess_log": preprocessor.processing_log,
    }


def kpi_row(metrics: list[tuple[str, str]]) -> None:
    cols = st.columns(len(metrics))
    for col, (val, label) in zip(cols, metrics):
        col.markdown(
            f'<div class="kpi-card"><div class="kpi-val">{val}</div>'
            f'<div class="kpi-lbl">{label}</div></div>',
            unsafe_allow_html=True,
        )


def generate_insights(raw_df, clean_df, eda_results) -> list[str]:
    """Generate simple human-readable insights from EDA results."""
    insights = []

    # Data cleaning impact
    rows_removed = len(raw_df) - len(clean_df)
    if rows_removed > 0:
        pct = rows_removed / len(raw_df) * 100
        insights.append(f"Cleaning removed **{rows_removed:,}** rows ({pct:.1f}%) — duplicates and malformed entries were dropped.")
    else:
        insights.append("No rows were removed during cleaning — your data was already in great shape!")

    # Missing values
    total_missing = int(raw_df.isna().sum().sum())
    if total_missing > 0:
        insights.append(f"**{total_missing:,}** missing values were detected and automatically handled using imputation.")
    else:
        insights.append("Your dataset had **zero missing values** — no imputation was needed.")

    # Outliers
    outlier_col = clean_df.get("is_outlier", pd.Series(dtype=bool))
    n_outliers = int(outlier_col.sum()) if not outlier_col.empty else 0
    if n_outliers > 0:
        insights.append(f"**{n_outliers}** rows were flagged as potential outliers using statistical detection.")

    # Top correlation
    top_corr = eda_results.get("top_correlations", pd.DataFrame())
    if not top_corr.empty:
        row = top_corr.iloc[0]
        insights.append(
            f"Strongest relationship found: **{row['feature_1']}** and **{row['feature_2']}** "
            f"(correlation: {row['correlation']:.2f})."
        )

    # Distribution skew
    dist = eda_results.get("distribution", {})
    skewed = [col for col, v in dist.items() if abs(v.get("skewness", 0)) > 1.5]
    if skewed:
        insights.append(f"**{len(skewed)}** feature(s) are highly skewed: {', '.join(skewed[:3])}.")

    # Trending features
    trends = eda_results.get("trends", {})
    trending = [col for col, v in trends.items() if v.get("trending")]
    if trending:
        insights.append(f"**{len(trending)}** feature(s) show a statistically significant time trend.")

    return insights


# ── Auth & History ─────────────────────────────────────────────────────────────
from src.auth import AuthManager
from src.history import HistoryManager
auth = AuthManager()
history_mgr = HistoryManager()

# Session state defaults
for key, default in [
    ("authenticated", False), ("username", ""), ("reg_step", "form"),
    ("reg_email", ""), ("reg_otp", ""), ("reg_username", ""),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ── Google OAuth config (graceful if not configured) ──────────────────────────
_google_configured = False
_gconf: dict = {}
try:
    _gconf = dict(st.secrets.get("google_oauth", {}))
    if _gconf.get("client_id", "").endswith("googleusercontent.com"):
        _google_configured = True
except Exception:
    pass

# ── Handle Google OAuth callback ──────────────────────────────────────────────
_g_code = st.query_params.get("code")
if _g_code and not st.session_state.authenticated and _google_configured:
    user_info = auth.exchange_google_code(
        code=_g_code,
        client_id=_gconf["client_id"],
        client_secret=_gconf["client_secret"],
        redirect_uri=_gconf["redirect_uri"],
    )
    if user_info and user_info.get("email"):
        ok, msg, username = auth.google_login_or_register(user_info)
        if ok:
            st.session_state.authenticated = True
            st.session_state.username = username
            st.query_params.clear()
            st.rerun()
    st.query_params.clear()


def _show_login_page() -> None:
    """Display a polished login / register page with Google + email auth."""
    st.markdown("""
    <div class="hero">
      <h1>🔬 DataNova Analytics</h1>
      <p>Your automated data exploration and reporting platform. Sign in to get started.</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Google Sign-In ────────────────────────────────────────────────
    if _google_configured:
        auth_url = auth.google_auth_url(
            client_id=_gconf["client_id"],
            redirect_uri=_gconf["redirect_uri"],
        )
        st.markdown(
            f'<a href="{auth_url}" target="_self" style="'
            f'display:block; text-align:center; background:#4285F4; color:#fff;'
            f'padding:0.7rem 1.5rem; border-radius:8px; font-weight:600;'
            f'text-decoration:none; font-size:1rem; margin-bottom:0.5rem;'
            f'">🔵 Sign in with Google</a>',
            unsafe_allow_html=True,
        )
        st.caption("Sign in securely using your Google account.")
        st.markdown('<hr class="section-sep">', unsafe_allow_html=True)

    # ── Email Login / Register ────────────────────────────────────────
    tab_login, tab_register = st.tabs(["🔑 Sign In", "📝 Create Account"])

    # --- Sign In ---
    with tab_login:
        with st.form("login_form"):
            user = st.text_input("Username", placeholder="Enter your username")
            pwd  = st.text_input("Password", type="password", placeholder="Enter your password")
            submitted = st.form_submit_button("Sign In", use_container_width=True)
            if submitted:
                ok, msg = auth.login(user, pwd)
                if ok:
                    st.session_state.authenticated = True
                    st.session_state.username = user.strip().lower()
                    st.rerun()
                else:
                    st.error(msg)

    # --- Create Account (multi-step) ---
    with tab_register:
        if st.session_state.reg_step == "form":
            # Step 1: Registration form
            with st.form("register_form"):
                st.markdown("##### Account Details")
                new_user = st.text_input("Username", placeholder="Choose a username")
                new_email = st.text_input("Email", placeholder="you@example.com")

                st.markdown("##### Account Type")
                acc_type = st.radio(
                    "Select your account type:",
                    options=["student", "business"],
                    format_func=lambda x: "🎓 Student — for individual use" if x == "student"
                        else "🏢 Business — for teams and organisations",
                    horizontal=True,
                )

                st.markdown("##### Security")
                new_pwd  = st.text_input("Password", type="password", placeholder="Min 4 characters")
                new_pwd2 = st.text_input("Confirm Password", type="password", placeholder="Re-enter password")

                st.markdown("##### Terms & Conditions")
                terms_agreed = st.checkbox(
                    "I agree to the Terms & Conditions (Student: 5 runs / 10MB limit. Business: 25 runs / 50MB limit)."
                )

                reg_submitted = st.form_submit_button("Create Account", use_container_width=True)
                if reg_submitted:
                    if not terms_agreed:
                        st.error("You must agree to the Terms & Conditions to register.")
                    elif new_pwd != new_pwd2:
                        st.error("Passwords do not match.")
                    else:
                        ok, msg = auth.register(new_user, new_email, new_pwd, acc_type)
                        if ok:
                            # Generate OTP and go to verification step
                            otp = auth.generate_otp(new_email)
                            st.session_state.reg_step = "otp"
                            st.session_state.reg_email = new_email.strip().lower()
                            st.session_state.reg_otp = otp
                            st.session_state.reg_username = new_user.strip().lower()
                            st.rerun()
                        else:
                            st.error(msg)

        elif st.session_state.reg_step == "otp":
            # Step 2: OTP verification
            st.markdown("##### Verify Your Email")
            st.info(f"We've sent a verification code to **{st.session_state.reg_email}**")

            # For demo: show the OTP on screen
            st.markdown(
                f'<div class="insight-card">'
                f'<strong>Demo Mode:</strong> <span>Your verification code is '
                f'<code style="font-size:1.3rem; color:#4f86c6; letter-spacing:3px;">'
                f'{st.session_state.reg_otp}</code></span></div>',
                unsafe_allow_html=True,
            )
            st.caption("In production, this code would be sent via email.")

            with st.form("otp_form"):
                otp_input = st.text_input(
                    "Enter 6-digit verification code",
                    placeholder="000000",
                    max_chars=6,
                )
                verify_btn = st.form_submit_button("Verify & Complete", use_container_width=True)
                if verify_btn:
                    ok, msg = auth.verify_otp(st.session_state.reg_email, otp_input)
                    if ok:
                        st.session_state.reg_step = "form"
                        st.success("Account verified! You can now sign in.")
                        st.balloons()
                    else:
                        st.error(msg)

            if st.button("← Back to registration"):
                st.session_state.reg_step = "form"
                st.rerun()


# ── Auth gate ──────────────────────────────────────────────────────────────────
if not st.session_state.authenticated:
    _show_login_page()
    st.stop()


# ══════════════════════════════════════════════════════════════════════════════
#   AUTHENTICATED DASHBOARD BELOW
# ══════════════════════════════════════════════════════════════════════════════

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔬 DataNova")
    user_info = auth.get_user_info(st.session_state.username)
    display = user_info["display_name"] if user_info else st.session_state.username
    method = user_info.get("auth_method", "local") if user_info else "local"
    acct = user_info.get("account_type", "student") if user_info else "student"
    verified = user_info.get("verified", 0) if user_info else 0
    is_premium = st.session_state.get("is_premium", False)

    st.markdown(f"👤  **{display}**")
    acct_badge = "🌟 Premium" if is_premium else ("🏢 Business" if acct == "business" else "🎓 Student")
    method_badge = "🔵 Google" if method == "google" else "🔑 Email"
    verified_badge = "✅ Verified" if verified else "⚠️ Unverified"
    st.caption(f"{acct_badge}  ·  {method_badge}  ·  {verified_badge}")
    run_count = history_mgr.get_total_runs(st.session_state.username)
    st.caption(f"{run_count} analysis{'es' if run_count != 1 else ''} completed")
    if st.button("Sign Out", use_container_width=True):
        st.session_state.authenticated = False
        st.session_state.username = ""
        st.rerun()
    st.markdown("---")
    st.markdown("#### Plan Details")
    if acct == "business":
        if is_premium:
            st.success("🌟 Premium Plan\n\nUnlimited runs & 500MB storage.")
        else:
            st.info("🏢 Business Plan\n\n25 runs / 50MB storage.")
            if st.button("🌟 Upgrade to Premium", use_container_width=True):
                st.session_state.is_premium = True
                st.rerun()
    else:
        st.info("🎓 Student Plan\n\n5 runs / 10MB storage limit.")
    
    st.markdown("---")
    st.caption("DataNova · v1.0.0")


# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="hero">
  <h1>Welcome back, {st.session_state.username}</h1>
  <p>Your automated data exploration and reporting platform.</p>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#   FILE UPLOAD (MAIN AREA)
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("### 📤 Upload Your Dataset")

limit_txt = "500MB max" if is_premium else ("50MB max" if acct == "business" else "10MB max")
st.markdown(
    f"<span style='color:#e0e0e0; font-size:1rem;'>"
    f"**Supported formats:** CSV, Excel (.xlsx/.xls), JSON "
    f"&nbsp;•&nbsp; <span style='color:#4f86c6; font-weight:600;'>{limit_txt} per file</span>"
    f"</span>", 
    unsafe_allow_html=True
)

uploaded = st.file_uploader(
    "Drop your dataset here",
    type=["csv", "xlsx", "xls", "json"],
    label_visibility="collapsed",
)



# ══════════════════════════════════════════════════════════════════════════════
#   EMPTY STATE — no file uploaded yet
# ══════════════════════════════════════════════════════════════════════════════
if uploaded is None:
    st.markdown("")
    st.markdown("### How It Works")
    st.markdown("DataNova analyses your data in **3 simple steps**:")
    st.markdown("")

    c1, c2, c3 = st.columns(3)
    c1.markdown(
        '<div class="step-card">'
        '<div class="step-num">1</div>'
        '<h4>Upload & Clean</h4>'
        '<p>Drop in a CSV, Excel, or JSON file. '
        'We auto-detect the format, fix missing values, remove duplicates, and flag outliers.</p>'
        '</div>', unsafe_allow_html=True,
    )
    c2.markdown(
        '<div class="step-card">'
        '<div class="step-num">2</div>'
        '<h4>Analyse & Visualise</h4>'
        '<p>Get summary stats, correlations, distributions, time trends, '
        'and both static and interactive charts — all automated.</p>'
        '</div>', unsafe_allow_html=True,
    )
    c3.markdown(
        '<div class="step-card">'
        '<div class="step-num">3</div>'
        '<h4>Download Results</h4>'
        '<p>Export your cleaned dataset as CSV and a professional '
        'self-contained HTML report — ready to share.</p>'
        '</div>', unsafe_allow_html=True,
    )

    st.markdown("")
    st.info("☝️  **Get started** by dropping your dataset in the box above.")

    # Show recent history if any
    past = history_mgr.get_runs(st.session_state.username, limit=5)
    if past:
        st.markdown('<hr class="section-sep">', unsafe_allow_html=True)
        st.markdown("### Your Recent Analyses")
        hist_df = pd.DataFrame(past).rename(columns={
            "id": "#", "filename": "Dataset", "run_at": "Date",
            "rows_count": "Rows", "cols_count": "Cols",
            "charts_count": "Charts", "elapsed_secs": "Time (s)",
        }).drop(columns=["report_path"], errors="ignore")
        st.dataframe(hist_df, use_container_width=True, hide_index=True)

    st.stop()


# ══════════════════════════════════════════════════════════════════════════════
#   PIPELINE EXECUTION
# ══════════════════════════════════════════════════════════════════════════════
try:
    with st.spinner("Analysing your dataset — loading, cleaning, and generating insights…"):
        results = run_pipeline_cached(uploaded.getvalue(), uploaded.name)
except Exception as e:
    st.error(f"**Something went wrong:** {type(e).__name__} — {e}")
    st.info(
        "This usually means the file format isn't supported or the data has "
        "unexpected structure. Please try a different file."
    )
    logging.getLogger(__name__).exception("Pipeline error")
    st.stop()

raw_df      = results["raw_df"]
clean_df    = results["clean_df"]
eda         = results["eda_results"]
chart_paths = results["chart_paths"]
report_path = results["report_path"]
prep_log    = results["preprocess_log"]

# ── Save to history (once per file) ───────────────────────────────────────────
_hkey = f"saved_{hash(uploaded.getvalue())}"
if _hkey not in st.session_state:
    history_mgr.save_run(
        username=st.session_state.username,
        filename=uploaded.name,
        rows=len(clean_df),
        cols=clean_df.shape[1],
        charts=len(chart_paths),
        report_path=report_path,
    )
    st.session_state[_hkey] = True


# ══════════════════════════════════════════════════════════════════════════════
#   RESULTS DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════

# ── KPI overview ──────────────────────────────────────────────────────────────
st.markdown(f"### Analysis Results — *{uploaded.name}*")
rows_removed = len(raw_df) - len(clean_df)
kpi_row([
    (f"{len(raw_df):,}",                     "Rows Before Cleaning"),
    (f"{len(clean_df):,}",                   "Rows After Cleaning"),
    (f"{clean_df.shape[1]}",                 "Features"),
    (f"{int(raw_df.isna().sum().sum()):,}",   "Missing Values Found"),
    (f"{int(clean_df.get('is_outlier', pd.Series(0)).sum())}", "Outliers Detected"),
    (f"{len(chart_paths)}",                  "Charts Generated"),
])
st.markdown("")


# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_insights, tab_data, tab_eda, tab_viz, tab_report, tab_download, tab_history = st.tabs([
    "💡 Key Insights",
    "🗂 Data Overview",
    "📊 Data Insights",
    "📈 Charts & Trends",
    "📄 Full Report",
    "⬇ Export & Download",
    "🕐 Run History",
])


# ══════════════════════════════════════════════════════════════════════════════
#   TAB: KEY INSIGHTS
# ══════════════════════════════════════════════════════════════════════════════
with tab_insights:
    st.markdown("### What We Found")
    st.caption("Auto-generated insights from your dataset at a glance.")
    st.markdown("")

    insights = generate_insights(raw_df, clean_df, eda)
    for ins in insights:
        st.markdown(
            f'<div class="insight-card"><span>{ins}</span></div>',
            unsafe_allow_html=True,
        )

    # Categorical summary
    cat_data = eda.get("categorical", {})
    if cat_data:
        st.markdown('<hr class="section-sep">', unsafe_allow_html=True)
        st.markdown("#### Categorical Columns")
        for col, info in cat_data.items():
            st.markdown(
                f'<div class="insight-card">'
                f'<strong>{col}</strong> — '
                f'<span>{info["unique_count"]} unique values, '
                f'most common: "{info["top_value"]}" ({info["top_freq"]:,} occurrences)</span>'
                f'</div>',
                unsafe_allow_html=True,
            )


# ══════════════════════════════════════════════════════════════════════════════
#   TAB: DATA OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
with tab_data:
    st.markdown("### Compare Original vs Processed Data")
    st.caption("See how cleaning transformed your dataset.")
    st.markdown("")

    col_raw, col_clean = st.columns(2)
    with col_raw:
        st.markdown("#### Original Data")
        st.dataframe(raw_df.head(200), use_container_width=True, height=350)
        st.caption(f"{len(raw_df):,} rows · {raw_df.shape[1]} columns")
    with col_clean:
        st.markdown("#### Processed Data")
        st.dataframe(clean_df.head(200), use_container_width=True, height=350)
        st.caption(f"{len(clean_df):,} rows · {clean_df.shape[1]} columns")

    st.markdown('<hr class="section-sep">', unsafe_allow_html=True)
    st.markdown("#### What Was Done — Preprocessing Steps")
    st.caption("Each step the pipeline performed on your data:")
    for entry in prep_log:
        st.markdown(f"<span class='step-badge'>✔</span>{entry}", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#   TAB: DATA INSIGHTS (EDA)
# ══════════════════════════════════════════════════════════════════════════════
with tab_eda:
    st.markdown("### Statistical Insights")
    st.caption("Detailed statistics, correlations, and distributions.")
    st.markdown("")

    summary_df = eda.get("summary", pd.DataFrame())
    missing_df = eda.get("missing_report", pd.DataFrame())
    top_corr   = eda.get("top_correlations", pd.DataFrame())
    dist       = eda.get("distribution", {})

    if not summary_df.empty:
        st.markdown("#### Summary Statistics")
        st.dataframe(summary_df.round(4), use_container_width=True)
        st.markdown("")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### Missing Value Analysis")
        if not missing_df.empty:
            fig = px.bar(
                missing_df.reset_index().rename(columns={"index": "column"}),
                x="column", y="missing_pct",
                title="Missing Data by Column (%)",
                template="plotly_dark",
                color="missing_pct",
                color_continuous_scale="reds",
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.success("No missing values detected — your data is complete.")

    with col_b:
        st.markdown("#### Strongest Relationships")
        if not top_corr.empty:
            fig = px.bar(
                top_corr,
                x="abs_corr",
                y=top_corr["feature_1"] + "  ↔  " + top_corr["feature_2"],
                orientation="h",
                title="Most Correlated Feature Pairs",
                template="plotly_dark",
                color="abs_corr",
                color_continuous_scale="blues",
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Not enough numeric features to compute correlations.")

    if dist:
        st.markdown('<hr class="section-sep">', unsafe_allow_html=True)
        st.markdown("#### Feature Distribution Statistics")
        st.caption("Skewness, kurtosis, and normality test for each numeric column.")
        dist_df = pd.DataFrame(dist).T.reset_index().rename(columns={"index": "Feature"})
        st.dataframe(dist_df.round(4), use_container_width=True, hide_index=True)

    corr_mtx = eda.get("correlation", pd.DataFrame())
    if not corr_mtx.empty:
        st.markdown('<hr class="section-sep">', unsafe_allow_html=True)
        st.markdown("#### Correlation Heatmap")
        st.caption("Explore relationships between all numeric features.")
        fig = px.imshow(
            corr_mtx,
            color_continuous_scale="RdBu",
            zmin=-1, zmax=1,
            title="Feature Correlation Matrix",
            template="plotly_dark",
        )
        st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#   TAB: CHARTS & TRENDS
# ══════════════════════════════════════════════════════════════════════════════
with tab_viz:
    st.markdown("### Charts & Trends")
    st.caption("Visual summaries generated automatically from your data.")
    st.markdown("")

    png_paths  = [p for p in chart_paths if p.endswith(".png")]
    html_paths = [p for p in chart_paths if p.endswith(".html")]

    if png_paths:
        st.markdown("#### Generated Charts")
        st.caption("Click any image to expand it.")
        cols = st.columns(2)
        for i, img_path in enumerate(png_paths):
            name = Path(img_path).stem.replace("_", " ").title()
            cols[i % 2].image(img_path, use_container_width=True, caption=name)

    if html_paths:
        st.markdown('<hr class="section-sep">', unsafe_allow_html=True)
        st.markdown("#### Interactive Charts")
        st.caption("Hover over data points for details. Use the toolbar to zoom and pan.")
        selected = st.selectbox(
            "Choose a chart to explore:",
            options=html_paths,
            format_func=lambda p: Path(p).stem.replace("_", " ").title(),
        )
        with open(selected, "r", encoding="utf-8") as f:
            html_content = f.read()
        st.components.v1.html(html_content, height=520, scrolling=True)

    st.markdown('<hr class="section-sep">', unsafe_allow_html=True)
    st.markdown("#### Explore a Feature")
    st.caption("Pick any numeric column to see its distribution and box plot.")
    numeric_cols = clean_df.select_dtypes(include="number").columns.tolist()
    if numeric_cols:
        chosen = st.selectbox("Select column:", numeric_cols)
        fig = px.histogram(
            clean_df, x=chosen, nbins=40,
            marginal="box",
            title=f"Distribution of {chosen}",
            template="plotly_dark",
            color_discrete_sequence=["#4f86c6"],
        )
        st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#   TAB: FULL REPORT
# ══════════════════════════════════════════════════════════════════════════════
with tab_report:
    st.markdown("### Full HTML Report")
    st.caption(
        "A self-contained report with all statistics, charts, and preprocessing details. "
        "You can also download it from the Export tab."
    )
    st.markdown("")
    if os.path.isfile(report_path):
        with open(report_path, "r", encoding="utf-8") as f:
            report_html = f.read()
        st.components.v1.html(report_html, height=800, scrolling=True)
    else:
        st.error("Report file not found.")


# ══════════════════════════════════════════════════════════════════════════════
#   TAB: EXPORT & DOWNLOAD
# ══════════════════════════════════════════════════════════════════════════════
with tab_download:
    st.markdown("### Export Your Results")
    st.caption("Download the cleaned dataset and the full analysis report.")
    st.markdown("")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Cleaned Dataset")
        st.markdown(
            f"Your processed data with **{len(clean_df):,} rows** and "
            f"**{clean_df.shape[1]} columns** — cleaned, deduplicated, and enriched."
        )
        csv_buf = io.StringIO()
        clean_df.to_csv(csv_buf, index=False)
        st.download_button(
            label="Download as CSV",
            data=csv_buf.getvalue().encode("utf-8"),
            file_name=f"cleaned_{uploaded.name.rsplit('.', 1)[0]}.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with col2:
        st.markdown("#### Analysis Report")
        st.markdown(
            "A self-contained HTML report with all charts embedded. "
            "Open it in any browser — no dependencies needed."
        )
        if os.path.isfile(report_path):
            with open(report_path, "rb") as f:
                st.download_button(
                    label="Download as HTML",
                    data=f.read(),
                    file_name=f"report_{uploaded.name.rsplit('.', 1)[0]}.html",
                    mime="text/html",
                    use_container_width=True,
                )


# ══════════════════════════════════════════════════════════════════════════════
#   TAB: RUN HISTORY
# ══════════════════════════════════════════════════════════════════════════════
with tab_history:
    st.markdown("### Your Analysis History")
    st.caption("A log of every dataset you've analysed through DataNova.")
    st.markdown("")

    past_runs = history_mgr.get_runs(st.session_state.username)
    if past_runs:
        hist_df = pd.DataFrame(past_runs).rename(columns={
            "id": "Run #",
            "filename": "Dataset",
            "run_at": "Date & Time",
            "rows_count": "Rows",
            "cols_count": "Columns",
            "charts_count": "Charts",
            "elapsed_secs": "Time (s)",
        }).drop(columns=["report_path"], errors="ignore")
        st.dataframe(hist_df, use_container_width=True, hide_index=True)
        st.caption(f"Total: {len(past_runs)} analysis runs.")
    else:
        st.info("No analyses recorded yet. Upload a dataset to get started!")
