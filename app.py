import os
import tempfile
from datetime import datetime
from pathlib import Path
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
st.set_page_config(
    page_title="FraudShield AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)
FEATURES = [
    "type", "amount", "oldbalanceOrg", "newbalanceOrig",
    "oldbalanceDest", "newbalanceDest"
]
MODEL_PATH = Path("upi_fraud_detection_model.pkl")
OUTPUT_DIR = Path("scanned_datasets")
OUTPUT_DIR.mkdir(exist_ok=True)
st.markdown("""
<style>
:root { --bg:#07111f; --panel:#101d31; --line:#263b59; --muted:#93a4bd; }
.stApp { background: radial-gradient(ellipse at top right,#15264a 0%,#07111f 48%,#050b14 100%); color:#edf4ff; }
.block-container { padding-top:1.35rem; padding-bottom:2.5rem; max-width:1500px; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#0b1628,#080f1c); border-right:1px solid #20324d; }
[data-testid="stMetric"] { background:linear-gradient(145deg,#14243b,#0d192b); border:1px solid #263d5e; padding:18px 20px; border-radius:16px; box-shadow:0 8px 24px #00000022; }
[data-testid="stMetricLabel"] { color:#9eb2ce !important; }
[data-testid="stMetricValue"] { color:#f4f8ff !important; }
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] button {
 background:linear-gradient(90deg,#2563eb,#7c3aed); color:white; border:0; border-radius:11px;
 min-height:2.8rem; font-weight:650; transition:all .2s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover { box-shadow:0 0 18px #6366f155; transform:translateY(-1px); color:white; }
h1,h2,h3 { color:#f1f6ff !important; letter-spacing:-.02em; }
p, label, .stMarkdown { color:#d5e2f5; }
div[data-testid="stVerticalBlockBorderWrapper"] { border-color:#263b59 !important; border-radius:16px; }
hr { border-color:#263b59; }
.hero { padding:25px 28px; border:1px solid #29466c; border-radius:22px;
 background:linear-gradient(120deg,#132742dd,#171b39dd); margin-bottom:18px; }
.hero-kicker { color:#7dd3fc; font-size:.78rem; letter-spacing:.16em; font-weight:800; text-transform:uppercase; }
.hero-title { font-size:2.25rem; font-weight:850; color:#f8fbff; margin:.3rem 0; }
.hero-sub { color:#a9bdd8; font-size:1rem; }
.section-note { color:#93a4bd; font-size:.88rem; }
.pill { display:inline-block; border:1px solid #345276; background:#10233a; color:#a5d8ff; border-radius:999px; padding:5px 10px; font-size:.76rem; margin-right:6px; }
</style>
""", unsafe_allow_html=True)
@st.cache_resource(show_spinner="Loading fraud detection model…")
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}. Put the trained .pkl beside app.py."
        )
    return joblib.load(MODEL_PATH)
try:
    model = load_model()
    model_error = None
except Exception as exc:
    model = None
    model_error = str(exc)
def get_prediction(frame):
    preds = model.predict(frame)
    probs = model.predict_proba(frame)
    fraud_index = list(model.classes_).index(1)
    return preds.astype(int), probs[:, fraud_index].astype(float)
def risk_level(probability):
    if probability >= 0.80: return "CRITICAL", 
    if probability >= 0.50: return "HIGH", 
    if probability >= 0.20: return "MEDIUM", 
    return "LOW", 
def format_mb(size):
    return f"{size / (1024 * 1024):,.2f} MB"
def csv_download_button(data, filename, label):
    st.download_button(label, data=data, file_name=filename, mime="text/csv", use_container_width=True)
def file_download_button(path, filename, label):
    with open(path, "rb") as file_handle:
        st.download_button(label, data=file_handle, file_name=filename, mime="text/csv", use_container_width=True)
def header():
    st.markdown("""
    <div class="hero">
      <div class="hero-title">FraudShield AI</div>
      <div class="hero-sub">Intelligent transaction screening model.</div>
      <div style="margin-top:14px">
        <span class="pill">ML-powered scoring</span><span class="pill">Upload CSV up to 500 MB</span><span class="pill">Exportable reports</span>
      </div>
    </div>
    """, unsafe_allow_html=True)
st.sidebar.markdown("## 🛡️FraudShield AI")
st.sidebar.caption("FRAUD INTELLIGENCE CONSOLE")
page = st.sidebar.radio(
    "Workspace",
    ["🔍 Transaction Scanner", "📊 Analytics Dashboard", "📁 Bulk CSV Scanner", "📜 Transaction History"],
)
header()
if model_error:
    st.error(f"Model could not be loaded: {model_error}")
    st.info("Check that the model file is beside app.py and that your local scikit-learn version matches the training environment.")
if "history" not in st.session_state:
    st.session_state.history = []
if "bulk_summary" not in st.session_state:
    st.session_state.bulk_summary = []
history_df = pd.DataFrame(st.session_state.history)
history_total = len(history_df)
history_fraud = int((history_df["prediction"] == 1).sum()) if history_total else 0
history_genuine = history_total - history_fraud
m1, m2, m3, m4 = st.columns(4)
m1.metric("Transactions analyzed", f"{history_total:,}")
m2.metric("Possible fraud", f"{history_fraud:,}")
m3.metric("Classified genuine", f"{history_genuine:,}")
m4.metric("Fraud share", f"{history_fraud / history_total * 100:.2f}%" if history_total else "0.00%")
st.divider()
if page == "🔍 Transaction Scanner":
    st.subheader("Single transaction scanner")
    st.markdown('<div class="section-note">Enter transaction attributes to get a model score and risk band.</div>', unsafe_allow_html=True)
    left, right = st.columns([1.1, .9], gap="large")
    with left:
        with st.form("transaction_form", border=True):
            transaction_type = st.selectbox("Transaction type", ["TRANSFER", "CASH OUT", "PAYMENT", "CASH IN", "DEBIT"])
            amount = st.number_input("Transaction amount (₹)", min_value=0.0, value=50000.0, step=500.0)
            oldbalanceOrg = st.number_input("Sender old balance (₹)", min_value=0.0, value=50000.0, step=500.0)
            newbalanceOrig = st.number_input("Sender new balance (₹)", min_value=0.0, value=0.0, step=500.0)
            oldbalanceDest = st.number_input("Receiver old balance (₹)", min_value=0.0, value=0.0, step=500.0)
            newbalanceDest = st.number_input("Receiver new balance (₹)", min_value=0.0, value=50000.0, step=500.0)
            submit = st.form_submit_button("⚡ Analyze transaction", use_container_width=True, disabled=model is None)
    with right:
        with st.container(border=True):
            st.markdown("### What the model evaluates")
            st.write("• Transaction category and amount")
            st.write("• Sender balance movement")
            st.write("• Receiver balance movement")
            st.write("• Learned patterns in the training dataset")
    if submit and model is not None:
        data = {
            "type": transaction_type, "amount": amount,
            "oldbalanceOrg": oldbalanceOrg, "newbalanceOrig": newbalanceOrig,
            "oldbalanceDest": oldbalanceDest, "newbalanceDest": newbalanceDest,
        }
        frame = pd.DataFrame([data], columns=FEATURES)
        prediction, probability = get_prediction(frame)
        level, emoji = risk_level(probability[0])
        st.divider()
        c1, c2, c3 = st.columns(3)
        c1.metric("Classification", "⚠️ Possible fraud" if prediction[0] == 1 else "✅ Likely genuine")
        c2.metric("Risk band", f"{emoji} {level}")
        c3.metric("Fraud probability", f"{probability[0] * 100:.2f}%")
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=probability[0] * 100,
            title={"text": "Fraud probability score"},
            number={"suffix": "%"},
            gauge={"axis":{"range":[0,100]}, "bar":{"color":"#38bdf8"},
                   "steps":[{"range":[0,20],"color":"#14532d"},{"range":[20,50],"color":"#854d0e"},
                            {"range":[50,80],"color":"#9a3412"},{"range":[80,100],"color":"#7f1d1d"}]}
        ))
        gauge.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#eaf2ff", height=300)
        st.plotly_chart(gauge, use_container_width=True)
        st.session_state.history.append({
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            **data, "prediction": int(prediction[0]), "probability": float(probability[0] * 100), "risk": level
        })
elif page == "📊 Analytics Dashboard":
    st.subheader("Analytics dashboard")
    h = pd.DataFrame(st.session_state.history)
    if h.empty:
        st.info("Analyze a few transactions first; charts will appear here.")
    else:
        a, b = st.columns(2, gap="large")
        with a:
            fig = px.pie(h, names="risk", hole=.52, title="Risk-band distribution")
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#eaf2ff")
            st.plotly_chart(fig, use_container_width=True)
        with b:
            fig = px.bar(h, x="risk", y="amount", color="risk", title="Transaction amount by risk band")
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#eaf2ff")
            st.plotly_chart(fig, use_container_width=True)
        st.line_chart(h["probability"], height=260)
elif page == "📁 Bulk CSV Scanner":
    st.subheader("Bulk dataset scanner")
    st.markdown('<div class="section-note">Upload transaction CSVs up to 500 MB.</div>', unsafe_allow_html=True)
    with st.container(border=True):
        uploaded_file = st.file_uploader("Drop a CSV dataset here or browse files", type=["csv"], help="Required columns: " + ", ".join(FEATURES))
        chunk_size = st.selectbox("Rows per processing chunk", [10000, 25000, 50000, 100000], index=2, format_func=lambda x: f"{x:,} rows")
        save_local = st.checkbox("Save completed scan to the app's scanned_datasets folder", value=True)
    if uploaded_file is not None:
        size_bytes = uploaded_file.size
        colA, colB, colC = st.columns(3)
        colA.metric("Dataset file size", format_mb(size_bytes))
        colB.metric("Upload limit", "500 MB")
        colC.metric("Chunk size", f"{chunk_size:,} rows")
        if size_bytes > 500 * 1024 * 1024:
            st.error("File exceeds the 500 MB upload limit.")
        elif model is None:
            st.warning("Model is not loaded; fix the model loading error before scanning.")
        else:
            try:
                uploaded_file.seek(0)
                header_df = pd.read_csv(uploaded_file, nrows=0)
                missing = [col for col in FEATURES if col not in header_df.columns]
                uploaded_file.seek(0)
                if missing:
                    st.error("Missing required columns: " + ", ".join(missing))
                else:
                    st.markdown("#### Scan controls")
                    start_scan = st.button("🚀 Start bulk scan", type="primary", use_container_width=True)
                    if start_scan:
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        safe_stem = Path(uploaded_file.name).stem.replace(" ", "_")
                        output_path = OUTPUT_DIR / f"{safe_stem}_scanned_{timestamp}.csv"
                        fraud_path = OUTPUT_DIR / f"{safe_stem}_fraud_{timestamp}.csv"
                        genuine_path = OUTPUT_DIR / f"{safe_stem}_genuine_{timestamp}.csv"
                        progress = st.progress(0, text="Preparing dataset…")
                        status = st.empty()
                        total_rows = fraud_rows = genuine_rows = 0
                        fraud_probability_sum = 0.0
                        first_chunk = True
                        fraud_first = genuine_first = True
                        uploaded_file.seek(0)
                        try:
                            for chunk_num, chunk in enumerate(pd.read_csv(uploaded_file, chunksize=chunk_size)):
                                missing_chunk = [col for col in FEATURES if col not in chunk.columns]
                                if missing_chunk:
                                    raise ValueError("Required columns absent in data chunk: " + ", ".join(missing_chunk))
                                feature_frame = chunk[FEATURES].copy()
                                preds, probs = get_prediction(feature_frame)
                                chunk["Prediction"] = preds
                                chunk["Fraud Probability (%)"] = probs * 100
                                chunk["Risk Band"] = [risk_level(float(p))[0] for p in probs]
                                chunk.to_csv(output_path, index=False, mode="w" if first_chunk else "a", header=first_chunk)
                                first_chunk = False
                                fraud_mask = chunk["Prediction"] == 1
                                fraud_chunk = chunk.loc[fraud_mask]
                                genuine_chunk = chunk.loc[~fraud_mask]
                                if not fraud_chunk.empty:
                                    fraud_chunk.to_csv(fraud_path, index=False, mode="w" if fraud_first else "a", header=fraud_first)
                                    fraud_first = False
                                if not genuine_chunk.empty:
                                    genuine_chunk.to_csv(genuine_path, index=False, mode="w" if genuine_first else "a", header=genuine_first)
                                    genuine_first = False
                                rows = len(chunk)
                                total_rows += rows
                                fraud_rows += int(fraud_mask.sum())
                                genuine_rows += int((~fraud_mask).sum())
                                fraud_probability_sum += float(probs.sum())
                                progress.progress(min(0.99, 0.1 + (chunk_num + 1) / (chunk_num + 2)), text=f"Processed {total_rows:,} rows…")
                                status.info(f"Chunk {chunk_num + 1} complete • {total_rows:,} transactions scanned")
                            progress.progress(1.0, text="Scan complete!")
                            status.success("Bulk scan completed successfully.")
                            summary = {
                                "dataset": uploaded_file.name,
                                "file_size": format_mb(size_bytes),
                                "scanned_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                "rows": total_rows, "fraud": fraud_rows, "genuine": genuine_rows,
                                "fraud_share": (fraud_rows / total_rows * 100) if total_rows else 0,
                            }
                            st.session_state.bulk_summary.append(summary)
                            r1, r2, r3, r4 = st.columns(4)
                            r1.metric("Rows scanned", f"{total_rows:,}")
                            r2.metric("Possible fraud", f"{fraud_rows:,}")
                            r3.metric("Likely genuine", f"{genuine_rows:,}")
                            r4.metric("Fraud share", f"{summary['fraud_share']:.2f}%")
                            st.caption(f"Average model fraud probability: {fraud_probability_sum / total_rows * 100:.2f}%" if total_rows else "No rows found.")
                            file_download_button(output_path, output_path.name, "⬇️ Download full scanned dataset")
                            if fraud_path.exists():
                                file_download_button(fraud_path, fraud_path.name, "⬇️ Download fraud-only CSV")
                            else:
                                st.info("No transactions were classified as possible fraud in this scan.")
                            if genuine_path.exists():
                                file_download_button(genuine_path, genuine_path.name, "⬇️ Download genuine-only CSV")
                            if save_local:
                                st.success(f"Saved output files in: {OUTPUT_DIR.resolve()}")
                            else:
                                st.caption("Output files were created in the app folder for download during this session.")
                        except Exception as exc:
                            progress.empty()
                            status.error(f"Scan failed: {exc}")
            except Exception as exc:
                st.error(f"Could not read CSV header: {exc}")
    if st.session_state.bulk_summary:
        st.divider()
        st.markdown("#### Recent bulk scan summaries")
        st.dataframe(pd.DataFrame(st.session_state.bulk_summary).iloc[::-1], use_container_width=True, hide_index=True)
elif page == "📜 Transaction History":
    st.subheader("Transaction history")
    h = pd.DataFrame(st.session_state.history)
    if h.empty:
        st.info("No single-transaction scans have been recorded in this session.")
    else:
        st.dataframe(h, use_container_width=True, hide_index=True)
        csv_download_button(h.to_csv(index=False), "transaction_history.csv", "⬇️ Export history")
        if st.button(" Clear history"):
            st.session_state.history = []
            st.rerun()
st.divider()
st.caption("FraudShield AI • Model predictions should be independently validated before any real Payment.")