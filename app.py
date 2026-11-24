import streamlit as st
import torch
import numpy as np
import pandas as pd
import joblib
import html
from transformers import AutoTokenizer
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve, f1_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from dataset import TEXT_MODEL_NAME, FEATURE_COLS
from model import MultimodalICUMortalityModel

# ---------------------------------------------------------
# 1. Page Configuration & Clinical Dashboard Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="ICU Multimodal Clinical Decision Support",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* Clean clinical header banner */
    .clinical-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 1.2rem;
        border-left: 6px solid #38bdf8;
        box-shadow: 0 4px 12px rgba(0,0,0,0.12);
    }
    .clinical-banner h1 {
        margin: 0;
        font-size: 1.75rem;
        font-weight: 700;
        letter-spacing: -0.3px;
        color: #f8fafc;
    }
    .clinical-banner p {
        margin: 0.35rem 0 0 0;
        font-size: 0.95rem;
        color: #cbd5e1;
    }
    /* Metric & section cards */
    .vital-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        text-align: center;
    }
    .vital-card .label {
        font-size: 0.78rem;
        text-transform: uppercase;
        color: #64748b;
        font-weight: 600;
        letter-spacing: 0.5px;
    }
    .vital-card .val {
        font-size: 1.35rem;
        font-weight: 700;
        color: #0f172a;
        margin-top: 2px;
    }
    .vital-card .sub {
        font-size: 0.75rem;
        margin-top: 2px;
    }
    /* Attention heatmap box */
    .heatmap-box {
        background-color: #ffffff;
        border: 1px solid #cbd5e1;
        border-radius: 10px;
        padding: 1.15rem;
        line-height: 2.0;
        font-size: 1.02rem;
        color: #1e293b;
        box-shadow: inset 0 1px 3px rgba(0,0,0,0.04);
    }
    .token-span {
        padding: 3px 6px;
        margin: 2px;
        border-radius: 5px;
        display: inline-block;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 2. Cached Model & Cohort Evaluation Loaders
# ---------------------------------------------------------
@st.cache_resource
def load_artifacts():
    scaler = joblib.load("scaler.pkl")
    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL_NAME)
    model = MultimodalICUMortalityModel()
    model.load_state_dict(torch.load("best_multimodal_model.pt", map_location="cpu"))
    model.eval()
    return scaler, tokenizer, model

@st.cache_data
def run_cohort_benchmark(csv_path="icu_data.csv"):
    df = pd.read_csv(csv_path)
    X_tab = df[FEATURE_COLS].to_numpy(dtype="float32")
    X_text = df["clinical_note"].astype(str).tolist()
    y = df["mortality"].to_numpy(dtype="int64")

    X_tab_train, X_tab_test, _, X_text_test, y_train, y_test = train_test_split(
        X_tab, X_text, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler, tokenizer, model = load_artifacts()
    X_tab_train_scaled = scaler.transform(X_tab_train)
    X_tab_test_scaled = scaler.transform(X_tab_test)

    # 1. Structured-Only Baseline (Random Forest)
    rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
    rf.fit(X_tab_train_scaled, y_train)
    rf_probs = rf.predict_proba(X_tab_test_scaled)[:, 1]

    # 2. Multimodal Cross-Attention Model
    enc = tokenizer(
        X_text_test,
        truncation=True,
        padding="max_length",
        max_length=128,
        return_tensors="pt"
    )
    with torch.no_grad():
        logits, _ = model(
            enc["input_ids"],
            enc["attention_mask"],
            torch.tensor(X_tab_test_scaled, dtype=torch.float32)
        )
        mm_probs = torch.sigmoid(logits).numpy()

    return df, y_test, rf_probs, mm_probs

# ---------------------------------------------------------
# 3. Helper Functions (Word Merging & Gauge SVG)
# ---------------------------------------------------------
def aggregate_word_attention(tokens, weights):
    """Merges WordPiece subwords (e.g., 'hypo', '##tens', '##ive') into clean words."""
    words = []
    word_weights = []

    for tok, w in zip(tokens, weights):
        if tok in ["[CLS]", "[SEP]", "[PAD]"]:
            continue
        if tok.startswith("##") and words:
            words[-1] += tok[2:]
            word_weights[-1] = max(word_weights[-1], float(w))
        else:
            words.append(tok)
            word_weights.append(float(w))

    if not word_weights:
        return []

    w_arr = np.array(word_weights)
    w_min, w_max = w_arr.min(), w_arr.max()
    if w_max - w_min > 1e-8:
        norm_w = (w_arr - w_min) / (w_max - w_min)
    else:
        norm_w = np.zeros_like(w_arr)

    return list(zip(words, word_weights, norm_w))

def render_risk_gauge(prob):
    """Renders a clean semi-circular SVG risk gauge."""
    pct = prob * 100
    if prob >= 0.60:
        color = "#dc2626"
        status = "HIGH MORTALITY RISK"
    elif prob >= 0.30:
        color = "#d97706"
        status = "MODERATE RISK"
    else:
        color = "#16a34a"
        status = "LOW RISK / STABLE"

    # Arc length for half circle (radius 80 -> pi * 80 ≈ 251.3)
    arc_len = 251.3
    dash_offset = arc_len * (1 - prob)

    svg = f"""
    <div style="text-align:center; background:#f8fafc; border:1px solid #e2e8f0; border-radius:12px; padding:1rem;">
        <svg width="220" height="130" viewBox="0 0 220 130">
            <path d="M 30 110 A 80 80 0 0 1 190 110" fill="none" stroke="#e2e8f0" stroke-width="18" stroke-linecap="round"/>
            <path d="M 30 110 A 80 80 0 0 1 190 110" fill="none" stroke="{color}" stroke-width="18"
                  stroke-linecap="round" stroke-dasharray="{arc_len}" stroke-dashoffset="{dash_offset}"/>
            <text x="110" y="92" text-anchor="middle" font-size="28" font-weight="800" fill="#0f172a">{pct:.1f}%</text>
            <text x="110" y="114" text-anchor="middle" font-size="11" font-weight="700" fill="{color}">{status}</text>
        </svg>
    </div>
    """
    return svg

# ---------------------------------------------------------
# 4. Load Artifacts & Initialize Session Presets
# ---------------------------------------------------------
try:
    scaler, tokenizer, model = load_artifacts()
except Exception:
    st.error("Model artifacts not found. Run `python generate_data.py` and `python train.py` in `clinical notes` first.")
    st.stop()

PRESETS = {
    "Case 1: Septic Shock (Critical)": {
        "age": 72, "heart_rate": 126, "systolic_bp": 80, "diastolic_bp": 48,
        "resp_rate": 28, "spo2": 89, "temp_c": 38.9, "lactate": 5.4,
        "creatinine": 2.9, "wbc": 19.2, "gcs": 9,
        "note": "Patient lethargic and unresponsive to verbal stimuli. Severe hypotension noted, started on norepinephrine vasopressor drip. Suspected septic shock and acute renal failure."
    },
    "Case 2: Borderline Trauma (Ambiguous Vitals)": {
        "age": 54, "heart_rate": 106, "systolic_bp": 96, "diastolic_bp": 60,
        "resp_rate": 22, "spo2": 93, "temp_c": 37.6, "lactate": 2.6,
        "creatinine": 1.4, "wbc": 13.0, "gcs": 13,
        "note": "Hemodynamically borderline with occasional drops in blood pressure. Responding to IV fluid boluses. Monitoring urine output and renal function closely."
    },
    "Case 3: Post-Op Recovery (Stable)": {
        "age": 45, "heart_rate": 78, "systolic_bp": 122, "diastolic_bp": 78,
        "resp_rate": 15, "spo2": 98, "temp_c": 36.8, "lactate": 1.1,
        "creatinine": 0.9, "wbc": 8.4, "gcs": 15,
        "note": "Patient alert, oriented, and hemodynamically stable on room air. Vitals within normal limits. Tolerating oral diet, plan to transfer to general ward tomorrow."
    }
}

if "selected_preset" not in st.session_state:
    st.session_state.selected_preset = "Case 1: Septic Shock (Critical)"

# ---------------------------------------------------------
# 5. Sidebar: Clinical Case Loader & Model Specs
# ---------------------------------------------------------
with st.sidebar:
    st.header("🩺 Patient Case Simulator")
    st.caption("Load a clinical scenario or customize vitals & notes on the main panel.")

    preset_choice = st.radio(
        "Select Sample ICU Admission:",
        list(PRESETS.keys()),
        index=list(PRESETS.keys()).index(st.session_state.selected_preset)
    )
    if preset_choice != st.session_state.selected_preset:
        st.session_state.selected_preset = preset_choice
        st.rerun()

    st.divider()
    st.subheader("💡 Live Demo Tip")
    st.info(
        "Select **Case 2 (Borderline)**, then edit only the clinical note to see how "
        "cross-attention shifts mortality risk even when vitals stay identical."
    )

    st.divider()
    st.subheader("⚙️ Active Model Specs")
    st.markdown(f"""
    - **Text Encoder:** `{TEXT_MODEL_NAME.split('/')[-1]}`
    - **Fusion Mechanism:** 4-Head Cross-Attention
    - **Latent Dimension:** `64-D` Shared Space
    - **Structured Inputs:** `11` Vitals & Labs
    """)

active_data = PRESETS[st.session_state.selected_preset]

# ---------------------------------------------------------
# 6. Top Banner
# ---------------------------------------------------------
st.markdown("""
<div class="clinical-banner">
    <h1>🏥 ICU Multimodal Mortality Prediction Cockpit</h1>
    <p>Real-Time Cross-Attention Fusion of Structured Bedside Vitals/Labs &amp; Unstructured Physician Progress Notes</p>
</div>
""", unsafe_allow_html=True)

tab_triage, tab_eval, tab_arch = st.tabs([
    "🩺 Live Clinical Triage & Explainability",
    "📊 Model Validation & Ablation Curves",
    "🧠 Multimodal Architecture Guide"
])

# =========================================================
# TAB 1: LIVE CLINICAL TRIAGE & EXPLAINABILITY
# =========================================================
with tab_triage:
    left_col, right_col = st.columns([1.05, 1.15], gap="large")

    with left_col:
        st.subheader("1. Structured Bedside Vitals & Lab Panel")
        with st.expander("🫀 Hemodynamics & Respiratory Vitals", expanded=True):
            v1, v2 = st.columns(2)
            with v1:
                heart_rate = st.slider("Heart Rate (bpm)", 40, 180, active_data["heart_rate"])
                systolic_bp = st.slider("Systolic BP (mmHg)", 50, 220, active_data["systolic_bp"])
                diastolic_bp = st.slider("Diastolic BP (mmHg)", 30, 130, active_data["diastolic_bp"])
            with v2:
                resp_rate = st.slider("Respiratory Rate (/min)", 8, 45, active_data["resp_rate"])
                spo2 = st.slider("SpO2 Saturation (%)", 70, 100, active_data["spo2"])
                temp_c = st.slider("Core Temp (°C)", 34.0, 41.5, float(active_data["temp_c"]), 0.1)

        with st.expander("🧪 Blood Gas, Labs & Neurological Status", expanded=True):
            l1, l2 = st.columns(2)
            with l1:
                lactate = st.slider("Blood Lactate (mmol/L)", 0.5, 15.0, float(active_data["lactate"]), 0.1)
                creatinine = st.slider("Creatinine (mg/dL)", 0.4, 10.0, float(active_data["creatinine"]), 0.1)
                wbc = st.slider("WBC Count (×10³/µL)", 1.0, 35.0, float(active_data["wbc"]), 0.5)
            with l2:
                gcs = st.slider("Glasgow Coma Scale (3–15)", 3, 15, active_data["gcs"])
                age = st.slider("Patient Age (years)", 18, 95, active_data["age"])

        # Derived bedside physiological indices
        map_val = (systolic_bp + 2 * diastolic_bp) / 3.0
        shock_index = heart_rate / max(systolic_bp, 1)

        k1, k2, k3 = st.columns(3)
        with k1:
            map_status = "⚠️ Low (<65)" if map_val < 65 else "✅ Normal"
            st.markdown(f"""
            <div class="vital-card">
                <div class="label">Mean Arterial BP</div>
                <div class="val">{map_val:.0f} mmHg</div>
                <div class="sub">{map_status}</div>
            </div>""", unsafe_allow_html=True)
        with k2:
            si_status = "🚨 Elevated (>0.9)" if shock_index > 0.9 else "✅ Normal"
            st.markdown(f"""
            <div class="vital-card">
                <div class="label">Shock Index (HR/SBP)</div>
                <div class="val">{shock_index:.2f}</div>
                <div class="sub">{si_status}</div>
            </div>""", unsafe_allow_html=True)
        with k3:
            lac_status = "🚨 Hyperlactatemia" if lactate > 2.0 else "✅ Normal (<2.0)"
            st.markdown(f"""
            <div class="vital-card">
                <div class="label">Lactate Status</div>
                <div class="val">{lactate:.1f} mmol/L</div>
                <div class="sub">{lac_status}</div>
            </div>""", unsafe_allow_html=True)

    with right_col:
        st.subheader("2. Unstructured Clinical Progress Note (24h)")
        clinical_note = st.text_area(
            "Attending Physician / ICU Nursing Note:",
            value=active_data["note"],
            height=135,
            help="Edit this text to see how clinical language alters the fused mortality prediction."
        )

        # Run Multimodal Inference Automatically
        raw_features = np.array([[
            age, heart_rate, systolic_bp, diastolic_bp, resp_rate,
            spo2, temp_c, lactate, creatinine, wbc, gcs
        ]])
        scaled_features = torch.tensor(scaler.transform(raw_features), dtype=torch.float32)

        encoding = tokenizer(
            clinical_note,
            truncation=True,
            padding="max_length",
            max_length=128,
            return_tensors="pt"
        )

        with torch.no_grad():
            logits, attn_weights = model(
                encoding["input_ids"],
                encoding["attention_mask"],
                scaled_features
            )
            risk_prob = torch.sigmoid(logits).item()

        st.subheader("3. Multimodal Risk Assessment & Triage Protocol")
        g_col, t_col = st.columns([1, 1.35])
        with g_col:
            st.markdown(render_risk_gauge(risk_prob), unsafe_allow_html=True)
        with t_col:
            if risk_prob >= 0.60:
                st.error(
                    "**CRITICAL ALERT — Immediate Escalation**\n\n"
                    "- Notify ICU attending physician immediately.\n"
                    "- Prepare vasopressor titration & arterial line monitoring.\n"
                    "- Re-assess serial lactate and urine output hourly."
                )
            elif risk_prob >= 0.30:
                st.warning(
                    "**MODERATE RISK — Close Surveillance**\n\n"
                    "- Maintain continuous telemetry & pulse oximetry.\n"
                    "- Review fluid responsiveness and repeat blood gas in 2–4h.\n"
                    "- Keep bedside airway & resuscitation cart accessible."
                )
            else:
                st.success(
                    "**LOW RISK — Stable Trajectory**\n\n"
                    "- Continue standard ICU observation protocol.\n"
                    "- Evaluate readiness for step-down / general ward transfer.\n"
                    "- Encourage early mobilization and oral intake if tolerated."
                )

    st.divider()

    # Explainability Row (Text Attention Heatmap + Structured Deviation)
    xai_col1, xai_col2 = st.columns([1.2, 1], gap="large")

    with xai_col1:
        st.subheader("🔍 Cross-Attention Clinical Note Heatmap")
        st.caption("Highlights the exact clinical words that the patient's structured vitals attended to most strongly:")

        tokens = tokenizer.convert_ids_to_tokens(encoding["input_ids"].squeeze(0))
        weights = attn_weights.squeeze(0).numpy()
        word_attns = aggregate_word_attention(tokens, weights)

        if word_attns:
            html_tokens = []
            for word, raw_w, norm_w in word_attns:
                safe_word = html.escape(word)
                if norm_w >= 0.65:
                    bg = f"rgba(239, 68, 68, {0.25 + 0.45 * norm_w:.2f})"
                    border = "1px solid #ef4444"
                elif norm_w >= 0.35:
                    bg = f"rgba(245, 158, 11, {0.18 + 0.35 * norm_w:.2f})"
                    border = "1px solid #f59e0b"
                else:
                    bg = "rgba(241, 245, 249, 0.7)"
                    border = "1px solid transparent"
                html_tokens.append(
                    f'<span class="token-span" style="background:{bg}; border:{border};" '
                    f'title="Attention weight: {raw_w:.4f}">{safe_word}</span>'
                )
            st.markdown(f'<div class="heatmap-box">{"".join(html_tokens)}</div>', unsafe_allow_html=True)

            # Top Attended Tokens Bar Chart
            top_df = pd.DataFrame(word_attns, columns=["Clinical Term", "Raw Weight", "Normalized"])
            top_df = top_df.sort_values(by="Raw Weight", ascending=False).head(8)
            st.markdown("**Top Attended Medical Terms:**")
            st.bar_chart(top_df.set_index("Clinical Term")["Raw Weight"], color="#2563eb", height=220)

    with xai_col2:
        st.subheader("📈 Physiological Severity Deviation (Z-Score)")
        st.caption("Shows which structured vitals/labs deviate furthest from the ICU cohort mean:")

        z_scores = scaled_features.squeeze(0).numpy()
        # Flip sign for features where LOW values indicate danger (BP, SpO2, GCS)
        clinical_names = [
            "Age", "Heart Rate", "Systolic BP (Low Risk)", "Diastolic BP (Low Risk)",
            "Resp Rate", "SpO2 (Low Risk)", "Temperature", "Blood Lactate",
            "Creatinine", "WBC Count", "GCS Score (Low Risk)"
        ]
        dev_df = pd.DataFrame({
            "Clinical Feature": clinical_names,
            "Standard Deviations from Cohort Mean": np.abs(z_scores)
        }).sort_values(by="Standard Deviations from Cohort Mean", ascending=False)

        st.bar_chart(
            dev_df.set_index("Clinical Feature")["Standard Deviations from Cohort Mean"],
            color="#0ea5e9",
            height=380
        )

# =========================================================
# TAB 2: MODEL VALIDATION & ABLATION CURVES
# =========================================================
with tab_eval:
    st.subheader("📊 Quantitative Ablation Study: Multimodal Fusion vs. Tabular Baseline")
    st.markdown(
        "Evaluated on the held-out 20% test split from `icu_data.csv` comparing a **Structured-Only Random Forest** "
        "against our **PyTorch Multimodal Cross-Attention Network**."
    )

    try:
        df_cohort, y_test, rf_probs, mm_probs = run_cohort_benchmark()

        rf_auroc = roc_auc_score(y_test, rf_probs)
        mm_auroc = roc_auc_score(y_test, mm_probs)

        rf_auprc = average_precision_score(y_test, rf_probs)
        mm_auprc = average_precision_score(y_test, mm_probs)

        rf_f1 = f1_score(y_test, (rf_probs >= 0.5).astype(int))
        mm_f1 = f1_score(y_test, (mm_probs >= 0.5).astype(int))

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Multimodal AUROC", f"{mm_auroc:.4f}", delta=f"+{mm_auroc - rf_auroc:.4f} vs Tabular")
        m2.metric("Multimodal AUPRC", f"{mm_auprc:.4f}", delta=f"+{mm_auprc - rf_auprc:.4f} vs Tabular")
        m3.metric("Multimodal F1-Score", f"{mm_f1:.4f}", delta=f"+{mm_f1 - rf_f1:.4f} vs Tabular")
        m4.metric("Cohort Mortality Rate", f"{df_cohort['mortality'].mean():.1%}", delta=f"{len(df_cohort)} ICU Stays", delta_color="off")

        st.divider()
        c_roc, c_pr = st.columns(2, gap="large")

        with c_roc:
            st.markdown("**ROC Curve Comparison (Discrimination)**")
            fpr_mm, tpr_mm, _ = roc_curve(y_test, mm_probs)
            fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_probs)

            # Interpolate onto uniform FPR grid for clean multi-line plotting
            grid = np.linspace(0, 1, 100)
            roc_df = pd.DataFrame({
                "False Positive Rate": grid,
                "Multimodal Fusion (Vitals + Notes)": np.interp(grid, fpr_mm, tpr_mm),
                "Structured Baseline (Vitals Only)": np.interp(grid, fpr_rf, tpr_rf),
                "Random Classifier": grid
            }).set_index("False Positive Rate")
            st.line_chart(roc_df, height=340)

        with c_pr:
            st.markdown("**Precision-Recall Curve (Imbalanced Class Performance)**")
            prec_mm, rec_mm, _ = precision_recall_curve(y_test, mm_probs)
            prec_rf, rec_rf, _ = precision_recall_curve(y_test, rf_probs)

            rec_grid = np.linspace(0, 1, 100)
            pr_df = pd.DataFrame({
                "Recall": rec_grid,
                "Multimodal Fusion (Vitals + Notes)": np.interp(rec_grid, rec_mm[::-1], prec_mm[::-1]),
                "Structured Baseline (Vitals Only)": np.interp(rec_grid, rec_rf[::-1], prec_rf[::-1])
            }).set_index("Recall")
            st.line_chart(pr_df, height=340)

        with st.expander("📋 View Sample Cohort Records (`icu_data.csv`)"):
            st.dataframe(df_cohort.head(15), use_container_width=True)

    except Exception as e:
        st.warning(f"Could not load `icu_data.csv` for live evaluation: {e}")

# =========================================================
# TAB 3: ARCHITECTURE & FUSION EXPLAINER
# =========================================================
with tab_arch:
    st.subheader("🧠 How Multimodal Cross-Attention Works")
    st.markdown("""
    Unlike **Early Fusion** (simple concatenation) or **Late Fusion** (averaging two separate models), this system uses **Intermediate Cross-Modal Attention**:

    1. **Structured Encoder (Tabular MLP):** Normalizes the 11 physiological features (`StandardScaler`) and projects them through `Linear -> BatchNorm1d -> ReLU -> Dropout -> Linear -> LayerNorm` into a **64-dimensional Query vector ($Q$)**.
    2. **Clinical Text Encoder (Transformer):** Tokenizes the 24-hour progress note and extracts contextual token embeddings, projecting every word into a **64-dimensional Key ($K$) and Value ($V$) sequence**.
    3. **Multi-Head Cross-Attention (4 Heads):** The patient's physiological state ($Q$) attends across all non-padding words ($K, V$) in the note:
       $$\\text{Attention}(Q, K, V) = \\text{softmax}\\left(\\frac{QK^T}{\\sqrt{d_k}}\\right)V$$
    4. **Joint Classification Head:** Concatenates the structured representation with the attended clinical text context ($64 + 64 = 128\\text{-D}$) to output the final mortality logit.
    """)

    st.info(
        "**Why This Matters Clinically:** When a patient has borderline blood pressure and rising lactate, "
        "the Query vector assigns high attention weights to words like *'septic'*, *'norepinephrine'*, or *'unresponsive'*, "
        "separating true life-threatening decompensation from transient vital sign fluctuations."
    )