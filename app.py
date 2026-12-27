from pathlib import Path
import json
import pandas as pd
import streamlit as st
from src.data import FEATURES, make_transactions
from src.model import load_model, train_and_evaluate, score_transaction, save_model

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS / "model.joblib"

st.set_page_config(page_title="Fraud Detection Lab", page_icon="🛡️", layout="wide")
st.title("🛡️ Financial Fraud Detection Lab")
st.caption("Educational ML prototype using simulated transactions — not a real payment-risk decision system.")

@st.cache_resource
def get_model():
    if MODEL_PATH.exists():
        return load_model(MODEL_PATH)
    data = make_transactions()
    model, metrics = train_and_evaluate(data)
    save_model(model, MODEL_PATH)
    (ARTIFACTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return model

with st.sidebar:
    st.header("Model settings")
    threshold = st.slider("Fraud alert threshold", 0.05, 0.95, 0.50, 0.05)
    st.caption("Lower thresholds flag more transactions and may increase false positives.")
    if st.button("Retrain demo model"):
        with st.spinner("Training on simulated data..."):
            data = make_transactions(seed=42)
            model, metrics = train_and_evaluate(data)
            save_model(model, MODEL_PATH)
            (ARTIFACTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
            get_model.clear()
        st.success("Demo model retrained.")

model = get_model()
if (ARTIFACTS / "metrics.json").exists():
    metrics = json.loads((ARTIFACTS / "metrics.json").read_text())
    st.subheader("Model evaluation")
    cols = st.columns(4)
    for col, label, key in zip(cols, ["Precision", "Recall", "F1 score", "PR-AUC"],
                               ["precision", "recall", "f1", "pr_auc"]):
        col.metric(label, f"{metrics[key]:.3f}")
    st.info(f"Evaluation uses {metrics.get('test_rows', 0):,} held-out synthetic rows. These results do not represent real payment traffic.")
    st.write("Confusion matrix — rows: actual, columns: predicted")
    st.dataframe(pd.DataFrame(metrics["confusion_matrix"],
        index=["Actual legitimate", "Actual fraud"],
        columns=["Predicted legitimate", "Predicted fraud"]), use_container_width=True)

st.divider()
st.subheader("Score a simulated transaction")
with st.form("transaction_form"):
    c1, c2, c3 = st.columns(3)
    amount = c1.number_input("Amount", min_value=0.01, value=125.00, step=5.0)
    hour = c2.slider("Hour of day", 0, 23, 14)
    age = c3.number_input("Account age (days)", min_value=1, value=365)
    c4, c5, c6 = st.columns(3)
    velocity = c4.number_input("Transactions in last 24h", min_value=0, value=2)
    distance = c5.number_input("Distance from usual location (km)", min_value=0.0, value=5.0)
    international = c6.selectbox("International transaction", [0, 1],
        format_func=lambda x: "No" if x == 0 else "Yes")
    device = st.slider("Device trust score", 0.0, 1.0, 0.8, 0.01)
    submitted = st.form_submit_button("Analyse transaction", type="primary")

if submitted:
    row = {"amount": amount, "hour": hour, "account_age_days": age,
        "transactions_last_24h": velocity, "distance_from_usual_km": distance,
        "is_international": international, "device_trust_score": device}
    probability = score_transaction(model, row)
    st.subheader("Analysis result")
    st.metric("Estimated model fraud score", f"{probability:.1%}")
    if probability >= threshold:
        st.warning("Flagged for review by the selected demo threshold. This is not proof of fraud.")
    else:
        st.success("Below the selected demo alert threshold. This does not guarantee legitimacy.")
    signals = []
    if amount > 500: signals.append("Transaction amount is relatively high in this demo.")
    if hour < 5: signals.append("Transaction occurred during overnight hours.")
    if age < 90: signals.append("Account is relatively new.")
    if velocity >= 5: signals.append("High transaction count in the last 24 hours.")
    if distance > 100: signals.append("Transaction location is far from the usual location.")
    if international: signals.append("Transaction is marked international.")
    if device < 0.4: signals.append("Device trust score is low.")
    st.write("Input signals to review:")
    st.write("\n".join(f"- {s}" for s in signals) if signals else "No simple rule-based signals triggered.")
    st.caption("These are transparent input checks, not causal explanations of the model prediction.")

st.divider()
st.subheader("Explore synthetic data")
if st.button("Generate preview data"):
    st.session_state["preview"] = make_transactions(rows=1000, seed=7)
if "preview" in st.session_state:
    sample = st.session_state["preview"]
    st.write(f"Simulated fraud prevalence: {sample['is_fraud'].mean():.2%}")
    st.dataframe(sample.head(100), use_container_width=True)

with st.expander("About this project and responsible use"):
    st.write("All transaction records and labels are simulated. This portfolio prototype is not a production fraud system. Before real use, representative lawfully usable data, privacy/security review, fairness and robustness testing, calibration, monitoring, human oversight, and compliance review are essential.")
