"""
Streamlit demo: enter a customer's details, get a live churn prediction,
risk segment, and the top factors driving that prediction (SHAP, if
available).

Usage
-----
    streamlit run app.py

Requires `best_model.joblib` to already exist (created by running
`customer_churn_complete.py` at least once — see README).
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from customer_churn_complete import clean_data, engineer_features

try:
    import shap
except ImportError:
    shap = None

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="centered")

MODEL_PATH = Path("best_model.joblib")


@st.cache_resource
def load_model_bundle():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


def build_raw_row(inputs: dict) -> pd.DataFrame:
    """Turn form inputs into a one-row DataFrame matching the raw dataset schema."""
    row = {
        "Tenure Months": inputs["tenure"],
        "Monthly Charges": inputs["monthly_charges"],
        "Total Charges": inputs["monthly_charges"] * inputs["tenure"],
        "Senior Citizen": inputs["senior_citizen"],
        "Partner": inputs["partner"],
        "Dependents": inputs["dependents"],
        "Phone Service": inputs["phone_service"],
        "Multiple Lines": inputs["multiple_lines"],
        "Internet Service": inputs["internet_service"],
        "Online Security": inputs["online_security"],
        "Online Backup": inputs["online_backup"],
        "Device Protection": inputs["device_protection"],
        "Tech Support": inputs["tech_support"],
        "Streaming TV": inputs["streaming_tv"],
        "Streaming Movies": inputs["streaming_movies"],
        "Contract": inputs["contract"],
        "Paperless Billing": inputs["paperless_billing"],
        "Payment Method": inputs["payment_method"],
        "Gender": inputs["gender"],
        # Churn Value is required by clean_data's downstream pipeline shape;
        # it's a placeholder here since we only ever predict, never train.
        "Churn Value": 0,
    }
    return pd.DataFrame([row])


def preprocess_and_predict(raw_row: pd.DataFrame, bundle: dict):
    df = clean_data(raw_row)
    df = engineer_features(df)
    df_encoded = pd.get_dummies(df, drop_first=True)
    df_encoded = df_encoded.drop(columns=["Churn Value"], errors="ignore")

    # Align to the exact column set/order the model was trained on
    df_aligned = df_encoded.reindex(columns=bundle["feature_columns"], fill_value=0)

    X_scaled = bundle["scaler"].transform(df_aligned)
    prob = bundle["model"].predict_proba(X_scaled)[:, 1][0]
    pred = int(prob >= bundle["threshold"])
    return prob, pred, X_scaled, df_aligned


st.title("📉 Customer Churn Predictor")
st.caption("Live demo using the model trained by `customer_churn_complete.py`.")

bundle = load_model_bundle()
if bundle is None:
    st.error(
        "No trained model found at `best_model.joblib`. "
        "Run `python customer_churn_complete.py --data Telco_customer_churn.xlsx` first, "
        "then restart this app from the same folder."
    )
    st.stop()

with st.form("customer_form"):
    st.subheader("Customer Details")
    col1, col2 = st.columns(2)

    with col1:
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        monthly_charges = st.number_input("Monthly Charges ($)", 18.0, 120.0, 70.0)
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
        partner = st.selectbox("Partner", ["No", "Yes"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment_method = st.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        )

    with col2:
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
        internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
        online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
        device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
        tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

    submitted = st.form_submit_button("Predict Churn Risk")

if submitted:
    inputs = dict(
        tenure=tenure, monthly_charges=monthly_charges, gender=gender,
        senior_citizen=senior_citizen, partner=partner, dependents=dependents,
        phone_service=phone_service, multiple_lines=multiple_lines,
        internet_service=internet_service, online_security=online_security,
        online_backup=online_backup, device_protection=device_protection,
        tech_support=tech_support, streaming_tv=streaming_tv,
        streaming_movies=streaming_movies, contract=contract,
        paperless_billing=paperless_billing, payment_method=payment_method,
    )
    raw_row = build_raw_row(inputs)
    prob, pred, X_scaled, df_aligned = preprocess_and_predict(raw_row, bundle)

    st.subheader("Result")
    risk_label = "🔴 High Risk of Churning" if pred == 1 else "🟢 Likely to Stay"
    st.metric("Predicted Churn Probability", f"{prob:.1%}", delta=risk_label)
    st.progress(min(max(prob, 0.0), 1.0))

    if prob >= 0.66:
        segment = "High Risk Customer"
    elif prob >= 0.33:
        segment = "At-Risk Customer"
    else:
        segment = "Loyal Customer"
    st.write(f"**Approximate segment:** {segment}")

    if shap is not None and hasattr(bundle["model"], "feature_importances_"):
        st.subheader("What's driving this prediction?")
        try:
            explainer = shap.TreeExplainer(bundle["model"])
            sv = explainer.shap_values(X_scaled)
            if isinstance(sv, list):
                sv = sv[1]
            contrib = pd.Series(sv[0], index=bundle["feature_columns"]).sort_values(key=abs, ascending=False).head(8)
            st.bar_chart(contrib)
            st.caption("Positive values push churn risk up; negative values push it down.")
        except Exception as exc:
            st.caption(f"(SHAP explanation unavailable for this prediction: {exc})")
    else:
        st.caption("Install `shap` and use a tree-based best model to see per-prediction explanations here.")

st.divider()
st.caption(
    "This is a demo interface for the churn-prediction pipeline in this repo. "
    "See README.md for training details and known limitations."
)
