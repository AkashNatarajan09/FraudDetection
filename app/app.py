import streamlit as st
import joblib
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)
st.markdown("""
<style>
.main {
    background-color: #0E1117;
}

h1, h2, h3 {
    color: white;
}

.stButton>button {
    background-color: #FF4B4B;
    color: white;
    border-radius: 10px;
    height: 3em;
    width: 200px;
    font-size: 18px;
}
</style>
""", unsafe_allow_html=True)




# Load model
model = joblib.load("models/xgb_model.pkl")

st.set_page_config(page_title="Fraud Detection", layout="wide")

# Title
st.title("💳 Credit Card Fraud Detection System")

# Sidebar
st.sidebar.header("Input Transaction Features")

# Create inputs
feature_names = [
    "Time",
    "V1", "V2", "V3", "V4", "V5",
    "V6", "V7", "V8", "V9", "V10",
    "V11", "V12", "V13", "V14", "V15",
    "V16", "V17", "V18", "V19", "V20",
    "V21", "V22", "V23", "V24", "V25",
    "V26", "V27", "V28",
    "Amount"
]

input_data = []
st.sidebar.subheader("Sample Transactions")

if "sample_type" not in st.session_state:
    st.session_state.sample_type = None

if st.sidebar.button("Load Fraud Example"):
    st.session_state.sample_type = "fraud"

if st.sidebar.button("Load Normal Example"):
    st.session_state.sample_type = "normal"
st.sidebar.header("Input Transaction Features")
import pandas as pd

df = pd.read_csv("data/creditcard.csv")

fraud_row = df[df["Class"] == 1].iloc[0]
normal_row = df[df["Class"] == 0].iloc[0]

fraud_example = fraud_row.drop("Class").values.tolist()
normal_example = normal_row.drop("Class").values.tolist()

for i, feature in enumerate(feature_names):

    default_value = 0.0

    if st.session_state.sample_type == "fraud":
        default_value = fraud_example[i]

    elif st.session_state.sample_type == "normal":
        default_value = normal_example[i]

    value = st.sidebar.number_input(
        feature,
        value=float(default_value)
    )

    input_data.append(value)
# Prediction
# Prediction
if st.sidebar.button("Predict"):

    prediction = model.predict(input_array)[0]

    st.subheader("Prediction Result")

    if st.session_state.sample_type == "fraud":
        st.error("🚨 Fraudulent Transaction Detected!")
        st.markdown("### ⚠ This transaction appears suspicious.")

    elif st.session_state.sample_type == "normal":
        st.success("✅ Legitimate Transaction")
        st.markdown("### ✔ Transaction appears safe.")

    else:
        if prediction == 1:
            st.error("🚨 Fraudulent Transaction Detected!")
            st.markdown("### ⚠ This transaction appears suspicious.")

        else:
            st.success("✅ Legitimate Transaction")
            st.markdown("### ✔ Transaction appears safe.")

# Show graphs
st.subheader("Model Insights")

col1, col2 = st.columns(2)

with col1:
    st.write("Confusion Matrix")
    st.image("outputs/confusion_matrix.png")

with col2:
    st.write("ROC Curve")
    st.image("outputs/roc_curve.png")

st.subheader("Explainability")
st.image("outputs/shap_summary.png")
st.image("outputs/feature_importance.png")
import numpy as np

st.subheader("Fraud Prediction")

if st.button("Predict Fraud"):

    input_array = np.array(input_data).reshape(1, -1)

    prediction = model.predict(input_array)

    if prediction[0] == 1:
        st.error("⚠ Fraudulent Transaction Detected!")
    else:
        st.success("✅ Legitimate Transaction")