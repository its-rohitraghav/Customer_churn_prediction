import streamlit as st
import pandas as pd
import joblib

# Load trained model (pipeline)
model = joblib.load("churn_model.pkl")

st.set_page_config(page_title="Customer Churn Prediction", layout="centered")

st.title("📊 Customer Churn Prediction App")

st.write("Fill the details below to predict whether a customer will churn.")

# =========================
# 🔹 Inputs (MATCH YOUR DATASET)
# =========================

age = st.number_input("Age", min_value=18, max_value=100, value=30)

total = st.number_input("Total Charges", min_value=0.0, value=1000.0)

gender = st.selectbox("Gender", ["Male", "Female"])

tenure = st.slider("Tenure (Months)", 0, 72, 12)

monthly = st.number_input("Monthly Charges", min_value=0.0, value=50.0)

contract = st.selectbox("Contract Type", ["Month-to-month", "One-Year", "Two-Year"])

internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

tech = st.selectbox("Tech Support", ["Yes", "No"])

# =========================
# 🔹 Create Input DataFrame
# =========================

input_data = pd.DataFrame({
    'Age': [age],
    'Gender': [gender],
    'Tenure': [tenure],
    'MonthlyCharges': [monthly],
    'TotalCharges': [total],   # ✅ ADD THIS
    'ContractType': [contract],
    'InternetService': [internet],
    'TechSupport': [tech]
})

# =========================
# 🔹 Prediction
# =========================

if st.button("Predict"):
    try:
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

        if prediction == 1:
            st.error(f"❌ Customer is likely to CHURN\nProbability: {probability:.2f}")
        else:
            st.success(f"✅ Customer will STAY\nProbability: {probability:.2f}")

    except Exception as e:
        st.error(f"Error: {e}")