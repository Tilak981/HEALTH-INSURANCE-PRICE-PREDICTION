import streamlit as st
import pandas as pd
import joblib


# Load saved model and feature names

model = joblib.load("model.pkl")
feature_names = joblib.load("feature_columns.pkl")

st.title("Health insurance price Prediction App (USD → INR)")


# 1. User Inputs

age = st.number_input("Age", min_value=0, max_value=120, value=30)
bmi = st.number_input("BMI", min_value=0.0, max_value=60.0, value=25.0)
smoker = st.selectbox("Smoker", ["no", "yes"])
region = st.selectbox("Region", ["northeast", "northwest", "southeast", "southwest"])


# 2. Preprocess Input

smoker_val = 1 if smoker == "yes" else 0

input_data = pd.DataFrame({
    "age": [age],
    "bmi": [bmi],
    "smoker": [smoker_val]
})

# Handle one-hot encoded columns dynamically
for col in feature_names:
    if col not in input_data.columns:
        input_data[col] = 0

# Reorder columns to match model features
input_data = input_data[feature_names]


# 3. Predict on button click

usd_to_inr = 83  # conversion rate

if st.button("Predict"):
    prediction_usd = model.predict(input_data)
    prediction_inr = prediction_usd[0] * usd_to_inr
    
    prediction_inr_formatted = f"₹ {prediction_inr:,.2f}"
    st.success(f"Predicted Value: {prediction_inr_formatted}")


st.markdown("<br><hr><p style='text-align:center;'>Made by Tanishq</p>", unsafe_allow_html=True)
