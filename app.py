

import streamlit as st
import pandas as pd
import joblib

# Load trained model
saved = joblib.load("loan_model.pkl")

model = saved["model"]
scaler = saved["scaler"]
columns = saved["columns"]

st.title("Loan Approval Prediction")
st.write("Enter applicant details to predict loan status.")

# Applicant details
gender = st.selectbox("Gender", ["Male", "Female"])
married = st.selectbox("Married", ["Yes", "No"])
dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
education = st.selectbox("Education", ["Graduate", "Not Graduate"])
self_employed = st.selectbox("Self Employed", ["Yes", "No"])

applicant_income = st.number_input("Applicant Income", min_value=0)
coapplicant_income = st.number_input("Coapplicant Income", min_value=0)
loan_amount = st.number_input("Loan Amount", min_value=0)
loan_term = st.number_input("Loan Amount Term", min_value=1, value=360)

credit_history = st.selectbox("Credit History", [1, 0])
property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

if st.button("Predict Loan Status"):

    data = pd.DataFrame([{
        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_term,
        "Credit_History": credit_history,
        "Property_Area": property_area
    }])

    # Convert categorical values
    data["Dependents"] = data["Dependents"].replace("3+", "3")
    data = pd.get_dummies(data, drop_first=True, dtype=int)

    # Match training columns
    data = data.reindex(columns=columns, fill_value=0)

    st.write("Training columns:", columns)
    st.write("Input data:", data)

    data_scaled = scaler.transform(data)

    st.write("Scaled input:", data_scaled)
    st.write("Model prediction:", model.predict(data_scaled))
    st.write("Approval probability:", model.predict_proba(data_scaled))

    # Prediction
    prediction = model.predict(data_scaled)[0]
    probability = model.predict_proba(data_scaled)[0][1]

    st.subheader("Prediction Result")
    st.write(f"Approval Probability: {probability * 100:.2f}%")

    if prediction == 1:
        st.success("Loan Approved")
    else:
        st.error("Loan Rejected")

    st.caption("This is an ML model prediction, not an actual bank decision.")
