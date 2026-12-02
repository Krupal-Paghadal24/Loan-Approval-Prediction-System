import streamlit as st
import requests

# -------------------------------------------------
# FASTAPI CONFIG
# -------------------------------------------------
API_URL = "http://127.0.0.1:8000/predict"

st.set_page_config(
    page_title="Loan Approval Prediction",
    layout="centered"
)

st.title("🏦 Loan Approval Prediction System")
st.write("Predict loan approval using Machine Learning models")

# -------------------------------------------------
# USER INPUT FORM
# -------------------------------------------------
with st.form("loan_form"):
    st.subheader("Applicant Details")

    Gender = st.selectbox("Gender", ["Male", "Female"])
    Married = st.selectbox("Married", ["Yes", "No"])
    Dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
    Education = st.selectbox("Education", ["Graduate", "Not Graduate"])
    Self_Employed = st.selectbox("Self Employed", ["Yes", "No"])
    Property_Area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

    st.subheader("Financial Details")

    ApplicantIncome = st.number_input(
        "Applicant Income",
        min_value=1.0,
        step=500.0
    )
    CoapplicantIncome = st.number_input("Coapplicant Income", min_value=0.0, step=500.0)
    LoanAmount = st.number_input(
        "Loan Amount",
        min_value=1.0,
        step=10.0
    )
    Loan_Amount_Term = st.number_input("Loan Amount Term (months)", min_value=1.0, step=12.0)
    Credit_History = st.selectbox("Credit History", [0, 1])

    st.subheader("Model Selection")
    model_name = st.radio(
        "Choose ML Model",
        ["rf", "lg"],
        format_func=lambda x: "Random Forest" if x == "rf" else "Logistic Regression"
    )

    submit = st.form_submit_button("Predict Loan Status")

# -------------------------------------------------
# API CALL
# -------------------------------------------------
if submit:
    payload = {
        "Gender": Gender,
        "Married": Married,
        "Dependents": Dependents,
        "Education": Education,
        "Self_Employed": Self_Employed,
        "ApplicantIncome": ApplicantIncome,
        "CoapplicantIncome": CoapplicantIncome,
        "LoanAmount": LoanAmount,
        "Loan_Amount_Term": Loan_Amount_Term,
        "Credit_History": Credit_History,
        "Property_Area": Property_Area,
        "model_name": model_name
    }

    try:
        response = requests.post(API_URL, json=payload)

        if response.status_code == 200:
            result = response.json()

            st.success(f"✅ Loan {result['result']}")
            st.write(f"**Model Used:** {result['model_used']}")

            if result["confidence"] is not None:
                st.write(f"**Confidence:** {round(result['confidence'] * 100, 2)}%")

        else:
            st.error(f"API Error: {response.text}")

    except Exception as e:
        st.error("Unable to connect to FastAPI server.")
        st.write(str(e))
