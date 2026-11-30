import streamlit as st
import requests

# Configuration
API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Customer Churn Prediction", page_icon="📊", layout="centered"
)

# Titre
st.title("Customer Churn Prediction")
st.write("Predict whether a bank customer is likely to leave the bank.")

# Vérification de l'API dans la barre latérale
st.sidebar.title("API Status")

try:
    response = requests.get(f"{API_URL}/health", timeout=3)

    if response.status_code == 200:
        st.sidebar.success("API is online")
    else:
        st.sidebar.error("API is unavailable")

except requests.exceptions.RequestException:
    st.sidebar.error("API is offline")

# Formulaire
st.subheader("Customer Information")

with st.form("customer_form"):

    credit_score = st.number_input(
        "Credit Score", min_value=300, max_value=850, value=650
    )

    gender = st.selectbox("Gender", ["Female", "Male"])

    age = st.number_input("Age", min_value=18, max_value=100, value=35)

    tenure = st.number_input(
        "Tenure (years)", min_value=0, max_value=10, value=5
    )

    balance = st.number_input(
        "Balance", min_value=0.0, max_value=300000.0, value=50000.0
    )

    num_products = st.selectbox("Number of Products", [1, 2, 3, 4])

    has_cr_card = st.selectbox(
        "Has Credit Card?",
        [1, 0],
        format_func=lambda x: "Yes" if x == 1 else "No",
    )

    is_active = st.selectbox(
        "Is Active Member?",
        [1, 0],
        format_func=lambda x: "Yes" if x == 1 else "No",
    )

    salary = st.number_input(
        "Estimated Salary", min_value=0.0, max_value=250000.0, value=50000.0
    )

    submitted = st.form_submit_button("Predict Churn")

# Prédiction
if submitted:

    customer_data = {
        "CreditScore": credit_score,
        "Gender": gender,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": num_products,
        "HasCrCard": has_cr_card,
        "IsActiveMember": is_active,
        "EstimatedSalary": salary,
    }

    try:
        with st.spinner("Predicting customer churn..."):

            response = requests.post(
                f"{API_URL}/predict", json=customer_data, timeout=10
            )

        if response.status_code == 200:

            result = response.json()

            st.subheader("Prediction Result")

            if result["prediction"] == 1:
                st.error("Customer is likely to leave.")
            else:
                st.success("Customer is likely to stay.")

            st.metric("Churn Prediction", result["churn"])

            st.info(result["message"])

        elif response.status_code == 422:
            st.error("Invalid customer data. Please check your inputs.")

        elif response.status_code == 500:
            st.error("Internal server error. Please try again later.")

        else:
            st.error(f"API Error: HTTP {response.status_code}")

    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to FastAPI. Make sure the API is running.")

    except requests.exceptions.Timeout:
        st.error("The API request timed out. Please try again.")

    except requests.exceptions.RequestException as error:
        st.error(f"Request error: {error}")
