import streamlit as st
import joblib
import pandas as pd

@st.cache_resource
def load_model():
    return joblib.load("pipeline.pkl")

model = load_model()

columns = [
    'Transaction_Amount', 'Time_of_Transaction', 'Previous_Fraudulent_Transactions',
    'Account_Age', 'Number_of_Transactions_Last_24H',
    'Transaction_Type_Bank Transfer', 'Transaction_Type_Bill Payment',
    'Transaction_Type_Online Purchase', 'Transaction_Type_POS Payment',
    'Device_Used_Missing', 'Device_Used_Mobile', 'Device_Used_Tablet',
    'Location_Chicago', 'Location_Houston', 'Location_Los Angeles', 'Location_Miami',
    'Location_Missing', 'Location_New York', 'Location_San Francisco', 'Location_Seattle',
    'Payment_Method_Debit Card', 'Payment_Method_Missing', 'Payment_Method_Net Banking',
    'Payment_Method_UPI', 'Amount_vs_User_Avg'
]

st.title("Fraud Detection App")
st.write("Enter the transaction details below.")

amount = st.number_input("Transaction amount", min_value=0.0)
hour = st.number_input("Time of transaction (hour, 0 to 23)", min_value=0, max_value=23, step=1)
previous_fraud = st.number_input("Previous fraudulent transactions", min_value=0, step=1)
account_age = st.number_input("Account age", min_value=0, step=1)
num_24h = st.number_input("Number of transactions in the last 24 hours", min_value=0, step=1)
user_avg = st.number_input("User's average transaction amount", min_value=0.01, value=2400.0, step=100.0)

trans_type = st.selectbox("Transaction type", ["Bank Transfer", "Bill Payment", "Online Purchase", "POS Payment", "Other"])
device = st.selectbox("Device used", ["Mobile", "Tablet", "Missing", "Other"])
location = st.selectbox("Location", ["Chicago", "Houston", "Los Angeles", "Miami", "New York", "San Francisco", "Seattle", "Missing", "Other"])
payment = st.selectbox("Payment method", ["Debit Card", "Net Banking", "UPI", "Missing", "Other"])

if st.button("Predict"):
    row = dict.fromkeys(columns, 0)
    row["Transaction_Amount"] = amount
    row["Time_of_Transaction"] = hour
    row["Previous_Fraudulent_Transactions"] = previous_fraud
    row["Account_Age"] = account_age
    row["Number_of_Transactions_Last_24H"] = num_24h
    row["Amount_vs_User_Avg"] = amount / user_avg

    chosen = [
        "Transaction_Type_" + trans_type,
        "Device_Used_" + device,
        "Location_" + location,
        "Payment_Method_" + payment,
    ]
    for key in chosen:
        if key in row:
            row[key] = 1

    features = pd.DataFrame([row], columns=columns)
    prediction = model.predict(features)

    if prediction[0] == 1:
        st.error("This transaction looks fraudulent.")
    else:
        st.success("This transaction looks legitimate.")
