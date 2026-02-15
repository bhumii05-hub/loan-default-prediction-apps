import streamlit as st

from src.predict import model_exists, predict_customer

st.title("Loan Default Prediction AI")
st.caption("Provide all features used by the trained model.")

if not model_exists():
    st.error("Model file `model/model.pkl` is missing.")
    st.info("Generate it locally with `python src/train_model.py` and commit it before deploying.")
    st.stop()

customer_data = {
    "credit.policy": st.selectbox("Credit Policy", options=[0, 1], index=1),
    "purpose": st.selectbox(
        "Purpose",
        options=[
            "debt_consolidation",
            "credit_card",
            "all_other",
            "home_improvement",
            "small_business",
            "major_purchase",
            "educational",
        ],
        index=0,
    ),
    "int.rate": st.number_input("Interest Rate", min_value=0.0, value=0.12, step=0.0001, format="%.4f"),
    "installment": st.number_input("Installment", min_value=0.0, value=300.0, step=1.0),
    "log.annual.inc": st.number_input("Log Annual Income", min_value=0.0, value=11.0, step=0.01, format="%.2f"),
    "dti": st.number_input("Debt-to-Income Ratio", min_value=0.0, value=15.0, step=0.1),
    "fico": st.number_input("FICO Score", min_value=300, max_value=850, value=700, step=1),
    "days.with.cr.line": st.number_input("Days with Credit Line", min_value=0.0, value=4000.0, step=1.0),
    "revol.bal": st.number_input("Revolving Balance", min_value=0.0, value=12000.0, step=1.0),
    "revol.util": st.number_input("Revolving Utilization", min_value=0.0, max_value=150.0, value=45.0, step=0.1),
    "inq.last.6mths": st.number_input("Inquiries (Last 6 Months)", min_value=0, value=1, step=1),
    "delinq.2yrs": st.number_input("Delinquencies (2 Years)", min_value=0, value=0, step=1),
    "pub.rec": st.number_input("Public Records", min_value=0, value=0, step=1),
}

if st.button("Predict"):
    try:
        result = predict_customer(customer_data)
        st.success(result)
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
