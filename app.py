# app.py
import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
from src.predict import CreditScorer
from src.explainer import explain_prediction
from src.data_prep import load_and_clean_data

st.set_page_config(
    page_title="AI Credit Scoring Dashboard",
    page_icon="💳",
    layout="wide"
)

# Load model
scorer = CreditScorer("models/credit_xgboost_pipe.joblib")

# Sidebar Navigation
st.sidebar.title(" Credit Scoring System")
menu = st.sidebar.radio(
    "Navigate",
    [" Home", " Predict Score", " Explainability", " Insights"]
)

# ------------------------- HOME -------------------------
if menu == " Home":
    st.title(" AI Credit Scoring Dashboard")
    st.markdown("""
    Welcome to the **AI-powered Credit Risk Assessment Tool**.

    This dashboard allows you to:
    - Predict the credit risk (Good / High Risk)
    - Visualize **key features** affecting the score
    - Explore **feature importance and insights**
    """)

    st.image("https://cdn-icons-png.flaticon.com/512/3591/3591831.png", width=150)
    st.markdown("---")
    st.markdown("###  Model Summary")
    st.write("""
    - Algorithm: **XGBoost Classifier**
    - Training Data: `cs-training.csv`
    - Explainability: **SHAP (SHapley Additive exPlanations)**
    """)

# ------------------------- PREDICT -------------------------
elif menu == " Predict Score":
    st.title(" Predict Credit Risk")

    with st.form("prediction_form"):
        st.subheader("Enter Applicant Information")
        RevolvingUtilizationOfUnsecuredLines = st.number_input("Revolving Utilization of Unsecured Lines", 0.0, 2.0, 0.1)
        age = st.number_input("Age", 18, 100, 35)
        NumberOfTime30_59DaysPastDueNotWorse = st.number_input("Times 30-59 Days Past Due", 0, 20, 0)
        DebtRatio = st.number_input("Debt Ratio", 0.0, 10.0, 0.3)
        MonthlyIncome = st.number_input("Monthly Income", 0, 50000, 5000)
        NumberOfOpenCreditLinesAndLoans = st.number_input("Open Credit Lines and Loans", 0, 50, 8)
        NumberOfTimes90DaysLate = st.number_input("Times 90 Days Late", 0, 20, 0)
        NumberRealEstateLoansOrLines = st.number_input("Real Estate Loans or Lines", 0, 20, 1)
        NumberOfTime60_89DaysPastDueNotWorse = st.number_input("Times 60-89 Days Past Due", 0, 20, 0)
        NumberOfDependents = st.number_input("Dependents", 0, 10, 0)

        submit = st.form_submit_button(" Predict")

    if submit:
        input_data = pd.DataFrame([{
            "RevolvingUtilizationOfUnsecuredLines": RevolvingUtilizationOfUnsecuredLines,
            "age": age,
            "NumberOfTime30-59DaysPastDueNotWorse": NumberOfTime30_59DaysPastDueNotWorse,
            "DebtRatio": DebtRatio,
            "MonthlyIncome": MonthlyIncome,
            "NumberOfOpenCreditLinesAndLoans": NumberOfOpenCreditLinesAndLoans,
            "NumberOfTimes90DaysLate": NumberOfTimes90DaysLate,
            "NumberRealEstateLoansOrLines": NumberRealEstateLoansOrLines,
            "NumberOfTime60-89DaysPastDueNotWorse": NumberOfTime60_89DaysPastDueNotWorse,
            "NumberOfDependents": NumberOfDependents
        }])

        pred = scorer.predict(input_data)[0]
        prob = scorer.predict_proba(input_data)[0][1]

        st.markdown("###  Prediction Result")
        if pred == 0:
            st.success(f" **Good Credit** (Low Risk) — Probability of default: {prob:.2%}")
        else:
            st.error(f" **High Credit Risk** — Probability of default: {prob:.2%}")

        # Store input for explainability
        st.session_state["last_input"] = input_data
        st.session_state["last_prediction"] = prob

# ------------------------- EXPLAINABILITY -------------------------
# ------------------------- EXPLAINABILITY -------------------------
elif menu == " Explainability":
    st.title(" Explain Prediction with SHAP")

    if "last_input" not in st.session_state:
        st.warning(" Please make a prediction first in the 'Predict Score' section.")
    else:
        input_df = st.session_state["last_input"]
        explainer, shap_values = explain_prediction(scorer.pipe, input_df)

        st.subheader("Feature Impact Visualization (SHAP)")

        # --- Handle differences in SHAP API ---
        try:
            # For TreeExplainer (newer SHAP)
            base_value = explainer.expected_value
            shap_val = shap_values[0]
        except AttributeError:
            # For ExactExplainer or Explainer API (newer)
            base_value = shap_values.base_values[0] if hasattr(shap_values, "base_values") else 0
            shap_val = shap_values.values[0] if hasattr(shap_values, "values") else shap_values[0]

        # --- Create Waterfall Plot ---
        try:
            shap_fig, ax = plt.subplots(figsize=(8, 4))
            shap.waterfall_plot(
                shap.Explanation(
                    values=shap_val,
                    base_values=base_value,
                    data=input_df.iloc[0].values,
                    feature_names=input_df.columns,
                )
            )
            st.pyplot(shap_fig)
        except Exception as e:
            st.error(f"Could not display SHAP waterfall plot: {e}")

        st.markdown(" SHAP values computed successfully — each bar shows how much a feature pushes the prediction toward risk or safety.")


# ------------------------- INSIGHTS -------------------------
# ------------------------- INSIGHTS -------------------------
elif menu == "Insights":
    st.title("Model Insights and Feature Importance")

    with st.spinner("Loading data and insights..."):
        data = load_and_clean_data("data/cs-training.csv")
        model = scorer.pipe.named_steps["model"]

        st.subheader(" Feature Importance (XGBoost)")

        # ---- Get feature names from pipeline safely ----
        try:
            preprocessor = scorer.pipe.named_steps["preprocessor"]
            # If preprocessor has get_feature_names_out (new sklearn versions)
            feature_names = preprocessor.get_feature_names_out()
        except Exception:
            # Fallback to original columns
            feature_names = data.drop("SeriousDlqin2yrs", axis=1).columns

        importances = model.feature_importances_

        # ---- Match lengths safely ----
        min_len = min(len(importances), len(feature_names))
        imp_df = pd.DataFrame({
            "Feature": feature_names[:min_len],
            "Importance": importances[:min_len]
        }).sort_values("Importance", ascending=False)

        # ---- Plot ----
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh(imp_df["Feature"], imp_df["Importance"])
        ax.set_xlabel("Importance")
        ax.set_ylabel("Feature")
        ax.set_title("Top Feature Importances")
        ax.invert_yaxis()
        st.pyplot(fig)

        st.markdown("###  Dataset Overview")
        st.write(data.describe())
