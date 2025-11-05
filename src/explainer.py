# src/explainer.py

import shap

def explain_prediction(pipeline, input_df):
    model = pipeline.named_steps["model"]
    preprocessor = pipeline.named_steps["preprocessor"]
    X_transformed = preprocessor.transform(input_df)

    # Try TreeExplainer first (for XGBoost)
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer(X_transformed)
    except Exception:
        explainer = shap.Explainer(model.predict, X_transformed)
        shap_values = explainer(X_transformed)

    return explainer, shap_values
