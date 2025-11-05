# src/predict.py

import joblib
import pandas as pd

class CreditScorer:
    def __init__(self, model_path="models/credit_xgboost_pipe.joblib"):
        """
        Load the trained credit scoring pipeline.
        """
        self.pipe = joblib.load(model_path)

    def predict(self, input_df: pd.DataFrame):
        """
        Predict the credit risk category (Good / High Risk).
        Returns class predictions (0 = Good, 1 = High Risk)
        """
        preds = self.pipe.predict(input_df)
        return preds

    def predict_proba(self, input_df: pd.DataFrame):
        """
        Predict the probability of default (High Risk).
        Returns probabilities for each class.
        """
        probs = self.pipe.predict_proba(input_df)
        return probs
