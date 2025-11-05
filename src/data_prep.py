# src/data_prep.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

def load_and_clean_data(path):
    """
    Load and clean the Credit Scoring dataset.
    Handles missing values and prepares numerical/categorical columns.
    """
    df = pd.read_csv(path)

    # Standard dataset column names for the cs-training.csv
    # If your dataset differs, adjust column names below
    df.columns = df.columns.str.strip()

    # Drop rows with all NaN values
    df.dropna(how="all", inplace=True)

    # Replace negative or zero ages with median
    if "age" in df.columns:
        df.loc[df["age"] <= 0, "age"] = df["age"].median()

    # Fill missing monthly income with median
    if "MonthlyIncome" in df.columns:
        df["MonthlyIncome"].fillna(df["MonthlyIncome"].median(), inplace=True)

    # Fill dependents missing values with mode
    if "NumberOfDependents" in df.columns:
        df["NumberOfDependents"].fillna(df["NumberOfDependents"].mode()[0], inplace=True)

    return df


def get_preprocessor(df):
    """
    Create preprocessing pipeline for numeric features.
    """
    numeric_features = df.select_dtypes(include=['int64', 'float64']).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler())
            ]), numeric_features)
        ]
    )
    return preprocessor


def split_data(df, target_col="SeriousDlqin2yrs", test_size=0.2, random_state=42):
    """
    Splits dataset into train and test sets.
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
