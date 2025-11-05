# src/model_train.py
import joblib
import xgboost as xgb
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.pipeline import Pipeline
from data_prep import load_data, preprocess_features, split_data

def train_model():
    df = load_data()
    X, y, preprocessor = preprocess_features(df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    model = xgb.XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric='logloss',
        random_state=42
    )

    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', model)
    ])

    print("Training XGBoost model...")
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    proba = pipeline.predict_proba(X_test)[:, 1]

    print(classification_report(y_test, preds))
    print("ROC-AUC:", roc_auc_score(y_test, proba))

    joblib.dump(pipeline, '../models/credit_xgboost_pipe.joblib')
    print(" Model saved to ../models/credit_xgboost_pipe.joblib")

if __name__ == '__main__':
    train_model()
