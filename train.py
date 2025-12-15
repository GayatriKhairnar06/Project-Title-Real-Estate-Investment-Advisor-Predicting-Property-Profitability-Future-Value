# train.py
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import mlflow
import mlflow.sklearn
import os

def train_models(path="processed.csv"):
    df = pd.read_csv(path)

    # Features and targets
    feature_cols = [col for col in df.columns if col not in ['Good_Investment','Future_Price_5Y']]
    X = df[feature_cols]
    y_class = df['Good_Investment']
    y_reg = df['Future_Price_5Y']

    # Classification
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X, y_class, test_size=0.2, random_state=42)
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train_c, y_train_c)
    joblib.dump(clf, "models/classification_model.pkl")

    # Regression
    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X, y_reg, test_size=0.2, random_state=42)
    reg = RandomForestRegressor(n_estimators=100, random_state=42)
    reg.fit(X_train_r, y_train_r)
    joblib.dump(reg, "models/regression_model.pkl")

    # MLflow logging
    mlflow.set_experiment("RealEstateInvestment")
    with mlflow.start_run():
        mlflow.log_metric("classification_accuracy", accuracy_score(y_test_c, clf.predict(X_test_c)))
        mlflow.log_metric("classification_precision", precision_score(y_test_c, clf.predict(X_test_c)))
        mlflow.log_metric("classification_recall", recall_score(y_test_c, clf.predict(X_test_c)))
        mlflow.log_metric("classification_roc_auc", roc_auc_score(y_test_c, clf.predict(X_test_c)))

        mlflow.log_metric("regression_rmse", np.sqrt(mean_squared_error(y_test_r, reg.predict(X_test_r))))
        mlflow.log_metric("regression_mae", mean_absolute_error(y_test_r, reg.predict(X_test_r)))
        mlflow.log_metric("regression_r2", r2_score(y_test_r, reg.predict(X_test_r)))

        mlflow.sklearn.log_model(clf, "classification_model")
        mlflow.sklearn.log_model(reg, "regression_model")

    print("✅ Training complete. Models saved in models/ and logged in MLflow.")

if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)
    train_models()