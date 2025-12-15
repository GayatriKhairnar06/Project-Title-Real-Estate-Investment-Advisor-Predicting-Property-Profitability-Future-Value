# experiments/classification.py
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

def run_classification_experiments():
    df = pd.read_csv("processed.csv")  # ✅ matches your root folder setup

    X = df.drop(columns=["Good_Investment", "Future_Price_5Y"])
    y = df["Good_Investment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, stratify=y, test_size=0.2, random_state=42
    )

    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "RandomForest": RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
                                 subsample=0.8, colsample_bytree=0.8,
                                 random_state=42, tree_method="hist")
    }

    mlflow.set_experiment("Classification_Experiments")

    for name, model in models.items():
        with mlflow.start_run(run_name=name):
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

            mlflow.log_param("model", name)
            mlflow.log_metric("accuracy", accuracy_score(y_test, y_pred))
            mlflow.log_metric("precision", precision_score(y_test, y_pred))
            mlflow.log_metric("recall", recall_score(y_test, y_pred))
            if y_proba is not None:
                mlflow.log_metric("roc_auc", roc_auc_score(y_test, y_proba))

            mlflow.sklearn.log_model(model, artifact_path="classification_model")

    print("✅ Classification experiments complete. Check MLflow UI for results.")

if __name__ == "__main__":
    run_classification_experiments()