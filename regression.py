# experiments/experiment_regression.py
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np

def run_regression_experiments(path="processed.csv"):
    df = pd.read_csv(path)
    X = df.drop(columns=["Good_Investment", "Future_Price_5Y"])
    y = df["Future_Price_5Y"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "LinearRegression": LinearRegression(),
        "RandomForestRegressor": RandomForestRegressor(n_estimators=200, max_depth=20, random_state=42),
        "XGBoostRegressor": XGBRegressor(n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42, tree_method="hist")
    }

    mlflow.set_experiment("Regression_Experiments")

    for name, model in models.items():
        with mlflow.start_run(run_name=name):
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            mlflow.log_param("model", name)
            mlflow.log_metric("rmse", float(np.sqrt(mean_squared_error(y_test, y_pred))))
            mlflow.log_metric("mae", float(mean_absolute_error(y_test, y_pred)))
            mlflow.log_metric("r2", float(r2_score(y_test, y_pred)))

            mlflow.sklearn.log_model(model, artifact_path="regression_model")

if __name__ == "__main__":
    run_regression_experiments()