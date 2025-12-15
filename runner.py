# experiments/experiment_runner.py
from classification import run_classification_experiments
from regression import run_regression_experiments

if __name__ == "__main__":
    print("🚀 Running classification experiments...")
    run_classification_experiments()

    print("🚀 Running regression experiments...")
    run_regression_experiments()

    print("✅ All experiments complete. Check MLflow UI for results.")