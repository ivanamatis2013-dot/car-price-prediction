from pathlib import Path
import joblib
import pandas as pd
from src.model_training import train_and_compare
from src.model_evaluation import evaluate_models

def main():
    root = Path(__file__).resolve().parents[1]
    csv_path = root / "data" / "cars.csv"
    models, X_train, X_test, y_train, y_test, data = train_and_compare(csv_path, root/"models")
    results = evaluate_models(models, X_test, y_test)
    results.to_csv(root/"reports"/"model_comparison.csv", index=False)
    best_name = results.iloc[0]["model"]
    joblib.dump(models[best_name], root/"models"/"car_price_model.joblib")
    print(results.to_string(index=False))
    print(f"\\nBest model by MAE: {best_name}")
    print(f"Cleaned rows: {len(data):,}; training rows: {len(X_train):,}; test rows: {len(X_test):,}")
if __name__ == "__main__":
    main()
