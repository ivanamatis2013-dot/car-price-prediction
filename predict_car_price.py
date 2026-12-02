"""Example usage: python predict_car_price.py"""
from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
model = joblib.load(ROOT / "models" / "car_price_model.joblib")

example = pd.DataFrame([{
    "make": "volkswagen",
    "model": "golf",
    "year": 2014,
    "condition": "with mileage",
    "mileage(kilometers)": 180000,
    "fuel_type": "diesel",
    "volume(cm3)": 1600,
    "color": "black",
    "transmission": "mechanics",
    "drive_unit": "front-wheel drive",
    "segment": "c",
}])
print(f"Predicted price: ${model.predict(example)[0]:,.0f}")
