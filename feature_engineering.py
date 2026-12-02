import pandas as pd
import numpy as np

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["car_age"] = (2026 - pd.to_numeric(df["year"], errors="coerce")).clip(lower=0)
    mileage = pd.to_numeric(df["mileage_km"], errors="coerce")
    df["mileage_per_year"] = mileage / df["car_age"].replace(0, 1)
    df["engine_volume_liters"] = pd.to_numeric(df["volume_cm3"], errors="coerce") / 1000
    df["is_newer_car"] = (df["car_age"] <= 5).astype(int)
    df["is_high_mileage"] = (mileage >= 250000).astype(int)
    df["brand_model"] = (
        df["make"].fillna("unknown").astype(str) + "_" +
        df["model"].fillna("unknown").astype(str)
    )
    return df
