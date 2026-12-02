import pandas as pd
import numpy as np

RENAME = {
    "mileage(kilometers)": "mileage_km",
    "volume(cm3)": "volume_cm3",
}

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize columns/categories and remove clearly invalid records."""
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    df = df.rename(columns=RENAME)
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip().str.lower()
        df[col] = df[col].replace({"": np.nan, "nan": np.nan, "none": np.nan})
    for col in ["priceusd", "year", "mileage_km", "volume_cm3"]:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["priceusd", "year", "mileage_km"])
    df = df[(df.priceusd > 0) & (df.priceusd <= 200000)]
    df = df[(df.year >= 1900) & (df.year <= 2026)]
    df = df[(df.mileage_km >= 0) & (df.mileage_km <= 1500000)]
    if "volume_cm3" in df:
        df.loc[~df.volume_cm3.between(500, 8000), "volume_cm3"] = np.nan
    df = df.drop_duplicates().reset_index(drop=True)
    return df
