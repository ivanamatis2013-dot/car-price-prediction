from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from .data_cleaning import clean_data
from .feature_engineering import add_features
from .data_preprocessing import build_preprocessor, TARGET

def prepare_xy(csv_path):
    raw = pd.read_csv(csv_path)
    data = add_features(clean_data(raw))
    X = data.drop(columns=[TARGET])
    y = data[TARGET]
    return X, y, data

def train_and_compare(csv_path, model_dir="models", random_state=42):
    X, y, data = prepare_xy(csv_path)
    # A stratified-free random sample keeps the workflow practical on a laptop.
    if len(X) > 18000:
        X, _, y, _ = train_test_split(X, y, train_size=18000, random_state=random_state)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )
    candidates = {
        "Ridge Regression": Ridge(alpha=10.0),
        "Decision Tree": DecisionTreeRegressor(
            max_depth=22, min_samples_leaf=5, random_state=random_state
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=40, max_depth=18, min_samples_leaf=3,
            max_features=0.8, n_jobs=-1, random_state=random_state
        ),
    }
    fitted = {}
    for name, estimator in candidates.items():
        pipe = Pipeline([
            ("preprocessor", build_preprocessor(X_train)),
            ("model", estimator),
        ])
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    return fitted, X_train, X_test, y_train, y_test, data
