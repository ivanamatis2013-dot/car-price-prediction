import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def evaluate_models(models, X_test, y_test):
    rows = []
    for name, model in models.items():
        pred = model.predict(X_test)
        mse = mean_squared_error(y_test, pred)
        rows.append({
            "model": name,
            "MAE_USD": mean_absolute_error(y_test, pred),
            "MSE": mse,
            "RMSE_USD": np.sqrt(mse),
            "R2": r2_score(y_test, pred),
        })
    return pd.DataFrame(rows).sort_values("MAE_USD").reset_index(drop=True)
