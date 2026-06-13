
from pathlib import Path
import json
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import joblib

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "lyon_rent_sample.csv"
MODEL_OUT = ROOT / "models" / "rent_model.joblib"
METRICS_OUT = ROOT / "reports" / "metrics.json"

def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA)

def build_pipeline(model):
    numeric = ["surface_m2", "rooms", "furnished", "distance_to_metro_min", "monthly_charges_eur"]
    categorical = ["arrondissement", "energy_rating"]
    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    return Pipeline([("preprocess", preprocessor), ("model", model)])

def main() -> None:
    df = load_data()
    X = df.drop(columns=["rent_eur", "listing_id"])
    y = df["rent_eur"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    candidates = {
        "linear_regression": build_pipeline(LinearRegression()),
        "random_forest": build_pipeline(RandomForestRegressor(n_estimators=200, random_state=42, min_samples_leaf=3)),
    }
    results = {}
    best_name, best_model, best_mae = None, None, float("inf")
    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        mae = mean_absolute_error(y_test, preds)
        results[name] = {"mae_eur": round(mae, 2), "r2": round(r2_score(y_test, preds), 3)}
        if mae < best_mae:
            best_name, best_model, best_mae = name, pipe, mae

    MODEL_OUT.parent.mkdir(exist_ok=True)
    joblib.dump(best_model, MODEL_OUT)
    METRICS_OUT.write_text(json.dumps({"best_model": best_name, "results": results}, indent=2))
    print(json.dumps({"best_model": best_name, "results": results}, indent=2))

if __name__ == "__main__":
    main()
