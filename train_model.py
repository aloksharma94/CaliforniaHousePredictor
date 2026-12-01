"""Train and export the California Housing models from california_housing_colab.ipynb."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.datasets import fetch_california_housing, fetch_openml
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"

MLP_CANDIDATES = [
    {"name": "MLP (64, 32), alpha=1e-4", "layers": (64, 32), "alpha": 1e-4},
    {"name": "MLP (64, 32), alpha=1e-2", "layers": (64, 32), "alpha": 1e-2},
    {"name": "MLP (128, 64), alpha=1e-3", "layers": (128, 64), "alpha": 1e-3},
    {"name": "MLP (128, 64), alpha=1e-2", "layers": (128, 64), "alpha": 1e-2},
    {"name": "MLP (128, 64, 32), alpha=1e-2", "layers": (128, 64, 32), "alpha": 1e-2},
]


def evaluate_regression(
    name: str,
    y_train_true: pd.Series,
    y_train_pred: np.ndarray,
    y_val_true: pd.Series,
    y_val_pred: np.ndarray,
) -> dict[str, float | str]:
    """Compute Train and Validation RMSE, MAE, and R2."""
    train_mse = mean_squared_error(y_train_true, y_train_pred)
    val_mse = mean_squared_error(y_val_true, y_val_pred)
    return {
        "Model": name,
        "Train RMSE": float(np.sqrt(train_mse)),
        "Val RMSE": float(np.sqrt(val_mse)),
        "Train MAE": float(mean_absolute_error(y_train_true, y_train_pred)),
        "Val MAE": float(mean_absolute_error(y_val_true, y_val_pred)),
        "Train R2": float(r2_score(y_train_true, y_train_pred)),
        "Val R2": float(r2_score(y_val_true, y_val_pred)),
    }


def evaluate_test(name: str, y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float | str]:
    """Compute final held-out test metrics."""
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    return {
        "Model": name,
        "Test MSE": mse,
        "Test RMSE ($100k)": rmse,
        "Test RMSE (USD)": rmse * 100_000.0,
        "Test MAE ($100k)": float(mean_absolute_error(y_true, y_pred)),
        "Test R2": float(r2_score(y_true, y_pred)),
    }


def _raw_openml_to_sklearn_schema(raw: pd.DataFrame) -> pd.DataFrame:
    """Map OpenML 44977 columns to sklearn fetch_california_housing schema."""
    return pd.DataFrame(
        {
            "MedInc": raw["medianIncome"].astype(float),
            "HouseAge": raw["housingMedianAge"].astype(float),
            "AveRooms": (raw["totalRooms"] / raw["households"]).astype(float),
            "AveBedrms": (raw["totalBedrooms"] / raw["households"]).astype(float),
            "Population": raw["population"].astype(float),
            "AveOccup": (raw["population"] / raw["households"]).astype(float),
            "Latitude": raw["latitude"].astype(float),
            "Longitude": raw["longitude"].astype(float),
            "MedHouseVal": (raw["medianHouseValue"] / 100_000.0).astype(float),
        }
    )


def load_california_housing_df() -> pd.DataFrame:
    """Load California Housing DataFrame from local cache or OpenML 44977."""
    try:
        return fetch_california_housing(as_frame=True, download_if_missing=False).frame
    except OSError:
        cached = list(Path.home().glob("scikit_learn_data/openml/**/22111841/*.arff.gz"))
        if cached:
            with gzip.open(cached[0], "rt", encoding="utf-8") as fh:
                records, _ = arff.loadarff(fh)
            return _raw_openml_to_sklearn_schema(pd.DataFrame(records))
        raw = fetch_openml(data_id=44977, as_frame=True, parser="auto").frame
        return _raw_openml_to_sklearn_schema(raw)


def main() -> None:
    np.random.seed(42)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_california_housing_df()
    X = df.drop(columns="MedHouseVal")
    y = df["MedHouseVal"]

    # Leakage-free 70% Train / 15% Validation / 15% Test split
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42
    )

    results: list[dict[str, float | str]] = []

    # 1. Naive Mean Baseline
    mean_train_pred = np.full(shape=len(y_train), fill_value=float(y_train.mean()))
    mean_val_pred = np.full(shape=len(y_val), fill_value=float(y_train.mean()))
    results.append(
        evaluate_regression(
            "Naive Mean Baseline", y_train, mean_train_pred, y_val, mean_val_pred
        )
    )

    # 2. Linear Regression Pipeline
    lr_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", LinearRegression()),
    ])
    lr_pipeline.fit(X_train, y_train)
    results.append(
        evaluate_regression(
            "Linear Regression",
            y_train,
            lr_pipeline.predict(X_train),
            y_val,
            lr_pipeline.predict(X_val),
        )
    )

    # 3. Tuned MLPRegressor Candidates
    trained_candidates: dict[str, Pipeline] = {}
    mlp_tuning_rows: list[dict[str, float | str | int]] = []

    for cfg in MLP_CANDIDATES:
        print(f"Training {cfg['name']}...", flush=True)
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPRegressor(
                    hidden_layer_sizes=cfg["layers"],
                    activation="relu",
                    solver="adam",
                    alpha=cfg["alpha"],
                    max_iter=400,
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=15,
                    random_state=42,
                ),
            ),
        ])
        pipe.fit(X_train, y_train)
        row = evaluate_regression(
            cfg["name"],
            y_train,
            pipe.predict(X_train),
            y_val,
            pipe.predict(X_val),
        )
        row_with_epochs = {**row, "Epochs Run": int(pipe.named_steps["mlp"].n_iter_)}
        mlp_tuning_rows.append(row_with_epochs)
        trained_candidates[cfg["name"]] = pipe

    mlp_tuning_rows.sort(key=lambda item: float(item["Val RMSE"]))
    best_name = str(mlp_tuning_rows[0]["Model"])
    best_mlp_pipeline = trained_candidates[best_name]

    # Combine baselines and all tuned MLP rows for display
    all_val_rows = results + [
        {k: v for k, v in row.items() if k != "Epochs Run"} for row in mlp_tuning_rows
    ]

    # Final evaluation on untouched Test set
    test_metrics = [
        evaluate_test("Linear Regression (Test)", y_test, lr_pipeline.predict(X_test)),
        evaluate_test(
            f"{best_name} (Selected)", y_test, best_mlp_pipeline.predict(X_test)
        ),
    ]

    # Feature statistics from X_train for UI defaults & bounds
    feature_stats: dict[str, dict[str, float]] = {}
    for col in X_train.columns:
        series = X_train[col]
        feature_stats[col] = {
            "min": float(series.min()),
            "p01": float(series.quantile(0.01)),
            "median": float(series.median()),
            "mean": float(series.mean()),
            "p99": float(series.quantile(0.99)),
            "max": float(series.max()),
        }

    # Export a compact stratified-like sample for the map view in Streamlit
    sample_df = df.sample(n=600, random_state=42)[
        ["Latitude", "Longitude", "MedInc", "MedHouseVal"]
    ].rename(columns={"Latitude": "lat", "Longitude": "lon"})

    joblib.dump(best_mlp_pipeline, ARTIFACTS_DIR / "best_model.joblib")
    joblib.dump(lr_pipeline, ARTIFACTS_DIR / "linear_model.joblib")
    sample_df.to_csv(ARTIFACTS_DIR / "sample_blocks.csv", index=False)

    metadata = {
        "best_model_name": best_name,
        "feature_names": list(X.columns),
        "feature_stats": feature_stats,
        "validation_comparison": all_val_rows,
        "mlp_tuning": mlp_tuning_rows,
        "test_metrics": test_metrics,
        "dataset_summary": {
            "total_rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "val_rows": int(len(X_val)),
            "test_rows": int(len(X_test)),
            "target_cap": float(y.max()),
        },
    }
    (ARTIFACTS_DIR / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print(f"Best validation model: {best_name}")
    print(pd.DataFrame(test_metrics).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
