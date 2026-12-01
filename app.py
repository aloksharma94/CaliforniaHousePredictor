"""Streamlit web app for California Housing Price Prediction."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"

FEATURE_INFO = {
    "MedInc": {
        "label": "Median Income ($10k USD)",
        "help": "Median household income in the block group, in tens of thousands of USD (e.g., 5.0 = $50,000).",
        "step": 0.1,
    },
    "HouseAge": {
        "label": "Median House Age (years)",
        "help": "Median age of houses in the census block group.",
        "step": 1.0,
    },
    "AveRooms": {
        "label": "Average Rooms / Household",
        "help": "Average total number of rooms per household.",
        "step": 0.1,
    },
    "AveBedrms": {
        "label": "Average Bedrooms / Household",
        "help": "Average number of bedrooms per household.",
        "step": 0.05,
    },
    "Population": {
        "label": "Block Group Population",
        "help": "Total population residing in the census block group.",
        "step": 25.0,
    },
    "AveOccup": {
        "label": "Average Occupancy / Household",
        "help": "Average number of household members.",
        "step": 0.1,
    },
    "Latitude": {
        "label": "Latitude",
        "help": "North-south coordinate in California (~32.5 to ~42.0).",
        "step": 0.05,
    },
    "Longitude": {
        "label": "Longitude",
        "help": "East-west coordinate in California (~-124.3 to ~-114.3).",
        "step": 0.05,
    },
}

LOCATION_PRESETS = {
    "Dataset Median": None,
    "San Francisco (High Income)": {
        "MedInc": 8.33,
        "HouseAge": 41.0,
        "AveRooms": 6.98,
        "AveBedrms": 1.02,
        "Population": 322.0,
        "AveOccup": 2.56,
        "Latitude": 37.88,
        "Longitude": -122.23,
    },
    "Los Angeles (Metro)": {
        "MedInc": 4.20,
        "HouseAge": 34.0,
        "AveRooms": 5.10,
        "AveBedrms": 1.08,
        "Population": 1450.0,
        "AveOccup": 3.10,
        "Latitude": 34.05,
        "Longitude": -118.24,
    },
    "San Diego (Coastal)": {
        "MedInc": 5.40,
        "HouseAge": 26.0,
        "AveRooms": 5.80,
        "AveBedrms": 1.05,
        "Population": 1100.0,
        "AveOccup": 2.65,
        "Latitude": 32.72,
        "Longitude": -117.16,
    },
    "Sacramento / Central Valley": {
        "MedInc": 3.15,
        "HouseAge": 22.0,
        "AveRooms": 5.30,
        "AveBedrms": 1.07,
        "Population": 1250.0,
        "AveOccup": 2.85,
        "Latitude": 38.58,
        "Longitude": -121.49,
    },
}


@st.cache_resource
def load_models():
    best_model = joblib.load(ARTIFACTS_DIR / "best_model.joblib")
    linear_model = joblib.load(ARTIFACTS_DIR / "linear_model.joblib")
    return best_model, linear_model


@st.cache_data
def load_metadata() -> dict:
    return json.loads((ARTIFACTS_DIR / "metadata.json").read_text(encoding="utf-8"))


@st.cache_data
def load_sample_blocks() -> pd.DataFrame:
    return pd.read_csv(ARTIFACTS_DIR / "sample_blocks.csv")


def apply_preset(preset_name: str, stats: dict) -> None:
    values = LOCATION_PRESETS[preset_name]
    for feat, feat_stats in stats.items():
        if values is None:
            st.session_state[f"input_{feat}"] = round(float(feat_stats["median"]), 2)
        else:
            st.session_state[f"input_{feat}"] = float(values[feat])


def main() -> None:
    st.set_page_config(
        page_title="California Housing Price Predictor",
        layout="wide",
    )

    if not (ARTIFACTS_DIR / "best_model.joblib").exists():
        st.error(
            "Trained model artifacts were not found in `artifacts/`. "
            "Run `python train_model.py` first to generate them."
        )
        st.stop()

    best_model, linear_model = load_models()
    metadata = load_metadata()
    sample_blocks = load_sample_blocks()

    stats = metadata["feature_stats"]
    feature_names = metadata["feature_names"]
    best_model_name = metadata["best_model_name"]

    st.title("California Housing Price Predictor")
    st.caption(
        f"Powered by a leakage-free scikit-learn Pipeline (`StandardScaler` + `{best_model_name}`) "
        "trained on the 1990 California Census block-group dataset."
    )

    # Sidebar: Preset selector & feature inputs
    with st.sidebar:
        st.header("District Features")
        selected_preset = st.selectbox(
            "Load a regional preset",
            options=list(LOCATION_PRESETS.keys()),
            index=0,
        )
        if st.session_state.get("active_preset") != selected_preset:
            apply_preset(selected_preset, stats)
            st.session_state["active_preset"] = selected_preset

        inputs: dict[str, float] = {}
        for feat in feature_names:
            info = FEATURE_INFO[feat]
            s = stats[feat]
            # Allow full raw min/max while defaulting slider range to sensible bounds
            min_val = round(float(s["min"]), 2)
            max_val = round(float(s["max"]), 2)
            key = f"input_{feat}"
            if key not in st.session_state:
                st.session_state[key] = round(float(s["median"]), 2)

            inputs[feat] = st.slider(
                label=info["label"],
                min_value=min_val,
                max_value=max_val,
                step=float(info["step"]),
                key=key,
                help=info["help"],
            )

    input_df = pd.DataFrame([inputs], columns=feature_names)

    # Predictions (in $100,000s)
    mlp_pred_raw = float(best_model.predict(input_df)[0])
    lr_pred_raw = float(linear_model.predict(input_df)[0])

    # Clip display for realism if linear regression goes negative on extreme inputs
    mlp_pred_usd = max(0.0, mlp_pred_raw) * 100_000.0
    lr_pred_usd = max(0.0, lr_pred_raw) * 100_000.0
    diff_usd = mlp_pred_usd - lr_pred_usd

    tab_predict, tab_metrics, tab_about = st.tabs(
        ["Predict & Map", "Model Performance", "Dataset & Pipeline"]
    )

    with tab_predict:
        col_left, col_right = st.columns([1.05, 1.2], gap="large")

        with col_left:
            st.subheader("Estimated Median House Value")
            m1, m2 = st.columns(2)
            m1.metric(
                label=f"Neural Net ({best_model_name})",
                value=f"${mlp_pred_usd:,.0f}",
                delta=f"{mlp_pred_raw:.3f} ($100k units)",
            )
            m2.metric(
                label="Linear Regression Baseline",
                value=f"${lr_pred_usd:,.0f}",
                delta=f"{diff_usd:+,.0f} vs Neural Net",
                delta_color="off",
            )

            if mlp_pred_raw >= 4.95:
                st.warning(
                    "This estimate is near or above the **$500,001 (`5.00001`)** census top-coding cap. "
                    "Actual market values in top-coded districts may exceed the predicted ceiling."
                )

            st.markdown("#### Current Feature Summary")
            summary_df = pd.DataFrame(
                {
                    "Feature": [FEATURE_INFO[f]["label"] for f in feature_names],
                    "Selected Value": [inputs[f] for f in feature_names],
                    "Train Median": [round(stats[f]["median"], 2) for f in feature_names],
                }
            )
            st.dataframe(summary_df, width="stretch", hide_index=True)

        with col_right:
            st.subheader("Selected Location in California")
            selected_point = pd.DataFrame(
                {"lat": [inputs["Latitude"]], "lon": [inputs["Longitude"]]}
            )
            st.map(selected_point, zoom=5)
            st.caption(
                f"Coordinates: **({inputs['Latitude']:.2f}, {inputs['Longitude']:.2f})** "
                f"| Sample income shown: **${inputs['MedInc'] * 10_000:,.0f}/yr**."
            )

            with st.expander("View 600 Sample Census Block Groups"):
                st.map(sample_blocks[["lat", "lon"]], zoom=5)

    with tab_metrics:
        st.subheader("Held-Out Test Set Performance (15% Unseen Data)")
        test_df = pd.DataFrame(metadata["test_metrics"])
        st.dataframe(
            test_df.style.format(
                {
                    "Test MSE": "{:.4f}",
                    "Test RMSE ($100k)": "{:.4f}",
                    "Test RMSE (USD)": "${:,.0f}",
                    "Test MAE ($100k)": "{:.4f}",
                    "Test R2": "{:.4f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )

        st.subheader("Validation Set Model Selection (15% Validation Split)")
        val_df = pd.DataFrame(metadata["validation_comparison"]).sort_values(
            by="Val RMSE"
        )
        st.dataframe(
            val_df.style.format(
                {
                    "Train RMSE": "{:.4f}",
                    "Val RMSE": "{:.4f}",
                    "Train MAE": "{:.4f}",
                    "Val MAE": "{:.4f}",
                    "Train R2": "{:.4f}",
                    "Val R2": "{:.4f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )

        chart_df = val_df.set_index("Model")[["Train RMSE", "Val RMSE"]]
        st.bar_chart(chart_df)

    with tab_about:
        ds = metadata["dataset_summary"]
        st.markdown(
            f"""
            ### Workflow Summary
            - **Dataset:** `sklearn.datasets.fetch_california_housing` ({ds['total_rows']:,} California census block groups, 8 numeric features).
            - **Data Splits (`random_state=42`):** {ds['train_rows']:,} Train (70%) / {ds['val_rows']:,} Validation (15%) / {ds['test_rows']:,} Test (15%).
            - **Leakage Prevention:** `StandardScaler` is wrapped inside a scikit-learn `Pipeline` and fitted strictly on the training split.
            - **Model Selection:** Compared Naive Mean Baseline, `LinearRegression`, and 5 `MLPRegressor` architectures (`ReLU`, `Adam`, early stopping) on the Validation set, selecting **`{best_model_name}`**.
            - **Target Capping Caveat:** Original 1990 Census house values were top-coded at **`{ds['target_cap']:.5f}`** ($500,001).
            """
        )


if __name__ == "__main__":
    main()
