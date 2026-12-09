
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import altair as alt
import pandas as pd
import streamlit as st

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split


# ---------------- CONFIGURATION ----------------

DEFAULT_CSV_NAME = "weatherAUS_rainfall_prediction_dataset_cleaned.csv"

FEATURE_COLS = ["MinTemp", "MaxTemp", "WindGustSpeed"]
TARGET_COL = "RainTomorrow"

DEFAULT_INPUTS = {
    "MinTemp": 10.8,
    "MaxTemp": 21.2,
    "WindGustSpeed": 22.0,
}


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Rainfall Prediction Dashboard",
    page_icon="🌧️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------- CUSTOM CSS ----------------

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2rem;
    }

    .prediction-card {
        padding: 1.25rem 1.5rem;
        border-radius: 0.75rem;
        border: 1px solid rgba(128, 128, 128, 0.25);
        margin-bottom: 1rem;
    }

    .prediction-rain {
        background: linear-gradient(
            135deg,
            rgba(37, 99, 235, 0.14),
            rgba(14, 165, 233, 0.08)
        );
        border-left: 5px solid #2563eb;
    }

    .prediction-clear {
        background: linear-gradient(
            135deg,
            rgba(16, 185, 129, 0.14),
            rgba(245, 158, 11, 0.08)
        );
        border-left: 5px solid #10b981;
    }

    .prediction-idle {
        background: rgba(128, 128, 128, 0.06);
        border-left: 5px solid rgba(128, 128, 128, 0.45);
    }

    .prediction-title {
        font-size: 1.45rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
    }

    .prediction-subtitle {
        font-size: 0.95rem;
        opacity: 0.85;
        margin: 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------- LOAD DATASET AUTOMATICALLY ----------------

@st.cache_data(show_spinner="Loading rainfall dataset...")
def load_dataset_from_path(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(csv_path)


def resolve_local_csv_path() -> Path | None:

    candidates = [
        Path(__file__).resolve().parent / DEFAULT_CSV_NAME,
        Path.cwd() / DEFAULT_CSV_NAME,
    ]

    for path in candidates:
        if path.is_file():
            return path

    return None


# ---------------- PREPARE TRAINING DATA ----------------

def prepare_training_data(
    df: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, int]:

    required = FEATURE_COLS + [TARGET_COL]

    missing_cols = [
        col for col in required if col not in df.columns
    ]

    if missing_cols:
        raise ValueError(
            f"Missing required columns: {', '.join(missing_cols)}"
        )

    model_df = df[required].copy()

    dropped_rows = int(
        model_df.isna().any(axis=1).sum()
    )

    model_df = model_df.dropna().reset_index(drop=True)

    if model_df.empty:
        raise ValueError(
            "No valid rows remain after removing missing values."
        )

    if pd.api.types.is_numeric_dtype(model_df[TARGET_COL]):

        model_df[TARGET_COL] = (
            model_df[TARGET_COL]
            .map({0: "No", 1: "Yes"})
            .fillna(model_df[TARGET_COL].astype(str))
        )

    else:
        model_df[TARGET_COL] = (
            model_df[TARGET_COL].astype(str).str.strip()
        )

    x = model_df[FEATURE_COLS]
    y = model_df[TARGET_COL]

    if y.nunique() < 2:
        raise ValueError(
            "The dataset must contain at least two target classes."
        )

    return model_df, x, y, dropped_rows


# ---------------- TRAIN RANDOM FOREST MODEL ----------------

@st.cache_resource(show_spinner="Training Random Forest model...")
def train_rainfall_model(
    data_signature: str,
    x: pd.DataFrame,
    y: pd.Series
) -> dict:

    _ = data_signature

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.3,
        random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(x_train, y_train)

    y_pred = model.predict(x_test)

    accuracy = accuracy_score(y_test, y_pred)

    feature_importance_df = pd.DataFrame(
        {
            "Feature": FEATURE_COLS,
            "Importance": model.feature_importances_,
        }
    ).sort_values(
        "Importance",
        ascending=False
    ).reset_index(drop=True)

    labels = sorted(y.unique().tolist())

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=labels
    )

    report = classification_report(
        y_test,
        y_pred,
        output_dict=True,
        zero_division=0
    )

    return {
        "model": model,
        "accuracy": accuracy,
        "train_count": len(x_train),
        "test_count": len(x_test),
        "feature_importance_df": feature_importance_df,
        "confusion_matrix": cm,
        "labels": labels,
        "report": report,
    }


# ---------------- SLIDER BOUNDS ----------------

def compute_slider_bounds(
    series: pd.Series,
    default_val: float
) -> Tuple[float, float]:

    s_min = float(series.min())
    s_max = float(series.max())

    low = round(min(s_min, default_val) - 2.0, 1)
    high = round(max(s_max, default_val) + 2.0, 1)

    if low >= high:
        high = low + 10.0

    return low, high


# ---------------- MAIN APPLICATION ----------------

def main():

    st.title("🌧️ Rainfall Prediction Dashboard")

    st.caption(
        "Predict RainTomorrow (Yes / No) using MinTemp, "
        "MaxTemp and WindGustSpeed with Random Forest Classification."
    )

    # Automatically locate dataset

    local_csv = resolve_local_csv_path()

    with st.sidebar:

        st.header("Dataset Source")

        if local_csv is not None:

            data_signature = (
                f"{local_csv}:{local_csv.stat().st_mtime_ns}"
            )

            df = load_dataset_from_path(str(local_csv))

            st.success("Dataset loaded automatically!")

            st.caption(
                f"Dataset: {DEFAULT_CSV_NAME}"
            )

        else:

            df = None
            data_signature = ""

            st.error(
                f"Dataset {DEFAULT_CSV_NAME} not found."
            )

    if df is None:

        st.error(
            "Please check that your CSV dataset is uploaded "
            "in the same GitHub folder as app.py."
        )

        st.stop()

    # Prepare dataset

    try:

        clean_df, x, y, dropped_rows = prepare_training_data(df)

    except ValueError as exc:

        st.error(f"Dataset validation error: {exc}")

        st.stop()

    # Train model

    try:

        artifacts = train_rainfall_model(
            data_signature,
            x,
            y
        )

    except ValueError as exc:

        st.error(f"Model training error: {exc}")

        st.stop()

    model = artifacts["model"]

    accuracy = artifacts["accuracy"]

    # ---------------- WEATHER INPUTS ----------------

    with st.sidebar:

        st.divider()

        st.header("Weather Inputs")

        min_low, min_high = compute_slider_bounds(
            clean_df["MinTemp"],
            DEFAULT_INPUTS["MinTemp"]
        )

        max_low, max_high = compute_slider_bounds(
            clean_df["MaxTemp"],
            DEFAULT_INPUTS["MaxTemp"]
        )

        wind_low, wind_high = compute_slider_bounds(
            clean_df["WindGustSpeed"],
            DEFAULT_INPUTS["WindGustSpeed"]
        )

        wind_low = max(0.0, wind_low)

        min_temp = st.slider(
            "MinTemp (°C)",
            min_value=min_low,
            max_value=min_high,
            value=DEFAULT_INPUTS["MinTemp"],
            step=0.1,
            format="%.1f"
        )

        max_temp = st.slider(
            "MaxTemp (°C)",
            min_value=max_low,
            max_value=max_high,
            value=DEFAULT_INPUTS["MaxTemp"],
            step=0.1,
            format="%.1f"
        )

        wind_gust_speed = st.slider(
            "WindGustSpeed (km/h)",
            min_value=wind_low,
            max_value=wind_high,
            value=DEFAULT_INPUTS["WindGustSpeed"],
            step=0.5,
            format="%.1f"
        )

        predict_clicked = st.button(
            "Predict Tomorrow's Weather",
            type="primary",
            width="stretch"
        )

    # ---------------- PREDICTION ----------------

    if predict_clicked:

        new_data = pd.DataFrame(
            {
                "MinTemp": [min_temp],
                "MaxTemp": [max_temp],
                "WindGustSpeed": [wind_gust_speed],
            }
        )

        pred_label = str(model.predict(new_data)[0])

        proba = model.predict_proba(new_data)[0]

        class_probs = dict(
            zip(
                [str(c) for c in model.classes_],
                proba
            )
        )

        st.session_state["last_prediction"] = {
            "label": pred_label,
            "rain_prob": float(class_probs.get("Yes", 0.0)),
            "no_rain_prob": float(class_probs.get("No", 0.0)),
            "inputs": {
                "MinTemp": min_temp,
                "MaxTemp": max_temp,
                "WindGustSpeed": wind_gust_speed,
            },
            "data_signature": data_signature,
        }

    # ---------------- KPI METRICS ----------------

    rain_rate = float((y == "Yes").mean() * 100)

    total_nulls = int(
        df[FEATURE_COLS + [TARGET_COL]].isna().sum().sum()
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Model Accuracy",
        f"{accuracy * 100:.2f}%"
    )

    col2.metric(
        "Usable Records",
        f"{len(clean_df):,}",
        delta=f"{artifacts['train_count']:,} train / "
              f"{artifacts['test_count']:,} test",
        delta_color="off"
    )

    col3.metric(
        "Rainy Days (Yes)",
        f"{rain_rate:.1f}%",
        delta=f"{int((y == 'Yes').sum()):,} days",
        delta_color="off"
    )

    col4.metric(
        "Missing Values",
        f"{total_nulls:,}",
        delta=f"{dropped_rows:,} rows excluded"
        if dropped_rows else "Clean dataset",
        delta_color="off"
    )

    # ---------------- FORECAST RESULT ----------------

    st.subheader("Forecast Result")

    saved_pred = st.session_state.get("last_prediction")

    if (
        saved_pred
        and saved_pred.get("data_signature") == data_signature
    ):

        is_rain = saved_pred["label"] != "No"

        card_class = (
            "prediction-rain"
            if is_rain
            else "prediction-clear"
        )

        headline = (
            "☔ It Will Rain Tomorrow"
            if is_rain
            else "☀️ Won't Rain"
        )

        confidence = (
            saved_pred["rain_prob"]
            if is_rain
            else saved_pred["no_rain_prob"]
        )

        inp = saved_pred["inputs"]

        st.markdown(
            f"""
            <div class="prediction-card {card_class}">
                <p class="prediction-title">{headline}</p>
                <p class="prediction-subtitle">
                    Predicted class:
                    <strong>{saved_pred["label"]}</strong>
                    &nbsp;|&nbsp;
                    Confidence:
                    <strong>{confidence * 100:.1f}%</strong>
                    &nbsp;|&nbsp;
                    Inputs:
                    MinTemp <strong>{inp["MinTemp"]:.1f}°C</strong>,
                    MaxTemp <strong>{inp["MaxTemp"]:.1f}°C</strong>,
                    WindGustSpeed
                    <strong>{inp["WindGustSpeed"]:.1f} km/h</strong>
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    else:

        st.markdown(
            f"""
            <div class="prediction-card prediction-idle">
                <p class="prediction-title">Ready to Predict</p>
                <p class="prediction-subtitle">
                    Adjust MinTemp ({min_temp:.1f}°C),
                    MaxTemp ({max_temp:.1f}°C), and
                    WindGustSpeed ({wind_gust_speed:.1f} km/h)
                    in the sidebar, then click
                    <strong>Predict Tomorrow's Weather</strong>.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    # ---------------- CHARTS ----------------

    chart_col1, chart_col2 = st.columns(
        [1, 1.35],
        gap="large"
    )

    with chart_col1:

        st.subheader("Feature Importances")

        fi_df = artifacts["feature_importance_df"].copy()

        fi_df["ImportancePct"] = (
            fi_df["Importance"] * 100
        )

        fi_chart = (
            alt.Chart(fi_df)
            .mark_bar(
                cornerRadiusEnd=6,
                color="#2563eb"
            )
            .encode(
                x=alt.X(
                    "ImportancePct:Q",
                    title="Relative Importance (%)"
                ),
                y=alt.Y(
                    "Feature:N",
                    sort="-x",
                    title=None
                ),
                tooltip=[
                    alt.Tooltip("Feature:N"),
                    alt.Tooltip(
                        "ImportancePct:Q",
                        title="Importance (%)",
                        format=".2f"
                    ),
                ],
            )
            .properties(height=240)
        )

        st.altair_chart(
            fi_chart,
            width="stretch"
        )

        summary_df = pd.DataFrame(
            {
                "RainTomorrow": ["No (0)", "Yes (1)"],
                "Count": [
                    int((y == "No").sum()),
                    int((y == "Yes").sum())
                ],
                "Share (%)": [
                    round(float((y == "No").mean() * 100), 1),
                    round(float((y == "Yes").mean() * 100), 1)
                ],
            }
        )

        st.dataframe(
            summary_df,
            hide_index=True,
            width="stretch"
        )

    with chart_col2:

        st.subheader(
            "Feature Distributions by RainTomorrow"
        )

        selected_feature = st.selectbox(
            "Inspect distribution",
            options=FEATURE_COLS,
            index=2,
            label_visibility="collapsed"
        )

        plot_df = clean_df[
            [selected_feature, TARGET_COL]
        ].copy()

        if len(plot_df) > 5000:

            plot_df = plot_df.sample(
                n=5000,
                random_state=42
            )

        dist_chart = (
            alt.Chart(plot_df)
            .mark_bar(opacity=0.65)
            .encode(
                x=alt.X(
                    f"{selected_feature}:Q",
                    bin=alt.Bin(maxbins=28),
                    title=selected_feature
                ),
                y=alt.Y(
                    "count():Q",
                    stack=None,
                    title="Observations"
                ),
                color=alt.Color(
                    f"{TARGET_COL}:N",
                    scale=alt.Scale(
                        domain=["No", "Yes"],
                        range=["#10b981", "#2563eb"]
                    ),
                    legend=alt.Legend(
                        title="RainTomorrow"
                    )
                ),
                tooltip=[
                    alt.Tooltip(f"{TARGET_COL}:N"),
                    alt.Tooltip(
                        "count():Q",
                        title="Count"
                    ),
                ],
            )
            .properties(height=320)
        )

        st.altair_chart(
            dist_chart,
            width="stretch"
        )

    # ---------------- DATASET PREVIEW ----------------

    st.subheader("Dataset Preview")

    preview_tab, nulls_tab = st.tabs(
        [
            "Sample Rows (Head)",
            "Missing Values & Summary"
        ]
    )

    with preview_tab:

        preview_df = df.head(10).copy()

        if TARGET_COL in preview_df.columns:

            preview_df["RainTomorrow (0/1)"] = (
                preview_df[TARGET_COL]
                .map({"No": 0, "Yes": 1})
            )

        st.dataframe(
            preview_df,
            width="stretch"
        )

    with nulls_tab:

        null_summary = pd.DataFrame(
            {
                "Column": df.columns,
                "Missing Count": df.isna().sum().values,
                "Data Type": df.dtypes.astype(str).values,
            }
        )

        c_left, c_right = st.columns(2)

        with c_left:

            st.caption(
                "Null counts across raw dataset columns"
            )

            st.dataframe(
                null_summary,
                hide_index=True,
                width="stretch"
            )

        with c_right:

            st.caption(
                "Descriptive statistics for model features"
            )

            st.dataframe(
                clean_df[FEATURE_COLS].describe().round(2),
                width="stretch"
            )


# ---------------- RUN APPLICATION ----------------

if __name__ == "__main__":
    main()
