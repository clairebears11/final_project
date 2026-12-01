
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

st.set_page_config(
    page_title="Model Performance",
    page_icon="📈",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parents[1]

# Load experiment results
@st.cache_data
def load_results(filename):
    path = BASE_DIR / filename

    if not path.exists():
        return pd.DataFrame()

    return pd.read_csv(path)


original = load_results("model_results.csv")
comparison = load_results("model_comparison.csv")
advanced = load_results("advanced_model_results.csv")
live = load_results("live_model_results.csv")
test = load_results("live_test_results.csv")

# Page introduction
st.title("📈 Model Performance Dashboard")

st.markdown("""
This dashboard evaluates the machine learning models
developed throughout the FlightIQ project.

Our experiments investigate traditional machine learning,
deep learning, foundation models, historical feature
engineering, and post-departure arrival delay prediction.
""")

st.info(
    "Experiments may use different training samples, "
    "validation sets, test sets, and available features. "
    "Models should be compared within the same evaluation "
    "group rather than directly across all experiments."
)

# ---------------------------------------------------
# 1. Final model overview
# ---------------------------------------------------

st.divider()
st.header("1. Final Model Overview")

if not test.empty:

    ml_test = test[
        ~test["Model"].str.contains(
            "Baseline", case=False
        )
    ]

    best = ml_test.sort_values("MAE").iloc[0]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Selected Model", best["Model"])
    c2.metric("Test R²", f"{best['R2']:.3f}")
    c3.metric("Test MAE", f"{best['MAE']:.2f} min")
    c4.metric("Test RMSE", f"{best['RMSE']:.2f} min")

    st.success(
        "The post-departure model achieved strong "
        "predictive performance when actual departure "
        "delay was available."
    )

else:
    st.warning("Final test results file not found.")

st.markdown("""
**Evaluation metrics**

- **MAE:** Average absolute prediction error in minutes.
  Lower values indicate better predictions.
- **RMSE:** Penalizes large prediction errors more heavily.
  Lower values are preferred.
- **R²:** Measures the proportion of target variance
  explained by the model. Higher values are preferred.
  Negative values indicate poor predictive performance.
""")

# ---------------------------------------------------
# Reusable model comparison function
# ---------------------------------------------------

def show_comparison(data, key):

    if data.empty:
        st.warning("Results file not found.")
        return

    metric = st.selectbox(
        "Select evaluation metric",
        ["MAE", "RMSE", "R2"],
        key=key
    )

    ascending = metric != "R2"

    ranked = data.sort_values(
        metric,
        ascending=ascending
    ).copy()

    ranked["Model Type"] = ranked["Model"].apply(
        lambda name: "Baseline"
        if "baseline" in name.lower()
        else "Machine Learning"
    )

    fig = px.bar(
        ranked,
        x="Model",
        y=metric,
        color="Model Type",
        text=metric,
        color_discrete_map={
            "Machine Learning": "#1764AB",
            "Baseline": "#A0AEC0"
        },
        title=f"Model Comparison — {metric}"
    )

    fig.update_traces(
        texttemplate="%{text:.3f}",
        textposition="outside"
    )

    fig.update_layout(
        height=450,
        xaxis_title="",
        yaxis_title=metric,
        legend_title=""
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        ranked[["Model", "MAE", "RMSE", "R2"]]
        .round(4),
        use_container_width=True,
        hide_index=True
    )

# ---------------------------------------------------
# 2. Original machine learning models
# ---------------------------------------------------

st.divider()
st.header("2. Initial Machine Learning Experiments")

st.markdown("""
The initial experiments used scheduled flight information,
including airline, airport, distance, scheduled duration,
and calendar variables.

These features are available before departure, making
them useful for advance travel planning.
""")

show_comparison(original, "original_metric")

st.markdown("""
The initial models struggled to predict exact arrival
delays. Scheduled information alone cannot fully capture
unexpected operational disruptions.
""")

# ---------------------------------------------------
# 3. Foundation model comparison
# ---------------------------------------------------

st.divider()
st.header("3. Foundation Model — TabPFN")

st.markdown("""
TabPFN is a foundation model designed for tabular data.

It was evaluated alongside traditional machine learning
models and a deep neural network to investigate whether
a pretrained foundation model could improve prediction
performance.
""")

show_comparison(comparison, "foundation_metric")

if not comparison.empty:

    best_mae = comparison.loc[
        comparison["MAE"].idxmin()
    ]

    best_r2 = comparison.loc[
        comparison["R2"].idxmax()
    ]

    c1, c2 = st.columns(2)

    c1.metric(
        "Lowest MAE",
        best_mae["Model"],
        f"{best_mae['MAE']:.2f} min",
        delta_color="off"
    )

    c2.metric(
        "Highest R²",
        best_r2["Model"],
        f"{best_r2['R2']:.4f}",
        delta_color="off"
    )

st.caption(
    "The best model can differ depending on the "
    "evaluation metric selected."
)

# ---------------------------------------------------
# 4. Historical feature engineering
# ---------------------------------------------------

st.divider()
st.header("4. Historical Feature Engineering")

st.markdown("""
Additional historical features were introduced to
investigate whether previous flight performance could
improve pre-departure predictions.
""")

show_comparison(advanced, "advanced_metric")

st.markdown("""
Historical feature engineering did not fully overcome
the limitations of predicting delays before departure.

This motivated the development of a separate prediction
model that incorporates actual departure delay.
""")

# ---------------------------------------------------
# 5. Post-departure validation results
# ---------------------------------------------------

st.divider()
st.header("5. Post-Departure Model Validation")

st.markdown("""
The post-departure prediction model incorporates actual
departure delay in addition to scheduled flight features.

Exploratory analysis identified a strong correlation
between departure delay and arrival delay.
""")

c1, c2 = st.columns(2)

c1.metric(
    "Departure–Arrival Delay Correlation",
    "0.947"
)

c2.metric(
    "Prediction Stage",
    "Post-Departure"
)

show_comparison(live, "live_metric")

st.markdown("""
Linear Regression was selected based on its strong
validation performance and relatively low prediction
error.
""")

# ---------------------------------------------------
# 6. Final held-out test results
# ---------------------------------------------------

st.divider()
st.header("6. Final Held-Out Test Results")

st.markdown("""
The selected model was evaluated on a separate test set
and compared against simple prediction baselines.
""")

show_comparison(test, "test_metric")

if not test.empty:

    selected = test[
        test["Model"] == "Linear Regression"
    ]

    mean_base = test[
        test["Model"] == "Mean Baseline"
    ]

    departure_base = test[
        test["Model"] == "Departure Delay Baseline"
    ]

    if (
        not selected.empty
        and not mean_base.empty
        and not departure_base.empty
    ):

        model_mae = selected["MAE"].iloc[0]
        mean_mae = mean_base["MAE"].iloc[0]
        departure_mae = departure_base["MAE"].iloc[0]

        mean_improvement = (
            (mean_mae - model_mae)
            / mean_mae * 100
        )

        departure_improvement = (
            (departure_mae - model_mae)
            / departure_mae * 100
        )

        st.subheader("Error Reduction")

        c1, c2 = st.columns(2)

        c1.metric(
            "MAE Reduction vs. Mean Baseline",
            f"{mean_improvement:.1f}%"
        )

        c2.metric(
            "MAE Reduction vs. Departure Delay Baseline",
            f"{departure_improvement:.1f}%"
        )

        st.success(
            "The selected machine learning model "
            "improved upon simply using the actual "
            "departure delay as the arrival delay estimate."
        )

# ---------------------------------------------------
# 7. Prediction strategy
# ---------------------------------------------------

st.divider()
st.header("7. Recommended Prediction Strategy")

left, right = st.columns(2)

with left:

    st.subheader("📅 Before Departure")

    st.markdown("""
    **Available information**

    - Airline and route
    - Scheduled departure and arrival
    - Flight distance and duration
    - Historical flight performance

    **Use cases**

    - Travel planning
    - Historical delay analysis
    - Preliminary risk assessment

    **Limitation**

    Unexpected disruptions are not yet known, making
    precise arrival delay prediction difficult.
    """)

with right:

    st.subheader("✈️ After Departure")

    st.markdown("""
    **Available information**

    - Scheduled flight information
    - Actual departure delay

    **Use cases**

    - Updated arrival estimates
    - Passenger connection planning
    - Airport operational planning

    **Advantage**

    Actual departure delay provides a strong predictive
    signal for estimating arrival delay.
    """)

# ---------------------------------------------------
# 8. Conclusions
# ---------------------------------------------------

st.divider()
st.header("8. Key Findings")

st.markdown("""
1. Scheduled flight information alone provides limited
   predictive power for exact arrival delays.

2. More complex machine learning models do not
   necessarily outperform simpler models.

3. TabPFN demonstrated competitive performance in the
   foundation model comparison.

4. Actual departure delay is a highly informative
   feature for post-departure prediction.

5. Linear Regression achieved a strong balance of
   predictive performance, simplicity, and
   interpretability in the post-departure experiment.

6. Baseline comparisons are essential for determining
   whether machine learning provides meaningful value.
""")

# ---------------------------------------------------
# 9. Limitations
# ---------------------------------------------------

st.divider()
st.header("9. Limitations and Future Improvements")

st.markdown("""
### Current Limitations

- The dataset represents historical flight operations.
- The application does not retrieve real-time flight data.
- Weather and air traffic conditions are not directly
  incorporated as live inputs.
- Actual departure delay is unavailable for advance
  predictions.
- Cancelled flights and diverted flights are outside
  the arrival delay prediction task.
- Different experimental datasets and evaluation splits
  limit direct comparisons across experiments.
- Individual prediction errors may exceed the reported
  average error.

### Future Improvements

- Integrate live flight tracking APIs.
- Incorporate weather forecasts and airport congestion.
- Train on more recent flight data.
- Evaluate both prediction stages on matched test sets.
- Develop prediction intervals to quantify uncertainty.
- Monitor model performance over time.
""")

st.divider()

st.caption(
    "FlightIQ Analytics | Machine Learning Final Project"
)
