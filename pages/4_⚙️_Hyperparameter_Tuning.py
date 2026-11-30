
import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(
    page_title="FlightIQ | Hyperparameter Tuning",
    page_icon="⚙️",
    layout="wide"
)

st.title("⚙️ Hyperparameter Tuning")

st.markdown("""
This section explores how different model
configurations affect flight delay prediction
performance.

Eight Gradient Boosting experiments were conducted
and tracked using Weights & Biases (W&B).
""")

@st.cache_data
def load_results():
    return pd.read_csv("tuning_results.csv")

results = load_results()

results = results.sort_values("MAE")
best = results.iloc[0]

original_results = pd.read_csv("model_results.csv")

original = original_results[
    original_results["Model"] == "Gradient Boosting"
].iloc[0]

baseline = original_results[
    original_results["Model"] == "Mean Baseline"
].iloc[0]

improvement = (
    (original["MAE"] - best["MAE"])
    / original["MAE"]
) * 100

st.divider()

# EXPERIMENT OVERVIEW

st.header("1. Experiment Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Experiments",
    len(results)
)

col2.metric(
    "Best MAE",
    f"{best['MAE']:.2f} min"
)

col3.metric(
    "Best RMSE",
    f"{best['RMSE']:.2f} min"
)

col4.metric(
    "MAE Improvement",
    f"{improvement:.2f}%"
)

st.divider()

# BEST CONFIGURATION

st.header("2. Best Model Configuration")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Number of Estimators",
    int(best["n_estimators"])
)

col2.metric(
    "Learning Rate",
    best["learning_rate"]
)

col3.metric(
    "Maximum Depth",
    int(best["max_depth"])
)

st.success(
    f"Experiment {int(best['Experiment'])} achieved "
    f"the lowest validation MAE of "
    f"{best['MAE']:.2f} minutes."
)

st.markdown("""
**Hyperparameter definitions**

- **Number of estimators:** Number of boosting trees.
- **Learning rate:** Contribution of each new tree.
- **Maximum depth:** Complexity of each decision tree.
""")

st.divider()

# EXPERIMENT COMPARISON

st.header("3. Experiment Comparison")

metric = st.selectbox(
    "Select Evaluation Metric",
    ["MAE", "RMSE", "R2"]
)

plot_data = results.copy()

plot_data["Experiment"] = (
    "Experiment " +
    plot_data["Experiment"].astype(str)
)

fig = px.bar(
    plot_data.sort_values(
        metric,
        ascending=(metric != "R2")
    ),
    x="Experiment",
    y=metric,
    color="max_depth",
    title=f"Experiment Performance — {metric}",
    color_continuous_scale="Blues",
    hover_data=[
        "n_estimators",
        "learning_rate",
        "max_depth"
    ]
)

if metric == "MAE":
    fig.add_hline(
        y=baseline["MAE"],
        line_dash="dash",
        annotation_text="Mean Baseline"
    )

st.plotly_chart(
    fig,
    use_container_width=True
)

st.dataframe(
    results.round(4),
    hide_index=True,
    use_container_width=True,
    column_config={
        "Run_URL": st.column_config.LinkColumn(
            "W&B Experiment"
        )
    }
)

st.divider()

# HYPERPARAMETER ANALYSIS

st.header("4. Hyperparameter Analysis")

col1, col2 = st.columns(2)

with col1:

    fig = px.scatter(
        results,
        x="n_estimators",
        y="MAE",
        color="max_depth",
        size="learning_rate",
        title="Number of Trees vs. Prediction Error",
        hover_data=["Experiment"]
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

with col2:

    fig = px.scatter(
        results,
        x="learning_rate",
        y="MAE",
        color="max_depth",
        size="n_estimators",
        title="Learning Rate vs. Prediction Error",
        hover_data=["Experiment"]
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

st.divider()

# BEFORE AND AFTER

st.header("5. Before and After Tuning")

comparison = pd.DataFrame({
    "Model": [
        "Mean Baseline",
        "Original Gradient Boosting",
        "Tuned Gradient Boosting"
    ],
    "MAE": [
        baseline["MAE"],
        original["MAE"],
        best["MAE"]
    ],
    "RMSE": [
        baseline["RMSE"],
        original["RMSE"],
        best["RMSE"]
    ],
    "R2": [
        baseline["R2"],
        original["R2"],
        best["R2"]
    ]
})

fig = px.bar(
    comparison,
    x="Model",
    y="MAE",
    color="Model",
    text_auto=".2f",
    title="Model Performance Before and After Tuning"
)

fig.update_layout(showlegend=False)

st.plotly_chart(
    fig,
    use_container_width=True
)

st.dataframe(
    comparison.round(4),
    hide_index=True,
    use_container_width=True
)

st.divider()

# WEIGHTS AND BIASES

st.header("6. Weights & Biases Experiment Tracking")

st.markdown("""
Weights & Biases was used to record:

- Model hyperparameters
- Mean Absolute Error
- Root Mean Squared Error
- R-squared scores
- Individual experiment results

Experiment tracking improves reproducibility
and makes model selection more transparent.
""")

st.link_button(
    "View Best Experiment on W&B",
    best["Run_URL"]
)

st.divider()

st.header("7. Key Findings")

st.markdown(f"""
- Eight different model configurations were evaluated.
- Experiment {int(best['Experiment'])} achieved the
  lowest validation MAE.
- Hyperparameter tuning reduced MAE by
  **{improvement:.2f}%** compared with the original
  Gradient Boosting model.
- Simpler configurations may generalize better
  than more complex models.
- Further feature engineering is needed to improve
  predictive performance.
""")

st.warning("""
These results are based on validation data.
The final test dataset has not yet been evaluated.

The tuned model has not yet replaced the original
model used by the prediction page.
""")

st.caption("FlightIQ | Machine Learning Optimization")
