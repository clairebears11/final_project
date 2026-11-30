
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import plotly.express as px

st.set_page_config(
    page_title="FlightIQ | Explainable AI",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 Explainable AI — SHAP")

st.markdown("""
Machine learning models can make predictions,
but understanding why they make those predictions
is equally important.

SHAP (SHapley Additive exPlanations) measures
how individual features contribute to a model's
prediction.
""")

st.info("""
Positive SHAP values increase predicted arrival
delay. Negative SHAP values decrease predicted
arrival delay.
""")

# Load dataset and trained model
@st.cache_data
def load_data():
    return pd.read_csv("cleaned_flights.csv")

@st.cache_resource
def load_model():
    return joblib.load(
        "models/gradient_boosting.pkl"
    )

df = load_data()
pipeline = load_model()

categorical_features = [
    "AIRLINE",
    "ORIGIN_AIRPORT",
    "DESTINATION_AIRPORT"
]

numerical_features = [
    "MONTH",
    "DAY",
    "DAY_OF_WEEK",
    "DEPARTURE_HOUR",
    "ARRIVAL_HOUR",
    "SCHEDULED_TIME",
    "DISTANCE",
    "IS_WEEKEND"
]

features = categorical_features + numerical_features

# Reproduce chronological validation split
df = df.sort_values(
    ["MONTH", "DAY", "SCHEDULED_DEPARTURE"]
).reset_index(drop=True)

train_end = int(len(df) * 0.70)
val_end = int(len(df) * 0.85)

validation = df.iloc[train_end:val_end]

# Calculate SHAP values
@st.cache_data
def calculate_shap(sample_size):

    sample = validation.sample(
        n=sample_size,
        random_state=42
    )

    X = sample[features]

    preprocessor = pipeline.named_steps[
        "preprocessor"
    ]

    model = pipeline.named_steps["model"]

    X_transformed = preprocessor.transform(X)

    if hasattr(X_transformed, "toarray"):
        X_transformed = X_transformed.toarray()

    feature_names = (
        preprocessor.get_feature_names_out()
    )

    explainer = shap.TreeExplainer(model)

    shap_values = explainer.shap_values(
        X_transformed
    )

    base_value = float(
        np.asarray(explainer.expected_value)
        .reshape(-1)[0]
    )

    return (
        sample,
        X_transformed,
        feature_names,
        shap_values,
        base_value
    )

st.sidebar.header("SHAP Settings")

sample_size = st.sidebar.slider(
    "Number of validation flights",
    min_value=50,
    max_value=500,
    value=200,
    step=50
)

with st.spinner("Calculating SHAP values..."):

    (
        sample,
        X_transformed,
        feature_names,
        shap_values,
        base_value
    ) = calculate_shap(sample_size)

st.divider()

# GLOBAL FEATURE IMPORTANCE
st.header("1. Global Feature Importance")

st.markdown("""
Global feature importance identifies which
variables have the greatest overall influence
on the model's predictions.
""")

# Group encoded features by original variable
groups = {}

for feature in features:

    indices = [
        i for i, name in enumerate(feature_names)
        if name == f"numerical__{feature}"
        or name.startswith(
            f"categorical__{feature}_"
        )
    ]

    if indices:
        groups[feature] = shap_values[
            :, indices
        ].sum(axis=1)

importance = pd.DataFrame({
    "Feature": list(groups.keys()),
    "Importance": [
        np.abs(values).mean()
        for values in groups.values()
    ]
})

importance = importance.sort_values(
    "Importance",
    ascending=True
)

fig = px.bar(
    importance,
    x="Importance",
    y="Feature",
    orientation="h",
    color="Importance",
    color_continuous_scale="Blues",
    title="Mean Absolute SHAP Value",
    labels={
        "Importance": "Average Impact (minutes)"
    }
)

st.plotly_chart(fig, use_container_width=True)

st.divider()

# SHAP SUMMARY PLOT
st.header("2. SHAP Summary Plot")

st.markdown("""
The summary plot shows the direction and
magnitude of feature contributions across
multiple flight predictions.
""")

fig, ax = plt.subplots(figsize=(10, 7))

shap.summary_plot(
    shap_values,
    X_transformed,
    feature_names=feature_names,
    max_display=15,
    show=False
)

st.pyplot(fig)
plt.close(fig)

st.caption("""
Red represents higher feature values and blue
represents lower feature values. Points farther
from zero have a greater impact on predictions.
""")

st.divider()

# INDIVIDUAL PREDICTION
st.header("3. Individual Flight Explanation")

flight_index = st.selectbox(
    "Select a validation flight",
    range(len(sample))
)

flight = sample.iloc[flight_index]

prediction = float(
    pipeline.predict(
        sample[features].iloc[[flight_index]]
    )[0]
)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Predicted Delay",
    f"{prediction:.2f} min"
)

col2.metric(
    "Actual Delay",
    f"{flight['ARRIVAL_DELAY']:.2f} min"
)

col3.metric(
    "Absolute Error",
    f"{abs(prediction - flight['ARRIVAL_DELAY']):.2f} min"
)

st.dataframe(
    sample[features].iloc[[flight_index]],
    hide_index=True,
    use_container_width=True
)

# Group SHAP contributions
local_values = np.array([
    values[flight_index]
    for values in groups.values()
])

explanation = shap.Explanation(
    values=local_values,
    base_values=base_value,
    feature_names=list(groups.keys())
)

fig, ax = plt.subplots(figsize=(10, 7))

shap.plots.waterfall(
    explanation,
    max_display=11,
    show=False
)

st.pyplot(fig)
plt.close(fig)

st.markdown("""
The waterfall plot starts with the model's
expected prediction. Each feature pushes the
prediction higher or lower until the final
predicted delay is reached.
""")

st.divider()

st.header("4. Business Implications")

st.markdown("""
Explainable AI can help aviation analysts:

- Identify influential scheduling variables.
- Understand individual flight predictions.
- Investigate historical airline and airport patterns.
- Evaluate whether model behavior is reasonable.
- Improve transparency in machine learning systems.

However, feature importance does not establish
causation. SHAP explains the model's behavior,
not necessarily the real-world causes of delays.
""")

st.warning("""
These explanations are based on the Gradient
Boosting model. They do not establish that the
model is accurate or reliable for real-world use.
""")

st.caption("FlightIQ | Explainable Machine Learning")
