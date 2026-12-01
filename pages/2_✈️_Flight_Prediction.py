
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

st.set_page_config(
    page_title="FlightIQ | Flight Prediction",
    page_icon="✈️",
    layout="wide"
)

@st.cache_data
def load_data():
    return (
        pd.read_csv("cleaned_flights.csv"),
        pd.read_csv("airlines.csv"),
        pd.read_csv("airports.csv"),
        pd.read_csv("model_comparison.csv")
    )

df, airlines, airports, results = load_data()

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

airline_names = airlines.set_index(
    "IATA_CODE"
)["AIRLINE"].to_dict()

airport_names = airports.set_index(
    "IATA_CODE"
)["AIRPORT"].to_dict()

model_paths = {
    "Linear Regression": "models/linear_regression.pkl",
    "Random Forest": "models/random_forest.pkl",
    "Gradient Boosting": "models/gradient_boosting.pkl",
    "Deep Neural Network": "models/deep_neural_network.pkl"
}

@st.cache_resource
def load_model(name):
    return joblib.load(model_paths[name])

@st.cache_resource
def load_tabpfn():
    from tabpfn import TabPFNRegressor
    from sklearn.preprocessing import OrdinalEncoder

    train = pd.read_csv("tabpfn_training_data.csv")

    X = train[features].copy()
    y = train["ARRIVAL_DELAY"]

    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1
    )

    X[categorical_features] = encoder.fit_transform(
        X[categorical_features]
    )

    model = TabPFNRegressor(
        device="cpu",
        n_estimators=1
    )

    model.fit(X.astype(float), y)

    return model, encoder


def predict_delay(model_name, flight):

    if model_name == "TabPFN":
        model, encoder = load_tabpfn()

        X = flight.copy()

        X[categorical_features] = encoder.transform(
            X[categorical_features]
        )

        return model.predict(X.astype(float))

    model = load_model(model_name)
    return model.predict(flight)


# PAGE TITLE
st.title("✈️ Flight Delay Predictor")

st.markdown("""
Enter your flight information and select a machine
learning model to estimate your arrival delay before
departure.
""")

st.warning("""
This application uses historical 2015 flight data.
Predictions are experimental and should not be
used as real-time flight forecasts.
""")

st.divider()


# USER INPUTS
st.header("Flight Information")

col1, col2 = st.columns(2)

with col1:

    airline = st.selectbox(
        "Airline",
        sorted(df["AIRLINE"].unique()),
        format_func=lambda x: airline_names.get(x, x)
    )

    airline_flights = df[df["AIRLINE"] == airline]

    origin = st.selectbox(
        "Departure Airport",
        sorted(airline_flights["ORIGIN_AIRPORT"].unique()),
        format_func=lambda x: (
            f"{x} — {airport_names.get(x, x)}"
        )
    )

    route_options = airline_flights[
        airline_flights["ORIGIN_AIRPORT"] == origin
    ]

    destinations = sorted(
        route_options.loc[
            route_options["DESTINATION_AIRPORT"] != origin,
            "DESTINATION_AIRPORT"
        ].unique()
    )

    if not destinations:
        st.error("No valid destinations found for this airport.")
        st.stop()

    destination = st.selectbox(
        "Arrival Airport",
        destinations,
        format_func=lambda x: (
            f"{x} — {airport_names.get(x, x)}"
        )
    )

with col2:

    flight_date = st.date_input("Flight Date")

    departure_time = st.time_input(
        "Scheduled Departure Time"
    )

    arrival_time = st.time_input(
        "Scheduled Arrival Time"
    )

st.caption("""
Enter scheduled times in each airport's local time.
Scheduled flight duration should account for time
zone differences and overnight flights.
""")


# AUTOMATIC ROUTE INFORMATION
route = df[
    (df["AIRLINE"] == airline) &
    (df["ORIGIN_AIRPORT"] == origin) &
    (df["DESTINATION_AIRPORT"] == destination)
]

default_distance = float(route["DISTANCE"].median())
default_duration = float(route["SCHEDULED_TIME"].median())

# Ensure historical estimates are valid
if (
    not np.isfinite(default_distance)
    or not np.isfinite(default_duration)
    or not 1 <= default_distance <= 10000
    or not 15 <= default_duration <= 1440
):
    st.error(
        "Valid historical distance or duration information "
        "is unavailable for this route."
    )
    st.stop()

# Reset estimated values when selected route changes
route_key = f"{airline}_{origin}_{destination}"

col3, col4 = st.columns(2)

with col3:

    distance = st.number_input(
        "Flight Distance (miles)",
        min_value=1.0,
        max_value=10000.0,
        value=default_distance,
        key=f"distance_{route_key}"
    )

with col4:

    duration = st.number_input(
        "Scheduled Flight Duration (minutes)",
        min_value=15.0,
        max_value=1440.0,
        value=default_duration,
        key=f"duration_{route_key}"
    )

st.caption("""
Distance and duration are automatically estimated
from historical flights on the selected route.
You can adjust them manually.
""")


# MODEL SELECTION
model_name = st.selectbox(
    "Select Machine Learning Model",
    [
        "Linear Regression",
        "Random Forest",
        "Gradient Boosting",
        "Deep Neural Network",
        "TabPFN"
    ]
)


# INPUT VALIDATION
errors = []
warnings = []

# Validate airports
if origin == destination:
    errors.append(
        "Departure and arrival airports must be different."
    )

# Validate distance
if distance <= 0:
    errors.append(
        "Flight distance must be greater than zero."
    )

# Validate duration
if duration <= 0:
    errors.append(
        "Flight duration must be greater than zero."
    )

# Calculate implied average flight speed
if duration > 0:

    average_speed = distance / (duration / 60)

    if average_speed > 650:
        errors.append(
            f"The entered flight duration is unrealistic "
            f"for the selected distance. The implied "
            f"average speed is {average_speed:.0f} mph. "
            f"Please adjust your flight information."
        )

    elif average_speed < 100:
        warnings.append(
            "The entered flight duration is unusually "
            "long for the selected distance."
        )

# Compare distance with historical route information
if default_distance > 0:

    distance_difference = (
        abs(distance - default_distance)
        / default_distance
    )

    if distance_difference > 0.20:
        warnings.append(
            f"The entered distance differs substantially "
            f"from the historical route distance of "
            f"{default_distance:.0f} miles."
        )

# Compare duration with historical route information
if default_duration > 0:

    duration_difference = (
        abs(duration - default_duration)
        / default_duration
    )

    if duration_difference > 0.30:
        warnings.append(
            f"The entered duration differs substantially "
            f"from the historical route duration of "
            f"{default_duration:.0f} minutes."
        )

# Check historical data availability
if len(route) < 10:
    warnings.append(
        f"Only {len(route)} historical flights are "
        f"available for this airline and route. "
        f"Predictions may be less reliable."
    )

# Display validation messages
for error in errors:
    st.error(error)

for warning in warnings:
    st.warning(warning)

valid_input = len(errors) == 0


# CONSTRUCT PREDICTION INPUT
flight = pd.DataFrame([{
    "AIRLINE": airline,
    "ORIGIN_AIRPORT": origin,
    "DESTINATION_AIRPORT": destination,
    "MONTH": flight_date.month,
    "DAY": flight_date.day,
    "DAY_OF_WEEK": flight_date.weekday() + 1,
    "DEPARTURE_HOUR": departure_time.hour,
    "ARRIVAL_HOUR": arrival_time.hour,
    "SCHEDULED_TIME": duration,
    "DISTANCE": distance,
    "IS_WEEKEND": int(flight_date.weekday() >= 5)
}])[features]


# MAKE PREDICTION
if st.button(
    "Predict Flight Delay",
    type="primary",
    use_container_width=True,
    disabled=not valid_input
):

    try:

        with st.spinner("Generating prediction..."):

            prediction = float(
                predict_delay(model_name, flight)[0]
            )

        st.header("Prediction Results")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Predicted Arrival Delay",
            f"{prediction:.1f} min"
        )

        col2.metric(
            "Historical Route Delay",
            f"{route['ARRIVAL_DELAY'].mean():.1f} min"
        )

        col3.metric(
            "Historical Route Flights",
            len(route)
        )

        if prediction >= 15:

            st.warning(
                "The model predicts a significant "
                "arrival delay."
            )

        elif prediction >= 0:

            st.success(
                "The model predicts an arrival less "
                "than 15 minutes late."
            )

        else:

            st.success(
                f"The model predicts an early arrival "
                f"of {abs(prediction):.1f} minutes."
            )

        st.caption(f"Selected model: {model_name}")

        st.info("""
        This prediction is based on scheduled flight
        information and historical patterns. Unexpected
        operational disruptions may significantly affect
        the actual arrival time.

        If your flight has already departed, use the
        Live Flight Prediction page for an updated
        estimate based on actual departure delay.
        """)

    except Exception as e:

        st.error(f"Prediction failed: {e}")

st.divider()


# HISTORICAL ROUTE PERFORMANCE
st.header("Historical Route Performance")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Historical Flights",
    f"{len(route):,}"
)

col2.metric(
    "Average Arrival Delay",
    f"{route['ARRIVAL_DELAY'].mean():.1f} min"
)

col3.metric(
    "Delayed Flights",
    f"{route['IS_DELAYED'].mean() * 100:.1f}%"
)

st.caption("""
Historical statistics are calculated for the selected
airline, departure airport, and arrival airport.
They provide context rather than a real-time forecast.
""")

st.divider()


# MODEL COMPARISON
st.header("Machine Learning Model Comparison")

st.markdown("""
Five machine learning models and a mean baseline
were evaluated on the same sample of 100 validation
flights.
""")

st.dataframe(
    results.round(4),
    hide_index=True,
    use_container_width=True
)

col1, col2 = st.columns(2)

with col1:

    fig = px.bar(
        results.sort_values("MAE"),
        x="Model",
        y="MAE",
        color="Model",
        title="Mean Absolute Error",
        labels={"MAE": "Error (minutes)"}
    )

    fig.update_layout(showlegend=False)

    st.plotly_chart(
        fig,
        use_container_width=True
    )

with col2:

    fig = px.bar(
        results.sort_values("R2", ascending=False),
        x="Model",
        y="R2",
        color="Model",
        title="R² Score"
    )

    fig.update_layout(showlegend=False)

    st.plotly_chart(
        fig,
        use_container_width=True
    )

best = results.loc[results["MAE"].idxmin()]

st.info(
    f"Lowest validation MAE: {best['Model']} "
    f"with {best['MAE']:.2f} minutes."
)

st.caption("""
Lower MAE and RMSE indicate smaller prediction
errors. Higher R² indicates better predictive
performance.
""")

st.warning("""
Evaluation limitation: TabPFN was trained using
1,000 records due to CPU limitations, while the
other models used the full training partition.
These are preliminary validation results, not
final test results.
""")

st.divider()

st.caption(
    "FlightIQ | Machine Learning Final Project"
)
