
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import datetime, time, timedelta
from pathlib import Path

st.set_page_config(
    page_title="Live Flight Prediction",
    page_icon="✈️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parents[1]


# LOAD DATASETS AND TRAINED MODEL
@st.cache_resource
def load_model():
    model = joblib.load(
        BASE_DIR / "models/live_best_model.pkl"
    )
    metadata = joblib.load(
        BASE_DIR / "models/live_model_metadata.pkl"
    )
    return model, metadata


@st.cache_data
def load_data():
    flights = pd.read_csv(
        BASE_DIR / "cleaned_flights.csv"
    )
    airlines = pd.read_csv(
        BASE_DIR / "airlines.csv"
    )
    airports = pd.read_csv(
        BASE_DIR / "airports.csv"
    )
    return flights, airlines, airports


model, metadata = load_model()
df, airlines, airports = load_data()


# PAGE INTRODUCTION
st.title("✈️ Live Flight Prediction")

st.markdown("""
Predict your flight's arrival delay using its actual
departure delay and scheduled flight information.

Unlike the pre-departure prediction tool, this model
uses information available once a flight has departed,
allowing for more accurate arrival predictions.
""")

st.info(
    "This tool requires a known departure delay. "
    "It does not retrieve real-time flight tracking data."
)

st.warning("""
This model was developed using historical 2015 flight
data. Predictions are experimental and should not
replace official airline arrival estimates.
""")


# MODEL PERFORMANCE
st.subheader("Model Performance")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Best Model", metadata["model_name"])
col2.metric("Test R²", "0.913")
col3.metric("Test MAE", "8.85 min")
col4.metric("Test RMSE", "12.78 min")

st.divider()


# AIRLINE AND AIRPORT LABELS
airline_names = dict(
    zip(airlines["IATA_CODE"], airlines["AIRLINE"])
)

airport_names = dict(
    zip(airports["IATA_CODE"], airports["AIRPORT"])
)


def airport_label(code):
    return f"{code} — {airport_names.get(code, code)}"


# FLIGHT INFORMATION
st.header("Flight Information")

left, right = st.columns(2)

with left:

    airline = st.selectbox(
        "Airline",
        sorted(df["AIRLINE"].unique()),
        format_func=lambda x: airline_names.get(x, x)
    )

    airline_flights = df[
        df["AIRLINE"] == airline
    ]

    origin = st.selectbox(
        "Departure Airport",
        sorted(
            airline_flights["ORIGIN_AIRPORT"].unique()
        ),
        format_func=airport_label
    )

    destinations = sorted(
        airline_flights.loc[
            (airline_flights["ORIGIN_AIRPORT"] == origin) &
            (airline_flights["DESTINATION_AIRPORT"] != origin),
            "DESTINATION_AIRPORT"
        ].unique()
    )

    if not destinations:
        st.error(
            "No valid destinations are available "
            "for this airline and departure airport."
        )
        st.stop()

    destination = st.selectbox(
        "Arrival Airport",
        destinations,
        format_func=airport_label
    )

with right:

    flight_date = st.date_input(
        "Flight Date",
        value=datetime.today().date()
    )

    departure_time = st.time_input(
        "Scheduled Departure Time",
        value=time(10, 0)
    )

    arrival_time = st.time_input(
        "Scheduled Arrival Time",
        value=time(13, 0)
    )

    arrival_day = st.selectbox(
        "Scheduled Arrival Day",
        [
            "Same day",
            "Next day",
            "Previous day"
        ]
    )

st.caption("""
Enter scheduled departure and arrival times in each
airport's local time. Select the appropriate arrival
day for overnight flights or time zone differences.
""")


# HISTORICAL ROUTE INFORMATION
route = df[
    (df["ORIGIN_AIRPORT"] == origin) &
    (df["DESTINATION_AIRPORT"] == destination)
]

airline_route = route[
    route["AIRLINE"] == airline
]

default_distance = float(
    route["DISTANCE"].median()
)

default_duration = float(
    route["SCHEDULED_TIME"].median()
)

# Validate historical estimates
if (
    not np.isfinite(default_distance)
    or not np.isfinite(default_duration)
    or not 1 <= default_distance <= 10000
    or not 15 <= default_duration <= 1440
):
    st.error(
        "Valid historical distance or duration "
        "information is unavailable for this route."
    )
    st.stop()

# Reset estimates when selected route changes
route_key = f"{airline}_{origin}_{destination}"

col1, col2 = st.columns(2)

with col1:

    distance = st.number_input(
        "Flight Distance (miles)",
        min_value=1.0,
        max_value=10000.0,
        value=default_distance,
        key=f"distance_{route_key}"
    )

with col2:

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

st.divider()


# ACTUAL DEPARTURE DELAY
st.header("Actual Departure Status")

departure_delay = st.number_input(
    "Actual Departure Delay (minutes)",
    min_value=-60,
    max_value=1500,
    value=0,
    step=1,
    help=(
        "Enter a negative number if the flight "
        "departed early, zero if it departed on "
        "time, or a positive number if it departed late."
    )
)

if departure_delay >= 15:

    st.warning(
        f"The flight departed "
        f"{departure_delay} minutes late."
    )

elif departure_delay < 0:

    st.success(
        f"The flight departed "
        f"{abs(departure_delay)} minutes early."
    )

elif departure_delay == 0:

    st.success(
        "The flight departed on time."
    )

else:

    st.success(
        f"The flight departed {departure_delay} "
        "minutes late, within 15 minutes of schedule."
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
scheduled_speed = (
    distance / (duration / 60)
    if duration > 0 else 0
)

if duration > 0:

    if scheduled_speed > 650:

        errors.append(
            f"The entered flight duration is unrealistic "
            f"for the selected distance. The implied "
            f"average speed is {scheduled_speed:.0f} mph. "
            f"Please adjust your flight information."
        )

    elif scheduled_speed < 100:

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
if len(airline_route) < 10:

    warnings.append(
        f"Only {len(airline_route)} historical flights "
        f"are available for this airline and route. "
        f"Predictions may be less reliable."
    )

# Validate actual departure delay
if departure_delay < -30:

    warnings.append(
        "The entered early departure is unusual. "
        "Please verify the actual departure delay."
    )

if departure_delay > 360:

    warnings.append(
        "The entered departure delay exceeds six hours. "
        "Predictions for extreme delays may be less reliable."
    )

# Warn if the flight date is in the future
if flight_date > datetime.today().date():

    warnings.append(
        "The selected flight date is in the future. "
        "This tool requires a known departure delay. "
        "Continue only if you are testing a hypothetical "
        "flight scenario."
    )

# Display validation messages
for error in errors:
    st.error(error)

for warning in warnings:
    st.warning(warning)

valid_input = len(errors) == 0

st.caption(
    f"Implied average scheduled speed: "
    f"{scheduled_speed:.0f} mph"
)


# FEATURE ENGINEERING
input_data = pd.DataFrame([{
    "AIRLINE": airline,
    "ORIGIN_AIRPORT": origin,
    "DESTINATION_AIRPORT": destination,
    "MONTH": flight_date.month,
    "DAY": flight_date.day,
    "DAY_OF_WEEK": flight_date.isoweekday(),
    "DEPARTURE_HOUR": departure_time.hour,
    "ARRIVAL_HOUR": arrival_time.hour,
    "SCHEDULED_TIME": duration,
    "DISTANCE": distance,
    "IS_WEEKEND": int(
        flight_date.isoweekday() >= 6
    ),
    "SCHEDULED_SPEED": scheduled_speed,
    "DEPARTURE_DELAY": departure_delay
}])

# Match training feature order
input_data = input_data[metadata["features"]]


# GENERATE PREDICTION
if st.button(
    "Predict Arrival Delay",
    type="primary",
    use_container_width=True,
    disabled=not valid_input
):

    try:

        with st.spinner("Generating arrival prediction..."):

            prediction = float(
                model.predict(input_data)[0]
            )

            if not np.isfinite(prediction):
                raise ValueError(
                    "The model returned an invalid prediction."
                )

        st.divider()
        st.header("Prediction Results")

        recovered_time = departure_delay - prediction

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Predicted Arrival Delay",
            f"{prediction:.1f} min"
        )

        col2.metric(
            "Actual Departure Delay",
            f"{departure_delay} min"
        )

        col3.metric(
            "Predicted Time Recovered",
            f"{recovered_time:.1f} min"
        )

        # Explain prediction
        if prediction >= 60:

            st.error(
                "Significant arrival delay predicted."
            )

        elif prediction >= 15:

            st.warning(
                "The flight is predicted to arrive late."
            )

        elif prediction < 0:

            st.success(
                f"The flight is predicted to arrive "
                f"{abs(prediction):.1f} minutes early."
            )

        else:

            st.success(
                "The flight is predicted to arrive "
                "within 15 minutes of schedule."
            )

        # Explain recovered time
        if recovered_time > 0:

            st.info(
                f"The model predicts that the flight "
                f"will recover approximately "
                f"{recovered_time:.1f} minutes "
                f"relative to its departure delay."
            )

        elif recovered_time < 0:

            st.warning(
                f"The model predicts approximately "
                f"{abs(recovered_time):.1f} minutes "
                f"of additional delay during the journey."
            )

        # ESTIMATED ARRIVAL TIME
        arrival_day_offsets = {
            "Same day": 0,
            "Next day": 1,
            "Previous day": -1
        }

        scheduled_arrival_date = (
            flight_date +
            timedelta(
                days=arrival_day_offsets[arrival_day]
            )
        )

        scheduled_arrival = datetime.combine(
            scheduled_arrival_date,
            arrival_time
        )

        estimated_arrival = (
            scheduled_arrival +
            pd.Timedelta(minutes=prediction)
        )

        st.subheader("Estimated Arrival Time")

        col1, col2 = st.columns(2)

        col1.metric(
            "Scheduled Arrival",
            scheduled_arrival.strftime("%H:%M")
        )

        col2.metric(
            "Estimated Arrival",
            estimated_arrival.strftime("%H:%M")
        )

        col1.caption(
            scheduled_arrival.strftime("%B %d, %Y")
        )

        col2.caption(
            estimated_arrival.strftime("%B %d, %Y")
        )

        st.caption("""
        Arrival times are displayed in destination local
        time, based on the scheduled arrival day and
        time entered by the user.
        """)

        st.info("""
        The model achieved a test MAE of 8.85 minutes.
        This represents the average absolute error on
        the held-out test set. Individual predictions
        may have substantially larger errors.
        """)

        with st.expander("View Model Input Features"):

            st.dataframe(
                input_data,
                use_container_width=True
            )

    except Exception as e:

        st.error(f"Prediction failed: {e}")

st.divider()


# HISTORICAL ROUTE CONTEXT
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
These statistics include historical flights across
all airlines operating on the selected route.
""")

st.subheader("Selected Airline Performance")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Historical Airline Flights",
    f"{len(airline_route):,}"
)

col2.metric(
    "Average Airline Arrival Delay",
    f"{airline_route['ARRIVAL_DELAY'].mean():.1f} min"
)

col3.metric(
    "Delayed Airline Flights",
    f"{airline_route['IS_DELAYED'].mean() * 100:.1f}%"
)

st.caption("""
These statistics are specific to the selected airline
and route. Historical performance provides context
rather than a guarantee of future performance.
""")

st.divider()


# MODEL EXPLANATION
st.subheader("Why Is This Model More Accurate?")

st.markdown("""
Actual departure delay is strongly correlated with arrival
delay. Our exploratory analysis found a correlation of
approximately **0.947** between these two variables.

By incorporating departure delay, the model can estimate
whether a flight will recover lost time during its journey
or experience additional delays.

The selected Linear Regression model reduced test MAE
by approximately **18.2%** compared with using departure
delay alone.
""")


# BASELINE COMPARISON
st.subheader("Final Test Performance Comparison")

comparison = pd.DataFrame({
    "Model": [
        "Mean Baseline",
        "Median Baseline",
        "Departure Delay Baseline",
        "Linear Regression"
    ],
    "MAE (minutes)": [
        23.15,
        20.36,
        10.82,
        8.85
    ],
    "RMSE (minutes)": [
        43.35,
        44.18,
        14.20,
        12.78
    ],
    "R²": [
        -0.0008,
        -0.0395,
        0.8926,
        0.9130
    ]
})

st.dataframe(
    comparison,
    hide_index=True,
    use_container_width=True
)

col1, col2 = st.columns(2)

col1.metric(
    "MAE Reduction vs. Mean Baseline",
    "61.8%"
)

col2.metric(
    "MAE Reduction vs. Departure Delay Baseline",
    "18.2%"
)

st.caption("""
All results in this table correspond to the final
held-out post-departure test set.
""")

st.divider()


# LIMITATIONS
st.subheader("Model Limitations")

st.markdown("""
- Requires a known actual departure delay.
- Does not automatically retrieve live flight information.
- Does not incorporate real-time weather, air traffic,
  or airport congestion.
- Relies on historical 2015 flight data.
- Extreme delays and routes with limited historical
  observations may produce less reliable predictions.
- Input validation catches obviously unrealistic flight
  information but does not independently verify flight
  schedules or airport time zones.
""")

st.divider()

st.caption(
    "FlightIQ Analytics | Machine Learning Final Project"
)
