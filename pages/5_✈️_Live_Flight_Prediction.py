
import streamlit as st
import pandas as pd
import joblib
from datetime import datetime, time
from pathlib import Path

st.set_page_config(
    page_title="Live Flight Prediction",
    page_icon="✈️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parents[1]

# Load datasets and trained model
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

# Page introduction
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

# Model performance
st.subheader("Model Performance")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Best Model", metadata["model_name"])
col2.metric("Test R²", "0.913")
col3.metric("Test MAE", "8.85 min")
col4.metric("Test RMSE", "12.78 min")

st.divider()

# Airline and airport labels
airline_names = dict(
    zip(airlines["IATA_CODE"], airlines["AIRLINE"])
)

airport_names = dict(
    zip(airports["IATA_CODE"], airports["AIRPORT"])
)

def airport_label(code):
    return f"{code} — {airport_names.get(code, code)}"


st.header("Flight Information")

left, right = st.columns(2)

with left:
    airline = st.selectbox(
        "Airline",
        sorted(df["AIRLINE"].unique()),
        format_func=lambda x: airline_names.get(x, x)
    )

    origin = st.selectbox(
        "Departure Airport",
        sorted(df["ORIGIN_AIRPORT"].unique()),
        format_func=airport_label
    )

    destinations = sorted(
        df.loc[
            df["ORIGIN_AIRPORT"] == origin,
            "DESTINATION_AIRPORT"
        ].unique()
    )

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

# Historical route information
route = df[
    (df["ORIGIN_AIRPORT"] == origin) &
    (df["DESTINATION_AIRPORT"] == destination)
]

default_distance = float(route["DISTANCE"].median())
default_duration = float(route["SCHEDULED_TIME"].median())

col1, col2 = st.columns(2)

with col1:
    distance = st.number_input(
        "Flight Distance (miles)",
        min_value=1.0,
        value=max(1.0, default_distance),
        key=f"distance_{origin}_{destination}"
    )

with col2:
    duration = st.number_input(
        "Scheduled Flight Duration (minutes)",
        min_value=1.0,
        value=max(1.0, default_duration),
        key=f"duration_{origin}_{destination}"
    )

st.caption(
    "Distance and duration are estimated from historical "
    "flights on the selected route."
)

st.divider()

# Actual departure delay
st.header("Actual Departure Status")

departure_delay = st.number_input(
    "Actual Departure Delay (minutes)",
    min_value=-60,
    max_value=1500,
    value=0,
    step=5,
    help="Enter a negative number if the flight departed early."
)

if departure_delay >= 15:
    st.warning(
        f"The flight departed {departure_delay} minutes late."
    )
elif departure_delay < 0:
    st.success(
        f"The flight departed {abs(departure_delay)} minutes early."
    )
else:
    st.success("The flight departed within 15 minutes of schedule.")

# Feature engineering
scheduled_speed = distance / (duration / 60)
if scheduled_speed > 650:
    st.error(
        "The flight duration is too short for the selected "
        "distance. Please enter a realistic flight duration."
    )
    st.stop()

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
    "IS_WEEKEND": int(flight_date.isoweekday() >= 6),
    "SCHEDULED_SPEED": scheduled_speed,
    "DEPARTURE_DELAY": departure_delay
}])

# Match training feature order
input_data = input_data[metadata["features"]]

# Generate prediction
if st.button(
    "Predict Arrival Delay",
    type="primary",
    use_container_width=True
):
    prediction = float(model.predict(input_data)[0])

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

    if prediction >= 60:
        st.error("Significant arrival delay predicted.")
    elif prediction >= 15:
        st.warning("The flight is predicted to arrive late.")
    elif prediction < 0:
        st.success("The flight is predicted to arrive early.")
    else:
        st.success(
            "The flight is predicted to arrive within "
            "15 minutes of schedule."
        )

    # Estimated arrival time
    scheduled_arrival = datetime.combine(
        flight_date, arrival_time
    )

    estimated_arrival = (
        scheduled_arrival +
        pd.Timedelta(minutes=prediction)
    )

    st.subheader("Estimated Arrival Time")

    col1, col2 = st.columns(2)

    col1.metric(
        "Scheduled Arrival",
        arrival_time.strftime("%H:%M")
    )

    col2.metric(
        "Estimated Arrival",
        estimated_arrival.strftime("%H:%M")
    )

    st.caption("Arrival times are displayed in destination local time.")

    st.info(
        "The model achieved a test MAE of 8.85 minutes. "
        "Individual predictions may have larger errors."
    )

    with st.expander("View Model Input Features"):
        st.dataframe(input_data, use_container_width=True)

st.divider()

# Historical route context
st.header("Historical Route Performance")

col1, col2, col3 = st.columns(3)

col1.metric("Historical Flights", f"{len(route):,}")

col2.metric(
    "Average Arrival Delay",
    f"{route['ARRIVAL_DELAY'].mean():.1f} min"
)

col3.metric(
    "Delayed Flights",
    f"{route['IS_DELAYED'].mean() * 100:.1f}%"
)

st.divider()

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

st.caption(
    "FlightIQ Analytics | Machine Learning Final Project"
)