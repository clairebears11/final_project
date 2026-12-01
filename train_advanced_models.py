
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import Ridge
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor
)

from sklearn.dummy import DummyRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# -----------------------------------
# 1. LOAD DATA
# -----------------------------------

df = pd.read_csv("cleaned_flights.csv")

df = df.sort_values(
    ["MONTH", "DAY", "SCHEDULED_DEPARTURE"]
).reset_index(drop=True)

df["DATE"] = pd.to_datetime({
    "year": 2015,
    "month": df["MONTH"],
    "day": df["DAY"]
})

print("Dataset shape:", df.shape)

# -----------------------------------
# 2. CHRONOLOGICAL DATA SPLIT
# -----------------------------------

dates = df["DATE"].drop_duplicates().tolist()

history_end = dates[int(len(dates) * 0.25)]
train_end = dates[int(len(dates) * 0.70)]
val_end = dates[int(len(dates) * 0.85)]

history = df[df["DATE"] < history_end].copy()

train = df[
    (df["DATE"] >= history_end) &
    (df["DATE"] < train_end)
].copy()

val = df[
    (df["DATE"] >= train_end) &
    (df["DATE"] < val_end)
].copy()

test = df[df["DATE"] >= val_end].copy()

print("Historical flights:", len(history))
print("Training flights:", len(train))
print("Validation flights:", len(val))
print("Reserved test flights:", len(test))

# -----------------------------------
# 3. HISTORICAL FEATURES
# -----------------------------------

global_delay = history["ARRIVAL_DELAY"].mean()
global_rate = history["IS_DELAYED"].mean()

def historical_average(keys):

    stats = history.groupby(keys)["ARRIVAL_DELAY"].agg(
        ["sum", "count"]
    )

    # Smooth estimates for small groups
    return (
        stats["sum"] + 20 * global_delay
    ) / (stats["count"] + 20)

airline_stats = historical_average(["AIRLINE"])

origin_stats = historical_average(
    ["ORIGIN_AIRPORT"]
)

dest_stats = historical_average(
    ["DESTINATION_AIRPORT"]
)

route_keys = [
    "ORIGIN_AIRPORT",
    "DESTINATION_AIRPORT"
]

airline_route_keys = [
    "AIRLINE",
    "ORIGIN_AIRPORT",
    "DESTINATION_AIRPORT"
]

route_stats = historical_average(route_keys)

airline_route_stats = historical_average(
    airline_route_keys
)

route_counts = history.groupby(route_keys).size()

rate_stats = history.groupby(route_keys)["IS_DELAYED"].agg(
    ["sum", "count"]
)

route_rates = (
    rate_stats["sum"] + 20 * global_rate
) / (rate_stats["count"] + 20)

# -----------------------------------
# 4. FEATURE ENGINEERING FUNCTION
# -----------------------------------

def add_features(data):

    data = data.copy()

    data["AIRLINE_AVG_DELAY"] = (
        data["AIRLINE"].map(airline_stats)
        .fillna(global_delay)
    )

    data["ORIGIN_AVG_DELAY"] = (
        data["ORIGIN_AIRPORT"].map(origin_stats)
        .fillna(global_delay)
    )

    data["DEST_AVG_DELAY"] = (
        data["DESTINATION_AIRPORT"].map(dest_stats)
        .fillna(global_delay)
    )

    route_index = pd.MultiIndex.from_frame(
        data[route_keys]
    )

    airline_route_index = pd.MultiIndex.from_frame(
        data[airline_route_keys]
    )

    data["ROUTE_AVG_DELAY"] = (
        route_stats.reindex(route_index)
        .fillna(global_delay).to_numpy()
    )

    data["AIRLINE_ROUTE_AVG_DELAY"] = (
        airline_route_stats.reindex(airline_route_index)
        .fillna(global_delay).to_numpy()
    )

    data["ROUTE_DELAY_RATE"] = (
        route_rates.reindex(route_index)
        .fillna(global_rate).to_numpy()
    )

    data["ROUTE_FLIGHT_COUNT"] = (
        route_counts.reindex(route_index)
        .fillna(0).to_numpy()
    )

    # Cyclical time features

    data["DEP_HOUR_SIN"] = np.sin(
        2 * np.pi * data["DEPARTURE_HOUR"] / 24
    )

    data["DEP_HOUR_COS"] = np.cos(
        2 * np.pi * data["DEPARTURE_HOUR"] / 24
    )

    data["ARR_HOUR_SIN"] = np.sin(
        2 * np.pi * data["ARRIVAL_HOUR"] / 24
    )

    data["ARR_HOUR_COS"] = np.cos(
        2 * np.pi * data["ARRIVAL_HOUR"] / 24
    )

    data["SCHEDULED_SPEED"] = (
        data["DISTANCE"] /
        data["SCHEDULED_TIME"].replace(0, np.nan)
    ) * 60

    return data

train = add_features(train)
val = add_features(val)

print("Feature engineering complete.")

# -----------------------------------
# 5. SELECT FEATURES
# -----------------------------------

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
    "IS_WEEKEND",
    "AIRLINE_AVG_DELAY",
    "ORIGIN_AVG_DELAY",
    "DEST_AVG_DELAY",
    "ROUTE_AVG_DELAY",
    "ROUTE_DELAY_RATE",
    "ROUTE_FLIGHT_COUNT",
    "AIRLINE_ROUTE_AVG_DELAY",
    "DEP_HOUR_SIN",
    "DEP_HOUR_COS",
    "ARR_HOUR_SIN",
    "ARR_HOUR_COS",
    "SCHEDULED_SPEED"
]

features = categorical_features + numerical_features

X_train = train[features]
y_train = train["ARRIVAL_DELAY"]

X_val = val[features]
y_val = val["ARRIVAL_DELAY"]

# -----------------------------------
# 6. MODEL CONFIGURATIONS
# -----------------------------------

models = {
    "Mean Baseline": DummyRegressor(
        strategy="mean"
    ),

    "Median Baseline": DummyRegressor(
        strategy="median"
    ),

    "Ridge Regression": Ridge(
        alpha=10
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        min_samples_leaf=20,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=50,
        learning_rate=0.05,
        max_depth=1,
        random_state=42
    ),

    "HistGradientBoosting": HistGradientBoostingRegressor(
        max_iter=100,
        learning_rate=0.05,
        max_leaf_nodes=15,
        min_samples_leaf=30,
        random_state=42
    )
}

# -----------------------------------
# 7. TRAIN AND EVALUATE
# -----------------------------------

os.makedirs("models", exist_ok=True)

results = []
best_mae = float("inf")
best_model = None
best_name = None

for name, model in models.items():

    print(f"\nTraining {name}...")

    preprocessor = ColumnTransformer([
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
            categorical_features
        ),
        (
            "numerical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            numerical_features
        )
    ])

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_val)

    mae = mean_absolute_error(y_val, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_val, predictions)
    )

    r2 = r2_score(y_val, predictions)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2: {r2:.4f}")

    if mae < best_mae:
        best_mae = mae
        best_model = pipeline
        best_name = name

# -----------------------------------
# 8. SAVE RESULTS
# -----------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values("MAE")

results_df.to_csv(
    "advanced_model_results.csv",
    index=False
)

joblib.dump(
    best_model,
    "models/advanced_best_model.pkl"
)

joblib.dump({
    "global_delay": global_delay,
    "global_rate": global_rate,
    "airline_stats": airline_stats,
    "origin_stats": origin_stats,
    "dest_stats": dest_stats,
    "route_stats": route_stats,
    "airline_route_stats": airline_route_stats,
    "route_counts": route_counts,
    "route_rates": route_rates,
    "features": features,
    "best_model_name": best_name,
    "test_start": val_end
}, "models/historical_features.pkl")

print("\nADVANCED MODEL PERFORMANCE")
print(results_df.to_string(index=False))

print("\nBEST MODEL:", best_name)
print("BEST MAE:", best_mae)

print("\nAdvanced model training complete!")
