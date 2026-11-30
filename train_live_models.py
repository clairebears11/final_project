
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# -----------------------------------
# 1. LOAD DATA
# -----------------------------------

df = pd.read_csv("flights_sample.csv")

print("Original dataset:", df.shape)

# Remove cancelled and diverted flights

df = df[
    (df["CANCELLED"] == 0) &
    (df["DIVERTED"] == 0)
].copy()

# Select relevant columns

columns = [
    "YEAR",
    "MONTH",
    "DAY",
    "DAY_OF_WEEK",
    "AIRLINE",
    "ORIGIN_AIRPORT",
    "DESTINATION_AIRPORT",
    "SCHEDULED_DEPARTURE",
    "SCHEDULED_ARRIVAL",
    "SCHEDULED_TIME",
    "DISTANCE",
    "DEPARTURE_DELAY",
    "ARRIVAL_DELAY"
]

df = df[columns].dropna().copy()

df = df[df["SCHEDULED_TIME"] > 0].copy()

# -----------------------------------
# 2. FEATURE ENGINEERING
# -----------------------------------

df["DATE"] = pd.to_datetime({
    "year": df["YEAR"],
    "month": df["MONTH"],
    "day": df["DAY"]
})

df["DEPARTURE_HOUR"] = (
    df["SCHEDULED_DEPARTURE"] // 100
) % 24

df["ARRIVAL_HOUR"] = (
    df["SCHEDULED_ARRIVAL"] // 100
) % 24

df["IS_WEEKEND"] = (
    df["DAY_OF_WEEK"].isin([6, 7])
).astype(int)

df["SCHEDULED_SPEED"] = (
    df["DISTANCE"] / df["SCHEDULED_TIME"]
) * 60

df = df.sort_values("DATE").reset_index(drop=True)

print("Cleaned dataset:", df.shape)

# -----------------------------------
# 3. CHRONOLOGICAL SPLIT
# -----------------------------------

dates = df["DATE"].drop_duplicates().tolist()

train_end = dates[int(len(dates) * 0.70)]
val_end = dates[int(len(dates) * 0.85)]

train = df[df["DATE"] < train_end].copy()

val = df[
    (df["DATE"] >= train_end) &
    (df["DATE"] < val_end)
].copy()

test = df[df["DATE"] >= val_end].copy()

print("Training flights:", len(train))
print("Validation flights:", len(val))
print("Test flights:", len(test))

# -----------------------------------
# 4. SELECT FEATURES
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
    "SCHEDULED_SPEED",
    "DEPARTURE_DELAY"
]

features = categorical_features + numerical_features

X_train = train[features]
y_train = train["ARRIVAL_DELAY"]

X_val = val[features]
y_val = val["ARRIVAL_DELAY"]

X_test = test[features]
y_test = test["ARRIVAL_DELAY"]

# -----------------------------------
# 5. MODEL CONFIGURATIONS
# -----------------------------------

models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=60,
        max_depth=10,
        min_samples_leaf=10,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    ),

    "Deep Neural Network": MLPRegressor(
        hidden_layer_sizes=(64, 32, 16),
        activation="relu",
        max_iter=100,
        early_stopping=True,
        random_state=42
    )
}

# -----------------------------------
# 6. EVALUATION FUNCTION
# -----------------------------------

def evaluate(name, actual, predicted):

    return {
        "Model": name,
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2": r2_score(actual, predicted)
    }

results = []

# -----------------------------------
# 7. BASELINE MODELS
# -----------------------------------

mean_prediction = np.full(
    len(val), y_train.mean()
)

median_prediction = np.full(
    len(val), y_train.median()
)

results.append(
    evaluate("Mean Baseline", y_val, mean_prediction)
)

results.append(
    evaluate("Median Baseline", y_val, median_prediction)
)

# Predict arrival delay using departure delay directly

results.append(
    evaluate(
        "Departure Delay Baseline",
        y_val,
        val["DEPARTURE_DELAY"]
    )
)

# -----------------------------------
# 8. TRAIN MACHINE LEARNING MODELS
# -----------------------------------

os.makedirs("models", exist_ok=True)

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
            StandardScaler(),
            numerical_features
        )
    ])

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_val)

    result = evaluate(
        name, y_val, predictions
    )

    results.append(result)

    print(f"MAE: {result['MAE']:.4f}")
    print(f"RMSE: {result['RMSE']:.4f}")
    print(f"R2: {result['R2']:.4f}")

    if result["MAE"] < best_mae:

        best_mae = result["MAE"]
        best_model = pipeline
        best_name = name

# -----------------------------------
# 9. SAVE VALIDATION RESULTS
# -----------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values("MAE")

results_df.to_csv(
    "live_model_results.csv",
    index=False
)

print("\nLIVE MODEL VALIDATION RESULTS")
print(results_df.to_string(index=False))

print("\nBEST MACHINE LEARNING MODEL:", best_name)

# -----------------------------------
# 10. FINAL TEST EVALUATION
# -----------------------------------

test_predictions = best_model.predict(X_test)

test_results = [
    evaluate(
        best_name,
        y_test,
        test_predictions
    ),

    evaluate(
        "Mean Baseline",
        y_test,
        np.full(len(test), y_train.mean())
    ),

    evaluate(
        "Median Baseline",
        y_test,
        np.full(len(test), y_train.median())
    ),

    evaluate(
        "Departure Delay Baseline",
        y_test,
        test["DEPARTURE_DELAY"]
    )
]

test_results_df = pd.DataFrame(test_results)

test_results_df.to_csv(
    "live_test_results.csv",
    index=False
)

print("\nFINAL TEST RESULTS")
print(test_results_df.to_string(index=False))

# -----------------------------------
# 11. SAVE MODEL
# -----------------------------------

joblib.dump(
    best_model,
    "models/live_best_model.pkl"
)

joblib.dump({
    "model_name": best_name,
    "features": features,
    "validation_mae": best_mae,
    "test_start": val_end
}, "models/live_model_metadata.pkl")

print("\nLive model training complete!")
