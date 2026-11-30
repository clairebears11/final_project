
import pandas as pd
import numpy as np
import wandb

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Load dataset
df = pd.read_csv("cleaned_flights.csv")

df = df.sort_values(
    ["MONTH", "DAY", "SCHEDULED_DEPARTURE"]
).reset_index(drop=True)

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

X = df[features]
y = df["ARRIVAL_DELAY"]

# Chronological split
train_end = int(len(df) * 0.70)
val_end = int(len(df) * 0.85)

X_train = X.iloc[:train_end]
y_train = y.iloc[:train_end]

X_val = X.iloc[train_end:val_end]
y_val = y.iloc[train_end:val_end]

# Hyperparameter configurations
experiments = [
    {"n_estimators": 50, "learning_rate": 0.01, "max_depth": 2},
    {"n_estimators": 100, "learning_rate": 0.01, "max_depth": 2},
    {"n_estimators": 100, "learning_rate": 0.05, "max_depth": 2},
    {"n_estimators": 150, "learning_rate": 0.05, "max_depth": 3},
    {"n_estimators": 100, "learning_rate": 0.10, "max_depth": 3},
    {"n_estimators": 150, "learning_rate": 0.01, "max_depth": 3},
    {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 2},
    {"n_estimators": 50, "learning_rate": 0.05, "max_depth": 1}
]

results = []

for i, config in enumerate(experiments):

    print(f"\nRunning experiment {i+1}/{len(experiments)}")

    run = wandb.init(
        project="FlightIQ",
        name=f"gradient-boosting-{i+1}",
        config=config
    )

    preprocessor = ColumnTransformer([
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            StandardScaler(),
            numerical_features
        )
    ])

    model = GradientBoostingRegressor(
        **config,
        random_state=42
    )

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

    wandb.log({
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    results.append({
        "Experiment": i + 1,
        **config,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Run_URL": run.url
    })

    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2: {r2:.4f}")

    run.finish()

    # Save progress after every experiment
    pd.DataFrame(results).to_csv(
        "tuning_results.csv",
        index=False
    )

# Compare experiments
results_df = pd.DataFrame(results)
results_df = results_df.sort_values("MAE")

results_df.to_csv(
    "tuning_results.csv",
    index=False
)

print("\nHYPERPARAMETER TUNING RESULTS")
print(results_df.to_string(index=False))

print("\nBEST CONFIGURATION")
print(results_df.iloc[0])

print("\nHyperparameter tuning complete!")
