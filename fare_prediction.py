import pandas as pd
from pathlib import Path

# Load dataset
file_path = Path(__file__).resolve().parent / "fare_prediction.csv"
df = pd.read_csv(file_path)
print("========== DATASET INVESTIGATION ==========")

# Dataset size
print("\nDataset Shape:")
print(df.shape)

# Column names
print("\nColumn Names:")
print(df.columns.tolist())

# First five records
print("\nFirst 5 Records:")
print(df.head().to_string())

# Data types
print("\nData Types:")
print(df.dtypes)

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Statistical summary
print("\nStatistical Summary:")
print(df.describe().to_string())

# Fare investigation
print("\nZero or Negative Fares:")
print((df["fare_amount"] <= 0).sum())

# Passenger count investigation
print("\nPassenger Count Distribution:")
print(df["passenger_count"].value_counts().sort_index())

# ==========================================
# STEP 5: DATA CLEANING AND PREPROCESSING
# ==========================================

print("\n========== DATA CLEANING ==========")

original_count = len(df)

# Remove unnecessary columns
df = df.drop(columns=["Unnamed: 0", "key"])

# Remove missing values
df = df.dropna()

# Remove duplicate records
df = df.drop_duplicates()

# Remove zero and negative fares
df = df[df["fare_amount"] > 0]

# Remove invalid passenger counts
df = df[df["passenger_count"].between(1, 6)]

# Keep coordinates within the greater NYC region
df = df[
    df["pickup_longitude"].between(-75, -72) &
    df["dropoff_longitude"].between(-75, -72) &
    df["pickup_latitude"].between(40, 42) &
    df["dropoff_latitude"].between(40, 42)
]

# Convert pickup date and time
df["pickup_datetime"] = pd.to_datetime(
    df["pickup_datetime"],
    errors="coerce",
    utc=True
)

# Remove invalid datetime values
df = df.dropna(subset=["pickup_datetime"])

# Reset index
df = df.reset_index(drop=True)

# Display cleaning results
print("\nOriginal Records:", original_count)
print("Cleaned Records:", len(df))
print("Removed Records:", original_count - len(df))

print("\nData Retained:",
      round(len(df) / original_count * 100, 2), "%")

print("\nCleaned Dataset Shape:")
print(df.shape)

print("\nRemaining Missing Values:")
print(df.isnull().sum())

print("\nRemaining Duplicate Records:")
print(df.duplicated().sum())

print("\nCleaned Statistical Summary:")
print(df.describe().to_string())

# Save cleaned dataset
cleaned_path = file_path.parent / "cleaned_fare_prediction.csv"
df.to_csv(cleaned_path, index=False)

print("\nCleaned dataset saved successfully!")

# ==========================================
# STEP 6: FEATURE ENGINEERING
# ==========================================

import numpy as np

print("\n========== FEATURE ENGINEERING ==========")

# Haversine formula for distance calculation
def haversine(lat1, lon1, lat2, lon2):
    radius = 6371

    lat1, lon1, lat2, lon2 = map(
        np.radians, [lat1, lon1, lat2, lon2]
    )

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2 +
        np.cos(lat1) * np.cos(lat2) *
        np.sin(dlon / 2) ** 2
    )

    return 2 * radius * np.arcsin(
        np.sqrt(np.clip(a, 0, 1))
    )

# Calculate distance in kilometers
df["distance_km"] = haversine(
    df["pickup_latitude"],
    df["pickup_longitude"],
    df["dropoff_latitude"],
    df["dropoff_longitude"]
)

# Convert UTC to New York local time
local_time = df["pickup_datetime"].dt.tz_convert(
    "America/New_York"
)

# Extract date and time features
df["hour"] = local_time.dt.hour
df["day"] = local_time.dt.day
df["month"] = local_time.dt.month
df["year"] = local_time.dt.year
df["day_of_week"] = local_time.dt.dayofweek

# Identify weekends
df["is_weekend"] = (
    df["day_of_week"] >= 5
).astype(int)

# Display new features
print("\nNew Features Created Successfully!")

print("\nSample Records:")
print(df[
    ["fare_amount", "distance_km", "hour",
     "day", "month", "year", "day_of_week",
     "is_weekend", "passenger_count"]
].head(10).to_string(index=False))

print("\nDistance Statistics:")
print(df["distance_km"].describe())

print("\nFinal Dataset Shape:")
print(df.shape)

print("\nRemaining Missing Values:")
print(df.isnull().sum().sum())

# Save processed dataset
df.to_csv(
    file_path.parent / "processed_fare_prediction.csv",
    index=False
)

print("\nProcessed dataset saved successfully!")

# ==========================================
# STEP 7: MODEL TRAINING AND EVALUATION
# ==========================================

import time
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

print("\n========== MODEL TRAINING ==========")

# Select input features
features = [
    "pickup_longitude",
    "pickup_latitude",
    "dropoff_longitude",
    "dropoff_latitude",
    "passenger_count",
    "distance_km",
    "hour",
    "day",
    "month",
    "year",
    "day_of_week",
    "is_weekend"
]

X = df[features]
y = df["fare_amount"]

# Split dataset: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))
print("Number of Features:", len(features))

# Define both models
models = {
    "Linear Regression": LinearRegression(),

    "Random Forest Regression": RandomForestRegressor(
        n_estimators=50,
        max_depth=15,
        random_state=42,
        n_jobs=-1
    )
}

results = []

# Train and evaluate models
for name, model in models.items():

    print(f"\n========== {name.upper()} ==========")

    start_time = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start_time

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    print("Model trained successfully!")
    print(f"R2 Score: {r2:.4f}")
    print(f"MAE: ${mae:.4f}")
    print(f"RMSE: ${rmse:.4f}")
    print(f"Training Time: {training_time:.4f} seconds")

    results.append({
        "Model": name,
        "R2 Score": r2,
        "MAE": mae,
        "RMSE": rmse,
        "Training Time": training_time
    })

# Create model comparison table
results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")
print(results_df.round(4).to_string(index=False))

# Save evaluation results
results_df.to_csv(
    file_path.parent / "model_comparison.csv",
    index=False
)

print("\nModel comparison saved successfully!")
# ==========================================
# STEP 8: OVERALL MODEL ASSESSMENT
# ==========================================

print("\n========== OVERALL MODEL ASSESSMENT ==========")

assessment = results_df.copy()

# Prediction accuracy score (30 points)
assessment["Accuracy Score"] = (
    assessment["R2 Score"].clip(0, 1) * 30
)

# MAE score (25 points)
assessment["MAE Score"] = (
    assessment["MAE"].min() / assessment["MAE"] * 25
)

# RMSE score (20 points)
assessment["RMSE Score"] = (
    assessment["RMSE"].min() / assessment["RMSE"] * 20
)

# Training speed score (15 points)
assessment["Speed Score"] = (
    assessment["Training Time"].min() /
    assessment["Training Time"] * 15
)

# Interpretability score (10 points)
assessment["Interpretability Score"] = (
    assessment["Model"].map({
        "Linear Regression": 10,
        "Random Forest Regression": 6
    })
)

# Calculate overall score
score_columns = [
    "Accuracy Score",
    "MAE Score",
    "RMSE Score",
    "Speed Score",
    "Interpretability Score"
]

assessment["Overall Score"] = (
    assessment[score_columns].sum(axis=1)
)

# Rank models
assessment = assessment.sort_values(
    "Overall Score", ascending=False
)

# Display final assessment
print(
    assessment[
        ["Model"] + score_columns + ["Overall Score"]
    ].round(2).to_string(index=False)
)

# Identify recommended model
best_model = assessment.iloc[0]

print("\n========== FINAL RECOMMENDATION ==========")

print("Recommended Model:", best_model["Model"])
print(f"Overall Score: {best_model['Overall Score']:.2f}/100")

# Save assessment results
assessment.to_csv(
    file_path.parent / "model_assessment.csv",
    index=False
)

print("\nModel assessment saved successfully!")
# ==========================================
# STEP 9: MODEL COMPARISON CHARTS
# ==========================================

import matplotlib.pyplot as plt

metrics = ["R2 Score", "MAE", "RMSE", "Training Time"]

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

for ax, metric in zip(axes.flatten(), metrics):

    bars = ax.bar(
        ["Linear Regression", "Random Forest"],
        results_df[metric],
        color=["steelblue", "orange"]
    )

    ax.set_title(metric)
    ax.bar_label(bars, fmt="%.4f")
    ax.margins(y=0.15)

fig.suptitle("Uber Fare Prediction - Model Comparison")
plt.tight_layout()

plt.savefig(
    file_path.parent / "model_comparison.png",
    dpi=300
)

plt.close()

# Overall assessment chart
plt.figure(figsize=(9, 5))

bars = plt.bar(
    assessment["Model"],
    assessment["Overall Score"],
    color=["seagreen", "steelblue"]
)

plt.bar_label(bars, fmt="%.2f")
plt.title("Overall Model Assessment")
plt.ylabel("Score out of 100")
plt.ylim(0, 100)
plt.tight_layout()

plt.savefig(
    file_path.parent / "overall_assessment.png",
    dpi=300
)

plt.close()

print("\nComparison charts saved successfully!")