
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# --------------------------------------------------
# 1. LOAD DATASETS
# --------------------------------------------------

print("=" * 55)
print("SOLAR POWER GENERATION PREDICTION")
print("=" * 55)

generation = pd.read_csv("Plant_1_Generation_Data.csv")
weather = pd.read_csv("Plant_1_Weather_Sensor_Data.csv")

print("\nGeneration dataset:", generation.shape)
print("Weather dataset:", weather.shape)

# --------------------------------------------------
# 2. CONVERT DATE AND TIME
# --------------------------------------------------

generation["DATE_TIME"] = pd.to_datetime(
    generation["DATE_TIME"],
    dayfirst=True,
    errors="coerce"
)

weather["DATE_TIME"] = pd.to_datetime(
    weather["DATE_TIME"],
    dayfirst=False,
    errors="coerce"
)

generation = generation.dropna(subset=["DATE_TIME"])
weather = weather.dropna(subset=["DATE_TIME"])

# --------------------------------------------------
# 3. PREPARE WEATHER DATA
# Average sensor readings at each timestamp
# --------------------------------------------------

weather_columns = [
    "AMBIENT_TEMPERATURE",
    "MODULE_TEMPERATURE",
    "IRRADIATION"
]

weather = weather.groupby("DATE_TIME", as_index=False)[
    weather_columns
].mean()

# --------------------------------------------------
# 4. MERGE BOTH DATASETS
# --------------------------------------------------

data = pd.merge(
    generation,
    weather,
    on="DATE_TIME",
    how="inner"
)

data = data.sort_values("DATE_TIME").reset_index(drop=True)

print("\nCombined dataset:", data.shape)

# --------------------------------------------------
# 5. CLEAN DATA
# --------------------------------------------------

features = [
    "AMBIENT_TEMPERATURE",
    "MODULE_TEMPERATURE",
    "IRRADIATION"
]

target = "AC_POWER"

data = data.replace([np.inf, -np.inf], np.nan)
data = data.dropna(subset=features + [target])

X = data[features]
y = data[target]

# --------------------------------------------------

# --------------------------------------------------
# 6. TIMESTAMP-BASED TRAINING AND TESTING SPLIT
# Keep all rows with the same timestamp together
# --------------------------------------------------

unique_timestamps = (
    data["DATE_TIME"]
    .drop_duplicates()
    .sort_values()
    .reset_index(drop=True)
)

if len(unique_timestamps) < 2:
    raise ValueError("Not enough unique timestamps to split the data.")

split_index = int(len(unique_timestamps) * 0.80)
split_index = max(1, min(split_index, len(unique_timestamps) - 1))

split_timestamp = unique_timestamps.iloc[split_index]

train_mask = data["DATE_TIME"] < split_timestamp
test_mask = data["DATE_TIME"] >= split_timestamp

X_train = X.loc[train_mask]
X_test = X.loc[test_mask]

y_train = y.loc[train_mask]
y_test = y.loc[test_mask]

print("\nTraining rows:", len(X_train))
print("Testing rows:", len(X_test))
print("Training ends before:", split_timestamp)
print("Testing starts at:", split_timestamp)

if X_train.empty or X_test.empty:
    raise ValueError("Not enough data for training and testing.")

# --------------------------------------------------
# 7. CREATE MACHINE LEARNING MODELS
# --------------------------------------------------

models = {
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=10,
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=50,
        max_depth=12,
        random_state=42,
        n_jobs=-1
    )
}

# --------------------------------------------------
# 8. TRAIN AND EVALUATE MODELS
# --------------------------------------------------

results = []
trained_models = {}

print("\n" + "=" * 55)
print("MODEL TRAINING AND EVALUATION")
print("=" * 55)

for name, model in models.items():

    print(f"\nTraining {name}...", flush=True)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(y_test, predictions)

    results.append({
        "Algorithm": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

    trained_models[name] = model

    print(f"{name} completed.", flush=True)

# --------------------------------------------------
# 9. DISPLAY COMPARISON RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n" + "=" * 65)
print("MODEL COMPARISON RESULTS")
print("=" * 65)

print(results_df.round(3).to_string(index=False))

# Select model with lowest MAE
best_index = results_df["MAE"].idxmin()

best_name = results_df.loc[
    best_index, "Algorithm"
]

best_model = trained_models[best_name]

print("\nBest model based on test MAE:", best_name)

# --------------------------------------------------
# 10. PREDICT POWER FOR SAMPLE WEATHER CONDITIONS
# --------------------------------------------------

new_weather = pd.DataFrame([{
    "AMBIENT_TEMPERATURE": 30.0,
    "MODULE_TEMPERATURE": 35.0,
    "IRRADIATION": 0.6
}])

predicted_power = best_model.predict(new_weather)[0]

print("\nSAMPLE WEATHER CONDITIONS")
print(new_weather.to_string(index=False))

print(
    f"\nPredicted AC Power: {predicted_power:.2f} kW"
)

# --------------------------------------------------
# 11. GRAPH: ACTUAL VS PREDICTED POWER
# --------------------------------------------------

test_predictions = best_model.predict(X_test)

plot_count = min(200, len(y_test))

plt.figure(figsize=(10, 5))

plt.plot(
    range(plot_count),
    y_test.iloc[:plot_count].values,
    label="Actual Power"
)

plt.plot(
    range(plot_count),
    test_predictions[:plot_count],
    label="Predicted Power"
)

plt.xlabel("Test Sample")
plt.ylabel("AC Power (kW)")
plt.title("Actual vs Predicted Solar Power")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# --------------------------------------------------
# 12. GRAPH: MODEL COMPARISON
# --------------------------------------------------

plt.figure(figsize=(9, 5))

plt.bar(
    results_df["Algorithm"],
    results_df["MAE"]
)

plt.xlabel("Machine Learning Algorithm")
plt.ylabel("Mean Absolute Error")
plt.title("Comparison of Prediction Models")
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()

# --------------------------------------------------
# 13. FINAL STATUS
# --------------------------------------------------

print("\n" + "=" * 55)
print("PROJECT EXECUTION COMPLETED SUCCESSFULLY!")
print("=" * 55)
