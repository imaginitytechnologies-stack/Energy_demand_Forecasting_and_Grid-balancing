import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# 1. LOAD DATASET


data = pd.read_csv("odisha_energy_optimized_30k.csv")

data["INTERVAL_END_TIME"] = pd.to_datetime(
    data["INTERVAL_END_TIME"], errors="coerce"
)

data["target_kwh_import"] = pd.to_numeric(
    data["target_kwh_import"], errors="coerce"
)

data = data.dropna(
    subset=["METER_CODE", "INTERVAL_END_TIME", "target_kwh_import"]
)

data["METER_CODE"] = data["METER_CODE"].astype(str).str.strip()

# Remove duplicate meter readings at the same timestamp
data = data.drop_duplicates(
    subset=["METER_CODE", "INTERVAL_END_TIME"]
)

# 2. CREATE RANDOM SUBSTATIONS

meters = data["METER_CODE"].unique().copy()

np.random.seed(42)
np.random.shuffle(meters)

number_of_meters = len(meters)

number_of_9_meter_groups = number_of_meters % 8
number_of_8_meter_groups = (
    number_of_meters - 9 * number_of_9_meter_groups
) // 8

mapping = []
position = 0
substation_number = 1

for i in range(number_of_9_meter_groups):
    group = meters[position:position + 9]
    position += 9

    for meter in group:
        mapping.append([meter, f"SUB_{substation_number:03d}"])

    substation_number += 1

for i in range(number_of_8_meter_groups):
    group = meters[position:position + 8]
    position += 8

    for meter in group:
        mapping.append([meter, f"SUB_{substation_number:03d}"])

    substation_number += 1

mapping_df = pd.DataFrame(
    mapping,
    columns=["METER_CODE", "SUBSTATION_ID"]
)

mapping_df.to_csv("meter_substation_mapping.csv", index=False)

print("Total meters:", number_of_meters)
print("Total substations:", mapping_df["SUBSTATION_ID"].nunique())

# 3. CONNECT METERS TO SUBSTATIONS

data = data.merge(mapping_df, on="METER_CODE", how="left")

# 4. CALCULATE TOTAL SUBSTATION CONSUMPTION

substation_data = data.groupby(
    ["SUBSTATION_ID", "INTERVAL_END_TIME"]
)["target_kwh_import"].sum().reset_index()

substation_data = substation_data.rename(
    columns={"target_kwh_import": "SUBSTATION_KWH"}
)

substation_data = substation_data.sort_values(
    ["SUBSTATION_ID", "INTERVAL_END_TIME"]
)

# 5. FEATURE ENGINEERING

substation_data["hour"] = (
    substation_data["INTERVAL_END_TIME"].dt.hour
)

substation_data["day"] = (
    substation_data["INTERVAL_END_TIME"].dt.day
)

substation_data["month"] = (
    substation_data["INTERVAL_END_TIME"].dt.month
)

substation_data["day_of_week"] = (
    substation_data["INTERVAL_END_TIME"].dt.dayofweek
)

substation_data["is_weekend"] = (
    substation_data["day_of_week"] >= 5
).astype(int)

for lag in [1, 2, 3, 4, 96]:
    substation_data[f"lag_{lag}"] = (
        substation_data.groupby("SUBSTATION_ID")["SUBSTATION_KWH"]
        .shift(lag)
    )

substation_data["rolling_mean_4"] = (
    substation_data.groupby("SUBSTATION_ID")["SUBSTATION_KWH"]
    .transform(lambda x: x.shift(1).rolling(4).mean())
)

# 6. SELECT FEATURES

features = [
    "hour",
    "day",
    "month",
    "day_of_week",
    "is_weekend",
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_4",
    "lag_96",
    "rolling_mean_4"
]

target = "SUBSTATION_KWH"

# 7. CHRONOLOGICAL TRAIN-TEST SPLIT

unique_times = np.sort(
    substation_data["INTERVAL_END_TIME"].unique()
)

split_position = int(len(unique_times) * 0.8)
split_time = unique_times[split_position]

train_data = substation_data[
    substation_data["INTERVAL_END_TIME"] < split_time
].copy()

test_data = substation_data[
    substation_data["INTERVAL_END_TIME"] >= split_time
].copy()

train_data = train_data.dropna(subset=["lag_1"])
test_data = test_data.dropna(subset=["lag_1"])

X_train = train_data[features]
y_train = train_data[target]

X_test = test_data[features]
y_test = test_data[target]

# 8. RANDOM FOREST MODEL

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("random_forest", RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        random_state=42,
        n_jobs=-1
    ))
])

model.fit(X_train, y_train)

# 9. PREDICTIONS

predictions = model.predict(X_test)

# 10. REGRESSION EVALUATION

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(mean_squared_error(y_test, predictions))

print("\n========== REGRESSION RESULTS ==========")
print("MAE:", mae)
print("RMSE:", rmse)

# 11. CLASSIFICATION METRICS

# Convert continuous consumption into Low, Medium and High

low_threshold = y_train.quantile(1 / 3)
high_threshold = y_train.quantile(2 / 3)

def classify(values):
    return np.where(
        values <= low_threshold,
        0,
        np.where(values <= high_threshold, 1, 2)
    )

actual_classes = classify(y_test)
predicted_classes = classify(predictions)

accuracy = accuracy_score(actual_classes, predicted_classes)

precision = precision_score(
    actual_classes, predicted_classes,
    average="macro", zero_division=0
)

recall = recall_score(
    actual_classes, predicted_classes,
    average="macro", zero_division=0
)

f1 = f1_score(
    actual_classes, predicted_classes,
    average="macro", zero_division=0
)

print("\n CLASSIFICATION RESULTS ")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

# 12. CONFUSION MATRIX

cm = confusion_matrix(
    actual_classes,
    predicted_classes,
    labels=[0, 1, 2]
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Low", "Medium", "High"]
)

display.plot(cmap="Blues")
plt.title("Random Forest - Substation Confusion Matrix")
plt.show()

# 13. SAVE TEST PREDICTIONS

results = test_data[
    ["SUBSTATION_ID", "INTERVAL_END_TIME"]
].copy()

results["Actual_Consumption"] = y_test.values
results["Predicted_Consumption"] = predictions

results.to_csv(
    "random_forest_test_predictions.csv",
    index=False
)

# 14. PREDICT NEXT 15-MINUTE INTERVAL

future_predictions = []

for substation in substation_data["SUBSTATION_ID"].unique():

    history = substation_data[
        substation_data["SUBSTATION_ID"] == substation
    ].sort_values("INTERVAL_END_TIME")

    history = history.dropna(subset=["SUBSTATION_KWH"])

    if len(history) == 0:
        continue

    last_time = history["INTERVAL_END_TIME"].iloc[-1]
    next_time = last_time + pd.Timedelta(minutes=15)

    values = history["SUBSTATION_KWH"].values

    next_features = {
        "hour": next_time.hour,
        "day": next_time.day,
        "month": next_time.month,
        "day_of_week": next_time.dayofweek,
        "is_weekend": int(next_time.dayofweek >= 5),
        "lag_1": values[-1],
        "lag_2": values[-2] if len(values) >= 2 else np.nan,
        "lag_3": values[-3] if len(values) >= 3 else np.nan,
        "lag_4": values[-4] if len(values) >= 4 else np.nan,
        "lag_96": values[-96] if len(values) >= 96 else np.nan,
        "rolling_mean_4": (
            np.mean(values[-4:]) if len(values) >= 4 else np.nan
        )
    }

    prediction = model.predict(
        pd.DataFrame([next_features], columns=features)
    )[0]

    future_predictions.append([
        substation,
        next_time,
        prediction
    ])

future_df = pd.DataFrame(
    future_predictions,
    columns=[
        "SUBSTATION_ID",
        "FORECAST_TIME",
        "PREDICTED_KWH"
    ]
)

future_df.to_csv(
    "random_forest_next_interval_forecast.csv",
    index=False
)

print("\n NEXT INTERVAL FORECAST ")
print(future_df.head(10))

print("\nAll results saved successfully!")