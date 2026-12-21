import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from xgboost import XGBRegressor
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
mapping = pd.read_csv("meter_substation_mapping.csv")

data["INTERVAL_END_TIME"] = pd.to_datetime(
    data["INTERVAL_END_TIME"], errors="coerce"
)

data["target_kwh_import"] = pd.to_numeric(
    data["target_kwh_import"], errors="coerce"
)

data["METER_CODE"] = data["METER_CODE"].astype(str).str.strip()
mapping["METER_CODE"] = mapping["METER_CODE"].astype(str).str.strip()

data = data.dropna(
    subset=["METER_CODE", "INTERVAL_END_TIME", "target_kwh_import"]
)

data = data.drop_duplicates(
    subset=["METER_CODE", "INTERVAL_END_TIME"]
)

# 2. CHECK METER MAPPING

missing_meters = set(data["METER_CODE"]) - set(mapping["METER_CODE"])

if missing_meters:
    raise ValueError(
        f"{len(missing_meters)} meters have no substation mapping."
    )

# 3. CONNECT METERS TO SUBSTATIONS

data = data.merge(
    mapping[["METER_CODE", "SUBSTATION_ID"]],
    on="METER_CODE",
    how="left"
)

# 4. AGGREGATE SUBSTATION CONSUMPTION

substation_data = data.groupby(
    ["SUBSTATION_ID", "INTERVAL_END_TIME"]
)["target_kwh_import"].sum().reset_index()

substation_data.rename(
    columns={"target_kwh_import": "SUBSTATION_KWH"},
    inplace=True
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
        substation_data.groupby("SUBSTATION_ID")[
            "SUBSTATION_KWH"
        ].shift(lag)
    )

substation_data["rolling_mean_4"] = (
    substation_data.groupby("SUBSTATION_ID")[
        "SUBSTATION_KWH"
    ].transform(
        lambda x: x.shift(1).rolling(4).mean()
    )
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

# 7. TRAIN-TEST SPLIT

unique_times = np.sort(
    substation_data["INTERVAL_END_TIME"].unique()
)

split_time = unique_times[int(len(unique_times) * 0.8)]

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

# 8. BUILD XGBOOST MODEL

model = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),

    (
        "xgboost",
        XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1
        )
    )
])

# 9. TRAIN MODEL

print("Training XGBoost model...")

model.fit(X_train, y_train)

print("Training completed!")

# 10. PREDICTIONS

predictions = model.predict(X_test)

# 11. REGRESSION EVALUATION

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

print("\n========== XGBOOST REGRESSION RESULTS ==========")

print("MAE:", mae)
print("RMSE:", rmse)

# 12. CLASSIFICATION METRICS

low_threshold = y_train.quantile(1 / 3)
high_threshold = y_train.quantile(2 / 3)

actual_classes = np.where(
    y_test <= low_threshold,
    0,
    np.where(y_test <= high_threshold, 1, 2)
)

predicted_classes = np.where(
    predictions <= low_threshold,
    0,
    np.where(predictions <= high_threshold, 1, 2)
)

print("\n XGBOOST CLASSIFICATION RESULTS ")

print(
    "Accuracy:",
    accuracy_score(actual_classes, predicted_classes)
)

print(
    "Precision:",
    precision_score(
        actual_classes,
        predicted_classes,
        average="macro",
        zero_division=0
    )
)

print(
    "Recall:",
    recall_score(
        actual_classes,
        predicted_classes,
        average="macro",
        zero_division=0
    )
)

print(
    "F1 Score:",
    f1_score(
        actual_classes,
        predicted_classes,
        average="macro",
        zero_division=0
    )
)

# 13. CONFUSION MATRIX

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
plt.title("XGBoost Substation Confusion Matrix")
plt.show()

# 14. SAVE TEST PREDICTIONS

results = test_data[
    ["SUBSTATION_ID", "INTERVAL_END_TIME"]
].copy()

results["Actual_Consumption"] = y_test.values
results["Predicted_Consumption"] = predictions

results.to_csv(
    "xgboost_test_predictions.csv",
    index=False
)

# 15. FEATURE IMPORTANCE

xgb_model = model.named_steps["xgboost"]

importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": xgb_model.feature_importances_
}).sort_values(
    by="Importance",
    ascending=False
)

print("\n FEATURE IMPORTANCE ")
print(importance_df)

plt.figure(figsize=(10, 6))

plt.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)

plt.xlabel("Importance")
plt.ylabel("Features")
plt.title("XGBoost Feature Importance")

plt.gca().invert_yaxis()
plt.show()

# 16. NEXT 15-MINUTE FORECAST

future_predictions = []

for substation in substation_data["SUBSTATION_ID"].unique():

    history = substation_data[
        substation_data["SUBSTATION_ID"] == substation
    ].sort_values("INTERVAL_END_TIME")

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

    predicted_value = model.predict(
        pd.DataFrame([next_features], columns=features)
    )[0]

    future_predictions.append([
        substation,
        next_time,
        predicted_value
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
    "xgboost_next_interval_forecast.csv",
    index=False
)

print("\n NEXT INTERVAL FORECAST")
print(future_df.head(10))

print("\nXGBoost model completed successfully!")