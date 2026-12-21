import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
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

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# 1. LOAD DATASET AND EXISTING MAPPING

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

# Check that every meter has a mapping
missing_meters = set(data["METER_CODE"]) - set(mapping["METER_CODE"])

if missing_meters:
    raise ValueError(
        f"{len(missing_meters)} meters have no substation mapping."
    )

# 2. AGGREGATE CONSUMPTION BY SUBSTATION

data = data.merge(
    mapping[["METER_CODE", "SUBSTATION_ID"]],
    on="METER_CODE",
    how="left"
)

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

# 3. CHRONOLOGICAL TRAIN-TEST SPLIT

unique_times = np.sort(
    substation_data["INTERVAL_END_TIME"].unique()
)

split_time = unique_times[int(len(unique_times) * 0.8)]

# 4. SCALE CONSUMPTION VALUES

train_values = substation_data.loc[
    substation_data["INTERVAL_END_TIME"] < split_time,
    ["SUBSTATION_KWH"]
]

scaler = MinMaxScaler()

scaler.fit(train_values)

substation_data["SCALED_KWH"] = scaler.transform(
    substation_data[["SUBSTATION_KWH"]]
)

# 5. CREATE SEQUENCES

lookback = 4

X_train = []
y_train = []

X_test = []
y_test = []

test_actual_scaled = []

for substation in substation_data["SUBSTATION_ID"].unique():

    history = substation_data[
        substation_data["SUBSTATION_ID"] == substation
    ].sort_values("INTERVAL_END_TIME").reset_index(drop=True)

    for i in range(lookback, len(history)):

        sequence = history["SCALED_KWH"].iloc[
            i - lookback:i
        ].values

        target_value = history["SCALED_KWH"].iloc[i]

        target_time = history["INTERVAL_END_TIME"].iloc[i]

        if target_time < split_time:

            X_train.append(sequence)
            y_train.append(target_value)

        else:

            X_test.append(sequence)
            y_test.append(target_value)

            test_actual_scaled.append(
                history["SUBSTATION_KWH"].iloc[i]
            )

X_train = np.array(X_train)
X_test = np.array(X_test)

y_train = np.array(y_train)
y_test = np.array(y_test)

X_train = X_train.reshape(
    X_train.shape[0], lookback, 1
)

X_test = X_test.reshape(
    X_test.shape[0], lookback, 1
)

# 6. BUILD LSTM MODEL

model = Sequential()

model.add(
    LSTM(
        64,
        activation="tanh",
        input_shape=(lookback, 1),
        return_sequences=True
    )
)

model.add(Dropout(0.2))

model.add(
    LSTM(32, activation="tanh")
)

model.add(Dense(16, activation="relu"))

model.add(Dense(1))

model.compile(
    optimizer="adam",
    loss="mean_squared_error"
)

# 7. TRAIN MODEL

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

history = model.fit(
    X_train,
    y_train,
    epochs=30,
    batch_size=32,
    validation_split=0.1,
    callbacks=[early_stop],
    verbose=1
)

# 8. PREDICTIONS

predicted_scaled = model.predict(X_test).flatten()

predictions = scaler.inverse_transform(
    predicted_scaled.reshape(-1, 1)
).flatten()

actual = np.array(test_actual_scaled)

# 9. REGRESSION EVALUATION

mae = mean_absolute_error(actual, predictions)

rmse = np.sqrt(
    mean_squared_error(actual, predictions)
)

print("\n LSTM REGRESSION RESULTS ")
print("MAE:", mae)
print("RMSE:", rmse)

# 10. CLASSIFICATION METRICS

low_threshold = train_values["SUBSTATION_KWH"].quantile(1 / 3)

high_threshold = train_values["SUBSTATION_KWH"].quantile(2 / 3)

actual_classes = np.where(
    actual <= low_threshold,
    0,
    np.where(actual <= high_threshold, 1, 2)
)

predicted_classes = np.where(
    predictions <= low_threshold,
    0,
    np.where(predictions <= high_threshold, 1, 2)
)

print("\n LSTM CLASSIFICATION RESULTS ")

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

# 11. CONFUSION MATRIX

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

plt.title("LSTM Substation Confusion Matrix")
plt.show()

# 12. SAVE TEST PREDICTIONS

results = pd.DataFrame({
    "Actual_Consumption": actual,
    "Predicted_Consumption": predictions
})

results.to_csv(
    "lstm_test_predictions.csv",
    index=False
)

# 13. FORECAST NEXT 15-MINUTE INTERVAL

future_predictions = []

for substation in substation_data["SUBSTATION_ID"].unique():

    history_data = substation_data[
        substation_data["SUBSTATION_ID"] == substation
    ].sort_values("INTERVAL_END_TIME")

    if len(history_data) < lookback:
        continue

    last_values = history_data[
        "SCALED_KWH"
    ].tail(lookback).values

    last_values = last_values.reshape(
        1, lookback, 1
    )

    predicted_value = model.predict(
        last_values, verbose=0
    )[0][0]

    predicted_kwh = scaler.inverse_transform(
        [[predicted_value]]
    )[0][0]

    last_time = history_data["INTERVAL_END_TIME"].iloc[-1]

    next_time = last_time + pd.Timedelta(minutes=15)

    future_predictions.append([
        substation,
        next_time,
        predicted_kwh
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
    "lstm_next_interval_forecast.csv",
    index=False
)

# 14. PLOT TRAINING LOSS

plt.plot(history.history["loss"], label="Training Loss")

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("LSTM Training Performance")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.show()

print("\n NEXT INTERVAL FORECAST ")
print(future_df.head(10))

print("\nLSTM model completed successfully!")