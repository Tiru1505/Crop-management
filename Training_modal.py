import pandas as pd
import numpy as np
import joblib
import json
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression

from keras.models import Sequential
from keras.layers import Dense, Dropout
from keras.callbacks import EarlyStopping


# ---------------- Load Dataset ----------------
df = pd.read_csv("crop_data.csv")

df.columns = df.columns.str.strip()

print("Dataset Loaded Successfully")
print(df.columns)


# ---------------- Yield Prediction Features ----------------
YIELD_FEATURES = [
    "Crop",
    "Season",
    "State",
    "Area",
    "Annual_Rainfall",
    "Fertilizer",
    "Pesticide",
    "Avg_Temperature",
    "Max_Temperature",
    "Min_Temperature",
    "Nitrogen_N",
    "Phosphorus_P",
    "Potassium_K"
]

TARGET = "Yield"


# ---------------- Encode Categorical Columns ----------------
crop_encoder = LabelEncoder()
season_encoder = LabelEncoder()
state_encoder = LabelEncoder()

df["Crop_Encoded"] = crop_encoder.fit_transform(df["Crop"])
df["Season_Encoded"] = season_encoder.fit_transform(df["Season"])
df["State_Encoded"] = state_encoder.fit_transform(df["State"])

joblib.dump(crop_encoder, "crop_encoder.pkl")
joblib.dump(season_encoder, "season_encoder.pkl")
joblib.dump(state_encoder, "state_encoder.pkl")


# ---------------- Final Yield Features ----------------
X_yield = df[
    [
        "Crop_Encoded",
        "Season_Encoded",
        "State_Encoded",
        "Area",
        "Annual_Rainfall",
        "Fertilizer",
        "Pesticide",
        "Avg_Temperature",
        "Max_Temperature",
        "Min_Temperature",
        "Nitrogen_N",
        "Phosphorus_P",
        "Potassium_K"
    ]
]

y_yield = df[TARGET]


# ---------------- Scale Yield Features ----------------
yield_scaler = StandardScaler()
X_yield_scaled = yield_scaler.fit_transform(X_yield)

joblib.dump(yield_scaler, "scaler.pkl")


# ---------------- Train Test Split ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X_yield_scaled,
    y_yield,
    test_size=0.2,
    random_state=42
)


# ---------------- ANN Yield Model ----------------
ann_model = Sequential([
    Dense(128, activation="relu", input_shape=(X_train.shape[1],)),
    Dropout(0.2),
    Dense(64, activation="relu"),
    Dropout(0.1),
    Dense(32, activation="relu"),
    Dense(1)
])

ann_model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)

early_stop = EarlyStopping(
    patience=15,
    restore_best_weights=True
)

history = ann_model.fit(
    X_train,
    y_train,
    epochs=200,
    batch_size=16,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=1
)

ann_model.save("ann_model.h5")


# ---------------- Evaluate ANN ----------------
ann_pred = ann_model.predict(X_test).flatten()

metrics = {}

metrics["ANN"] = {
    "MAE": round(mean_absolute_error(y_test, ann_pred), 4),
    "MSE": round(mean_squared_error(y_test, ann_pred), 4),
    "RMSE": round(np.sqrt(mean_squared_error(y_test, ann_pred)), 4),
    "R2 Score": round(r2_score(y_test, ann_pred), 4)
}


# ---------------- Other Yield Models ----------------
models = {
    "Linear Regression": LinearRegression(),
    "SVR": SVR(kernel="rbf"),
    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        max_depth=20
    )
}

for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    metrics[name] = {
        "MAE": round(mean_absolute_error(y_test, pred), 4),
        "MSE": round(mean_squared_error(y_test, pred), 4),
        "RMSE": round(np.sqrt(mean_squared_error(y_test, pred)), 4),
        "R2 Score": round(r2_score(y_test, pred), 4)
    }

    file_name = name.replace(" ", "_").lower() + "_model.pkl"
    joblib.dump(model, file_name)


# ---------------- Save Metrics ----------------
with open("model_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)


# ---------------- Loss Graph ----------------
plt.figure()
plt.plot(history.history["loss"])
plt.plot(history.history["val_loss"])
plt.title("ANN Loss Curve")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend(["Training Loss", "Validation Loss"])
plt.savefig("loss.png")
plt.close()


# ---------------- MAE Graph ----------------
plt.figure()
plt.plot(history.history["mae"])
plt.plot(history.history["val_mae"])
plt.title("ANN MAE Curve")
plt.xlabel("Epochs")
plt.ylabel("MAE")
plt.legend(["Training MAE", "Validation MAE"])
plt.savefig("mae.png")
plt.close()


# ---------------- Feature Importance ----------------
rf_model = models["Random Forest"]

feature_names = list(X_yield.columns)

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": rf_model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

importance_df.to_csv("feature_importance.csv", index=False)

plt.figure(figsize=(9, 6))
plt.barh(importance_df["Feature"], importance_df["Importance"])
plt.xlabel("Importance")
plt.title("Feature Importance for Yield Prediction")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.close()


# ---------------- Crop Recommendation Model ----------------
crop_rec_features = [
    "Annual_Rainfall",
    "Avg_Temperature",
    "Max_Temperature",
    "Min_Temperature",
    "Nitrogen_N",
    "Phosphorus_P",
    "Potassium_K"
]

X_crop = df[crop_rec_features]
y_crop = df["Crop_Encoded"]

crop_scaler = StandardScaler()
X_crop_scaled = crop_scaler.fit_transform(X_crop)

Xc_train, Xc_test, yc_train, yc_test = train_test_split(
    X_crop_scaled,
    y_crop,
    test_size=0.2,
    random_state=42
)

crop_model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    max_depth=25
)

crop_model.fit(Xc_train, yc_train)

crop_pred = crop_model.predict(Xc_test)
crop_accuracy = accuracy_score(yc_test, crop_pred)

joblib.dump(crop_model, "crop_recommendation_model.pkl")
joblib.dump(crop_scaler, "crop_recommendation_scaler.pkl")

crop_metrics = {
    "Crop Recommendation Accuracy": round(crop_accuracy, 4)
}

with open("crop_recommendation_metrics.json", "w") as f:
    json.dump(crop_metrics, f, indent=4)


# ---------------- Save Crop List ----------------
crop_list = list(crop_encoder.classes_)

with open("crop_list.json", "w") as f:
    json.dump(crop_list, f, indent=4)


# ---------------- Final Output ----------------
print("\n✅ Training Completed Successfully!")
print("✅ ANN Yield Model saved: ann_model.h5")
print("✅ Yield scaler saved: scaler.pkl")
print("✅ Crop, Season, State encoders saved")
print("✅ Model metrics saved: model_metrics.json")
print("✅ Feature importance saved")
print("✅ Crop recommendation model saved")
print("✅ Crop recommendation accuracy:", round(crop_accuracy, 4))

print("\n📊 Yield Model Metrics:")
for model_name, values in metrics.items():
    print(model_name, values)