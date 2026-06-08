import pandas as pd
import joblib
import json
import os


YIELD_COLUMNS = [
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


def load_all_files():
    model = joblib.load("random_forest_model.pkl")
    scaler = joblib.load("scaler.pkl")
    crop_encoder = joblib.load("crop_encoder.pkl")
    season_encoder = joblib.load("season_encoder.pkl")
    state_encoder = joblib.load("state_encoder.pkl")
    df = pd.read_csv("crop_data.csv")
    df.columns = df.columns.str.strip()
    return model, scaler, crop_encoder, season_encoder, state_encoder, df


def safe_encode(encoder, value):
    if value in encoder.classes_:
        return encoder.transform([value])[0]
    return 0


def predict_yield(model, scaler, values):
    input_df = pd.DataFrame([values], columns=YIELD_COLUMNS)
    scaled_input = scaler.transform(input_df)
    return float(model.predict(scaled_input)[0])


def soil_health_score(n, p, k):
    score = 0
    score += min(n / 140, 1) * 40
    score += min(p / 90, 1) * 30
    score += min(k / 100, 1) * 30
    return round(score, 2)


def get_yield_category(yield_value):
    if yield_value < 1:
        return "Low"
    elif yield_value < 5:
        return "Medium"
    return "High"


def weather_risk(rainfall, avg_temp, max_temp):
    if rainfall < 500 or max_temp > 40:
        return "High"
    elif rainfall < 800 or avg_temp > 32:
        return "Medium"
    return "Low"


def fertilizer_advice(n, p, k):
    advice = []

    if n < 60:
        advice.append("Nitrogen is low. Add nitrogen-rich fertilizer such as urea.")
    elif n > 130:
        advice.append("Nitrogen is high. Avoid excess urea.")
    else:
        advice.append("Nitrogen level is balanced.")

    if p < 35:
        advice.append("Phosphorus is low. Use DAP or phosphorus-based fertilizer.")
    elif p > 90:
        advice.append("Phosphorus is high. Reduce phosphorus usage.")
    else:
        advice.append("Phosphorus level is balanced.")

    if k < 35:
        advice.append("Potassium is low. Use potash-based fertilizer.")
    elif k > 100:
        advice.append("Potassium is high. Avoid excess potash.")
    else:
        advice.append("Potassium level is balanced.")

    return advice


def load_metrics():
    if os.path.exists("model_metrics.json"):
        with open("model_metrics.json", "r") as f:
            return json.load(f)
    return None