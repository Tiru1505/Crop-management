import streamlit as st
import pandas as pd
import plotly.express as px
import os

from utils import (
    load_all_files,
    safe_encode,
    predict_yield,
    soil_health_score,
    get_yield_category,
    weather_risk,
    fertilizer_advice,
    load_metrics
)

st.set_page_config(
    page_title="AgriSense AI",
    page_icon="🌾",
    layout="wide"
)


# ---------------- CSS UI ----------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #07140d, #0f1f18, #111827);
}

.main-title {
    font-size: 46px;
    font-weight: 800;
    color: #6ee7b7;
    animation: fadeIn 1.2s ease-in-out;
}

.sub-title {
    font-size: 20px;
    color: #d1d5db;
    margin-bottom: 30px;
}

.card {
    background: rgba(255,255,255,0.08);
    padding: 25px;
    border-radius: 20px;
    border: 1px solid rgba(255,255,255,0.12);
    box-shadow: 0px 8px 30px rgba(0,0,0,0.25);
    animation: slideUp 0.7s ease-in-out;
}

.metric-card {
    background: linear-gradient(135deg, #064e3b, #065f46);
    padding: 25px;
    border-radius: 18px;
    color: white;
    text-align: center;
    animation: popIn 0.8s ease-in-out;
}

.metric-value {
    font-size: 34px;
    font-weight: 800;
}

.metric-label {
    font-size: 15px;
    color: #d1fae5;
}

@keyframes fadeIn {
    from {opacity: 0;}
    to {opacity: 1;}
}

@keyframes slideUp {
    from {transform: translateY(25px); opacity: 0;}
    to {transform: translateY(0px); opacity: 1;}
}

@keyframes popIn {
    from {transform: scale(0.9); opacity: 0;}
    to {transform: scale(1); opacity: 1;}
}
</style>
""", unsafe_allow_html=True)


# ---------------- Load Files ----------------
try:
    model, scaler, crop_encoder, season_encoder, state_encoder, df = load_all_files()
except Exception as e:
    st.error(f"File loading error: {e}")
    st.stop()


# ---------------- Sidebar ----------------
st.sidebar.title("🌾 AgriSense AI")
page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Dashboard",
        "🌱 Yield Prediction",
        "🧪 Fertilizer Advisor",
        "📊 Analytics",
        "📈 Model Performance",
        "🔍 Feature Importance",
        "ℹ️ About"
    ]
)


# ---------------- Dashboard ----------------
if page == "🏠 Dashboard":
    st.markdown('<div class="main-title">🌾 AgriSense AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Smart Crop Yield Prediction & Farm Advisory Platform</div>', unsafe_allow_html=True)

    metrics = load_metrics()

    c1, c2, c3, c4 = st.columns(4)

    c1.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{len(df)}</div>
        <div class="metric-label">Dataset Rows</div>
    </div>
    """, unsafe_allow_html=True)

    c2.markdown("""
    <div class="metric-card">
        <div class="metric-value">13</div>
        <div class="metric-label">Features Used</div>
    </div>
    """, unsafe_allow_html=True)

    c3.markdown("""
    <div class="metric-card">
        <div class="metric-value">RF</div>
        <div class="metric-label">Best Model</div>
    </div>
    """, unsafe_allow_html=True)

    rf_score = metrics["Random Forest"]["R2 Score"] if metrics else "N/A"
    c4.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{rf_score}</div>
        <div class="metric-label">R² Score</div>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("📌 Dataset Preview")
    st.dataframe(df.head())

    st.subheader("🌾 Top Crops in Dataset")
    crop_count = df["Crop"].value_counts().head(10).reset_index()
    crop_count.columns = ["Crop", "Count"]
    fig = px.bar(crop_count, x="Count", y="Crop", orientation="h", title="Top 10 Crops")
    st.plotly_chart(fig, use_container_width=True)


# ---------------- Yield Prediction ----------------
elif page == "🌱 Yield Prediction":
    st.markdown('<div class="main-title">🌱 Yield Prediction</div>', unsafe_allow_html=True)

    with st.container():
        col1, col2, col3 = st.columns(3)

        with col1:
            crop = st.selectbox("Crop", sorted(df["Crop"].unique()))
            season = st.selectbox("Season", sorted(df["Season"].unique()))
            state = st.selectbox("State", sorted(df["State"].unique()))
            area = st.number_input("Area", min_value=0.0, value=1000.0)

        with col2:
            rainfall = st.number_input("Annual Rainfall", min_value=0.0, value=1200.0)
            fertilizer = st.number_input("Fertilizer", min_value=0.0, value=50000.0)
            pesticide = st.number_input("Pesticide", min_value=0.0, value=1000.0)

        with col3:
            avg_temp = st.number_input("Average Temperature", min_value=0.0, value=25.0)
            max_temp = st.number_input("Maximum Temperature", min_value=0.0, value=35.0)
            min_temp = st.number_input("Minimum Temperature", min_value=0.0, value=18.0)
            nitrogen = st.number_input("Nitrogen", min_value=0.0, value=80.0)
            phosphorus = st.number_input("Phosphorus", min_value=0.0, value=50.0)
            potassium = st.number_input("Potassium", min_value=0.0, value=50.0)

    if st.button("🚀 Predict Yield"):
        values = [
            safe_encode(crop_encoder, crop),
            safe_encode(season_encoder, season),
            safe_encode(state_encoder, state),
            area,
            rainfall,
            fertilizer,
            pesticide,
            avg_temp,
            max_temp,
            min_temp,
            nitrogen,
            phosphorus,
            potassium
        ]

        result = predict_yield(model, scaler, values)
        soil_score = soil_health_score(nitrogen, phosphorus, potassium)
        category = get_yield_category(result)
        risk = weather_risk(rainfall, avg_temp, max_temp)

        r1, r2, r3, r4 = st.columns(4)

        r1.metric("Predicted Yield", f"{result:.3f}")
        r2.metric("Yield Category", category)
        r3.metric("Soil Score", f"{soil_score}/100")
        r4.metric("Weather Risk", risk)

        st.subheader("📊 Nutrient Balance")
        nutrient_df = pd.DataFrame({
            "Nutrient": ["Nitrogen", "Phosphorus", "Potassium"],
            "Value": [nitrogen, phosphorus, potassium]
        })
        fig = px.bar(nutrient_df, x="Nutrient", y="Value", title="Soil Nutrient Levels")
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("🤖 AI Farming Advice")
        for advice in fertilizer_advice(nitrogen, phosphorus, potassium):
            st.success(advice)


# ---------------- Fertilizer Advisor ----------------
elif page == "🧪 Fertilizer Advisor":
    st.markdown('<div class="main-title">🧪 Fertilizer Advisor</div>', unsafe_allow_html=True)

    n = st.slider("Nitrogen", 0, 200, 80)
    p = st.slider("Phosphorus", 0, 150, 50)
    k = st.slider("Potassium", 0, 150, 50)

    score = soil_health_score(n, p, k)

    st.metric("Soil Health Score", f"{score}/100")

    nutrient_df = pd.DataFrame({
        "Nutrient": ["Nitrogen", "Phosphorus", "Potassium"],
        "Value": [n, p, k]
    })

    fig = px.pie(nutrient_df, names="Nutrient", values="Value", title="NPK Distribution")
    st.plotly_chart(fig, use_container_width=True)

    for advice in fertilizer_advice(n, p, k):
        st.info(advice)


# ---------------- Analytics ----------------
elif page == "📊 Analytics":
    st.markdown('<div class="main-title">📊 Data Analytics</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        fig = px.scatter(
            df,
            x="Annual_Rainfall",
            y="Yield",
            color="Season",
            title="Rainfall vs Yield"
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.scatter(
            df,
            x="Fertilizer",
            y="Yield",
            color="Season",
            title="Fertilizer vs Yield"
        )
        st.plotly_chart(fig, use_container_width=True)

    fig = px.box(
        df,
        x="Season",
        y="Yield",
        title="Yield Distribution by Season"
    )
    st.plotly_chart(fig, use_container_width=True)

    yearly = df.groupby("Crop_Year")["Yield"].mean().reset_index()
    fig = px.line(
        yearly,
        x="Crop_Year",
        y="Yield",
        title="Average Yield Trend Over Years"
    )
    st.plotly_chart(fig, use_container_width=True)


# ---------------- Model Performance ----------------
elif page == "📈 Model Performance":
    st.markdown('<div class="main-title">📈 Model Performance</div>', unsafe_allow_html=True)

    metrics = load_metrics()

    if metrics:
        metrics_df = pd.DataFrame(metrics).T
        st.dataframe(metrics_df)

        r2_df = metrics_df.reset_index()
        r2_df.columns = ["Model", "MAE", "MSE", "RMSE", "R2 Score"]

        fig = px.bar(
            r2_df,
            x="Model",
            y="R2 Score",
            title="Model R² Score Comparison"
        )
        st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        if os.path.exists("loss.png"):
            st.image("loss.png", caption="ANN Loss Curve")

    with col2:
        if os.path.exists("mae.png"):
            st.image("mae.png", caption="ANN MAE Curve")


# ---------------- Feature Importance ----------------
elif page == "🔍 Feature Importance":
    st.markdown('<div class="main-title">🔍 Feature Importance</div>', unsafe_allow_html=True)

    if os.path.exists("feature_importance.csv"):
        fi = pd.read_csv("feature_importance.csv")

        fig = px.bar(
            fi,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Feature Importance for Yield Prediction"
        )
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(fi)
    else:
        st.warning("feature_importance.csv not found.")


# ---------------- About ----------------
elif page == "ℹ️ About":
    st.markdown('<div class="main-title">ℹ️ About AgriSense AI</div>', unsafe_allow_html=True)

    st.write("""
    AgriSense AI is an AI-powered Smart Agriculture Decision Support System.

    It predicts crop yield using crop, season, state, area, rainfall, fertilizer,
    pesticide, temperature, and soil nutrient data.

    The system compares ANN, SVR, Linear Regression, and Random Forest models.
    Random Forest is used as the final prediction model because it achieved the best R² score.
    """)

    st.success("""
    Resume Point:
    Developed an AI-powered crop yield prediction and farm advisory platform using
    Random Forest, ANN, Streamlit, and Plotly, achieving high prediction performance
    with interactive analytics, feature importance visualization, soil health scoring,
    and fertilizer advisory.
    """)