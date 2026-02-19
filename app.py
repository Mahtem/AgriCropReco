import streamlit as st
import numpy as np
import joblib

# -------------------------------
# Load trained model
# -------------------------------
model = joblib.load("crop_recommender_model_constrained.pkl")

st.title("🌾 AI Crop Recommendation System")
st.write("Enter soil and environmental conditions:")

# -------------------------------
# User Inputs with validation
# -------------------------------
N = st.number_input("Nitrogen (N) [0-200]", min_value=0.0, max_value=200.0, value=50.0)
P = st.number_input("Phosphorus (P) [0-200]", min_value=0.0, max_value=200.0, value=50.0)
K = st.number_input("Potassium (K) [0-200]", min_value=0.0, max_value=200.0, value=50.0)
temperature = st.number_input("Temperature (°C) [0-50]", min_value=0.0, max_value=50.0, value=25.0)
humidity = st.slider("Humidity (%) [0-100]", 0.0, 100.0, 60.0)
ph = st.number_input("Soil pH [0-14]", min_value=0.0, max_value=14.0, value=6.5)
rainfall = st.number_input("Rainfall (mm) [0-500]", min_value=0.0, max_value=500.0, value=100.0)

# -------------------------------
# Validation check
# -------------------------------
validation_errors = []
if any([
    N < 0 or N > 200,
    P < 0 or P > 200,
    K < 0 or K > 200,
    temperature < 0 or temperature > 50,
    humidity < 0 or humidity > 100,
    ph < 0 or ph > 14,
    rainfall < 0 or rainfall > 500
]):
    st.error("⚠️ Please ensure all inputs are within realistic ranges.")
else:
    # -------------------------------
    # Prediction
    # -------------------------------
    if st.button("Recommend Crop"):
        input_data = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
        
        # Top 3 crops
        probabilities = model.predict_proba(input_data)[0]
        classes = model.classes_
        top_indices = np.argsort(probabilities)[::-1][:3]
        
        st.subheader("🌱 Top 3 Recommended Crops:")
        for i, idx in enumerate(top_indices, 1):
            crop = classes[idx]
            conf = probabilities[idx] * 100
            st.write(f"{i}. {crop} (Confidence: {conf:.2f}%)")
