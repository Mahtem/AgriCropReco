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

# Nitrogen, Phosphorus, Potassium
N = st.number_input("Nitrogen (N) [0-200]", min_value=0.0, max_value=200.0, value=50.0)
P = st.number_input("Phosphorus (P) [0-200]", min_value=0.0, max_value=200.0, value=50.0)
K = st.number_input("Potassium (K) [0-200]", min_value=0.0, max_value=200.0, value=50.0)

# Temperature (°C)
temperature = st.number_input("Temperature (°C) [0-50]", min_value=0.0, max_value=50.0, value=25.0)

# Humidity (%)
humidity = st.slider("Humidity (%) [0-100]", 0.0, 100.0, 60.0)

# Soil pH
ph = st.number_input("Soil pH [0-14]", min_value=0.0, max_value=14.0, value=6.5)

# Rainfall (mm)
rainfall = st.number_input("Rainfall (mm) [0-500]", min_value=0.0, max_value=500.0, value=100.0)

# -------------------------------
# Validation Checks
# -------------------------------
validation_errors = []

if N < 0 or N > 200:
    validation_errors.append("Nitrogen must be between 0 and 200.")
if P < 0 or P > 200:
    validation_errors.append("Phosphorus must be between 0 and 200.")
if K < 0 or K > 200:
    validation_errors.append("Potassium must be between 0 and 200.")
if temperature < 0 or temperature > 50:
    validation_errors.append("Temperature must be between 0°C and 50°C.")
if humidity < 0 or humidity > 100:
    validation_errors.append("Humidity must be between 0% and 100%.")
if ph < 0 or ph > 14:
    validation_errors.append("Soil pH must be between 0 and 14.")
if rainfall < 0 or rainfall > 500:
    validation_errors.append("Rainfall must be between 0 mm and 500 mm.")

# Display errors if any
if validation_errors:
    st.error("⚠️ Please fix the following input errors before prediction:")
    for err in validation_errors:
        st.write("- " + err)
else:
    # -------------------------------
    # Prediction
    # -------------------------------
    if st.button("Recommend Crop"):
        input_data = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
        
        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)
        confidence = np.max(probabilities) * 100

        st.success(f"🌱 Recommended Crop: {prediction}")
        st.info(f"Confidence: {confidence:.2f}%")
