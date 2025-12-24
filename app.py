import streamlit as st
import pandas as pd
import joblib
import numpy as np

# 1. Load the model
model = joblib.load('mpg_model.pkl')

# 2. Page Title
st.set_page_config(page_title="Car MPG Predictor")
st.title(" Car Fuel Efficiency Predictor")
st.write("Adjust the sliders to see how they affect the car's MPG.")

# 3. User Inputs (The Features)
# Note: These must be in the EXACT order your model was trained on
cyl = st.selectbox("Cylinders", [3, 4, 5, 6, 8])
disp = st.slider("Displacement", 68.0, 455.0, 150.0)
hp = st.slider("Horsepower", 46.0, 230.0, 100.0)
wt = st.number_input("Weight (lbs)", 1500, 5000, 2800)
acc = st.slider("Acceleration (0-60mph)", 8.0, 25.0, 15.0)

# 4. Prediction Button
if st.button("Predict MPG"):
    # Convert inputs to a format the model understands
    features = np.array([[cyl, disp, hp, wt, acc]])
    prediction = model.predict(features)
    
    # Display result
    st.success(f"Estimated efficiency: **{prediction[0]:.2f} MPG**")
