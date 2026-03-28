import streamlit as st
import joblib
import os
import pandas as pd


# SAFE PATH HANDLING

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'model.pkl')


# LOAD MODEL SAFELY

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error("Model file not found. Please run training first.")
        st.stop()
    return joblib.load(MODEL_PATH)

model = load_model()


# UI SETTINGS

st.set_page_config(page_title="Heart Disease Predictor", layout="centered")

st.title("Heart Disease Prediction App")
st.write("Enter patient details to predict risk.")


# INPUTS

age = st.number_input("Age", 20, 100, 50)
sex = st.selectbox("Sex", [0, 1])
chest_pain_type = st.selectbox("Chest Pain Type", [0, 1, 2, 3])
bp = st.number_input("Resting Blood Pressure", 80, 200, 120)
cholesterol = st.number_input("Cholesterol", 100, 600, 200)
fbs_over_120 = st.selectbox("Fasting Blood Sugar > 120", [0, 1])
ekg_results = st.selectbox("Resting ECG", [0, 1, 2])
max_hr = st.number_input("Max Heart Rate", 60, 220, 150)
exercise_angina = st.selectbox("Exercise Induced Angina", [0, 1])
st_depression = st.number_input("ST Depression", 0.0, 10.0, 1.0)
slope_st = st.selectbox("Slope of ST", [0, 1, 2])
num_vessels = st.selectbox("Number of Vessels", [0, 1, 2, 3])
thallium = st.selectbox("Thallium", [0, 1, 2, 3])


# PREDICTION

if st.button("Predict"):

    try:
        input_data = pd.DataFrame([[ 
            age, sex, chest_pain_type, bp, cholesterol,
            fbs_over_120, ekg_results, max_hr,
            exercise_angina, st_depression,
            slope_st, num_vessels, thallium
        ]], columns=[
            'age', 'sex', 'chest_pain_type', 'bp', 'cholesterol',
            'fbs_over_120', 'ekg_results', 'max_hr',
            'exercise_angina', 'st_depression',
            'slope_st', 'num_vessels', 'thallium'
        ])

        prediction = model.predict(input_data)[0]

        # OUTPUT
        if prediction == 1:
            st.error("High Risk of Heart Disease")
        else:
            st.success("Low Risk of Heart Disease")

    except Exception as e:
        st.error(f"Prediction Error: {e}")