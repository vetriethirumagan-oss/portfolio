import streamlit as st
import pickle
import numpy as np

# Load model
model = pickle.load(open("model.pkl", "rb"))

st.title("🎓 Student Performance Predictor")

attendance = st.slider("Attendance (%)", 0, 100, 80)
study_hours = st.slider("Study Hours Per Day", 0, 10, 3)
internal_marks = st.slider("Internal Marks", 0, 100, 70)

if st.button("Predict Score"):
    prediction = model.predict(
        np.array([[attendance, study_hours, internal_marks]])
    )

    st.success(
        f"Predicted Final Score: {prediction[0]:.2f}"
    )