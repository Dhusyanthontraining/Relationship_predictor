import streamlit as st
import pandas as pd
import joblib

# Load the dumped model and country list
model = joblib.load(r"C:\Users\admin\Desktop\ML\ML_models_deployment\relationship_predictor\relationship_predictor.pkl")
top_countries = joblib.load(r"C:\Users\admin\Desktop\ML\ML_models_deployment\relationship_predictor\top_countries.pkl")

st.title("Social Media Relationship Predictor")
st.write("Enter details to predict relationship status based on social media habits.")

# User Inputs
age = st.number_input("Age", 15, 60, 20)
gender = st.selectbox("Gender", ["Male", "Female", "Non-binary"])
academic_level = st.selectbox("Academic Level", ["Undergraduate", "Graduate", "High School"])
country = st.text_input("Country (e.g., India, USA, France)")
platform = st.selectbox("Top Platform", ["Instagram", "TikTok", "Facebook", "Twitter", "YouTube"])
hours = st.slider("Daily Social Media Usage (Hours)", 0, 24, 4)
sleep = st.slider("Sleep Hours", 0, 12, 7)
performance = st.selectbox("Affects Academic Performance?", ["Yes", "No"])
mental_health = st.slider("Mental Health Score (1-10)", 1, 10, 5)
conflicts = st.slider("Conflicts over Social Media (1-10)", 1, 10, 2)
addiction = st.slider("Addiction Score (1-10)", 1, 10, 3)

if st.button("Predict Status"):
    # Group country if not in top 15
    country_input = country if country in top_countries else "Other"
    
    # Create DataFrame for the model
    input_df = pd.DataFrame([{
        "age": age,
        "gender": gender,
        "academic_level": academic_level,
        "country": country_input,
        "avg_daily_hours_in_social_media": hours,
        "most_used_social_media_platform": platform,
        "affects_academic_performance": performance,
        "sleep_hours_per_night": sleep,
        "mental_health_score": mental_health,
        "conflicts_over_social_media": conflicts,
        "addicted_score": addiction
    }])
    
    # Predict
    prediction = model.predict(input_df)[0]
    
    st.header(f"The predicted status is: {prediction}")