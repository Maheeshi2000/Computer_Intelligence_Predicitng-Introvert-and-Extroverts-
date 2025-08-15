import streamlit as st
import pandas as pd
import joblib

# ================================
# Load Models
# ================================
catboost_model = joblib.load(r"C:\Users\Dhupika Bandara\Desktop\ICBT_Project\models\catboost_tuned.pkl")
ensemble_model = joblib.load(r"C:\Users\Dhupika Bandara\Desktop\ICBT_Project\models\lgbm_cat_ensemble.pkl")

# ================================
# Dark Theme Configuration
# ================================
st.set_page_config(page_title="Personality Prediction App", page_icon="🧠", layout="centered")

st.markdown("""
    <style>
    .stApp { background-color: #121212; color: #f5f5f5; }
    .css-18e3th9 { padding-top: 2rem; }
    .stButton>button { background-color: #282828; color: #f5f5f5; border-radius: 8px; }
    .stButton>button:hover { background-color: #444; }
    </style>
""", unsafe_allow_html=True)

# ================================
# Title
# ================================
st.title("🧠 Personality Prediction")
st.markdown("Predict whether a person is **Introvert ** or **Extrovert ** based on their behavior.")

# ================================
# Input Fields
# ================================
st.header("🔧 Enter Features")

Time_spent_Alone = st.slider("Time Spent Alone (0-10)", 0, 10, 5, step=1)
Stage_fear_text = st.radio("Stage Fear", ["No", "Yes"])
Stage_fear = 1 if Stage_fear_text == "Yes" else 0

Social_event_attendance = st.slider("Social Event Attendance (0-10)", 0, 10, 5, step=1)
Going_outside = st.slider("Going Outside (0-10)", 0, 10, 5, step=1)

Drained_after_socializing_text = st.radio("Drained After Socializing", ["No", "Yes"])
Drained_after_socializing = 1 if Drained_after_socializing_text == "Yes" else 0

Friends_circle_size = st.slider("Friends Circle Size (0-15)", 0, 15, 5, step=1)
Post_frequency = st.slider("Post Frequency (0-10)", 0, 10, 5, step=1)

# Combine inputs into DataFrame
input_data = pd.DataFrame({
    "Time_spent_Alone": [Time_spent_Alone],
    "Stage_fear": [Stage_fear],
    "Social_event_attendance": [Social_event_attendance],
    "Going_outside": [Going_outside],
    "Drained_after_socializing": [Drained_after_socializing],
    "Friends_circle_size": [Friends_circle_size],
    "Post_frequency": [Post_frequency]
})

# ================================
# Model Selection
# ================================
model_choice = st.radio("Select Model", ["CatBoost", "Ensemble (LightGBM + CatBoost)"])

# ================================
# Predict Button
# ================================
if st.button("🔮 Predict"):
    if model_choice == "CatBoost":
        pred = catboost_model.predict(input_data)[0]
        proba = catboost_model.predict_proba(input_data)[0][int(pred)]
    else:
        pred = ensemble_model.predict(input_data)[0]
        proba = ensemble_model.predict_proba(input_data)[0][int(pred)]

    label = "Introvert" if pred == 1 else "Extrovert"
    st.subheader(f"Prediction: **{label}**")
    st.progress(int(proba * 100))
    st.caption(f"Confidence: {proba * 100:.2f}%")
