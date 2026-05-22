import streamlit as st
import pickle
import numpy as np
import os
import subprocess


if not os.path.exists('diabetes_model.pkl'):
    subprocess.run(['python', 'train.py'])

# ─────────────────────────────────────────
# Load model and scaler
# ─────────────────────────────────────────
model  = pickle.load(open('classifier.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

# ─────────────────────────────────────────
# Page config
# ─────────────────────────────────────────
st.set_page_config(
    page_title = "Diabetes Prediction App",
    page_icon  = "🩺",
    layout     = "centered"
)

# ─────────────────────────────────────────
# Title
# ─────────────────────────────────────────
st.title("🩺 Diabetes Risk Prediction")
st.markdown("Fill in the patient details below and click **Predict** to check diabetes risk.")
st.divider()

# ─────────────────────────────────────────
# Input Section — Two Columns
# ─────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    age                 = st.number_input("Age",                min_value=1,    max_value=100,  value=30)
    bmi                 = st.number_input("BMI",                min_value=10.0, max_value=70.0, value=25.0, step=0.1)
    HbA1c_level         = st.number_input("HbA1c Level",        min_value=3.0,  max_value=15.0, value=5.0,  step=0.1)
    blood_glucose_level = st.number_input("Blood Glucose Level",min_value=50,   max_value=300,  value=100)

with col2:
    gender          = st.selectbox("Gender",          ["Male", "Female", "Other"])
    hypertension    = st.selectbox("Hypertension",    ["No", "Yes"])
    heart_disease   = st.selectbox("Heart Disease",   ["No", "Yes"])
    smoking_history = st.selectbox("Smoking History", [
        "No Info", "never", "current",
        "former", "ever", "not current"
    ])

st.divider()

# ─────────────────────────────────────────
# Encode Inputs
# ─────────────────────────────────────────

# Binary encoding
hypertension_val  = 1 if hypertension  == "Yes" else 0
heart_disease_val = 1 if heart_disease == "Yes" else 0

# Gender one-hot encoding
gender_Female = 1 if gender == "Female" else 0
gender_Male   = 1 if gender == "Male"   else 0
gender_Other  = 1 if gender == "Other"  else 0

# Smoking one-hot encoding
smoking_No_Info     = 1 if smoking_history == "No Info"     else 0
smoking_current     = 1 if smoking_history == "current"     else 0
smoking_ever        = 1 if smoking_history == "ever"        else 0
smoking_former      = 1 if smoking_history == "former"      else 0
smoking_never       = 1 if smoking_history == "never"       else 0
smoking_not_current = 1 if smoking_history == "not current" else 0

# ─────────────────────────────────────────
# Predict Button
# ─────────────────────────────────────────
if st.button("🔍 Predict Diabetes Risk", use_container_width=True):

    # Scale only the 4 numerical columns (same as training!)
    scaled    = scaler.transform([[age, bmi, HbA1c_level, blood_glucose_level]])
    age_s     = scaled[0][0]
    bmi_s     = scaled[0][1]
    HbA1c_s   = scaled[0][2]
    glucose_s = scaled[0][3]

    # Build input array — EXACT same column order as X_train!
    # ['age', 'hypertension', 'heart_disease', 'bmi', 'HbA1c_level',
    #  'blood_glucose_level', 'gender_Female', 'gender_Male', 'gender_Other',
    #  'smoking_history_No Info', 'smoking_history_current', 'smoking_history_ever',
    #  'smoking_history_former', 'smoking_history_never', 'smoking_history_not current']

    input_data = np.array([[
        age_s,
        hypertension_val,
        heart_disease_val,
        bmi_s,
        HbA1c_s,
        glucose_s,
        gender_Female,
        gender_Male,
        gender_Other,
        smoking_No_Info,
        smoking_current,
        smoking_ever,
        smoking_former,
        smoking_never,
        smoking_not_current
    ]])

    # Predict
    prediction  = model.predict(input_data)
    probability = model.predict_proba(input_data)
    confidence  = probability[0][prediction[0]] * 100

    # ─────────────────────────────────────
    # Show Result
    # ─────────────────────────────────────
    st.divider()
    if prediction[0] == 1:
        st.error(f"🚨 High Risk of Diabetes detected!")
        st.metric(label="Confidence", value=f"{confidence:.1f}%")
        st.warning("⚠️ Please consult a doctor immediately for further evaluation.")
    else:
        st.success(f"✅ Low Risk of Diabetes!")
        st.metric(label="Confidence", value=f"{confidence:.1f}%")
        st.info("💪 Keep maintaining a healthy lifestyle!")