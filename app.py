import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os

st.set_page_config(page_title="Heart Disease AI System", page_icon="❤️", layout="wide")

st.title("❤️ Heart Disease Detection System")
st.markdown("AI-powered ML + Rule-Based Prediction")
st.markdown("---")


# ---------------- Load Models ----------------
@st.cache_resource
def load_models():
    model = joblib.load("models/model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    features = joblib.load("models/feature_names.pkl")
    return model, scaler, features

try:
    model, scaler, feature_names = load_models()
    loaded = True
except:
    st.error("❌ Model files missing!")
    loaded = False


# ---------------- Rule System ----------------
def rule_system(age, chol, bp, hr, oldpeak, sex, fbs, exang, cp, ca):
    score = 0
    if age > 50 and chol > 240: score += 1
    if bp > 140: score += 1
    if exang == 1: score += 1
    if oldpeak > 2: score += 1
    if fbs == 1: score += 1
    if cp == 0: score += 1
    if ca >= 2: score += 1
    if hr < 120: score += 1
    return (1 if score >= 3 else 0), score


# ---------------- Inputs ----------------
st.sidebar.header("Patient Data")

age = st.sidebar.slider("Age", 20, 80, 50)
sex = st.sidebar.selectbox("Sex", [1,0])

cp = st.sidebar.selectbox("Chest Pain", [0,1,2,3])
bp = st.sidebar.slider("Blood Pressure", 80, 200, 120)
chol = st.sidebar.slider("Cholesterol", 100, 600, 200)

fbs = st.sidebar.selectbox("FBS", [0,1])
hr = st.sidebar.slider("Max Heart Rate", 60, 220, 150)
exang = st.sidebar.selectbox("Exercise Angina", [0,1])

oldpeak = st.sidebar.slider("Oldpeak", 0.0, 6.0, 1.0)
ca = st.sidebar.slider("Vessels", 0, 4, 0)

predict = st.sidebar.button("🔍 Predict")


# ---------------- Prediction ----------------
if predict and loaded:

    data = {
        "age": age,
        "sex": sex,
        "trestbps": bp,
        "chol": chol,
        "fbs": fbs,
        "thalach": hr,
        "exang": exang,
        "oldpeak": oldpeak,
        "ca": ca,

        "cp_1": int(cp==1),
        "cp_2": int(cp==2),
        "cp_3": int(cp==3),
    }

    df = pd.DataFrame([data])

    num_cols = ["age","trestbps","chol","thalach","oldpeak"]
    df[num_cols] = scaler.transform(df[num_cols])

    for col in feature_names:
        if col not in df.columns:
            df[col] = 0

    df = df[feature_names]

    ml = model.predict(df)[0]
    prob = model.predict_proba(df)[0]

    rb, score = rule_system(age, chol, bp, hr, oldpeak, sex, fbs, exang, cp, ca)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🤖 ML Model")
        st.metric("Risk Probability", f"{prob[1]*100:.2f}%")
        st.success("HIGH RISK" if ml else "LOW RISK")

    with col2:
        st.subheader("📋 Rule System")
        st.metric("Score", f"{score}/8")
        st.success("HIGH RISK" if rb else "LOW RISK")


    st.markdown("---")

    st.subheader("📊 Patient Summary")

    st.dataframe(pd.DataFrame({
        "Feature":["Age","Sex","BP","Chol","HR","Oldpeak","CA"],
        "Value":[age,sex,bp,chol,hr,oldpeak,ca]
    }))

else:
    st.info("👈 Enter data and click Predict")