import streamlit as st
import requests
import pandas as pd

st.set_page_config(page_title="Diabetes Prediction", page_icon="🏥", layout="centered")

st.title("🏥 Diabetes Prediction Dashboard")
st.markdown("Masukkan data pasien untuk memprediksi risiko diabetes.")

# Form input
st.subheader("📋 Data Pasien")

col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1)
    glucose = st.number_input("Glucose", min_value=0, max_value=300, value=100)
    blood_pressure = st.number_input("Blood Pressure", min_value=0, max_value=200, value=70)
    skin_thickness = st.number_input("Skin Thickness", min_value=0, max_value=100, value=20)

with col2:
    insulin = st.number_input("Insulin", min_value=0, max_value=900, value=0)
    bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0)
    dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5)
    age = st.number_input("Age", min_value=1, max_value=120, value=30)

# Tombol prediksi
if st.button("🔍 Prediksi Sekarang", use_container_width=True):
    payload = {
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "SkinThickness": skin_thickness,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": dpf,
        "Age": age
    }

    try:
        response = requests.post("http://localhost:8000/predict", json=payload)
        result = response.json()

        st.subheader("📊 Hasil Prediksi")

        if result["prediction"] == 1:
            st.error(f"⚠️ **{result['label']}**")
        else:
            st.success(f"✅ **{result['label']}**")

        st.metric("Probabilitas Diabetes", f"{result['probability_diabetes'] * 100:.1f}%")

    except Exception as e:
        st.error(f"Gagal konek ke API: {e}. Pastikan API sedang berjalan.")

# Tabel history
st.subheader("📜 History Prediksi")

try:
    history = requests.get("http://localhost:8000/history").json()
    if history:
        df = pd.DataFrame(history)
        st.dataframe(df, use_container_width=True)
    else:
        st.info("Belum ada history prediksi.")
except:
    st.warning("Tidak bisa mengambil history. Pastikan API berjalan.")