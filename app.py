from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
import sqlite3
from datetime import datetime

# Load model
model = joblib.load("model/diabetes_model.pkl")

# Inisialisasi FastAPI
app = FastAPI(title="Diabetes Prediction API", version="1.0.0")

# Setup database SQLite
def init_db():
    conn = sqlite3.connect("predictions.db")
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS prediction_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            pregnancies REAL,
            glucose REAL,
            blood_pressure REAL,
            skin_thickness REAL,
            insulin REAL,
            bmi REAL,
            diabetes_pedigree REAL,
            age REAL,
            prediction INTEGER,
            prediction_label TEXT,
            timestamp TEXT
        )
    """)
    conn.commit()
    conn.close()

init_db()

# Schema input
class DiabetesInput(BaseModel):
    Pregnancies: float
    Glucose: float
    BloodPressure: float
    SkinThickness: float
    Insulin: float
    BMI: float
    DiabetesPedigreeFunction: float
    Age: float

# Endpoint root
@app.get("/")
def root():
    return {"message": "Diabetes Prediction API is running!"}

# Endpoint prediksi
@app.post("/predict")
def predict(data: DiabetesInput):
    # Siapkan input untuk model
    input_data = np.array([[
        data.Pregnancies, data.Glucose, data.BloodPressure,
        data.SkinThickness, data.Insulin, data.BMI,
        data.DiabetesPedigreeFunction, data.Age
    ]])

    # Prediksi
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]
    label = "Diabetes" if prediction == 1 else "Tidak Diabetes"

    # Simpan ke database
    conn = sqlite3.connect("predictions.db")
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO prediction_log (
            pregnancies, glucose, blood_pressure, skin_thickness,
            insulin, bmi, diabetes_pedigree, age,
            prediction, prediction_label, timestamp
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        data.Pregnancies, data.Glucose, data.BloodPressure,
        data.SkinThickness, data.Insulin, data.BMI,
        data.DiabetesPedigreeFunction, data.Age,
        int(prediction), label, datetime.now().isoformat()
    ))
    conn.commit()
    conn.close()

    return {
        "prediction": int(prediction),
        "label": label,
        "probability_diabetes": round(float(probability), 4)
    }

@app.get("/history")
def history():
    conn = sqlite3.connect("predictions.db")
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM prediction_log ORDER BY id DESC LIMIT 20")
    rows = cursor.fetchall()
    conn.close()

    columns = [
        "id", "pregnancies", "glucose", "blood_pressure", "skin_thickness",
        "insulin", "bmi", "diabetes_pedigree", "age",
        "prediction", "prediction_label", "timestamp"
    ]
    return [dict(zip(columns, row)) for row in rows]