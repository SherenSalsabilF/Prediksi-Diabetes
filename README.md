# 🏥 Diabetes Prediction API

Aplikasi prediksi diabetes berbasis Machine Learning yang dibangun menggunakan FastAPI dan dideploy menggunakan Docker. Dilengkapi dengan Web Dashboard interaktif menggunakan Streamlit.

## 📌 Deskripsi

Aplikasi ini menerima data kesehatan pasien (seperti kadar glukosa, BMI, usia, dll) dan memprediksi apakah pasien tersebut berisiko diabetes atau tidak, menggunakan model **Random Forest Classifier** yang dilatih menggunakan **Pima Indians Diabetes Dataset**.

## 🛠️ Tech Stack

- **Python 3.13**
- **FastAPI** — Framework API
- **Scikit-Learn** — Machine Learning
- **SQLite** — Database log prediksi
- **Streamlit** — Web Dashboard
- **Docker** — Containerization

## 🚀 Cara Menjalankan

### 1. Clone Repository
```bash
git clone https://github.com/username/diabetes-prediction-api.git
cd diabetes-prediction-api
```

### 2. Jalankan dengan Docker
```bash
# Build image
docker build -t diabetes-api .

# Jalankan container
docker run -d -p 8000:8000 --name diabetes-container diabetes-api
```

### 3. Jalankan Web Dashboard
```bash
pip install streamlit requests
python -m streamlit run dashboard.py
```

## 🔗 Akses Aplikasi

| Layanan | URL |
|---------|-----|
| API Root | http://localhost:8000 |
| Swagger UI | http://localhost:8000/docs |
| Dashboard | http://localhost:8501 |

## 📊 Endpoint API

### POST /predict
Menerima data pasien dan mengembalikan hasil prediksi.

**Request Body:**
```json
{
  "Pregnancies": 2,
  "Glucose": 138,
  "BloodPressure": 62,
  "SkinThickness": 35,
  "Insulin": 0,
  "BMI": 33.6,
  "DiabetesPedigreeFunction": 0.627,
  "Age": 47
}
```

**Response:**
```json
{
  "prediction": 1,
  "label": "Diabetes",
  "probability_diabetes": 0.76
}
```

### GET /history
Mengembalikan 20 prediksi terakhir yang tersimpan di database.

## 📈 Performa Model

- **Algoritma:** Random Forest Classifier
- **Akurasi:** ~72%
- **Dataset:** Pima Indians Diabetes Dataset