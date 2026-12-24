https://lifespan-ai-gciv.onrender.com
# 🏥 LifeSpan AI — Healthcare Lifespan Prediction System

> An AI-powered healthcare application that predicts lifespan and provides personalized health insights based on vital signs, lifestyle data, and medical history.

---

## ✨ Features

- **AI-Driven Lifespan Prediction** — Machine learning model trained on health indicators to estimate expected lifespan.
- **Comprehensive Health Scoring** — Generates a 0–100 health score based on multiple input factors.
- **Risk Factor Analysis** — Identifies key risk factors and categorizes overall risk level (Low / Moderate / High / Critical).
- **Personalized Recommendations** — Delivers actionable health improvement suggestions tailored to each user's profile.
- **Prediction History** — Stores past predictions per session for comparison and tracking over time.
- **Dual Database Support** — Uses MySQL in production with automatic SQLite fallback for local development.
- **REST API** — Clean JSON API for integration with web, mobile, or third-party frontends.

---

## 🛠 Tech Stack

| Layer       | Technology                         |
|-------------|------------------------------------|
| Backend     | Python 3.8+, Flask                 |
| ML Model    | TensorFlow / Keras, scikit-learn   |
| Database    | MySQL (primary), SQLite (fallback) |
| Data        | NumPy, Pandas                      |
| API         | RESTful JSON over HTTP             |
| CORS        | Flask-CORS                         |

---

## 📋 Prerequisites

- **Python 3.8** or higher
- **pip** (Python package manager)
- **MySQL 8.0+** *(optional — SQLite is used automatically if MySQL is unavailable)*

---

## 🚀 Installation

### 1. Clone the Repository

```bash
git clone <repository-url>
cd healthcare-ai
```

### 2. Create a Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure MySQL *(Optional)*

If you have a MySQL server available, set the following environment variables:

```bash
export MYSQL_HOST=localhost
export MYSQL_USER=root
export MYSQL_PASSWORD=yourpassword
export MYSQL_DATABASE=healthcare_ai
```

On Windows (PowerShell):

```powershell
$env:MYSQL_HOST = "localhost"
$env:MYSQL_USER = "root"
$env:MYSQL_PASSWORD = "yourpassword"
$env:MYSQL_DATABASE = "healthcare_ai"
```

If MySQL is not configured, the application automatically falls back to a local SQLite database.

### 5. Run the Application

```bash
python app.py
```

The server starts at **http://localhost:5000**.

---

## 📖 Usage

1. Open your browser and navigate to `http://localhost:5000`.
2. Fill in the health assessment form with your personal information, vital signs, lifestyle habits, and medical history.
3. Submit the form to receive your predicted lifespan, health score, risk analysis, and personalized recommendations.
4. View your prediction history to track changes over time.

---

## 📡 API Documentation

All endpoints return JSON. The base URL is `http://localhost:5000`.

### `POST /api/predict`

Make a lifespan prediction.

**Request Body** (JSON):

```json
{
  "session_id": "uuid-string",
  "age": 35,
  "gender": "male",
  "height": 175.0,
  "weight": 78.0,
  "bmi": 25.5,
  "systolic_bp": 125,
  "diastolic_bp": 82,
  "cholesterol": 210.0,
  "blood_sugar": 95.0,
  "heart_rate": 72,
  "smoking_status": "never",
  "alcohol_consumption": "moderate",
  "exercise_hours": 4.5,
  "diet_quality": 7,
  "sleep_hours": 7.0,
  "stress_level": 4,
  "family_heart_disease": false,
  "family_cancer": false,
  "family_diabetes": true,
  "existing_conditions": ""
}
```

**Response** (`200 OK`):

```json
{
  "success": true,
  "prediction": {
    "id": 1,
    "predicted_lifespan": 82.4,
    "health_score": 74.2,
    "risk_level": "Moderate",
    "risk_factors": [
      "Slightly elevated BMI",
      "Family history of diabetes"
    ],
    "recommendations": [
      "Maintain a balanced diet to manage BMI",
      "Monitor blood sugar levels regularly",
      "Continue regular exercise routine"
    ]
  }
}
```

**Error Response** (`400 Bad Request`):

```json
{
  "success": false,
  "error": "Missing field: age"
}
```

---

### `GET /api/history?session_id=<uuid>`

Retrieve prediction history for a session.

**Query Parameters**:

| Parameter    | Type   | Required | Description              |
|--------------|--------|----------|--------------------------|
| `session_id` | string | Yes      | UUID of the user session  |

**Response** (`200 OK`):

```json
{
  "success": true,
  "predictions": [
    {
      "id": 2,
      "session_id": "abc-123",
      "created_at": "2026-07-05T10:30:00",
      "predicted_lifespan": 82.4,
      "health_score": 74.2,
      "risk_level": "Moderate",
      "..."
    }
  ]
}
```

---

### `GET /api/history/<prediction_id>`

Retrieve a single prediction by its ID.

**Response** (`200 OK`):

```json
{
  "success": true,
  "prediction": { "..." }
}
```

**Response** (`404 Not Found`):

```json
{
  "success": false,
  "error": "Not found"
}
```

---

### `DELETE /api/history/<prediction_id>`

Delete a prediction record.

**Response** (`200 OK`):

```json
{
  "success": true
}
```

---

## 📁 Project Structure

```
healthcare-ai/
├── app.py                  # Flask application & API endpoints
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
├── database/
│   ├── __init__.py         # Database package
│   ├── schema.sql          # MySQL schema definition
│   └── db_manager.py       # Database manager (MySQL + SQLite)
├── model/
│   ├── __init__.py         # Model package
│   └── predictor.py        # ML prediction engine
├── static/                 # CSS, JS, and assets
│   ├── css/
│   └── js/
└── templates/
    └── index.html          # Frontend UI
```

---

## 🧠 How the Model Works

The prediction engine uses a multi-layer neural network built with TensorFlow/Keras:

1. **Input Processing** — User-submitted health data (age, BMI, blood pressure, lifestyle metrics, etc.) is normalized and encoded.
2. **Feature Engineering** — Derived features such as BMI category, blood pressure classification, and composite lifestyle scores are computed.
3. **Neural Network** — A dense neural network with dropout regularization processes the features to produce three outputs:
   - **Predicted Lifespan** (years)
   - **Health Score** (0–100)
   - **Risk Level** (Low / Moderate / High / Critical)
4. **Risk Analysis** — Rule-based analysis identifies specific risk factors from the input data.
5. **Recommendations** — Personalized health improvement suggestions are generated based on identified risk factors and current health metrics.

---

## ⚠️ Disclaimer

> **This application is for educational and demonstration purposes only.**
>
> LifeSpan AI does **not** provide medical advice, diagnosis, or treatment. The predictions generated by this system are based on statistical models and should **never** be used as a substitute for professional medical consultation.
>
> Always consult a qualified healthcare provider for any health-related decisions.

---

## 📄 License

This project is licensed under the **MIT License**.

```
MIT License

Copyright (c) 2026 LifeSpan AI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

