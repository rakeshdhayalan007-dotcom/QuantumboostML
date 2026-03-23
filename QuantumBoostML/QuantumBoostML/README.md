# QuantumBoostML – AI-Based Healthcare Data Cleaning & Patient Risk Prediction

## Overview

QuantumBoostML is a full-stack healthcare AI system for hospital administrators to:
- Upload and inspect large patient datasets (CSV/Excel)
- Clean and preprocess data with vectorized operations
- Store cleaned data in SQLite with indexed patient lookup
- Train ML models (Random Forest + XGBoost/GBM) with a custom Quantum-Inspired Optimizer
- Generate AI-powered risk predictions with explanations
- Visualize data with interactive charts
- Download professional PDF reports

---

## Quick Start

### 1. Install Dependencies

```bash
pip install flask werkzeug pandas numpy scikit-learn reportlab matplotlib seaborn openpyxl Pillow
# Optional (for XGBoost support):
pip install xgboost
```

### 2. Run the Application

```bash
python app.py
```

Then open: **http://127.0.0.1:5000**

### 3. Login Credentials

| Username | Password   |
|----------|-----------|
| admin    | admin123  |
| doctor   | doctor123 |

---

## Generate Sample Dataset

```bash
python generate_sample_data.py
```

This creates `sample_healthcare_data.csv` with 1,000 realistic patient records including:
- Patient_ID, Age, Gender, BMI, BloodPressure, Glucose, Cholesterol, HbA1c
- Smoking, ExerciseLevel, FamilyHistory
- Risk label: Low / Medium / High

---

## Workflow

```
Login → Upload CSV → Inspect → Clean → Train (QuantumBoost) → Predict → Report
```

1. **Login** at `/login` with admin credentials
2. **Upload** your CSV or Excel file at `/upload`
3. **Inspect** data summary (rows, columns, missing values) at `/inspect`
4. **Clean** data with toggle options at `/clean`
5. **Train** model with QuantumBoost optimizer at `/train`
6. **Predict** by entering a Patient ID at `/predict`
7. **Visualize** charts at `/visualize`
8. **Download** PDF report at `/report`

---

## Project Structure

```
QuantumBoostML/
├── app.py                    # Main Flask application
├── requirements.txt
├── generate_sample_data.py   # Sample dataset generator
├── optimizer/
│   └── quantum_boost.py      # Quantum-Inspired Optimizer
├── models/
│   └── ml_model.py           # Random Forest + XGBoost/GBM training
├── utils/
│   ├── data_utils.py         # Cleaning, DB operations, patient lookup
│   ├── report_utils.py       # PDF report generation (ReportLab)
│   └── chart_utils.py        # Chart generation (Matplotlib/Seaborn)
├── templates/                # HTML templates (Jinja2)
│   ├── base.html
│   ├── login.html
│   ├── dashboard.html
│   ├── upload.html
│   ├── inspect.html
│   ├── clean.html
│   ├── train.html
│   ├── predict.html
│   ├── visualize.html
│   └── report.html
├── static/                   # CSS, JS, chart images
├── database/                 # SQLite DB + metadata
└── reports/                  # Generated PDF reports
```

---

## QuantumBoost Optimizer

The custom optimizer uses quantum-inspired techniques:
- **Quantum Tunneling**: probabilistic escape from local optima
- **Superposition Sampling**: simultaneous exploration of multiple parameter sets
- **Wave Collapse**: convergence to optimal configuration
- **Temperature Decay**: annealing schedule for controlled exploration

---

## Security

- Passwords hashed with Werkzeug (PBKDF2-SHA256)
- Input validation on all forms
- File type and size validation
- SQL injection prevention via parameterized queries
- Secure session handling

---

## Notes

- XGBoost is optional; the system falls back to GradientBoostingClassifier if not installed
- All data processing uses vectorized Pandas operations (no Python loops)
- Database uses SQLite with indexed Patient_ID for fast lookup
- Charts are generated server-side and embedded as base64 images
