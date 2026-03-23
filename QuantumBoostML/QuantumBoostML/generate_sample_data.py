"""
Generate a realistic sample healthcare dataset for testing QuantumBoostML.
Run: python generate_sample_data.py
"""
import pandas as pd
import numpy as np
import os

np.random.seed(42)
N = 1000

def generate_dataset(n=N):
    ages = np.random.randint(20, 85, n)
    bmis = np.random.normal(27, 6, n).clip(15, 50)
    bps = np.random.normal(125, 20, n).clip(80, 200)
    glucose = np.random.normal(110, 30, n).clip(60, 300)
    cholesterol = np.random.normal(200, 40, n).clip(100, 400)
    hba1c = np.random.normal(6.0, 1.5, n).clip(4, 12)
    smoking = np.random.choice(['Yes', 'No', 'Former'], n, p=[0.25, 0.55, 0.20])
    exercise = np.random.choice(['None', 'Light', 'Moderate', 'Heavy'], n, p=[0.30, 0.35, 0.25, 0.10])
    family_history = np.random.choice(['Yes', 'No'], n, p=[0.35, 0.65])
    gender = np.random.choice(['Male', 'Female'], n)

    # Compute risk score
    risk_score = (
        (ages > 50).astype(int) * 1.5 +
        (bmis > 30).astype(int) * 1.2 +
        (bps > 140).astype(int) * 1.5 +
        (glucose > 125).astype(int) * 2.0 +
        (cholesterol > 240).astype(int) * 1.0 +
        (hba1c > 6.5).astype(int) * 2.5 +
        (smoking == 'Yes').astype(int) * 1.2 +
        (exercise == 'None').astype(int) * 0.8 +
        (family_history == 'Yes').astype(int) * 1.0
    ) + np.random.normal(0, 0.5, n)

    risk_level = pd.cut(risk_score, bins=[-np.inf, 2, 5, np.inf],
                        labels=['Low', 'Medium', 'High'])

    # Introduce ~8% missing values in some columns
    for col_arr in [bmis, bps, glucose, cholesterol]:
        mask = np.random.random(n) < 0.08
        col_arr[mask] = np.nan

    df = pd.DataFrame({
        'Patient_ID': [f'P{str(i+1).zfill(4)}' for i in range(n)],
        'Age': ages,
        'Gender': gender,
        'BMI': np.round(bmis, 1),
        'BloodPressure': np.round(bps, 0),
        'Glucose': np.round(glucose, 1),
        'Cholesterol': np.round(cholesterol, 1),
        'HbA1c': np.round(hba1c, 2),
        'Smoking': smoking,
        'ExerciseLevel': exercise,
        'FamilyHistory': family_history,
        'Risk': risk_level,
    })

    # Add ~2% duplicate rows
    dup_idx = np.random.choice(n, int(n * 0.02), replace=False)
    dups = df.iloc[dup_idx].copy()
    df = pd.concat([df, dups], ignore_index=True)

    return df


if __name__ == '__main__':
    out_path = os.path.join(os.path.dirname(__file__), 'sample_healthcare_data.csv')
    df = generate_dataset(1000)
    df.to_csv(out_path, index=False)
    print(f"✓ Sample dataset saved: {out_path}")
    print(f"  Rows: {len(df)} | Columns: {len(df.columns)}")
    print(f"  Risk distribution:\n{df['Risk'].value_counts().to_string()}")
    print(f"\nUse this file to test QuantumBoostML!")
