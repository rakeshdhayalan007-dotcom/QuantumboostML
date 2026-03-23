"""
Data Cleaning & Preprocessing Utilities
All operations use vectorized Pandas – no Python loops for performance.
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
import sqlite3
import os
import json


# ─── DATABASE SETUP ──────────────────────────────────────────────────────────

DB_PATH = os.path.join(os.path.dirname(__file__), '..', 'database', 'patients.db')


def get_db_connection():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


# ─── FAST DATA INSPECTION ─────────────────────────────────────────────────────

def inspect_dataframe(df, sample_size=1000):
    """Fast inspection using first N rows sample."""
    sample = df.head(sample_size)
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)

    columns_info = []
    for col in df.columns:
        columns_info.append({
            'name': col,
            'dtype': str(df[col].dtype),
            'missing': int(missing[col]),
            'missing_pct': float(missing_pct[col]),
            'unique': int(df[col].nunique()),
        })

    return {
        'total_rows': len(df),
        'total_cols': len(df.columns),
        'total_missing': int(missing.sum()),
        'duplicate_rows': int(df.duplicated().sum()),
        'columns_info': columns_info,
        'preview': sample.head(10).to_dict(orient='records'),
        'column_names': list(df.columns),
    }


# ─── DATA CLEANING ────────────────────────────────────────────────────────────

def clean_dataframe(df, options=None):
    """
    Full cleaning pipeline – all vectorized.
    options: dict with keys: remove_duplicates, fill_method, normalize, encode
    """
    if options is None:
        options = {}

    report = []
    original_rows = len(df)

    # 1. Remove duplicates
    if options.get('remove_duplicates', True):
        before = len(df)
        df = df.drop_duplicates()
        removed = before - len(df)
        if removed:
            report.append(f"Removed {removed} duplicate rows.")

    # 2. Drop columns that are >90% missing
    high_missing = df.columns[df.isnull().mean() > 0.9]
    if len(high_missing):
        df = df.drop(columns=high_missing)
        report.append(f"Dropped {len(high_missing)} high-missing columns: {list(high_missing)}")

    # 3. Separate numeric and categorical
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

    # 4. Fill missing values (vectorized)
    fill_method = options.get('fill_method', 'mean')
    if numeric_cols:
        if fill_method == 'mean':
            df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
        elif fill_method == 'median':
            df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
        elif fill_method == 'interpolate':
            df[numeric_cols] = df[numeric_cols].interpolate(method='linear', limit_direction='both')
            df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
        report.append(f"Filled numeric missing values using '{fill_method}'.")

    if cat_cols:
        df[cat_cols] = df[cat_cols].fillna(df[cat_cols].mode().iloc[0] if len(df) > 0 else 'Unknown')
        report.append(f"Filled categorical missing values with mode.")

    # 5. Encode categoricals
    if options.get('encode', True) and cat_cols:
        le = LabelEncoder()
        for col in cat_cols:
            try:
                df[col] = le.fit_transform(df[col].astype(str))
            except Exception:
                pass
        report.append(f"Label-encoded {len(cat_cols)} categorical columns.")

    # 6. Normalize numeric data
    if options.get('normalize', True) and numeric_cols:
        # Don't normalize ID-like columns
        skip_cols = [c for c in numeric_cols if 'id' in c.lower() or 'ID' in c]
        norm_cols = [c for c in numeric_cols if c not in skip_cols]
        if norm_cols:
            scaler = MinMaxScaler()
            df[norm_cols] = scaler.fit_transform(df[norm_cols])
            report.append(f"Min-Max normalized {len(norm_cols)} numeric columns.")

    # 7. Final dtype safety
    df = df.infer_objects()

    report.append(f"Cleaning complete. {original_rows} → {len(df)} rows.")
    return df, report


# ─── DATABASE STORAGE ─────────────────────────────────────────────────────────

def store_to_database(df, table_name='patients'):
    """Store cleaned DataFrame to SQLite with Patient_ID index."""
    conn = get_db_connection()
    try:
        # Store data
        df.to_sql(table_name, conn, if_exists='replace', index=False)

        # Create index on Patient_ID if it exists
        id_col = None
        for col in df.columns:
            if 'patient' in col.lower() and 'id' in col.lower():
                id_col = col
                break
            elif col.lower() in ('id', 'patient_id', 'patientid'):
                id_col = col
                break

        if id_col:
            conn.execute(f'CREATE INDEX IF NOT EXISTS idx_patient_id ON {table_name} ("{id_col}")')

        conn.commit()

        # Save column metadata
        meta = {
            'columns': list(df.columns),
            'dtypes': {col: str(df[col].dtype) for col in df.columns},
            'id_col': id_col,
            'row_count': len(df),
            'table_name': table_name,
        }
        meta_path = os.path.join(os.path.dirname(__file__), '..', 'database', 'metadata.json')
        with open(meta_path, 'w') as f:
            json.dump(meta, f)

        return True, meta
    except Exception as e:
        return False, str(e)
    finally:
        conn.close()


def get_db_metadata():
    meta_path = os.path.join(os.path.dirname(__file__), '..', 'database', 'metadata.json')
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            return json.load(f)
    return None


def fetch_patient_by_id(patient_id):
    """Instant patient lookup using indexed Patient_ID."""
    meta = get_db_metadata()
    if not meta:
        return None, "No database loaded."

    table = meta.get('table_name', 'patients')
    id_col = meta.get('id_col')

    if not id_col:
        # Try first column
        cols = meta.get('columns', [])
        id_col = cols[0] if cols else None

    if not id_col:
        return None, "No Patient ID column found."

    conn = get_db_connection()
    try:
        # Try both string and numeric match
        cur = conn.execute(
            f'SELECT * FROM {table} WHERE "{id_col}" = ? OR "{id_col}" = ? LIMIT 1',
            (patient_id, str(patient_id))
        )
        row = cur.fetchone()
        if row:
            return dict(row), None
        return None, f"Patient ID '{patient_id}' not found."
    except Exception as e:
        return None, str(e)
    finally:
        conn.close()


def get_all_patients(limit=100):
    """Fetch patients for display."""
    meta = get_db_metadata()
    if not meta:
        return []
    table = meta.get('table_name', 'patients')
    conn = get_db_connection()
    try:
        cur = conn.execute(f'SELECT * FROM {table} LIMIT {limit}')
        rows = [dict(r) for r in cur.fetchall()]
        return rows
    except Exception:
        return []
    finally:
        conn.close()


def get_sample_for_viz(limit=500):
    """Sample data for visualization."""
    meta = get_db_metadata()
    if not meta:
        return pd.DataFrame()
    table = meta.get('table_name', 'patients')
    conn = get_db_connection()
    try:
        df = pd.read_sql(f'SELECT * FROM {table} LIMIT {limit}', conn)
        return df
    except Exception:
        return pd.DataFrame()
    finally:
        conn.close()
