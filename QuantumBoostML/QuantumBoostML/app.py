"""
QuantumBoostML – AI-Based Healthcare Data Cleaning & Patient Risk Prediction
Main Flask Application
"""
import os
import sys
import json
import traceback
import pandas as pd
from functools import wraps
from datetime import timedelta
from flask import (Flask, render_template, request, redirect, url_for,
                   session, flash, jsonify, send_file, g)
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename

# ── Path setup ────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from utils.data_utils import (
    inspect_dataframe, clean_dataframe, store_to_database,
    get_db_metadata, fetch_patient_by_id, get_sample_for_viz,
)
from models.ml_model import train_models, load_model, predict_patient
from utils.report_utils import generate_pdf_report
from utils.chart_utils import generate_all_charts, generate_feature_importance_chart

# ── App Config ─────────────────────────────────────────────────────────────────
app = Flask(__name__, template_folder='templates', static_folder='static')
app.secret_key = 'qboost-secret-2025-healthcare-secure'
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE='Lax',
    PERMANENT_SESSION_LIFETIME=timedelta(hours=8),
    MAX_CONTENT_LENGTH=100 * 1024 * 1024,  # 100 MB
)

UPLOAD_FOLDER = os.path.join(BASE_DIR, 'database', 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
ALLOWED_EXTENSIONS = {'csv', 'xlsx', 'xls'}

# ── Demo admin account (hashed) ───────────────────────────────────────────────
USERS = {
    'admin': generate_password_hash('admin123'),
    'doctor': generate_password_hash('doctor123'),
}

# ── Helpers ───────────────────────────────────────────────────────────────────

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated


def get_session_df():
    """Load the currently uploaded dataframe from disk."""
    path = session.get('upload_path')
    if path and os.path.exists(path):
        try:
            ext = path.rsplit('.', 1)[-1].lower()
            if ext == 'csv':
                return pd.read_csv(path)
            else:
                return pd.read_excel(path)
        except Exception:
            return None
    return None


# ── Auth Routes ───────────────────────────────────────────────────────────────

@app.route('/', methods=['GET'])
def index():
    if 'user' in session:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        user_hash = USERS.get(username)
        if user_hash and check_password_hash(user_hash, password):
            session.permanent = True
            session['user'] = username
            flash(f'Welcome back, {username.title()}!', 'success')
            return redirect(url_for('dashboard'))
        flash('Invalid credentials. Please try again.', 'error')
    return render_template('login.html')


@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('login'))


# ── Dashboard ─────────────────────────────────────────────────────────────────

@app.route('/dashboard')
@login_required
def dashboard():
    meta = get_db_metadata()
    model_data = load_model()
    stats = {
        'db_rows': meta.get('row_count', 0) if meta else 0,
        'db_cols': len(meta.get('columns', [])) if meta else 0,
        'model_ready': model_data is not None,
        'model_accuracy': round(model_data.get('ensemble_accuracy', 0) * 100, 1) if model_data else 0,
        'quantum_used': model_data.get('quantum_used', False) if model_data else False,
        'upload_done': session.get('upload_path') is not None,
        'cleaning_done': session.get('cleaning_done', False),
    }
    return render_template('dashboard.html', user=session['user'], stats=stats)


# ── Upload ─────────────────────────────────────────────────────────────────────

@app.route('/upload', methods=['GET', 'POST'])
@login_required
def upload():
    if request.method == 'POST':
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        file = request.files['file']
        if not file.filename:
            return jsonify({'error': 'No file selected'}), 400
        if not allowed_file(file.filename):
            return jsonify({'error': 'Only CSV and Excel files are supported.'}), 400

        filename = secure_filename(file.filename)
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)

        # Quick validation
        try:
            ext = filename.rsplit('.', 1)[-1].lower()
            if ext == 'csv':
                df = pd.read_csv(filepath, nrows=5)
            else:
                df = pd.read_excel(filepath, nrows=5)
            if df.empty:
                return jsonify({'error': 'File appears to be empty.'}), 400
        except Exception as e:
            return jsonify({'error': f'Could not read file: {str(e)}'}), 400

        session['upload_path'] = filepath
        session['cleaning_done'] = False
        return jsonify({'success': True, 'filename': filename})

    return render_template('upload.html', user=session['user'])


# ── Inspect ───────────────────────────────────────────────────────────────────

@app.route('/inspect')
@login_required
def inspect():
    df = get_session_df()
    if df is None:
        flash('Please upload a dataset first.', 'warning')
        return redirect(url_for('upload'))
    info = inspect_dataframe(df, sample_size=1000)
    return render_template('inspect.html', user=session['user'], info=info)


# ── Clean ─────────────────────────────────────────────────────────────────────

@app.route('/clean', methods=['GET', 'POST'])
@login_required
def clean():
    if request.method == 'POST':
        df = get_session_df()
        if df is None:
            return jsonify({'error': 'No dataset loaded.'}), 400

        options = {
            'remove_duplicates': request.form.get('remove_duplicates') == 'on',
            'fill_method': request.form.get('fill_method', 'mean'),
            'normalize': request.form.get('normalize') == 'on',
            'encode': request.form.get('encode') == 'on',
        }

        try:
            cleaned_df, report = clean_dataframe(df, options)
            ok, meta = store_to_database(cleaned_df)
            if not ok:
                return jsonify({'error': f'DB error: {meta}'}), 500
            session['cleaning_done'] = True
            return jsonify({
                'success': True,
                'report': report,
                'rows': len(cleaned_df),
                'cols': len(cleaned_df.columns),
            })
        except Exception as e:
            return jsonify({'error': traceback.format_exc()}), 500

    df = get_session_df()
    has_data = df is not None
    return render_template('clean.html', user=session['user'], has_data=has_data)


# ── Train ─────────────────────────────────────────────────────────────────────

@app.route('/train', methods=['GET', 'POST'])
@login_required
def train():
    if request.method == 'POST':
        meta = get_db_metadata()
        if not meta:
            return jsonify({'error': 'No cleaned data in database. Please clean first.'}), 400

        use_quantum = request.form.get('quantum', 'true').lower() == 'true'

        try:
            from utils.data_utils import get_sample_for_viz
            df = get_sample_for_viz(limit=50000)
            if df.empty:
                return jsonify({'error': 'Could not load data from database.'}), 400

            messages = []
            def prog(msg):
                messages.append(msg)

            result = train_models(df, use_quantum=use_quantum, progress_callback=prog)
            result['log'] = messages
            return jsonify({'success': True, **result})
        except Exception as e:
            return jsonify({'error': traceback.format_exc()}), 500

    model_data = load_model()
    return render_template('train.html', user=session['user'], model_data=model_data)


# ── Predict ───────────────────────────────────────────────────────────────────

@app.route('/predict', methods=['GET', 'POST'])
@login_required
def predict():
    if request.method == 'POST':
        patient_id = request.form.get('patient_id', '').strip()
        if not patient_id:
            return jsonify({'error': 'Patient ID is required.'}), 400

        patient_data, err = fetch_patient_by_id(patient_id)
        if err:
            return jsonify({'error': err}), 404

        prediction, perr = predict_patient(patient_data)
        if perr:
            return jsonify({'error': perr}), 500

        # Store in session for report generation
        session['last_patient'] = patient_data
        session['last_prediction'] = prediction

        return jsonify({
            'success': True,
            'patient': patient_data,
            'prediction': prediction,
        })

    model_data = load_model()
    return render_template('predict.html', user=session['user'],
                           model_ready=model_data is not None)


# ── Visualization ─────────────────────────────────────────────────────────────

@app.route('/visualize')
@login_required
def visualize():
    df = get_sample_for_viz(limit=500)
    charts = {}
    feat_chart = None

    if not df.empty:
        charts = generate_all_charts(df, sample_size=500)

    model_data = load_model()
    if model_data:
        feat_chart = generate_feature_importance_chart(model_data.get('feature_importance', []))

    return render_template('visualize.html', user=session['user'],
                           charts=charts, feat_chart=feat_chart)


# ── Report ─────────────────────────────────────────────────────────────────────

@app.route('/report')
@login_required
def report():
    patient_data = session.get('last_patient')
    prediction = session.get('last_prediction')
    if not patient_data or not prediction:
        flash('No prediction available. Search for a patient first.', 'warning')
        return redirect(url_for('predict'))
    return render_template('report.html', user=session['user'],
                           patient=patient_data, prediction=prediction)


@app.route('/download_report')
@login_required
def download_report():
    patient_data = session.get('last_patient')
    prediction = session.get('last_prediction')
    if not patient_data or not prediction:
        flash('No prediction to generate report for.', 'warning')
        return redirect(url_for('predict'))
    try:
        filepath, filename = generate_pdf_report(patient_data, prediction)
        return send_file(filepath, as_attachment=True, download_name=filename,
                         mimetype='application/pdf')
    except Exception as e:
        flash(f'Error generating PDF: {str(e)}', 'error')
        return redirect(url_for('report'))


# ── API: quick patient search ──────────────────────────────────────────────────

@app.route('/api/patient/<patient_id>')
@login_required
def api_patient(patient_id):
    patient_data, err = fetch_patient_by_id(patient_id)
    if err:
        return jsonify({'error': err}), 404
    return jsonify(patient_data)


# ── Error handlers ────────────────────────────────────────────────────────────

@app.errorhandler(413)
def too_large(e):
    return jsonify({'error': 'File too large. Max 100MB allowed.'}), 413


@app.errorhandler(404)
def not_found(e):
    return render_template('login.html'), 404


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("=" * 55)
    print("  QuantumBoostML – Healthcare AI System")
    print("  http://127.0.0.1:5000")
    print("  Login: admin / admin123  |  doctor / doctor123")
    print("=" * 55)
    app.run(debug=True, host='0.0.0.0', port=5000)
