"""
ML Training Module – Random Forest + (XGBoost if available) with QuantumBoost Optimizer
Ensemble predictions with feature importance and explainability.
"""
import numpy as np
import pandas as pd
import json
import os
import pickle
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from optimizer.quantum_boost import QuantumBoostOptimizer

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')
META_PATH = os.path.join(os.path.dirname(__file__), '..', 'database', 'metadata.json')


def _get_metadata():
    if os.path.exists(META_PATH):
        with open(META_PATH) as f:
            return json.load(f)
    return {}


def _cv_scorer(estimator_cls, params, X, y):
    """Cross-validation scorer for QuantumBoost."""
    try:
        model = estimator_cls(**{k: v for k, v in params.items()})
        scores = cross_val_score(model, X, y, cv=3, scoring='accuracy', n_jobs=-1)
        return scores.mean()
    except Exception:
        return 0.0


def prepare_features(df):
    """Auto-detect features and target column."""
    meta = _get_metadata()
    id_col = meta.get('id_col')
    columns = list(df.columns)

    # Possible target column names
    target_keywords = ['risk', 'disease', 'diagnosis', 'outcome', 'label',
                       'target', 'class', 'condition', 'status', 'result']

    target_col = None
    for col in columns:
        if any(kw in col.lower() for kw in target_keywords):
            target_col = col
            break

    # Fallback: last column
    if target_col is None:
        target_col = columns[-1]

    # Feature cols
    drop_cols = [c for c in [id_col] if c and c in columns]
    feature_cols = [c for c in columns if c != target_col and c not in drop_cols]

    X = df[feature_cols].copy()
    y = df[target_col].copy()

    # Encode target if needed
    le = LabelEncoder()
    if y.dtype == object or str(y.dtype) == 'category':
        y = pd.Series(le.fit_transform(y.astype(str)), name=target_col)
        label_map = dict(zip(le.transform(le.classes_), le.classes_))
    else:
        y = y.astype(int)
        unique_vals = sorted(y.unique())
        label_map = {v: str(v) for v in unique_vals}

    # Ensure all features are numeric
    for col in X.columns:
        if X[col].dtype == object:
            X[col] = LabelEncoder().fit_transform(X[col].astype(str))

    X = X.fillna(X.mean(numeric_only=True))

    return X, y, feature_cols, target_col, label_map


def train_models(df, use_quantum=True, progress_callback=None):
    """
    Full training pipeline:
    1. Prepare features
    2. QuantumBoost optimize RF hyperparams
    3. Train RF + XGBoost/GBM
    4. Ensemble
    5. Save models
    """
    def prog(msg):
        if progress_callback:
            progress_callback(msg)

    prog("Preparing features...")
    X, y, feature_cols, target_col, label_map = prepare_features(df)

    n_classes = len(y.unique())
    prog(f"Detected {len(feature_cols)} features, {n_classes} classes, {len(X)} samples.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if len(y) > 10 else None
    )

    results = {}

    # ── Random Forest + QuantumBoost ─────────────────────────────────────────
    prog("Running QuantumBoost Optimizer on Random Forest...")

    rf_param_grid = {
        'n_estimators': [50, 100, 150, 200],
        'max_depth': [3, 5, 7, 10, None],
        'min_samples_split': (2, 10, int),
        'min_samples_leaf': (1, 5, int),
    }

    if use_quantum and len(X_train) >= 20:
        qbo = QuantumBoostOptimizer(n_iterations=20, tunneling_prob=0.3, verbose=False)
        best_rf_params, best_rf_score = qbo.optimize(
            RandomForestClassifier,
            rf_param_grid,
            X_train, y_train,
            lambda cls, params, X, y: _cv_scorer(cls, {**{'random_state': 42}, **params}, X, y),
            verbose=False
        )
        best_rf_params['random_state'] = 42
        prog(f"QuantumBoost RF best CV score: {best_rf_score:.4f}")
    else:
        best_rf_params = {'n_estimators': 100, 'max_depth': 7, 'random_state': 42}

    rf_model = RandomForestClassifier(**best_rf_params)
    rf_model.fit(X_train, y_train)
    rf_preds = rf_model.predict(X_test)
    rf_acc = accuracy_score(y_test, rf_preds)
    results['random_forest'] = {'accuracy': round(rf_acc, 4), 'params': best_rf_params}
    prog(f"Random Forest accuracy: {rf_acc:.4f}")

    # ── XGBoost / GradientBoosting ────────────────────────────────────────────
    if XGBOOST_AVAILABLE:
        prog("Training XGBoost...")
        xgb_model = XGBClassifier(
            n_estimators=100, max_depth=5, learning_rate=0.1,
            use_label_encoder=False, eval_metric='logloss',
            random_state=42, verbosity=0
        )
        xgb_model.fit(X_train, y_train)
        xgb_preds = xgb_model.predict(X_test)
        xgb_acc = accuracy_score(y_test, xgb_preds)
        results['xgboost'] = {'accuracy': round(xgb_acc, 4)}
        prog(f"XGBoost accuracy: {xgb_acc:.4f}")
        secondary_model = xgb_model
        secondary_name = 'XGBoost'
    else:
        prog("Training Gradient Boosting (XGBoost not installed)...")
        gbm_model = GradientBoostingClassifier(
            n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42
        )
        gbm_model.fit(X_train, y_train)
        gbm_preds = gbm_model.predict(X_test)
        gbm_acc = accuracy_score(y_test, gbm_preds)
        results['gradient_boosting'] = {'accuracy': round(gbm_acc, 4)}
        prog(f"Gradient Boosting accuracy: {gbm_acc:.4f}")
        secondary_model = gbm_model
        secondary_name = 'GradientBoosting'

    # ── Ensemble ──────────────────────────────────────────────────────────────
    prog("Building ensemble model...")
    rf_proba = rf_model.predict_proba(X_test)
    sec_proba = secondary_model.predict_proba(X_test)
    ensemble_proba = (rf_proba + sec_proba) / 2
    ensemble_preds = np.argmax(ensemble_proba, axis=1)
    ensemble_acc = accuracy_score(y_test, ensemble_preds)
    results['ensemble'] = {'accuracy': round(ensemble_acc, 4)}
    prog(f"Ensemble accuracy: {ensemble_acc:.4f}")

    # Feature importance
    importances = rf_model.feature_importances_
    feat_imp = sorted(
        zip(feature_cols, importances.tolist()),
        key=lambda x: x[1], reverse=True
    )[:10]

    # Save models
    prog("Saving models...")
    model_data = {
        'rf_model': rf_model,
        'secondary_model': secondary_model,
        'secondary_name': secondary_name,
        'feature_cols': feature_cols,
        'target_col': target_col,
        'label_map': label_map,
        'n_classes': n_classes,
        'feature_importance': feat_imp,
        'results': results,
        'ensemble_accuracy': round(ensemble_acc, 4),
        'quantum_used': use_quantum,
    }
    model_path = os.path.join(MODEL_DIR, 'trained_model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(model_data, f)

    prog("Training complete!")
    return {
        'results': results,
        'ensemble_accuracy': round(ensemble_acc, 4),
        'feature_importance': feat_imp,
        'target_col': target_col,
        'n_features': len(feature_cols),
        'n_samples': len(X),
        'quantum_used': use_quantum,
        'secondary_name': secondary_name,
    }


def load_model():
    model_path = os.path.join(MODEL_DIR, 'trained_model.pkl')
    if not os.path.exists(model_path):
        return None
    with open(model_path, 'rb') as f:
        return pickle.load(f)


def predict_patient(patient_data):
    """
    Predict risk for a single patient dict.
    Returns human-readable prediction with confidence and reasons.
    """
    model_data = load_model()
    if not model_data:
        return None, "Model not trained yet."

    feature_cols = model_data['feature_cols']
    rf_model = model_data['rf_model']
    secondary_model = model_data['secondary_model']
    label_map = model_data['label_map']
    feat_imp = model_data['feature_importance']

    # Build feature vector
    row = []
    for col in feature_cols:
        val = patient_data.get(col, 0)
        try:
            row.append(float(val))
        except (ValueError, TypeError):
            row.append(0.0)

    X_input = np.array(row).reshape(1, -1)

    # Ensemble prediction
    rf_proba = rf_model.predict_proba(X_input)[0]
    sec_proba = secondary_model.predict_proba(X_input)[0]
    ensemble_proba = (rf_proba + sec_proba) / 2

    pred_class = int(np.argmax(ensemble_proba))
    confidence = float(np.max(ensemble_proba)) * 100

    # Map to risk level
    raw_label = label_map.get(pred_class, str(pred_class))
    risk_level, risk_color = _map_risk_level(pred_class, ensemble_proba, label_map)

    # Top feature reasons
    reasons = []
    for feat_name, importance in feat_imp[:5]:
        feat_val = patient_data.get(feat_name, 'N/A')
        reasons.append({
            'feature': feat_name.replace('_', ' ').title(),
            'value': round(float(feat_val), 3) if _is_numeric(feat_val) else feat_val,
            'importance': round(importance * 100, 1),
        })

    diet_recs = _get_diet_recommendations(risk_level, patient_data)

    return {
        'risk_level': risk_level,
        'risk_color': risk_color,
        'confidence': round(confidence, 1),
        'raw_label': raw_label,
        'top_reasons': reasons,
        'diet_recommendations': diet_recs,
        'probabilities': {label_map.get(i, str(i)): round(float(p)*100, 1)
                         for i, p in enumerate(ensemble_proba)},
    }, None


def _is_numeric(val):
    try:
        float(val)
        return True
    except (TypeError, ValueError):
        return False


def _map_risk_level(pred_class, proba, label_map):
    """Map prediction to Low/Medium/High risk."""
    raw = label_map.get(pred_class, '').lower()
    n_classes = len(proba)
    confidence = float(np.max(proba))

    if any(kw in raw for kw in ['high', 'severe', 'critical', 'positive', '1', 'yes', 'disease']):
        return 'High', '#ef4444'
    elif any(kw in raw for kw in ['medium', 'moderate', 'mild', 'borderline']):
        return 'Medium', '#f59e0b'
    elif any(kw in raw for kw in ['low', 'normal', 'healthy', 'negative', '0', 'no']):
        return 'Low', '#22c55e'
    else:
        # Determine by class index
        if n_classes >= 3:
            if pred_class == 0:
                return 'Low', '#22c55e'
            elif pred_class == n_classes - 1:
                return 'High', '#ef4444'
            else:
                return 'Medium', '#f59e0b'
        else:
            if pred_class == 0:
                return 'Low', '#22c55e'
            else:
                return 'High', '#ef4444'


def _get_diet_recommendations(risk_level, patient_data):
    """Generate diet recommendations based on risk level."""
    base = [
        "Stay well-hydrated (8-10 glasses of water daily)",
        "Include plenty of fruits and vegetables",
        "Limit processed and ultra-processed foods",
    ]
    if risk_level == 'High':
        return base + [
            "⚠️ Consult a registered dietitian immediately",
            "Reduce sodium intake to < 1500mg/day",
            "Eliminate sugary beverages and refined carbs",
            "Follow a heart-healthy Mediterranean diet",
            "Monitor blood pressure and glucose daily",
        ]
    elif risk_level == 'Medium':
        return base + [
            "Reduce saturated fats and added sugars",
            "Increase fiber intake (25-30g/day)",
            "Consider regular health check-ups every 3 months",
            "Light exercise: 30 min walking 5 days/week",
        ]
    else:
        return base + [
            "Maintain balanced macronutrient intake",
            "Regular exercise: 150 min moderate activity/week",
            "Annual health screenings recommended",
        ]
