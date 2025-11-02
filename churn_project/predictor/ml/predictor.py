"""Lightweight ML model loader and prediction helpers.

This module expects a model bundle saved as a joblib file at
predictor/ml/model_bundle.joblib containing a dict with keys:
- 'model': fitted sklearn model
- 'scaler': fitted sklearn scaler (optional)
- 'feature_names': list of feature names
- 'feature_importances': dict mapping feature->importance

The training script (train_model.py) will create this file.
"""
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / 'model_bundle.joblib'


def load_model():
    """Load the model bundle and return it as a dict.

    Raises FileNotFoundError if model is not trained yet.
    """
    try:
        import joblib
    except Exception as e:
        # raise a clearer ImportError so callers can handle/display a friendly message
        raise ImportError(f"joblib is required to load the model bundle: {e}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model bundle not found at {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


def predict_from_dict(bundle, X_dict):
    """Given a loaded bundle and a single input dict return (probability, label, reasons).

    reasons is a list of dicts {'feature': name, 'importance': imp, 'value': val} sorted by importance.
    """
    model = bundle['model']
    scaler = bundle.get('scaler')
    feature_names = bundle.get('feature_names', [])

    # Build ordered feature vector
    x = [float(X_dict.get(f, 0.0)) for f in feature_names]

    if scaler is not None:
        # If scaler was fitted with feature names (DataFrame), provide a DataFrame
        # with the same columns to avoid sklearn UserWarning about feature names.
        try:
            import pandas as pd

            X_df = pd.DataFrame([x], columns=feature_names)
            X_proc = scaler.transform(X_df)
        except Exception:
            # Fallback: pass a plain list if pandas isn't available or transform fails
            X_proc = scaler.transform([x])
    else:
        X_proc = [x]

    proba = float(model.predict_proba(X_proc)[0][1])
    label = proba >= 0.5

    # Simple reasons via feature importances
    importances = bundle.get('feature_importances')
    reasons = []
    if importances:
        for fname, imp in sorted(importances.items(), key=lambda kv: kv[1], reverse=True)[:5]:
            reasons.append({'feature': fname, 'importance': float(imp), 'value': float(X_dict.get(fname, 0.0))})

    # Add directional textual reasons if feature_stats available
    reasons_text = []
    stats = bundle.get('feature_stats') or {}
    for r in reasons:
        fname = r['feature']
        val = r['value']
        stat = stats.get(fname)
        if stat:
            mean = stat.get('mean')
            direction = stat.get('direction', 0)
            if mean is None:
                text = f"{fname}: value {val} (no baseline)"
            else:
                # Compare value to mean and interpret according to direction
                diff = val - mean
                pct = (diff / mean * 100) if mean != 0 else 0
                if direction == 1:
                    if diff > 0:
                        text = f"{fname}: {val} (higher than average {mean:.1f}) → increases churn risk"
                    else:
                        text = f"{fname}: {val} (lower than average {mean:.1f}) → decreases churn risk"
                elif direction == -1:
                    if diff > 0:
                        text = f"{fname}: {val} (higher than average {mean:.1f}) → decreases churn risk"
                    else:
                        text = f"{fname}: {val} (lower than average {mean:.1f}) → increases churn risk"
                else:
                    text = f"{fname}: {val} (baseline {mean:.1f})"
        else:
            text = f"{fname}: {val}"
        reasons_text.append(text)

    return proba, label, reasons, reasons_text

