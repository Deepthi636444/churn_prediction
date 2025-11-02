# Customer Churn Prediction (Django)

This project is a Django-based Customer Churn Prediction system. It includes:

- A small web UI (Bootstrap) with an index, prediction form, and dashboard.
- ML training script to train a RandomForest and save a model bundle.
- A lightweight predictor module that loads the model and returns probability + reasons.

Quick start (Windows PowerShell):

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Train a model (example):

```powershell
python predictor\ml\train_model.py data\churn_data.csv
```

Run migrations and start server:

```powershell
py manage.py makemigrations
py manage.py migrate
py manage.py runserver
```

Where to put files:
- Training CSV: anywhere, pass path to train_model.py. The script will save a bundle to `predictor/ml/model_bundle.joblib`.
- Templates: `predictor/templates/predictor/` (already added)
- Static CSS: `predictor/static/predictor/css/custom.css` (already added)

Risk categories
- Predictions include a risk category derived from the churn probability:
	- High risk: probability > 70%
	- Medium risk: probability between 10% and 70% (inclusive lower bound)
	- Low risk: probability < 10%

Dashboard
- The dashboard now aggregates predictions by risk category and shows a risk breakdown chart and counts. The `api_stats` endpoint returns `risk_counts` in addition to churn totals and feature importances.

New / removed input features
- Added: `frequency`, `num_connections`, `duration_of_usage`.
- Removed: `engagement_score` (no longer used in the demo model).

Notes and next steps:
- Improve explanations using SHAP if needed.
- Add unit tests and admin interfaces.
- Harden forms and validation for production.
