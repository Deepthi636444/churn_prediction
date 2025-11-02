"""Minimal training script for churn model.

Usage: run this locally to produce `model_bundle.joblib` used by the web app.

Expect a CSV with columns: tenure, monthly_charges, total_charges, num_services, age,
and the additional features: frequency, num_connections, duration_of_usage, plus churn (0/1).
where churn is 0/1.
"""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
from pathlib import Path

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / 'model_bundle.joblib'


def train(csv_path: str):
    df = pd.read_csv(csv_path)

    feature_names = [
        'tenure', 'monthly_charges', 'total_charges', 'num_services',
        'age',
        # new features
        'frequency', 'num_connections', 'duration_of_usage',
    ]
    X = df[feature_names].fillna(0.0)
    y = df['churn'].astype(int)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    importances = dict(zip(feature_names, model.feature_importances_.tolist()))

    # compute simple per-feature statistics and directionality
    feature_stats = {}
    for f in feature_names:
        mean_all = X[f].mean()
        median_all = X[f].median()
        # direction: compare mean in churned vs not churned
        mean_churn = df.loc[y == 1, f].mean() if (y == 1).any() else mean_all
        mean_not = df.loc[y == 0, f].mean() if (y == 0).any() else mean_all
        # direction = 1 means higher value is associated with churn, -1 means lower associated
        if pd.isna(mean_churn) or pd.isna(mean_not):
            direction = 0
        else:
            direction = 1 if mean_churn > mean_not else -1

        feature_stats[f] = {'mean': float(mean_all), 'median': float(median_all), 'direction': int(direction)}

    bundle = {
        'model': model,
        'scaler': scaler,
        'feature_names': feature_names,
        'feature_importances': importances,
        'feature_stats': feature_stats,
    }

    joblib.dump(bundle, MODEL_PATH)
    print('Saved model bundle to', MODEL_PATH)


if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        print('Usage: python train_model.py <data.csv>')
        sys.exit(1)
    train(sys.argv[1])
