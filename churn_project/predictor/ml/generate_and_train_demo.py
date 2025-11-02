"""Generate a small synthetic churn dataset and train a demo model.

This script writes `predictor/ml/sample_churn.csv` and calls the existing
`train_model.train()` function to create `model_bundle.joblib`.
"""
import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent
CSV_PATH = BASE / 'sample_churn.csv'


def generate(n=500, seed=42):
    rng = np.random.RandomState(seed)
    tenure = rng.uniform(0, 72, size=n)
    monthly = rng.uniform(10, 120, size=n)
    # total charges correlated with tenure and monthly, but add noise
    total = tenure * monthly + rng.normal(0, 50, size=n)
    num_services = rng.randint(1, 6, size=n)
    age = rng.randint(18, 80, size=n)
    # new synthetic features
    frequency = rng.uniform(0, 30, size=n)  # sessions per week
    num_connections = rng.randint(1, 8, size=n)
    duration = rng.uniform(1, 120, size=n)  # minutes per session

    # churn probability: higher if low tenure, high monthly,
    # and if frequency/duration patterns indicate instability
    logits = (
        -0.03 * tenure +
        0.02 * (monthly - 60) +
        0.01 * (num_services - 3) +
        0.005 * (frequency - 10) -
        0.004 * (duration - 30) +
        0.01 * (num_connections - 3)
    )
    probs = 1 / (1 + np.exp(-logits))
    churn = (rng.rand(n) < probs).astype(int)

    df = pd.DataFrame({
        'tenure': tenure,
        'monthly_charges': monthly,
        'total_charges': total,
        'num_services': num_services,
        'age': age,
        'frequency': frequency,
        'num_connections': num_connections,
        'duration_of_usage': duration,
        'churn': churn,
    })
    return df


def main():
    print('Generating synthetic dataset...')
    df = generate(800)
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CSV_PATH, index=False)
    print('Saved sample CSV to', CSV_PATH)

    print('Training model using train_model.py...')
    # call the existing training function
    from train_model import train
    train(str(CSV_PATH))


if __name__ == '__main__':
    main()
