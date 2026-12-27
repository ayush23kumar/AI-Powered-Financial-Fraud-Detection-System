"""Synthetic transaction data for reproducible demos and tests."""
import numpy as np
import pandas as pd

FEATURES = [
    "amount", "hour", "account_age_days", "transactions_last_24h",
    "distance_from_usual_km", "is_international", "device_trust_score",
]


def make_transactions(rows: int = 20_000, fraud_rate: float = 0.015, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic transactions; labels are simulated, not real fraud outcomes."""
    if rows < 100:
        raise ValueError("rows must be at least 100")
    if not 0 < fraud_rate < 0.5:
        raise ValueError("fraud_rate must be between 0 and 0.5")
    rng = np.random.default_rng(seed)
    fraud = rng.random(rows) < fraud_rate
    amount = rng.lognormal(3.4, 0.9, rows)
    amount[fraud] *= rng.uniform(1.8, 5.0, fraud.sum())
    hour = rng.integers(0, 24, rows)
    hour[fraud] = rng.choice([0, 1, 2, 3, 4], fraud.sum())
    age = rng.integers(1, 5000, rows)
    age[fraud] = rng.integers(1, 180, fraud.sum())
    velocity = rng.poisson(1.8, rows)
    velocity[fraud] += rng.integers(2, 10, fraud.sum())
    distance = rng.exponential(20, rows)
    distance[fraud] += rng.uniform(100, 1500, fraud.sum())
    international = rng.binomial(1, 0.08, rows)
    international[fraud] = rng.binomial(1, 0.65, fraud.sum())
    device = rng.beta(7, 2, rows)
    device[fraud] = rng.beta(2, 5, fraud.sum())
    return pd.DataFrame({
        "amount": amount.round(2), "hour": hour, "account_age_days": age,
        "transactions_last_24h": velocity, "distance_from_usual_km": distance.round(2),
        "is_international": international, "device_trust_score": device.round(3),
        "is_fraud": fraud.astype(int),
    })
