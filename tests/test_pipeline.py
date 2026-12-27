import pytest
from src.data import FEATURES, make_transactions
from src.model import train_and_evaluate, score_transaction


def test_generator_is_reproducible_and_valid():
    a = make_transactions(rows=500, seed=11)
    b = make_transactions(rows=500, seed=11)
    assert a.equals(b)
    assert set(a.columns) == set(FEATURES + ["is_fraud"])
    assert set(a["is_fraud"].unique()).issubset({0, 1})


def test_generator_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        make_transactions(rows=10)
    with pytest.raises(ValueError):
        make_transactions(fraud_rate=0)


def test_training_and_scoring():
    data = make_transactions(rows=1200, fraud_rate=0.08, seed=5)
    model, metrics = train_and_evaluate(data, "Logistic Regression")
    assert 0 <= metrics["precision"] <= 1
    assert 0 <= metrics["recall"] <= 1
    assert 0 <= metrics["pr_auc"] <= 1
    assert 0 <= score_transaction(model, data[FEATURES].iloc[0].to_dict()) <= 1
