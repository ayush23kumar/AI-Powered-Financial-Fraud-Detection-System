"""Model training, evaluation, persistence, and scoring helpers."""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from .data import FEATURES


def build_pipeline(model_name="Random Forest"):
    prep = ColumnTransformer([("numeric", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ]), FEATURES)])
    if model_name == "Logistic Regression":
        estimator = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    else:
        estimator = RandomForestClassifier(n_estimators=250, min_samples_leaf=2,
            class_weight="balanced_subsample", random_state=42, n_jobs=-1)
    return Pipeline([("preprocess", prep), ("model", estimator)])


def train_and_evaluate(data, model_name="Random Forest", threshold=0.5):
    X, y = data[FEATURES], data["is_fraud"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y)
    pipeline = build_pipeline(model_name)
    pipeline.fit(X_train, y_train)
    probabilities = pipeline.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    return pipeline, {
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "pr_auc": float(average_precision_score(y_test, probabilities)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "test_rows": int(len(y_test)), "fraud_rate_test": float(y_test.mean()),
        "threshold": float(threshold), "model": model_name,
    }


def save_model(model, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path):
    return joblib.load(path)


def score_transaction(model, row):
    frame = pd.DataFrame([row], columns=FEATURES)
    return float(model.predict_proba(frame)[0, 1])
