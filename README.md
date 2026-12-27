# AI-Powered Financial Fraud Detection System

An educational, reproducible fraud-detection prototype built with Python, scikit-learn, and Streamlit. It uses synthetic transaction data by default; it is not connected to payment rails and must not be used to make real financial decisions.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.train
streamlit run app.py
```

The app trains a model automatically if `artifacts/model.joblib` is missing. Evaluation emphasizes precision, recall, F1, PR-AUC, ROC-AUC, threshold trade-offs, and confusion matrix rather than accuracy alone.

## Features
- Reproducible synthetic transaction generator.
- Logistic Regression and Random Forest pipelines with imbalance handling.
- Hold-out evaluation and persisted metrics.
- Interactive transaction scoring dashboard.
- Unit tests.

## Responsible use
All records and labels are simulated. This is a portfolio prototype, not a production fraud system. It must not be used to block real payments or make consequential decisions. Real use would require representative lawfully usable data, privacy/security review, fairness and robustness testing, calibration, monitoring, human oversight, and compliance review.

## Deployment
Configured for Streamlit Community Cloud. Choose branch `main` and main file `app.py` after connecting the repository.
