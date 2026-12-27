"""Train the demo model and persist metrics/artifacts."""
import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from .data import make_transactions
from .model import train_and_evaluate, save_model

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=20_000)
    parser.add_argument("--fraud-rate", type=float, default=0.015)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", choices=["Random Forest", "Logistic Regression"], default="Random Forest")
    args = parser.parse_args()
    data = make_transactions(args.rows, args.fraud_rate, args.seed)
    model, metrics = train_and_evaluate(data, args.model)
    ARTIFACTS.mkdir(exist_ok=True)
    save_model(model, ARTIFACTS / "model.joblib")
    (ARTIFACTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    ConfusionMatrixDisplay(metrics["confusion_matrix"], display_labels=["Legitimate", "Fraud"])
    plt.tight_layout()
    plt.savefig(ARTIFACTS / "confusion_matrix.png", dpi=160)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
