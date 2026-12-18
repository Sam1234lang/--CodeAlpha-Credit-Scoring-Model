"""Train and evaluate a creditworthiness classification model.

The included CSV is synthetic practice data, not real customer/credit-bureau data.
Target: creditworthy (1 = positive class, 0 = negative class).
"""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_score, recall_score, f1_score, roc_auc_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "credit_data.csv"
MODEL_PATH = ROOT / "credit_scoring_model.joblib"

def main():
    df = pd.read_csv(DATA_PATH)
    target = "creditworthy"
    X = df.drop(columns=[target])
    y = df[target]

    numeric_features = X.columns.tolist()
    preprocess = ColumnTransformer(
        transformers=[
            ("numeric", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]), numeric_features)
        ]
    )

    model = Pipeline([
        ("preprocess", preprocess),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "classification_report": classification_report(
            y_test, predictions, zero_division=0, output_dict=True
        )
    }

    joblib.dump(model, MODEL_PATH)
    (ROOT / "evaluation_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Model training completed.")
    print(json.dumps({k: v for k, v in metrics.items() if k not in
                      ("classification_report", "confusion_matrix")}, indent=2))
    print(f"Saved model to: {MODEL_PATH}")

if __name__ == "__main__":
    main()
