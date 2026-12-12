
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
    confusion_matrix,
)

from riskengine.config import Config
from riskengine.loader import DataLoader
from riskengine.features import create_all_features

# Settings
TRAIN_END = 475
VALIDATION_END = 594
N_LEGITIMATE = 200_000

rng = np.random.default_rng(42)
loader = DataLoader(Config())

fraud_parts = []
legitimate_sample = pd.DataFrame()
validation_parts = []

# 1. Prepare training and validation data
for chunk in loader.iter_chunks():
    chunk = create_all_features(chunk)

    train = chunk[chunk["step"] <= TRAIN_END]

    fraud_parts.append(train[train["isFraud"] == 1])

    legitimate = train[train["isFraud"] == 0].copy()
    legitimate["_key"] = rng.random(len(legitimate))

    legitimate_sample = pd.concat(
        [legitimate_sample, legitimate],
        ignore_index=True
    )

    legitimate_sample = (
        legitimate_sample
        .nsmallest(N_LEGITIMATE, "_key")
        .reset_index(drop=True)
    )

    validation = chunk[
        chunk["step"].between(TRAIN_END + 1, VALIDATION_END)
    ]

    validation_parts.append(validation)

train_df = pd.concat(
    fraud_parts + [
        legitimate_sample.drop(columns="_key")
    ],
    ignore_index=True
)

validation_df = pd.concat(validation_parts, ignore_index=True)

# 2. Features WITHOUT balance_error and balance_error_dest
NUMERIC_FEATURES = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "balance_difference",
    "sender_balance_unchanged",
    "destination_balance_unchanged",
    "is_transfer",
    "is_cash_out",
    "hour_of_day",
]

def prepare_features(df):
    return pd.get_dummies(
        df[NUMERIC_FEATURES + ["type"]],
        columns=["type"],
        dtype="int8"
    )

X_train = prepare_features(train_df)
X_validation = prepare_features(validation_df)

X_validation = X_validation.reindex(
    columns=X_train.columns,
    fill_value=0
)

y_train = train_df["isFraud"]
y_validation = validation_df["isFraud"]

# 3. Train the same Random Forest
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    min_samples_leaf=5,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1,
)

print("Training model without balance-error features...")
model.fit(X_train, y_train)

# 4. Select threshold on validation data
scores = model.predict_proba(X_validation)[:, 1]

precision, recall, thresholds = precision_recall_curve(
    y_validation,
    scores
)

f1 = (
    2 * precision[:-1] * recall[:-1]
    / (precision[:-1] + recall[:-1] + 1e-12)
)

best = np.argmax(f1)
threshold = thresholds[best]

predictions = (scores >= threshold).astype("int8")

tn, fp, fn, tp = confusion_matrix(
    y_validation,
    predictions,
    labels=[0, 1]
).ravel()

print("\n===== FEATURE ABLATION RESULTS =====")
print(f"Threshold: {threshold:.6f}")
print(f"Precision: {precision[best]:.4f}")
print(f"Recall: {recall[best]:.4f}")
print(f"F1: {f1[best]:.4f}")
print(f"Average Precision: {average_precision_score(y_validation, scores):.4f}")
print(f"TP: {tp:,} | FP: {fp:,} | FN: {fn:,} | TN: {tn:,}")
print("===================================")

# Save the trained model and its configuration
Path("models").mkdir(exist_ok=True)

artifact = {
    "model": model,
    "threshold": float(threshold),
    "features": NUMERIC_FEATURES,
    "feature_columns": list(X_train.columns),
    "validation_f1": float(f1[best]),
    "validation_average_precision": float(
        average_precision_score(y_validation, scores)
    ),
}

joblib.dump(artifact, "models/fraud_model.joblib")

print("\nModel saved successfully!")
print("Location: models/fraud_model.joblib")
