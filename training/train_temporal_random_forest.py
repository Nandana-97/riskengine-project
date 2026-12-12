
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
)

from riskengine.config import Config
from riskengine.loader import DataLoader
from riskengine.features import create_all_features

# --------------------------------------------------
# 1. Prepare chronological datasets
# --------------------------------------------------

loader = DataLoader(Config())

TRAIN_END = 475
VALIDATION_END = 594
N_LEGITIMATE = 200_000

rng = np.random.default_rng(42)

fraud_parts = []
legitimate_sample = []
validation_parts = []

for chunk in loader.iter_chunks():

    chunk = create_all_features(chunk)

    train = chunk[chunk["step"] <= TRAIN_END]

    if not train.empty:
        fraud = train[train["isFraud"] == 1]
        legitimate = train[train["isFraud"] == 0].copy()

        fraud_parts.append(fraud)

        legitimate["_random_key"] = rng.random(len(legitimate))
        legitimate_sample.append(legitimate)

    validation = chunk[
        chunk["step"].between(TRAIN_END + 1, VALIDATION_END)
    ]

    if not validation.empty:
        validation_parts.append(validation)

# Uniformly retain 200,000 legitimate training transactions
legitimate_df = pd.concat(legitimate_sample, ignore_index=True)

legitimate_df = (
    legitimate_df
    .nsmallest(N_LEGITIMATE, "_random_key")
    .drop(columns="_random_key")
)

fraud_df = pd.concat(fraud_parts, ignore_index=True)

train_df = pd.concat(
    [fraud_df, legitimate_df],
    ignore_index=True
)

validation_df = pd.concat(validation_parts, ignore_index=True)

print("Training rows:", len(train_df))
print("Validation rows:", len(validation_df))

# --------------------------------------------------
# 2. Select model features
# --------------------------------------------------

NUMERIC_FEATURES = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "balance_difference",
    "balance_error",
    "balance_error_dest",
    "sender_balance_unchanged",
    "destination_balance_unchanged",
    "is_transfer",
    "is_cash_out",
    "hour_of_day",
]

def prepare_features(df):
    X = df[NUMERIC_FEATURES + ["type"]].copy()

    X = pd.get_dummies(
        X,
        columns=["type"],
        dtype="int8"
    )

    return X

X_train = prepare_features(train_df)
y_train = train_df["isFraud"]

X_validation = prepare_features(validation_df)
y_validation = validation_df["isFraud"]

# Ensure both datasets have identical columns
X_validation = X_validation.reindex(
    columns=X_train.columns,
    fill_value=0
)

# --------------------------------------------------
# 3. Train Random Forest
# --------------------------------------------------

print("\nTraining Random Forest...")

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    min_samples_leaf=5,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1,
)

model.fit(X_train, y_train)

print("Training completed.")

# --------------------------------------------------
# 4. Evaluate on the complete validation population
# --------------------------------------------------

validation_scores = model.predict_proba(X_validation)[:, 1]

precision, recall, thresholds = precision_recall_curve(
    y_validation,
    validation_scores
)

f1_scores = (
    2 * precision[:-1] * recall[:-1]
    / (precision[:-1] + recall[:-1] + 1e-12)
)

best_index = np.argmax(f1_scores)
best_threshold = thresholds[best_index]

validation_predictions = (
    validation_scores >= best_threshold
).astype("int8")

tp = int(((validation_predictions == 1) & (y_validation == 1)).sum())
fp = int(((validation_predictions == 1) & (y_validation == 0)).sum())
fn = int(((validation_predictions == 0) & (y_validation == 1)).sum())
tn = int(((validation_predictions == 0) & (y_validation == 0)).sum())

print("\n========== VALIDATION RESULTS ==========")
print(f"Threshold: {best_threshold:.6f}")
print(f"Precision: {precision[best_index]:.4f}")
print(f"Recall: {recall[best_index]:.4f}")
print(f"F1 score: {f1_scores[best_index]:.4f}")
print(f"Average Precision: {average_precision_score(y_validation, validation_scores):.4f}")

print("\nConfusion Matrix:")
print(f"True Positives: {tp:,}")
print(f"False Positives: {fp:,}")
print(f"False Negatives: {fn:,}")
print(f"True Negatives: {tn:,}")

print("\n========== TOP 10 FEATURE IMPORTANCES ==========")

importance = pd.Series(
    model.feature_importances_,
    index=X_train.columns
).sort_values(ascending=False)

print(importance.head(10).to_string())

print("\n===============================================")
print("Future test data has NOT been evaluated.")
