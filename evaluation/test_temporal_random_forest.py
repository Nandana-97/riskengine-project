
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    average_precision_score, confusion_matrix
)

from riskengine.config import Config
from riskengine.loader import DataLoader
from riskengine.features import create_all_features
from riskengine.rules import detect_transfer_destination_unchanged

# Fixed before looking at future test results
THRESHOLD = 0.921294
N_LEGITIMATE = 200_000
rng = np.random.default_rng(42)

loader = DataLoader(Config())

fraud_parts = []
legitimate_sample = pd.DataFrame()
validation_parts = []
test_parts = []

# Prepare chronological datasets
for chunk in loader.iter_chunks():
    chunk = create_all_features(chunk)

    train = chunk[chunk["step"] <= 475]

    fraud_parts.append(train[train["isFraud"] == 1])

    legitimate = train[train["isFraud"] == 0].copy()
    legitimate["_key"] = rng.random(len(legitimate))

    legitimate_sample = pd.concat(
        [legitimate_sample, legitimate],
        ignore_index=True
    ).nsmallest(N_LEGITIMATE, "_key").reset_index(drop=True)

    validation_parts.append(
        chunk[chunk["step"].between(476, 594)]
    )

    test_parts.append(chunk[chunk["step"] >= 595])

train_df = pd.concat(
    fraud_parts + [
        legitimate_sample.drop(columns="_key")
    ],
    ignore_index=True
)

validation_df = pd.concat(validation_parts, ignore_index=True)
test_df = pd.concat(test_parts, ignore_index=True)

# Prepare model features
features = [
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
        df[features + ["type"]],
        columns=["type"],
        dtype="int8"
    )

X_train = prepare_features(train_df)
X_validation = prepare_features(validation_df)
X_test = prepare_features(test_df)

X_validation = X_validation.reindex(
    columns=X_train.columns, fill_value=0
)
X_test = X_test.reindex(
    columns=X_train.columns, fill_value=0
)

y_train = train_df["isFraud"]
y_test = test_df["isFraud"]

# Train the same model
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    min_samples_leaf=5,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1,
)

model.fit(X_train, y_train)

# Evaluate future test using the frozen threshold
scores = model.predict_proba(X_test)[:, 1]
predictions = (scores >= THRESHOLD).astype("int8")

def report(name, actual, predicted):
    tn, fp, fn, tp = confusion_matrix(
        actual, predicted, labels=[0, 1]
    ).ravel()

    print(f"\n{name}")
    print(f"Precision: {precision_score(actual, predicted, zero_division=0):.4f}")
    print(f"Recall:    {recall_score(actual, predicted, zero_division=0):.4f}")
    print(f"F1 score:  {f1_score(actual, predicted, zero_division=0):.4f}")
    print(f"TP: {tp:,} | FP: {fp:,} | FN: {fn:,} | TN: {tn:,}")

print("\n========== FUTURE TEST RESULTS ==========")
print(f"Transactions: {len(test_df):,}")
print(f"Actual fraud: {int(y_test.sum()):,}")
print(f"Fraud prevalence: {y_test.mean() * 100:.4f}%")
print(f"Average Precision: {average_precision_score(y_test, scores):.4f}")

report("Random Forest", y_test, predictions)

# Compare with our existing rule
rule_predictions = detect_transfer_destination_unchanged(
    test_df
).astype("int8")

report("Existing Rule", y_test, rule_predictions)

print("\n=========================================")
