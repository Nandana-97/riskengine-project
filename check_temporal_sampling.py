
import numpy as np
import pandas as pd

from riskengine.config import Config
from riskengine.loader import DataLoader
from riskengine.features import create_all_features

loader = DataLoader(Config())

TRAIN_END = 475
VALIDATION_END = 594
N_LEGITIMATE = 200_000

rng = np.random.default_rng(42)

train_fraud_parts = []
train_legitimate_sample = pd.DataFrame()
validation_parts = []
test_parts = []

total_train_rows = 0
total_validation_rows = 0
total_test_rows = 0

for chunk in loader.iter_chunks():

    chunk = create_all_features(chunk)

    # Training period: steps 1–475
    train = chunk[chunk["step"] <= TRAIN_END].copy()

    if not train.empty:
        total_train_rows += len(train)

        fraud = train[train["isFraud"] == 1]
        legitimate = train[train["isFraud"] == 0].copy()

        train_fraud_parts.append(fraud)

        # Assign random keys for uniform legitimate sampling
        legitimate["_random_key"] = rng.random(len(legitimate))

        train_legitimate_sample = pd.concat(
            [train_legitimate_sample, legitimate],
            ignore_index=True
        )

        # Retain only the 200,000 smallest random keys
        if len(train_legitimate_sample) > N_LEGITIMATE:
            train_legitimate_sample = (
                train_legitimate_sample
                .nsmallest(N_LEGITIMATE, "_random_key")
                .reset_index(drop=True)
            )

    # Validation period: steps 476–594
    validation = chunk[
        chunk["step"].between(TRAIN_END + 1, VALIDATION_END)
    ]

    if not validation.empty:
        total_validation_rows += len(validation)
        validation_parts.append(validation)

    # Future test period: steps 595–743
    test = chunk[chunk["step"] > VALIDATION_END]

    if not test.empty:
        total_test_rows += len(test)
        test_parts.append(test)

# Combine training data
train_fraud = pd.concat(train_fraud_parts, ignore_index=True)

train_legitimate_sample = train_legitimate_sample.drop(
    columns=["_random_key"]
)

train_df = pd.concat(
    [train_fraud, train_legitimate_sample],
    ignore_index=True
)

# Combine complete validation and future test populations
validation_df = pd.concat(validation_parts, ignore_index=True)
test_df = pd.concat(test_parts, ignore_index=True)

print("\n========== TEMPORAL DATASET PREPARATION ==========")

for name, df in [
    ("Training sample", train_df),
    ("Validation population", validation_df),
    ("Future test population", test_df),
]:
    print(f"\n{name}")
    print(f"Transactions: {len(df):,}")
    print(f"Fraud: {int(df['isFraud'].sum()):,}")
    print(f"Legitimate: {int((df['isFraud'] == 0).sum()):,}")
    print(f"Fraud percentage: {df['isFraud'].mean() * 100:.4f}%")

print("\nOriginal period row counts:")
print(f"Training: {total_train_rows:,}")
print(f"Validation: {total_validation_rows:,}")
print(f"Future test: {total_test_rows:,}")

print("\n===================================================")
