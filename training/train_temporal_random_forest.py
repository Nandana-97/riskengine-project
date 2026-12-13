
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
)

from riskengine.config import Config
from riskengine.loader import DataLoader
from riskengine.features import create_all_features


# ==================================================
# CONFIGURATION
# ==================================================

TRAIN_END = 475
VALIDATION_END = 594
N_LEGITIMATE = 200_000
RANDOM_STATE = 42

MODEL_PATH = Path("models/fraud_model.joblib")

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

MODEL_PARAMS = {
    "n_estimators": 300,
    "max_depth": 12,
    "min_samples_leaf": 5,
    "class_weight": "balanced_subsample",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}


# ==================================================
# FEATURE PREPARATION
# ==================================================

def prepare_features(df):
    selected = df[NUMERIC_FEATURES + ["type"]]

    X = pd.get_dummies(
        selected,
        columns=["type"],
        dtype="int8",
    )

    return X


# ==================================================
# CHRONOLOGICAL DATA PREPARATION
# ==================================================

def prepare_datasets():

    loader = DataLoader(Config())
    rng = np.random.default_rng(RANDOM_STATE)

    fraud_parts = []
    validation_parts = []

    legitimate_candidates = pd.DataFrame()

    rows_scanned = 0

    print("Reading transaction data...")

    for chunk in loader.iter_chunks():

        rows_scanned += len(chunk)

        # Training period
        train = chunk[chunk["step"] <= TRAIN_END]

        if not train.empty:

            fraud = train[train["isFraud"] == 1]

            if not fraud.empty:
                fraud_parts.append(fraud)

            legitimate = train[
                train["isFraud"] == 0
            ].copy()

            if not legitimate.empty:

                legitimate["_sample_key"] = rng.random(
                    len(legitimate)
                )

                # Keep only the best candidates from this chunk
                candidates = legitimate.nsmallest(
                    N_LEGITIMATE,
                    "_sample_key",
                )

                # Merge with existing candidates
                legitimate_candidates = pd.concat(
                    [
                        legitimate_candidates,
                        candidates,
                    ],
                    ignore_index=True,
                )

                # Keep the globally best 200,000 candidates
                legitimate_candidates = (
                    legitimate_candidates
                    .nsmallest(
                        N_LEGITIMATE,
                        "_sample_key",
                    )
                    .reset_index(drop=True)
                )

        # Validation period
        validation = chunk[
            chunk["step"].between(
                TRAIN_END + 1,
                VALIDATION_END,
            )
        ]

        if not validation.empty:
            validation_parts.append(validation)

    print(f"Rows scanned: {rows_scanned:,}")

    # Assemble selected training records
    fraud_df = pd.concat(
        fraud_parts,
        ignore_index=True,
    )

    legitimate_df = legitimate_candidates.drop(
        columns="_sample_key"
    )

    train_df = pd.concat(
        [fraud_df, legitimate_df],
        ignore_index=True,
    )

    validation_df = pd.concat(
        validation_parts,
        ignore_index=True,
    )

    print(f"Training rows: {len(train_df):,}")
    print(f"Training fraud: {train_df['isFraud'].sum():,}")
    print(f"Training legitimate: {(train_df['isFraud'] == 0).sum():,}")
    print(f"Validation rows: {len(validation_df):,}")
    print(f"Validation fraud: {validation_df['isFraud'].sum():,}")

    return train_df, validation_df


# ==================================================
# TRAINING
# ==================================================

def main():

    total_start = time.perf_counter()

    train_df, validation_df = prepare_datasets()

    print("\nCreating model features...")

    X_train = prepare_features(
        create_all_features(train_df)
    )

    X_validation = prepare_features(
        create_all_features(validation_df)
    )

    X_validation = X_validation.reindex(
        columns=X_train.columns,
        fill_value=0,
    )

    y_train = train_df["isFraud"]
    y_validation = validation_df["isFraud"]

    print("Training feature shape:", X_train.shape)
    print("Validation feature shape:", X_validation.shape)

    # Release raw dataframes after feature preparation
    del train_df
    del validation_df

    print("\nTraining Random Forest...")

    model_start = time.perf_counter()

    model = RandomForestClassifier(**MODEL_PARAMS)
    model.fit(X_train, y_train)

    model_time = time.perf_counter() - model_start

    print(f"Model training time: {model_time:.2f} seconds")

    # ==================================================
    # VALIDATION AND THRESHOLD SELECTION
    # ==================================================

    print("\nEvaluating validation data...")

    scores = model.predict_proba(X_validation)[:, 1]

    precision, recall, thresholds = precision_recall_curve(
        y_validation,
        scores,
    )

    f1_scores = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-12)
    )

    best_index = int(np.argmax(f1_scores))
    threshold = float(thresholds[best_index])

    predictions = (
        scores >= threshold
    ).astype("int8")

    tn, fp, fn, tp = confusion_matrix(
        y_validation,
        predictions,
        labels=[0, 1],
    ).ravel()

    ap = average_precision_score(
        y_validation,
        scores,
    )

    # ==================================================
    # SAVE MODEL ARTIFACT
    # ==================================================

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    artifact = {
        "model": model,
        "threshold": threshold,
        "features": NUMERIC_FEATURES,
        "feature_columns": list(X_train.columns),
        "validation_f1": float(f1_scores[best_index]),
        "validation_precision": float(precision[best_index]),
        "validation_recall": float(recall[best_index]),
        "validation_average_precision": float(ap),
        "training_end_step": TRAIN_END,
        "validation_end_step": VALIDATION_END,
        "random_state": RANDOM_STATE,
        "model_params": MODEL_PARAMS,
    }

    joblib.dump(
        artifact,
        MODEL_PATH,
        compress=0,
    )

    # ==================================================
    # REPORT
    # ==================================================

    total_time = time.perf_counter() - total_start

    print("\n========== VALIDATION RESULTS ==========")

    print(f"Threshold: {threshold:.6f}")
    print(f"Precision: {precision[best_index]:.4f}")
    print(f"Recall: {recall[best_index]:.4f}")
    print(f"F1-score: {f1_scores[best_index]:.4f}")
    print(f"Average Precision: {ap:.4f}")

    print("\nConfusion Matrix:")
    print(f"True Positives: {tp:,}")
    print(f"False Positives: {fp:,}")
    print(f"False Negatives: {fn:,}")
    print(f"True Negatives: {tn:,}")

    print("\nModel saved:", MODEL_PATH)
    print(f"Training time: {model_time:.2f} seconds")
    print(f"Total pipeline time: {total_time:.2f} seconds")

    print("\nFuture test data was NOT used for training or threshold selection.")


if __name__ == "__main__":
    main()
