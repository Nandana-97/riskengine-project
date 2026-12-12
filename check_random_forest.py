
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
    confusion_matrix,
)

from riskengine.config import Config
from riskengine.loader import DataLoader
from riskengine.population import (
    create_development_sample,
    iter_population_test_chunks,
)
from riskengine.features import create_all_features
from riskengine.rules import detect_transfer_destination_unchanged


RANDOM_STATE = 42
N_LEGITIMATE = 200_000
TEST_MOD = 5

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
    df = create_all_features(df)

    X = df[NUMERIC_FEATURES + ["type"]].copy()

    X = pd.get_dummies(
        X,
        columns=["type"],
        dtype="int8",
    )

    return X


def main():
    loader = DataLoader(Config())

    # 1. Create development sample
    development_df, total_development_legitimate = (
        create_development_sample(
            loader,
            n_legitimate=N_LEGITIMATE,
            test_mod=TEST_MOD,
            random_state=RANDOM_STATE,
        )
    )

    print("\nPreparing features...")

    X = prepare_features(development_df)
    y = development_df["isFraud"].astype("int8")

    # 2. Split development data into training and validation
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.25,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    print("\n========== TRAINING SPLIT ==========")
    print(f"Training rows: {len(X_train):,}")
    print(f"Validation rows: {len(X_val):,}")
    print(f"Training fraud cases: {int(y_train.sum()):,}")
    print(f"Validation fraud cases: {int(y_val.sum()):,}")

    # 3. Train supervised Random Forest
    print("\nTraining Random Forest...")

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    # 4. Select threshold using weighted validation
    print("\nSelecting threshold using weighted validation...")

    validation_scores = model.predict_proba(X_val)[:, 1]

    legitimate_weight = (
        total_development_legitimate / N_LEGITIMATE
    )

    validation_weights = np.where(
        y_val.to_numpy() == 0,
        legitimate_weight,
        1.0,
    )

    precision, recall, thresholds = precision_recall_curve(
        y_val,
        validation_scores,
        sample_weight=validation_weights,
    )

    precision_values = precision[:-1]
    recall_values = recall[:-1]

    f1_values = (
        2 * precision_values * recall_values
        / (precision_values + recall_values + 1e-12)
    )

    best_index = int(np.argmax(f1_values))
    best_threshold = float(thresholds[best_index])

    print("\n========== VALIDATION RESULTS ==========")
    print(f"Selected threshold: {best_threshold:.8f}")
    print(f"Weighted precision: {precision_values[best_index]:.4f}")
    print(f"Weighted recall: {recall_values[best_index]:.4f}")
    print(f"Weighted F1: {f1_values[best_index]:.4f}")

    # 5. Evaluate on untouched population test set
    print("\nEvaluating population test set...")

    strategies = [
        "Rule",
        "Random Forest",
        "Hybrid OR",
        "Hybrid AND",
    ]

    confusion_counts = {
        name: np.zeros((2, 2), dtype=np.int64)
        for name in strategies
    }

    all_y = []
    all_rf_scores = []
    total_test_rows = 0

    for test_chunk in iter_population_test_chunks(
        loader,
        test_mod=TEST_MOD,
    ):

        test_chunk = create_all_features(test_chunk)

        y_test = test_chunk["isFraud"].to_numpy(dtype="int8")

        X_test = test_chunk[NUMERIC_FEATURES + ["type"]].copy()

        X_test = pd.get_dummies(
            X_test,
            columns=["type"],
            dtype="int8",
        )

        X_test = X_test.reindex(
            columns=X_train.columns,
            fill_value=0,
        )

        rf_scores = model.predict_proba(X_test)[:, 1]

        rf_predictions = (
            rf_scores >= best_threshold
        ).astype("int8")

        rule_predictions = (
            detect_transfer_destination_unchanged(test_chunk)
            .to_numpy(dtype="int8")
        )

        hybrid_or = (
            (rule_predictions == 1)
            | (rf_predictions == 1)
        ).astype("int8")

        hybrid_and = (
            (rule_predictions == 1)
            & (rf_predictions == 1)
        ).astype("int8")

        predictions = {
            "Rule": rule_predictions,
            "Random Forest": rf_predictions,
            "Hybrid OR": hybrid_or,
            "Hybrid AND": hybrid_and,
        }

        for name, predicted in predictions.items():
            confusion_counts[name] += confusion_matrix(
                y_test,
                predicted,
                labels=[0, 1],
            )

        all_y.append(y_test)
        all_rf_scores.append(rf_scores)

        total_test_rows += len(test_chunk)

        print(f"Evaluated test rows: {total_test_rows:,}")

    # 6. Final results
    y_population = np.concatenate(all_y)
    rf_scores_population = np.concatenate(all_rf_scores)

    print("\n========== POPULATION TEST SUMMARY ==========")
    print(f"Test transactions: {total_test_rows:,}")
    print(f"Actual fraud cases: {int(y_population.sum()):,}")
    print(f"Actual fraud percentage: {y_population.mean() * 100:.4f}%")

    results = []

    for name in strategies:
        tn, fp, fn, tp = confusion_counts[name].ravel()

        precision_value = tp / (tp + fp) if tp + fp else 0
        recall_value = tp / (tp + fn) if tp + fn else 0

        f1_value = (
            2 * precision_value * recall_value
            / (precision_value + recall_value)
            if precision_value + recall_value
            else 0
        )

        results.append({
            "Strategy": name,
            "Precision": precision_value,
            "Recall": recall_value,
            "F1": f1_value,
            "TP": int(tp),
            "FP": int(fp),
            "FN": int(fn),
            "TN": int(tn),
        })

    results_df = pd.DataFrame(results)

    print("\n========== MODEL COMPARISON ==========")
    print(
        results_df.to_string(
            index=False,
            formatters={
                "Precision": "{:.4f}".format,
                "Recall": "{:.4f}".format,
                "F1": "{:.4f}".format,
            },
        )
    )

    ap = average_precision_score(
        y_population,
        rf_scores_population,
    )

    print(f"\nRandom Forest Average Precision (PR-AUC): {ap:.4f}")

    print("\n========== TOP FEATURE IMPORTANCES ==========")

    importance_df = pd.DataFrame({
        "Feature": X_train.columns,
        "Importance": model.feature_importances_,
    }).sort_values(
        "Importance",
        ascending=False,
    )

    print(importance_df.head(10).to_string(index=False))

    print("\nRandom Forest evaluation completed.")


if __name__ == "__main__":
    main()
