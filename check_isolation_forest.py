
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    precision_recall_curve,
)

from riskengine.config import Config
from riskengine.loader import DataLoader
from riskengine.sampling import create_stratified_sample
from riskengine.features import create_all_features
from riskengine.rules import detect_transfer_destination_unchanged


# --------------------------------------------------
# 1. LOAD AND PREPARE DATA
# --------------------------------------------------

loader = DataLoader(Config())

df = create_stratified_sample(
    loader,
    n_legitimate=200_000,
    random_state=42,
)

df = create_all_features(df)

numeric_features = [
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

X = df[numeric_features + ["type"]].copy()

X = pd.get_dummies(
    X,
    columns=["type"],
    dtype="int8",
)

y = df["isFraud"]


# --------------------------------------------------
# 2. SPLIT INTO TRAINING, VALIDATION AND TEST SETS
# --------------------------------------------------

train_idx, remaining_idx = train_test_split(
    df.index,
    test_size=0.40,
    random_state=42,
    stratify=y,
)

validation_idx, test_idx = train_test_split(
    remaining_idx,
    test_size=0.50,
    random_state=42,
    stratify=y.loc[remaining_idx],
)

X_train = X.loc[train_idx]
y_train = y.loc[train_idx]

X_val = X.loc[validation_idx]
y_val = y.loc[validation_idx]

X_test = X.loc[test_idx]
y_test = y.loc[test_idx]

print("\n========== DATA SPLIT ==========")
print(f"Training rows:   {len(X_train):,}")
print(f"Validation rows: {len(X_val):,}")
print(f"Testing rows:    {len(X_test):,}")
print("================================")


# --------------------------------------------------
# 3. TRAIN ISOLATION FOREST
# --------------------------------------------------

X_train_normal = X_train[y_train == 0]

model = IsolationForest(
    n_estimators=200,
    contamination=0.01,
    random_state=42,
    n_jobs=-1,
)

print("\nTraining Isolation Forest...")

model.fit(X_train_normal)


# --------------------------------------------------
# 4. TUNE ANOMALY THRESHOLD ON VALIDATION DATA
# --------------------------------------------------

# Lower decision_function values mean more anomalous.
# Negating gives higher scores to more anomalous transactions.

validation_scores = -model.decision_function(X_val)

precision_values, recall_values, thresholds = (
    precision_recall_curve(y_val, validation_scores)
)

# Each threshold corresponds to one precision/recall pair,
# excluding the final extra precision/recall point.

f1_values = (
    2 * precision_values[:-1] * recall_values[:-1]
    / (
        precision_values[:-1]
        + recall_values[:-1]
        + 1e-10
    )
)

best_index = f1_values.argmax()
best_threshold = thresholds[best_index]

print("\n========== VALIDATION RESULTS ==========")
print(f"Selected anomaly threshold: {best_threshold:.6f}")
print(f"Validation precision: {precision_values[best_index]:.4f}")
print(f"Validation recall: {recall_values[best_index]:.4f}")
print(f"Validation F1: {f1_values[best_index]:.4f}")
print("========================================")


# --------------------------------------------------
# 5. EVALUATE ISOLATION FOREST ON TEST DATA
# --------------------------------------------------

test_scores = -model.decision_function(X_test)

if_predictions = (
    test_scores >= best_threshold
).astype("int8")


# --------------------------------------------------
# 6. EVALUATE RULE-BASED DETECTION ON SAME TEST DATA
# --------------------------------------------------

test_transactions = df.loc[test_idx]

rule_predictions = (
    detect_transfer_destination_unchanged(test_transactions)
    .astype("int8")
    .to_numpy()
)


# --------------------------------------------------
# 7. COMPARE BOTH APPROACHES
# --------------------------------------------------

def evaluate_model(name, actual, predicted):

    precision = precision_score(
        actual, predicted, zero_division=0
    )

    recall = recall_score(
        actual, predicted, zero_division=0
    )

    f1 = f1_score(
        actual, predicted, zero_division=0
    )

    matrix = confusion_matrix(
        actual, predicted, labels=[0, 1]
    )

    print(f"\n{name}")
    print("-" * 40)
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print("Confusion matrix:")
    print(matrix)

    return {
        "Method": name,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
    }



# --------------------------------------------------
# 7. COMPARE FOUR DETECTION STRATEGIES
# --------------------------------------------------

hybrid_union = (
    (rule_predictions == 1) | (if_predictions == 1)
).astype("int8")

hybrid_intersection = (
    (rule_predictions == 1) & (if_predictions == 1)
).astype("int8")


def evaluate_model(name, actual, predicted):

    precision = precision_score(
        actual, predicted, zero_division=0
    )

    recall = recall_score(
        actual, predicted, zero_division=0
    )

    f1 = f1_score(
        actual, predicted, zero_division=0
    )

    matrix = confusion_matrix(
        actual, predicted, labels=[0, 1]
    )

    tn, fp, fn, tp = matrix.ravel()

    print(f"\n{name}")
    print("-" * 45)
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"True positives:  {tp:,}")
    print(f"False positives: {fp:,}")
    print(f"False negatives: {fn:,}")
    print(f"True negatives:  {tn:,}")

    return {
        "Method": name,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "True Positives": tp,
        "False Positives": fp,
    }


print("\n========== FINAL TEST COMPARISON ==========")

results = []

results.append(
    evaluate_model(
        "Rule-Based",
        y_test,
        rule_predictions,
    )
)

results.append(
    evaluate_model(
        "Isolation Forest",
        y_test,
        if_predictions,
    )
)

results.append(
    evaluate_model(
        "Hybrid OR (either flags)",
        y_test,
        hybrid_union,
    )
)

results.append(
    evaluate_model(
        "Hybrid AND (both agree)",
        y_test,
        hybrid_intersection,
    )
)

comparison = pd.DataFrame(results)

print("\n========== COMPARISON TABLE ==========")
print(comparison.to_string(index=False))

print("\nIsolation Forest PR-AUC:")
print(f"{average_precision_score(y_test, test_scores):.4f}")

print("\n======================================")


# --------------------------------------------------
# 8. ESTIMATE PRECISION AT ORIGINAL FRAUD PREVALENCE
# --------------------------------------------------

original_prevalence = 8213 / 6362620

print("\n========== PREVALENCE-ADJUSTED PRECISION ==========")
print(f"Original dataset fraud prevalence: {original_prevalence * 100:.4f}%")

for result, predictions in zip(
    results,
    [
        rule_predictions,
        if_predictions,
        hybrid_union,
        hybrid_intersection,
    ],
):
    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    )

    tn, fp, fn, tp = matrix.ravel()

    tpr = tp / (tp + fn) if (tp + fn) else 0
    fpr = fp / (fp + tn) if (fp + tn) else 0

    denominator = (
        tpr * original_prevalence
        + fpr * (1 - original_prevalence)
    )

    adjusted_precision = (
        (tpr * original_prevalence) / denominator
        if denominator > 0 else 0
    )

    print(
        f"{result['Method']}: "
        f"{adjusted_precision * 100:.2f}%"
    )

print("===================================================")
