import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score

from riskengine.config import Config
from riskengine.loader import DataLoader
from riskengine.features import create_all_features

# Load trained model and metadata
artifact = joblib.load("models/fraud_model.joblib")
model = artifact["model"]
feature_columns = artifact["feature_columns"]

# Load the chronological validation period
loader = DataLoader(Config())
chunks = []

for chunk in loader.iter_chunks():
    validation_chunk = chunk[
        (chunk["step"] > artifact["training_end_step"])
        & (chunk["step"] <= artifact["validation_end_step"])
    ]

    if not validation_chunk.empty:
        chunks.append(validation_chunk)

validation_df = pd.concat(chunks, ignore_index=True)

print("Validation transactions:", len(validation_df))
print("Validation fraud:", int(validation_df["isFraud"].sum()))

# Prepare validation features
df = create_all_features(validation_df)
df = pd.get_dummies(df, columns=["type"], dtype="int8")

X_validation = df.reindex(
    columns=feature_columns,
    fill_value=0
)

y_validation = validation_df["isFraud"]

# Calculate baseline Average Precision
baseline_scores = model.predict_proba(X_validation)[:, 1]
baseline_ap = average_precision_score(
    y_validation,
    baseline_scores
)

print("\nBaseline Average Precision:", round(baseline_ap, 4))
print("\nCalculating permutation importance...")
print("This may take several minutes.")

# Shuffle one feature at a time and measure AP reduction
result = permutation_importance(
    model,
    X_validation,
    y_validation,
    scoring="average_precision",
    n_repeats=3,
    random_state=42,
    n_jobs=-1
)

importance = pd.DataFrame({
    "feature": feature_columns,
    "importance_mean": result.importances_mean,
    "importance_std": result.importances_std
})

importance = importance.sort_values(
    "importance_mean",
    ascending=False
)

print("\n========== PERMUTATION IMPORTANCE ==========\n")
print(importance.to_string(index=False))

# Save numerical results
importance.to_csv(
    "explainability/permutation_importance.csv",
    index=False
)

# Plot the top 12 features
top = importance.head(12).sort_values(
    "importance_mean",
    ascending=True
)

plt.figure(figsize=(10, 6))
plt.barh(
    top["feature"],
    top["importance_mean"],
    xerr=top["importance_std"],
    capsize=3
)

plt.xlabel("Decrease in Average Precision")
plt.ylabel("Transaction Features")
plt.title("Permutation Feature Importance")
plt.tight_layout()

plt.savefig(
    "explainability/permutation_importance.png",
    dpi=300
)

plt.show()
