import joblib
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load the trained model
artifact = joblib.load("models/fraud_model.joblib")
model = artifact["model"]
feature_columns = artifact["feature_columns"]

# Extract feature importance
importance = pd.DataFrame({
    "feature": feature_columns,
    "importance": model.feature_importances_
})

# Sort from highest to lowest
importance = importance.sort_values(
    by="importance",
    ascending=False
)

print("\n========== FEATURE IMPORTANCE ==========\n")
print(importance.to_string(index=False))

# Save results
Path("explainability").mkdir(exist_ok=True)

importance.to_csv(
    "explainability/feature_importance.csv",
    index=False
)

# Plot top 12 features
top_features = importance.head(12).sort_values(
    by="importance",
    ascending=True
)

plt.figure(figsize=(10, 6))
plt.barh(
    top_features["feature"],
    top_features["importance"]
)

plt.xlabel("Feature Importance")
plt.ylabel("Transaction Features")
plt.title("Random Forest Feature Importance")
plt.tight_layout()

plt.savefig(
    "explainability/feature_importance.png",
    dpi=300
)

plt.show()
