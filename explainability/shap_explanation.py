import joblib
import shap
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from riskengine.features import create_all_features

# Load trained model
artifact = joblib.load("models/fraud_model.joblib")
model = artifact["model"]
feature_columns = artifact["feature_columns"]
threshold = artifact["threshold"]

# Example transaction for explanation
transaction = pd.DataFrame([{
    "step": 500,
    "type": "TRANSFER",
    "amount": 500000.0,
    "oldbalanceOrg": 500000.0,
    "newbalanceOrig": 0.0,
    "oldbalanceDest": 0.0,
    "newbalanceDest": 0.0
}])

# Generate model features
df = create_all_features(transaction)
df = pd.get_dummies(df, columns=["type"], dtype="int8")
X = df.reindex(columns=feature_columns, fill_value=0)

# Calculate risk score
risk_score = model.predict_proba(X)[:, 1][0]
prediction = int(risk_score >= threshold)

print("\n========== TRANSACTION EXPLANATION ==========")
print("Transaction type:", transaction.iloc[0]["type"])
print("Transaction amount:", transaction.iloc[0]["amount"])
print("Model risk score:", round(risk_score, 6))
print("Decision:", "FLAGGED" if prediction else "NORMAL")
print("Threshold:", round(threshold, 6))

# Calculate SHAP values
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)

# Handle binary classification output formats
if isinstance(shap_values, list):
    values = shap_values[1][0]
else:
    values = shap_values[0]
    if values.ndim == 2:
        values = values[:, 1]

# Display feature contributions
explanation = pd.DataFrame({
    "feature": feature_columns,
    "shap_value": values
})

explanation["absolute_impact"] = explanation["shap_value"].abs()
explanation = explanation.sort_values(
    "absolute_impact",
    ascending=False
)

print("\n========== TOP FEATURE CONTRIBUTIONS ==========")
print(explanation.head(10).to_string(index=False))

# Save explanation
explanation.to_csv(
    "explainability/shap_transaction_explanation.csv",
    index=False
)

# Create SHAP waterfall plot
base_value = np.asarray(explainer.expected_value).reshape(-1)[-1]

shap_explanation = shap.Explanation(
    values=values,
    base_values=float(base_value),
    data=X.iloc[0].values,
    feature_names=feature_columns
)

plt.figure(figsize=(10, 7))
shap.plots.waterfall(shap_explanation, show=False)
plt.tight_layout()
plt.savefig(
    "explainability/shap_waterfall.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()
