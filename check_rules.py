from riskengine.loader import DataLoader
from riskengine.config import Config
from riskengine.features import create_all_features
from riskengine.rules import detect_transfer_destination_unchanged


# Load the first 10,000 transactions
loader = DataLoader(Config())
df = loader.load(nrows=10_000)

# Generate engineered features
df = create_all_features(df)

# Apply our transfer destination rule
df["rule_transfer_destination_unchanged"] = (
    detect_transfer_destination_unchanged(df).astype("int8")
)

# Evaluate the rule using the actual fraud labels
flagged = df[df["rule_transfer_destination_unchanged"] == 1]

true_positives = int(flagged["isFraud"].sum())
total_flagged = len(flagged)
total_fraud = int(df["isFraud"].sum())

precision = (
    true_positives / total_flagged if total_flagged else 0
)
recall = (
    true_positives / total_fraud if total_fraud else 0
)

print("\n========== RULE EVALUATION ==========")
print(f"Transactions analysed: {len(df):,}")
print(f"Actual fraud transactions: {total_fraud:,}")
print(f"Transactions flagged: {total_flagged:,}")
print(f"Fraud correctly detected: {true_positives:,}")
print(f"False positives: {total_flagged - true_positives:,}")
print(f"Precision: {precision:.4f} ({precision * 100:.2f}%)")
print(f"Recall: {recall:.4f} ({recall * 100:.2f}%)")
print("=====================================")
