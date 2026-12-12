from riskengine.loader import DataLoader
from riskengine.config import Config
from riskengine.features import create_all_features

config = Config()
loader = DataLoader(config)

# Load only 10,000 transactions for testing
df = loader.load(nrows=10_000)

# Generate new features
featured_df = create_all_features(df)

# Display original and engineered columns
print("\nFEATURE ENGINEERING RESULTS")
print("----------------------------")

columns = [
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "balance_difference",
    "balance_error",
    "balance_error_dest",
    "sender_balance_unchanged",
    "is_transfer",
    "is_cash_out",
]

print(featured_df[columns].head(10))

print("\nNew dataset shape:", featured_df.shape)
print("\nNew features:", [
    "balance_difference",
    "balance_error",
    "balance_error_dest",
    "sender_balance_unchanged",
    "is_transfer",
    "is_cash_out",
    "hour_of_day",
])