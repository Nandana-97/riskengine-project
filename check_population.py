
from riskengine.config import Config
from riskengine.loader import DataLoader
from riskengine.population import create_development_sample

loader = DataLoader(Config())

development_df, total_legitimate = create_development_sample(
    loader,
    n_legitimate=200_000,
    test_mod=5,
    random_state=42,
)

print("\nDevelopment sample shape:", development_df.shape)

print("\nDevelopment fraud distribution:")
print(development_df["isFraud"].value_counts())

print("\nTotal development legitimate transactions:", total_legitimate)

print(
    "\nDevelopment sample fraud percentage:",
    development_df["isFraud"].mean() * 100,
)
