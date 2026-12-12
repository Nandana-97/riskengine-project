
from riskengine.config import Config
from riskengine.loader import DataLoader
from riskengine.sampling import create_stratified_sample

loader = DataLoader(Config())

df = create_stratified_sample(
    loader,
    n_legitimate=200_000,
    random_state=42,
)

print("\nSample shape:", df.shape)
print("\nFraud distribution:")
print(df["isFraud"].value_counts())

print("\nFraud percentage:")
print(df["isFraud"].mean() * 100)
