
import pandas as pd

PATH = "data/raw/paysim.csv"

# Loading the dataset
df = pd.read_csv(PATH, nrows=None)

print("SHAPE (rows, columns):", df.shape)

print("\nCOLUMN TYPES:")
print(df.dtypes)

print("\nMEMORY (MB):", round(df.memory_usage(deep=True).sum() / 1e6, 1))

print("\nFIRST 5 ROWS:")
print(df.head())

print("\nMISSING VALUES PER COLUMN:")
print(df.isna().sum())

print("\nDUPLICATE ROWS:", df.duplicated().sum())

print("\nTRANSACTIONS BY TYPE:")
print(df["type"].value_counts())

fraud_rate = df["isFraud"].mean() * 100

print(f"\nFRAUD COUNT: {df['isFraud'].sum()} ({fraud_rate:.3f}% of all rows)")

print("\nFRAUD COUNT BY TYPE:")
print(df.groupby("type")["isFraud"].sum())

print("\nAMOUNT SUMMARY, FRAUD vs NORMAL:")
print(df.groupby("isFraud")["amount"].describe().round(0))
