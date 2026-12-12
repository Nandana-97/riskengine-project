
from riskengine.config import Config
from riskengine.loader import DataLoader

loader = DataLoader(Config())

fraud_by_step = {}
rows_by_step = {}

print("Scanning dataset by simulation step...")

for chunk in loader.iter_chunks():
    grouped = chunk.groupby("step", observed=True)["isFraud"].agg(
        ["count", "sum"]
    )

    for step, row in grouped.iterrows():
        step = int(step)

        rows_by_step[step] = (
            rows_by_step.get(step, 0) + int(row["count"])
        )

        fraud_by_step[step] = (
            fraud_by_step.get(step, 0) + int(row["sum"])
        )

steps = sorted(rows_by_step)

total_steps = len(steps)
cutoff_index = int(total_steps * 0.80)
cutoff_step = steps[cutoff_index]

training_rows = sum(
    rows_by_step[s] for s in steps if s < cutoff_step
)
training_fraud = sum(
    fraud_by_step[s] for s in steps if s < cutoff_step
)

test_rows = sum(
    rows_by_step[s] for s in steps if s >= cutoff_step
)
test_fraud = sum(
    fraud_by_step[s] for s in steps if s >= cutoff_step
)

print("\n========== TEMPORAL SPLIT ==========")
print("First simulation step:", steps[0])
print("Last simulation step:", steps[-1])
print("Total unique steps:", total_steps)
print("Temporal cutoff step:", cutoff_step)

print("\nDevelopment period:")
print("Rows:", f"{training_rows:,}")
print("Fraud:", f"{training_fraud:,}")

print("\nFuture test period:")
print("Rows:", f"{test_rows:,}")
print("Fraud:", f"{test_fraud:,}")
print(
    "Fraud percentage:",
    f"{test_fraud / test_rows * 100:.4f}%" if test_rows else "N/A",
)

print("====================================")
