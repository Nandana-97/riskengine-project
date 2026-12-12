
from riskengine.config import Config
from riskengine.loader import DataLoader

loader = DataLoader(Config())

periods = {
    "Training (1-475)": (1, 475),
    "Validation (476-594)": (476, 594),
    "Future test (595-743)": (595, 743),
}

stats = {
    name: {"rows": 0, "fraud": 0}
    for name in periods
}

for chunk in loader.iter_chunks():

    for name, (start, end) in periods.items():

        selected = chunk[
            chunk["step"].between(start, end)
        ]

        stats[name]["rows"] += len(selected)
        stats[name]["fraud"] += int(
            selected["isFraud"].sum()
        )

print("\n========== TEMPORAL PERIOD ANALYSIS ==========")

for name, values in stats.items():

    rows = values["rows"]
    fraud = values["fraud"]

    legitimate = rows - fraud

    print(f"\n{name}")
    print(f"Transactions: {rows:,}")
    print(f"Fraud: {fraud:,}")
    print(f"Legitimate: {legitimate:,}")
    print(
        f"Fraud prevalence: {fraud / rows * 100:.4f}%"
        if rows else "Fraud prevalence: N/A"
    )

print("\n==============================================")
