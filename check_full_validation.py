
from riskengine.loader import DataLoader
from riskengine.config import Config
from riskengine.validator import DataValidator

config = Config()

loader = DataLoader(config)
df = loader.load(nrows=100_000)

validator = DataValidator()
report = validator.validate(df)

print("\nVALIDATION REPORT")
print("-----------------")

for check, result in report.items():
    print(f"{check}: {result}")
