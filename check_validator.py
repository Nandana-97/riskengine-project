
import pandas as pd
from riskengine.validator import DataValidator

df = pd.DataFrame({
    "amount": [500, 1000, 2000],
    "type": ["PAYMENT", "TRANSFER", "UNKNOWN"],
})

validator = DataValidator()

report = validator.validate(df)

print(report)
