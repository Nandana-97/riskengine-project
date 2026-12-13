
import time
import pandas as pd

from riskengine.config import Config
from riskengine.loader import DataLoader
from riskengine.features import create_all_features
from riskengine.predictor import FraudPredictor

print("\n========== PERFORMANCE BASELINE ==========")

# 1. Load a representative dataset sample
loader = DataLoader(Config())

start = time.perf_counter()
df = loader.load(nrows=100_000)
load_time = time.perf_counter() - start

print(f"Rows loaded: {len(df):,}")
print(f"Data loading time: {load_time:.3f} seconds")

# 2. Measure feature engineering
start = time.perf_counter()
featured = create_all_features(df)
feature_time = time.perf_counter() - start

print(f"Feature engineering time: {feature_time:.3f} seconds")

# 3. Measure model loading
start = time.perf_counter()
predictor = FraudPredictor()
model_load_time = time.perf_counter() - start

print(f"Model loading time: {model_load_time:.3f} seconds")

# 4. Measure batch prediction
start = time.perf_counter()
predictions = predictor.predict(df)
prediction_time = time.perf_counter() - start

print(f"Prediction time: {prediction_time:.3f} seconds")
print(f"Prediction throughput: {len(df) / prediction_time:,.0f} rows/sec")

print("\n========== MEMORY USAGE ==========")
print(
    f"Input DataFrame: "
    f"{df.memory_usage(deep=True).sum() / 1024**2:.2f} MB"
)
print(
    f"Feature DataFrame: "
    f"{featured.memory_usage(deep=True).sum() / 1024**2:.2f} MB"
)

print("\n========== PREDICTION SUMMARY ==========")
print(f"Predictions generated: {len(predictions):,}")
print(f"Flagged transactions: {predictions['is_flagged'].sum():,}")

print("\n=========================================")
