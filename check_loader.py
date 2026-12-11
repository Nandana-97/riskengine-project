
import time
import pandas as pd

from riskengine.config import Config
from riskengine.loader import DataLoader

config = Config()
loader = DataLoader(config)

ROWS = 1_000_000

# Method 1: Read the CSV directly
start = time.perf_counter()

normal_df = pd.read_csv(
    config.raw_path,
    nrows=ROWS
)

normal_time = time.perf_counter() - start
normal_memory = normal_df.memory_usage(deep=True).sum() / (1024 ** 2)


# Method 2: Use DataLoader
start = time.perf_counter()

optimized_df = loader.load(nrows=ROWS)

optimized_time = time.perf_counter() - start
optimized_memory = (
    optimized_df.memory_usage(deep=True).sum() / (1024 ** 2)
)


# Display comparison
print("\nDATA LOADER COMPARISON")
print("----------------------")

print(f"Normal loading time: {normal_time:.2f} seconds")
print(f"Optimized loading time: {optimized_time:.2f} seconds")

print(f"\nNormal DataFrame memory: {normal_memory:.2f} MB")
print(f"Optimized DataFrame memory: {optimized_memory:.2f} MB")

print("\nData shapes:")
print("Normal:", normal_df.shape)
print("Optimized:", optimized_df.shape)
