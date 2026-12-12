
import numpy as np
import pandas as pd


def create_stratified_sample(
    loader,
    n_legitimate=200_000,
    random_state=42,
):
    """
    Retain all fraud transactions and select a random sample
    of legitimate transactions across the complete dataset.

    Uses chunk reading to avoid loading the entire CSV.
    """

    rng = np.random.default_rng(random_state)

    fraud_chunks = []
    legitimate_sample = pd.DataFrame()

    total_fraud = 0
    total_legitimate = 0

    for chunk in loader.iter_chunks():

        fraud = chunk[chunk["isFraud"] == 1]
        legitimate = chunk[chunk["isFraud"] == 0]

        total_fraud += len(fraud)
        total_legitimate += len(legitimate)

        if not fraud.empty:
            fraud_chunks.append(fraud)

        if not legitimate.empty and n_legitimate > 0:

            candidates = legitimate.copy()

            candidates["_sample_key"] = rng.random(len(candidates))

            if not legitimate_sample.empty:
                candidates = pd.concat(
                    [legitimate_sample, candidates],
                    ignore_index=True,
                )

            legitimate_sample = (
                candidates.nsmallest(n_legitimate, "_sample_key")
                .reset_index(drop=True)
            )

    legitimate_sample = legitimate_sample.drop(
        columns=["_sample_key"]
    )

    fraud_sample = pd.concat(
        fraud_chunks,
        ignore_index=True,
    )

    final_sample = pd.concat(
        [fraud_sample, legitimate_sample],
        ignore_index=True,
    )

    final_sample = final_sample.sample(
        frac=1,
        random_state=random_state,
    ).reset_index(drop=True)

    print("\n========== SAMPLING SUMMARY ==========")
    print(f"Total transactions scanned: {total_fraud + total_legitimate:,}")
    print(f"Total fraud transactions: {total_fraud:,}")
    print(f"Total legitimate transactions: {total_legitimate:,}")
    print(f"Fraud transactions retained: {len(fraud_sample):,}")
    print(f"Legitimate transactions sampled: {len(legitimate_sample):,}")
    print(f"Final sample size: {len(final_sample):,}")
    print(f"Fraud percentage in sample: {final_sample['isFraud'].mean() * 100:.3f}%")
    print("======================================")

    return final_sample
