
import numpy as np
import pandas as pd


def create_development_sample(
    loader,
    n_legitimate=200_000,
    test_mod=5,
    random_state=42,
):
    """
    Use 80% of source rows for development.
    Retain all development fraud cases and sample
    legitimate transactions across the development data.

    Every fifth original row is reserved for population testing.
    """

    rng = np.random.default_rng(random_state)

    fraud_chunks = []
    legitimate_sample = pd.DataFrame()

    total_development_fraud = 0
    total_development_legitimate = 0
    total_test_fraud = 0
    total_test_legitimate = 0

    row_offset = 0

    for chunk in loader.iter_chunks():

        row_numbers = np.arange(
            row_offset,
            row_offset + len(chunk),
        )

        test_mask = row_numbers % test_mod == 0
        development_mask = ~test_mask

        development = chunk.loc[development_mask]

        test = chunk.loc[test_mask]

        total_test_fraud += int(test["isFraud"].sum())
        total_test_legitimate += int((test["isFraud"] == 0).sum())

        fraud = development[development["isFraud"] == 1]
        legitimate = development[development["isFraud"] == 0]

        total_development_fraud += len(fraud)
        total_development_legitimate += len(legitimate)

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
                candidates.nsmallest(
                    n_legitimate,
                    "_sample_key",
                ).reset_index(drop=True)
            )

        row_offset += len(chunk)

    legitimate_sample = legitimate_sample.drop(
        columns=["_sample_key"]
    )

    fraud_sample = pd.concat(
        fraud_chunks,
        ignore_index=True,
    )

    development_sample = pd.concat(
        [fraud_sample, legitimate_sample],
        ignore_index=True,
    )

    development_sample = development_sample.sample(
        frac=1,
        random_state=random_state,
    ).reset_index(drop=True)

    print("\n========== POPULATION SPLIT ==========")
    print(f"Total source rows: {row_offset:,}")
    print(f"Development fraud: {total_development_fraud:,}")
    print(f"Development legitimate: {total_development_legitimate:,}")
    print(f"Development fraud retained: {len(fraud_sample):,}")
    print(f"Development legitimate sampled: {len(legitimate_sample):,}")
    print(f"Population test fraud: {total_test_fraud:,}")
    print(f"Population test legitimate: {total_test_legitimate:,}")
    print(
        "Population test fraud rate: "
        f"{total_test_fraud / (total_test_fraud + total_test_legitimate) * 100:.4f}%"
    )
    print("======================================")

    return development_sample, total_development_legitimate


def iter_population_test_chunks(
    loader,
    test_mod=5,
):
    """
    Yield every fifth original source row for population testing.
    Does not load the complete test set into memory.
    """

    row_offset = 0

    for chunk in loader.iter_chunks():

        row_numbers = np.arange(
            row_offset,
            row_offset + len(chunk),
        )

        test_mask = row_numbers % test_mod == 0

        test_chunk = chunk.loc[test_mask].copy()

        row_offset += len(chunk)

        if not test_chunk.empty:
            yield test_chunk
