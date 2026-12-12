
from pathlib import Path

import joblib
import pandas as pd

from riskengine.features import create_all_features


MODEL_PATH = Path("models/fraud_model.joblib")


class FraudPredictor:

    def __init__(self, model_path=MODEL_PATH):
        artifact = joblib.load(model_path)

        self.model = artifact["model"]
        self.threshold = artifact["threshold"]
        self.feature_columns = artifact["feature_columns"]

    def predict(self, transactions):

        # Accept either a DataFrame or a single transaction
        if isinstance(transactions, dict):
            transactions = pd.DataFrame([transactions])

        # Generate engineered features
        df = create_all_features(transactions)

        # Convert transaction type into model-compatible columns
        df = pd.get_dummies(
            df,
            columns=["type"],
            dtype="int8"
        )

        # Match the exact feature columns used during training
        X = df.reindex(
            columns=self.feature_columns,
            fill_value=0
        )

        # Generate model scores
        scores = self.model.predict_proba(X)[:, 1]

        # Apply the saved classification threshold
        results = transactions.copy()
        results["risk_score"] = scores
        results["is_flagged"] = (
            scores >= self.threshold
        ).astype("int8")

        return results
