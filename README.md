![Transaction Risk Engine CI](https://github.com/Nandana-97/riskengine-project/actions/workflows/tests.yml/badge.svg)

# Transaction Risk Engine

An end-to-end transaction risk analysis application built with Python, machine learning, FastAPI, SQLite and Streamlit. It scores incoming transactions, flags high-risk activity for review, and stores transaction records and alerts.

## What it does

- Validates transaction inputs before processing.
- Engineers transaction and balance-related features.
- Uses a trained Random Forest model to generate a risk score.
- Applies a validation-selected threshold to flag transactions.
- Stores transactions and alerts in SQLite.
- Provides a Streamlit dashboard for exploring transactions and alerts.
- Exposes prediction and health-check endpoints through FastAPI.
- Includes automated tests and a GitHub Actions CI workflow.


# Application screenshots

# System overview
![System overview](assets/transaction-history.webp)

# Live transaction risk analyzer
![Live transaction risk analyzer](assets/transaction-analytics.png)

# Transaction analytics
![Transaction analytics](assets/live-transaction-analyzer.png)

# Transaction history
![Transaction history](assets/dashboard-overview.png)

The screenshots show demonstration transactions processed by the application. They are not real banking records.
The screenshots show demonstration transactions processed by the application. They are not real banking records.

## System architecture

```text
Transaction
    |
Input validation
    |
Feature engineering
    |
Random Forest prediction
    |
Risk score and threshold decision
    |
SQLite storage
    |
Streamlit dashboard / FastAPI response
```

See [System Architecture](docs/architecture.md) for component details.

## Model evaluation

The final Random Forest candidate was evaluated with a chronological split: training and validation used earlier simulated periods, while the final metrics below come from a later, unseen test period. The decision threshold was selected using validation data.

| Metric | Future test result |
|---|---:|
| Precision | 98.62% |
| Recall | 86.52% |
| F1-score | 92.17% |
| Average Precision | 98.28% |

**Future test population**
- Transactions: 123,580
- Fraudulent transactions: 1,654 (1.3384%)
- True positives: 1,431
- False positives: 20
- False negatives: 223

These results are from the synthetic PaySim dataset only. They are not evidence of equivalent performance on real banking transactions.

## Model explainability

The repository includes three complementary views of model behaviour:

- **Feature importance:** Random Forest impurity-based importance.
- **Permutation importance:** change in validation Average Precision when a feature is shuffled.
- **SHAP:** feature contributions for an individual prediction.

![Feature Importance](explainability/feature_importance.png)

![Permutation Importance](explainability/permutation_importance.png)

![SHAP Waterfall](explainability/shap_waterfall.png)

These methods describe model behaviour, not causality. Correlated features can affect importance estimates.

## Technology

Python 3.11 · Pandas · NumPy · scikit-learn · Streamlit · Plotly · FastAPI · SQLite · Docker · Pytest · SHAP

## Run locally

### 1. Clone and install

```bash
git clone https://github.com/Nandana-97/riskengine-project.git
cd riskengine-project

python -m venv venv
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the Streamlit dashboard

```bash
streamlit run app.py
```

### 3. Run the FastAPI service

In a separate terminal, activate the virtual environment and run:

```bash
uvicorn api:app --reload
```

Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) to try the API, or use `GET /health` to check service status and `POST /predict` to score a transaction.

Example request:

```json
{
  "step": 500,
  "type": "TRANSFER",
  "amount": 500000,
  "oldbalanceOrg": 500000,
  "newbalanceOrig": 0,
  "oldbalanceDest": 0,
  "newbalanceDest": 0
}
```

The response includes a transaction ID, risk score, flag value and status. The risk score is a model score, not a calibrated probability.

## Run with Docker Compose

Docker Desktop (or a compatible Docker Engine with Compose) is required.

```bash
docker compose up -d --build
```

The API is available at [http://localhost:8000](http://localhost:8000), with interactive documentation at [http://localhost:8000/docs](http://localhost:8000/docs). Compose creates a named volume for persistent SQLite data.

Stop the service:

```bash
docker compose down
```

The named database volume is retained when the service is stopped. To permanently remove the stored database as well, use `docker compose down -v`.

## Run tests

```bash
python -m pytest -v
```

The test suite uses temporary test data and databases; the full PaySim CSV is not required to run the tests. GitHub Actions runs the tests on pushes to and pull requests against `main`.

## Dataset and model

This project uses the [PaySim synthetic financial transaction dataset](https://www.kaggle.com/datasets/ealaxi/paysim1).

For model training and dataset exploration, download the CSV and place it at:

```text
data/raw/paysim.csv
```

The dataset is excluded from Git because of its size. The trained model artifact is included at `models/fraud_model.joblib`, so the dashboard and API can use the saved model without downloading the full dataset.

## Limitations

- PaySim is synthetic data, not real banking transaction data.
- Model risk scores are not calibrated fraud probabilities.
- A flagged transaction should be investigated; it is not confirmed fraud.
- A normal prediction does not guarantee that a transaction is legitimate.
- Results on PaySim do not establish real-world effectiveness.
- The rule-based detector is a separate baseline experiment, not part of the live Random Forest prediction path.

## Potential next steps

- Add an alert review and resolution workflow.
- Monitor model performance and data drift.
- Evaluate on appropriately authorized real transaction data.

---

Built with Python and machine learning.
