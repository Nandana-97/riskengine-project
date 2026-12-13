![Transaction Risk Engine CI](https://github.com/Nandana-97/riskengine-project/actions/workflows/tests.yml/badge.svg)
# 🛡️ Transaction Risk Engine

An end-to-end machine learning application for transaction risk analysis and fraud detection using Python, Random Forest, SQLite and Streamlit.

# Overview

The Transaction Risk Engine analyzes financial transaction details and identifies potentially suspicious transactions using a trained Random Forest classifier.

It includes input validation, feature engineering, model-based risk scoring, automated alert storage and an interactive dashboard.

**Key capabilities**
- Transaction input validation
- Feature engineering and preprocessing
- Random Forest-based risk scoring
- Threshold-based transaction flagging
- SQLite transaction and alert storage
- Interactive Streamlit dashboard
- Chronological model evaluation

# Architecture

The application follows this workflow:

Transaction Input → Input Validation → Feature Engineering → Random Forest Prediction → Risk Decision → SQLite Storage → Streamlit Dashboard

See [System Architecture](docs/architecture.md) for details.

# Model Evaluation

The final candidate model was evaluated using a chronological split. The decision threshold was selected using validation data, and performance was measured on a later, unseen test period.

| Metric | Future Test Result |
|---|---:|
| Precision | 98.62% |
| Recall | 86.52% |
| F1-score | 92.17% |
| Average Precision (AP) | 98.28% |

**Future test population**
- Transactions: 123,580
- Fraudulent transactions: 1,654
- Fraud prevalence: 1.3384%
- True positives: 1,431
- False positives: 20
- False negatives: 223

The Random Forest was also compared against a rule-based baseline.

These results are specific to the synthetic PaySim dataset and should not be interpreted as expected performance on real banking transactions.

# Model Explainability

The project includes model explainability techniques to understand which transaction features influence fraud predictions.

# 1. Feature Importance

Uses Random Forest impurity-based feature importance to identify features that contribute most to the model's decision-making.

![Feature Importance](explainability/feature_importance.png)

# 2. Permutation Importance

Evaluates feature importance on the validation dataset by measuring the decrease in Average Precision when individual features are shuffled.

![Permutation Importance](explainability/permutation_importance.png)

# 3. SHAP Explanation

Uses SHAP (SHapley Additive exPlanations) to explain an individual transaction prediction and show how different features contribute to the model output.

![SHAP Waterfall](explainability/shap_waterfall.png)

These methods explain the model's learned behaviour; they do not establish causal relationships. Feature importance can also be affected by correlations between features.



# Technology Stack

- Python 3.11
- Pandas and NumPy
- Scikit-learn
- Streamlit
- Plotly
- SQLite
- Joblib
- Pytest

# Project Structure

```text
riskengine-project/
├── app.py
├── requirements.txt
├── README.md
├── docs/
│   └── architecture.md
├── models/
│   └── fraud_model.joblib
├── riskengine/
│   ├── config.py
│   ├── loader.py
│   ├── validator.py
│   ├── features.py
│   ├── rules.py
│   ├── sampling.py
│   ├── population.py
│   ├── predictor.py
│   ├── input_validator.py
│   ├── database.py
│   └── pipeline.py
├── training/
│   └── train_temporal_random_forest.py
├── evaluation/
│   ├── check_feature_ablation.py
│   ├── check_population_evaluation.py
│   └── test_temporal_random_forest.py
└── tests/
```

# Installation

Clone the repository:

```bash
git clone https://github.com/Nandana-97/riskengine-project.git
cd riskengine-project
```

Create and activate a virtual environment:

```bash
python -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

# Run the Dashboard

```bash
streamlit run app.py
```

The application opens in your browser.

Enter transaction details in the Live Transaction Risk Analyzer to generate a model risk score and transaction decision.

# Run Tests

```bash
python -m pytest -v
```

# Dataset

This project uses the PaySim synthetic financial transaction dataset.

Place the downloaded CSV file at:

```text
data/raw/paysim.csv
```

The dataset is excluded from Git because of its large size.

The trained model is included in the repository under `models/`.

# Important Limitations

- PaySim contains synthetic transactions, not real banking records.
- Model risk scores are not calibrated fraud probabilities.
- Flagged transactions require further investigation.
- A normal prediction does not guarantee a legitimate transaction.
- Performance on synthetic data does not establish real-world effectiveness.

# Future Improvements

- Alert review and resolution workflow
- Model monitoring and drift detection
- Improved dashboard analytics
- API integration for transaction scoring
- Evaluation on real, appropriately authorized transaction data

---

**Built with Python, Machine Learning and Streamlit.**