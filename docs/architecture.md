# Transaction Risk Engine — System Architecture

# 1. Overview

The Transaction Risk Engine is a Python-based transaction monitoring application that uses a trained Random Forest classifier to identify potentially high-risk transactions.

The application combines machine learning, input validation, feature engineering, rule-based detection, SQLite storage and an interactive Streamlit dashboard.

# 2. System Workflow

```mermaid
flowchart TD
    A[Transaction Input] --> B[Input Validation]
    B --> C[Feature Engineering]
    C --> D[Trained Random Forest Model]
    D --> E[Risk Score]
    E --> F{Threshold Decision}
    F -->|Score >= Threshold| G[Flag for Review]
    F -->|Score < Threshold| H[Normal]
    G --> I[SQLite Database]
    H --> I
    I --> J[Streamlit Dashboard]
    J --> K[Alerts and Analytics]
```

# 3. Main Components

| Component | Responsibility |
|---|---|
| Streamlit | User interface and dashboard |
| Input Validator | Checks transaction inputs |
| Feature Engineering | Creates model features |
| Random Forest | Generates model risk scores |
| Predictor | Loads model and applies threshold |
| SQLite | Stores transactions and alerts |
| Pipeline | Connects validation, prediction and storage |

# 4. Machine Learning Workflow

The model was developed using chronological training and validation periods.

Feature ablation was performed to investigate suspiciously strong results from balance-related features. The reduced-feature model was selected for the final application.

The decision threshold was selected using validation data and evaluated on a later, unseen temporal test period.

# 5. Important Limitations

- PaySim is a synthetic transaction dataset, not real banking data.
- The model risk score is not a calibrated fraud probability.
- A flagged transaction indicates a need for review, not confirmed fraud.
- A normal prediction does not guarantee that a transaction is legitimate.
- Performance on synthetic data does not establish real-world fraud detection performance.