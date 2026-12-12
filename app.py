
import streamlit as st
import pandas as pd
import plotly.express as px

from riskengine.database import RiskDatabase
from riskengine.pipeline import TransactionPipeline


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Transaction Risk Engine",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ Transaction Risk Engine")
st.caption("AI-powered transaction monitoring and fraud detection")


# ---------------- BACKEND ----------------

db = RiskDatabase()


@st.cache_resource
def get_pipeline():
    return TransactionPipeline()


pipeline = get_pipeline()


# ---------------- REFRESH ----------------

if st.button("🔄 Refresh Dashboard"):
    st.rerun()


# Fetch latest database records
summary = db.get_summary()
transactions = db.get_all_transactions(limit=1000)
alerts = db.get_fraud_alerts(limit=1000)

df = pd.DataFrame(transactions)
alerts_df = pd.DataFrame(alerts)


# ---------------- KPI CARDS ----------------

st.subheader("System Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Transactions",
    summary["total_transactions"]
)

col2.metric(
    "Fraud Alerts",
    summary["flagged_transactions"]
)

col3.metric(
    "Normal Transactions",
    summary["total_transactions"] - summary["flagged_transactions"]
)

col4.metric(
    "Average Risk Score",
    f'{summary["average_risk_score"]:.2%}'
)

st.divider()


# ---------------- LIVE TRANSACTION ANALYZER ----------------

st.subheader("🔍 Live Transaction Risk Analyzer")

st.write(
    "Enter transaction details to evaluate them using "
    "the trained Random Forest model."
)

with st.form("transaction_form"):

    col1, col2 = st.columns(2)

    with col1:

        step = st.number_input(
            "Simulation Step (hour)",
            min_value=1,
            value=None,
            step=1,
            placeholder="Enter simulation hour"
        )

        transaction_type = st.selectbox(
            "Transaction Type",
            ["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT"]
        )

        amount = st.number_input(
            "Transaction Amount",
            min_value=0.0,
            value=None,
            placeholder="Enter transaction amount"
        )

        oldbalanceOrg = st.number_input(
            "Sender Balance Before",
            min_value=0.0,
            value=None,
            placeholder="Enter sender's previous balance"
        )

    with col2:

        newbalanceOrig = st.number_input(
            "Sender Balance After",
            min_value=0.0,
            value=None,
            placeholder="Enter sender's new balance"
        )

        oldbalanceDest = st.number_input(
            "Receiver Balance Before",
            min_value=0.0,
            value=None,
            placeholder="Enter receiver's previous balance"
        )

        newbalanceDest = st.number_input(
            "Receiver Balance After",
            min_value=0.0,
            value=None,
            placeholder="Enter receiver's new balance"
        )

    submitted = st.form_submit_button(
        "🚀 Analyze Transaction",
        use_container_width=True
    )


# ---------------- PROCESS TRANSACTION ----------------

if submitted:

    required_values = {
        "Simulation Step": step,
        "Transaction Amount": amount,
        "Sender Balance Before": oldbalanceOrg,
        "Sender Balance After": newbalanceOrig,
        "Receiver Balance Before": oldbalanceDest,
        "Receiver Balance After": newbalanceDest
    }

    missing_fields = [
        name
        for name, value in required_values.items()
        if value is None
    ]

    if missing_fields:

        st.error(
            "Please enter all required fields: "
            + ", ".join(missing_fields)
        )

    else:

        transaction = {
            "step": int(step),
            "type": transaction_type,
            "amount": amount,
            "oldbalanceOrg": oldbalanceOrg,
            "newbalanceOrig": newbalanceOrig,
            "oldbalanceDest": oldbalanceDest,
            "newbalanceDest": newbalanceDest
        }

        try:

            result = pipeline.process_transaction(transaction)

            st.session_state["latest_result"] = result
            st.session_state["latest_transaction"] = transaction

        except (ValueError, TypeError) as error:

            st.error(f"Invalid transaction: {error}")

        except Exception as error:

            st.error(f"Transaction processing failed: {error}")


# ---------------- PREDICTION RESULT ----------------

if "latest_result" in st.session_state:

    result = st.session_state["latest_result"]

    st.divider()
    st.subheader("Prediction Result")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Transaction ID",
        result["transaction_id"]
    )

    col2.metric(
        "Model Risk Score",
        f'{result["risk_score"]:.4f}'
    )

    col3.metric(
        "Decision",
        result["status"]
    )

    if result["is_flagged"] == 1:

        st.error(
            "🚨 HIGH RISK: Transaction flagged for review."
        )

    else:

        st.success(
            "✅ NORMAL: Transaction was not flagged."
        )

    st.caption(
        "Risk score is a model output, not a calibrated fraud probability. "
        "A normal decision does not guarantee that a transaction is legitimate."
    )


st.divider()


# ---------------- FRAUD ALERTS ----------------

st.subheader("🚨 Open Fraud Alerts")

if not alerts_df.empty:

    st.dataframe(
        alerts_df,
        use_container_width=True,
        hide_index=True
    )

else:

    st.success("No open fraud alerts.")


st.divider()


# ---------------- ANALYTICS ----------------

st.subheader("📊 Transaction Analytics")

if not df.empty:

    col1, col2 = st.columns(2)

    with col1:

        type_counts = (
            df["transaction_type"]
            .value_counts()
            .reset_index()
        )

        type_counts.columns = ["Transaction Type", "Count"]

        fig_type = px.pie(
            type_counts,
            names="Transaction Type",
            values="Count",
            hole=0.55,
            title="Transaction Type Distribution"
        )

        st.plotly_chart(
            fig_type,
            use_container_width=True
        )

    with col2:

        risk_counts = pd.DataFrame({
            "Category": ["Flagged", "Normal"],
            "Count": [
                int(df["is_flagged"].sum()),
                int((df["is_flagged"] == 0).sum())
            ]
        })

        fig_risk = px.bar(
            risk_counts,
            x="Category",
            y="Count",
            color="Category",
            title="Flagged vs Normal Transactions",
            text="Count"
        )

        st.plotly_chart(
            fig_risk,
            use_container_width=True
        )

    st.subheader("Model Risk Score Distribution")

    fig_score = px.histogram(
        df,
        x="risk_score",
        color="is_flagged",
        nbins=20,
        title="Distribution of Model Risk Scores",
        labels={
            "risk_score": "Model Risk Score",
            "is_flagged": "Flagged"
        }
    )

    st.plotly_chart(
        fig_score,
        use_container_width=True
    )

    st.caption(
        "Risk scores are model outputs, not calibrated fraud probabilities. "
        "Charts reflect the latest 1,000 stored transactions."
    )

else:

    st.info("No transaction data available for analytics.")


st.divider()


# ---------------- TRANSACTION HISTORY ----------------

st.subheader("📋 Transaction History")

if not df.empty:

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

else:

    st.info("No transactions recorded yet.")


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "Transaction Risk Engine | Random Forest | "
    "SQLite | Python | Streamlit"
)
