import sqlite3
from pathlib import Path


class RiskDatabase:

    def __init__(self, db_path="data/riskengine.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.create_tables()

    def get_connection(self):
        return sqlite3.connect(self.db_path)

    def create_tables(self):
        with self.get_connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS transactions (
                    transaction_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    step INTEGER NOT NULL,
                    transaction_type TEXT NOT NULL,
                    amount REAL NOT NULL,
                    risk_score REAL NOT NULL,
                    is_flagged INTEGER NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS fraud_alerts (
                    alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    transaction_id INTEGER NOT NULL,
                    risk_score REAL NOT NULL,
                    alert_status TEXT DEFAULT 'OPEN',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (transaction_id)
                    REFERENCES transactions(transaction_id)
                )
            """)

    def save_transaction(self, transaction, prediction):
        with self.get_connection() as conn:
            cursor = conn.execute("""
                INSERT INTO transactions (
                    step, transaction_type, amount,
                    risk_score, is_flagged
                )
                VALUES (?, ?, ?, ?, ?)
            """, (
                int(transaction["step"]),
                str(transaction["type"]),
                float(transaction["amount"]),
                float(prediction["risk_score"]),
                int(prediction["is_flagged"])
            ))

            transaction_id = cursor.lastrowid

            if prediction["is_flagged"] == 1:
                conn.execute("""
                    INSERT INTO fraud_alerts (
                        transaction_id, risk_score
                    )
                    VALUES (?, ?)
                """, (
                    transaction_id,
                    float(prediction["risk_score"])
                ))

            return transaction_id

    def get_all_transactions(self, limit=100):
        with self.get_connection() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("""
                SELECT * FROM transactions
                ORDER BY transaction_id DESC
                LIMIT ?
            """, (limit,)).fetchall()

            return [dict(row) for row in rows]

    def get_fraud_alerts(self, limit=100):
        with self.get_connection() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("""
                SELECT
                    a.alert_id,
                    a.transaction_id,
                    t.transaction_type,
                    t.amount,
                    a.risk_score,
                    a.alert_status,
                    a.created_at
                FROM fraud_alerts a
                JOIN transactions t
                    ON a.transaction_id = t.transaction_id
                WHERE a.alert_status = 'OPEN'
                ORDER BY a.alert_id DESC
                LIMIT ?
            """, (limit,)).fetchall()

            return [dict(row) for row in rows]

    def get_summary(self):
        with self.get_connection() as conn:
            row = conn.execute("""
                SELECT
                    COUNT(*) AS total_transactions,
                    SUM(is_flagged) AS flagged_transactions,
                    AVG(risk_score) AS average_risk_score
                FROM transactions
            """).fetchone()

            return {
                "total_transactions": row[0],
                "flagged_transactions": row[1] or 0,
                "average_risk_score": row[2] or 0.0
            }
