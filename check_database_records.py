
import sqlite3

conn = sqlite3.connect("data/riskengine.db")

print("\n===== SAVED TRANSACTIONS =====")

transactions = conn.execute("""
    SELECT * FROM transactions
""").fetchall()

for row in transactions:
    print(row)

print("\n===== FRAUD ALERTS =====")

alerts = conn.execute("""
    SELECT * FROM fraud_alerts
""").fetchall()

for row in alerts:
    print(row)

print("\n===== DATABASE SUMMARY =====")

print("Total transactions:", len(transactions))
print("Total fraud alerts:", len(alerts))

conn.close()
