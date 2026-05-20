import pandas as pd
import sqlite3

df = pd.read_csv('data/credit_risk_dataset.csv')

df['person_emp_length'].fillna(df['person_emp_length'].median(), inplace=True)
df['loan_int_rate'].fillna(df['loan_int_rate'].median(), inplace=True)
df = df[df['person_age'] < 100]
df = df[df['person_emp_length'] < 60]

conn = sqlite3.connect(':memory:')
df.to_sql('loans', conn, index=False, if_exists='replace')

print("SQL ANALYSIS")

q1 = pd.read_sql_query("SELECT loan_status, COUNT(*) as Total FROM loans GROUP BY loan_status", conn)
print("\nQ1 - Default Count:\n", q1)

q2 = pd.read_sql_query("SELECT loan_intent, COUNT(*) as Total, SUM(loan_status) as Defaults FROM loans GROUP BY loan_intent ORDER BY Defaults DESC", conn)
print("\nQ2 - Defaults by Loan Intent:\n", q2)

q3 = pd.read_sql_query("SELECT loan_grade, ROUND(AVG(loan_int_rate),2) as Avg_Interest, SUM(loan_status) as Defaults FROM loans GROUP BY loan_grade ORDER BY loan_grade", conn)
print("\nQ3 - Loan Grade Analysis:\n", q3)

q4 = pd.read_sql_query("SELECT loan_status, ROUND(AVG(person_income),2) as Avg_Income, ROUND(AVG(loan_amnt),2) as Avg_Loan FROM loans GROUP BY loan_status", conn)
print("\nQ4 - Income vs Loan Amount:\n", q4)

q5 = pd.read_sql_query("SELECT person_home_ownership, COUNT(*) as Total, SUM(loan_status) as Defaults FROM loans GROUP BY person_home_ownership ORDER BY Defaults DESC", conn)
print("\nQ5 - Defaults by Home Ownership:\n", q5)

q6 = pd.read_sql_query("SELECT loan_status, ROUND(AVG(loan_int_rate),2) as Avg_Interest_Rate FROM loans GROUP BY loan_status", conn)
print("\nQ6 - Average Interest Rate by Default:\n", q6)

conn.close()
print("\nSQL ANALYSIS COMPLETE")