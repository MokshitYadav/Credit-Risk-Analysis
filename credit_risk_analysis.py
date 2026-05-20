import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('data/credit_risk_dataset.csv')

print("Shape:", df.shape)
print("\nColumns:\n", df.columns.tolist())
print("\nFirst 5 rows:\n", df.head())
print("\nData Types:\n", df.dtypes)
print("\nMissing Values:\n", df.isnull().sum())
print("\nLoan Status Value Counts:\n", df['loan_status'].value_counts())

print("\n--- DATA CLEANING ---")

df['person_emp_length'].fillna(df['person_emp_length'].median(), inplace=True)
df['loan_int_rate'].fillna(df['loan_int_rate'].median(), inplace=True)

df = df[df['person_age'] < 100]
df = df[df['person_emp_length'] < 60]

print("Missing Values after cleaning:\n", df.isnull().sum())
print("\nShape after cleaning:", df.shape)
print("\nCleaning Complete!")

print("\n--- EDA CHARTS ---")

plt.figure(figsize=(6,4))
df['loan_status'].value_counts().plot(kind='bar', color=['steelblue','tomato'])
plt.title('Loan Default Count')
plt.xlabel('Loan Status (0=No Default, 1=Default)')
plt.ylabel('Number of Applicants')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('outputs/chart1_loan_default_count.png')
plt.show()
print("Chart 1 saved!")

plt.figure(figsize=(8,5))
sns.countplot(data=df, x='person_home_ownership', hue='loan_status', palette=['steelblue','tomato'])
plt.title('Loan Default by Home Ownership')
plt.xlabel('Home Ownership')
plt.ylabel('Number of Applicants')
plt.tight_layout()
plt.savefig('outputs/chart2_default_by_homeownership.png')
plt.show()
print("Chart 2 saved!")

plt.figure(figsize=(8,5))
sns.boxplot(data=df, x='loan_status', y='loan_amnt', palette=['steelblue','tomato'])
plt.title('Loan Amount vs Default')
plt.xlabel('Loan Status (0=No Default, 1=Default)')
plt.ylabel('Loan Amount')
plt.tight_layout()
plt.savefig('outputs/chart3_loanamount_vs_default.png')
plt.show()
print("Chart 3 saved!")

plt.figure(figsize=(8,5))
sns.histplot(data=df, x='loan_int_rate', hue='loan_status', bins=30, palette=['steelblue','tomato'])
plt.title('Interest Rate Distribution by Default')
plt.xlabel('Interest Rate')
plt.ylabel('Count')
plt.tight_layout()
plt.savefig('outputs/chart4_interestrate_vs_default.png')
plt.show()
print("Chart 4 saved!")

plt.figure(figsize=(10,5))
sns.countplot(data=df, x='loan_intent', hue='loan_status', palette=['steelblue','tomato'])
plt.title('Loan Intent vs Default')
plt.xlabel('Loan Intent')
plt.ylabel('Number of Applicants')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('outputs/chart5_loanintent_vs_default.png')
plt.show()
print("Chart 5 saved!")

plt.figure(figsize=(8,5))
sns.boxplot(data=df, x='loan_status', y='person_income', palette=['steelblue','tomato'])
plt.title('Person Income vs Default')
plt.xlabel('Loan Status (0=No Default, 1=Default)')
plt.ylabel('Person Income')
plt.tight_layout()
plt.savefig('outputs/chart6_income_vs_default.png')
plt.show()
print("Chart 6 saved!")


from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.preprocessing import LabelEncoder

print("\n--- MACHINE LEARNING MODELS ---")

df_ml = df.copy()
df_ml = df_ml.fillna(df_ml.median(numeric_only=True))
print("Remaining missing values:", df_ml.isnull().sum().sum())
cat_cols = df_ml.select_dtypes(include='object').columns
le = LabelEncoder()
for col in cat_cols:
    df_ml[col] = le.fit_transform(df_ml[col])

X = df_ml.drop(columns=['loan_status'])
y = df_ml['loan_status']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    'Logistic Regression': LogisticRegression(),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = round(accuracy_score(y_test, y_pred) * 100, 2)
    auc = round(roc_auc_score(y_test, model.predict_proba(X_test)[:,1]) * 100, 2)
    results[name] = {'Accuracy': acc, 'AUC Score': auc}
    print(f"{name}: Accuracy = {acc}% | AUC = {auc}%")

print("\nBest Model:", max(results, key=lambda x: results[x]['Accuracy']))

model_names = list(results.keys())
accuracies = [results[m]['Accuracy'] for m in model_names]
auc_scores = [results[m]['AUC Score'] for m in model_names]

x = np.arange(len(model_names))
width = 0.35

plt.figure(figsize=(10,6))
plt.bar(x - width/2, accuracies, width, label='Accuracy', color='steelblue')
plt.bar(x + width/2, auc_scores, width, label='AUC Score', color='tomato')
plt.xlabel('Models')
plt.ylabel('Score (%)')
plt.title('ML Model Comparison — Accuracy vs AUC Score')
plt.xticks(x, model_names, rotation=15)
plt.legend()
plt.tight_layout()
plt.savefig('outputs/chart7_model_comparison.png')
plt.show()
print("Chart 7 - Model Comparison saved!")

rf_model = models['Random Forest']
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)

plt.figure(figsize=(10,6))
sns.barplot(data=feature_importance, x='Importance', y='Feature', palette='Reds_r')
plt.title('Top Features for Credit Risk Prediction')
plt.xlabel('Importance Score')
plt.ylabel('Feature')
plt.tight_layout()
plt.savefig('outputs/chart8_feature_importance.png')
plt.show()
print("Chart 8 (Feature Importance) saved")

from sklearn.metrics import roc_curve

plt.figure(figsize=(10,6))
for name, model in models.items():
    fpr, tpr, _ = roc_curve(y_test, model.predict_proba(X_test)[:,1])
    auc = results[name]['AUC Score']
    plt.plot(fpr, tpr, label=f'{name} (AUC = {auc}%)')

plt.plot([0,1], [0,1], 'k--', label='Random Guess')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve — All Models Comparison')
plt.legend()
plt.tight_layout()
plt.savefig('outputs/chart9_roc_curve.png')
plt.show()
print("Chart 9 (ROC Curve saved)")

df.to_csv('outputs/credit_clean_data.csv', index=False)
print("\nClean data exported for Power BI!")