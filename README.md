# Credit Risk Analysis & Loan Default Prediction

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-FF6F00?style=for-the-badge&logo=scikitlearn&logoColor=white)
![SQL](https://img.shields.io/badge/SQL-4479A1?style=for-the-badge&logo=mysql&logoColor=white)
![Power BI](https://img.shields.io/badge/Power%20BI-F2C811?style=for-the-badge&logo=powerbi&logoColor=black)
![Git](https://img.shields.io/badge/Git-F05032?style=for-the-badge&logo=git&logoColor=white)

## Project Overview
Analyzed credit risk dataset of 32,581 loan applicants to predict loan default using multiple ML models. Compared 4 different machine learning algorithms to find the best performing model with 92.74% accuracy.

## Dataset
- Source: Credit Risk Dataset (Kaggle)
- Records: 32,581 loan applicants
- Features: 12 columns
- Target Variable: Loan Status (0=No Default, 1=Default)
- Default Rate: 21.8%

## Tools & Technologies
- Python, Pandas, NumPy, Matplotlib, Seaborn
- Scikit-Learn (Multiple ML Models)
- SQL (SQLite)
- Power BI Desktop

## ML Models Comparison

| Model | Accuracy | AUC Score |
|---|---|---|
| Logistic Regression | 82.05% | 80.73% |
| Decision Tree | 88.04% | 83.28% |
| Random Forest | 92.74% | 92.77% |
| Gradient Boosting | 91.95% | 91.95% |

**Best Model: Random Forest — 92.74% Accuracy!**

## Key Findings
- Default Rate: 21.8% (6,825 out of 31,679 applicants)
- Medical & Debt Consolidation loans default most
- Renters default significantly more than homeowners
- Defaulters earn 30% less income (₹49,962 vs ₹71,028)
- Higher interest rate = higher default risk (13.12% vs 10.46%)
- Grade D loans have highest number of defaults (2,089)

## How to Run

```bash
# Clone the repository
git clone https://github.com/MokshitYadav/Credit-Risk-Analysis.git

# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn

# Run main analysis
python credit_risk_analysis.py

# Run SQL analysis
python credit_sql_analysis.py
```

## Project Structure

Credit-Risk-Analysis/
│
├── data/
│   └── credit_risk_dataset.csv
│
├── outputs/
│   ├── chart1_loan_default_count.png
│   ├── chart2_default_by_homeownership.png
│   ├── chart3_loanamount_vs_default.png
│   ├── chart4_interestrate_vs_default.png
│   ├── chart5_loanintent_vs_default.png
│   ├── chart6_income_vs_default.png
│   ├── chart7_model_comparison.png
│   ├── chart8_feature_importance.png
│   ├── chart9_roc_curve.png
│   ├── credit_clean_data.csv
│   └── Credit_Risk_Dashboard_Screenshot.png
│
├── credit_risk_analysis.py
├── credit_sql_analysis.py
├── Credit_Risk_Dashboard.pbix
└── README.md

## Dashboard Preview
![Dashboard](outputs/Credit_Risk_Dashboard_Screenshot.png.png)

## Author
**Mokshit Yadav**
BBA Finance | NDIM, GGSIPU
📧 mokshityadav21@gmail.com
[LinkedIn](https://linkedin.com/in/mokshit-yadav) | [GitHub](https://github.com/MokshitYadav)
