# 🤖 Machine_Learning_Exam

This project was developed as part of the **Machine Learning for Data Science Examination**.  
The notebook and interactive dashboard focus on **predicting the risk of job loss due to AI-driven automation** using South African labour force data.

---

## 📘 Project Overview

The goal of this project is to identify occupations and demographic groups most at risk of job displacement due to automation.  
By leveraging machine learning and interactive visualization, the dashboard serves as a **decision-support tool** for policymakers, labour unions, and industry stakeholders.

---

## 🧱 Repository Structure

Machine_Learning_Exam/
│
├── Machine_Learning_Exam.ipynb # Main analysis notebook (data cleaning, EDA, modeling)
├── app.py # Streamlit dashboard for interactive exploration
├── merged_df.pkl # Serialized dataset used by the dashboard
├── requirements.txt # List of Python dependencies
└── README.md # Project documentation (this file)


---

## 🧩 Project Components

### 1. **Data Acquisition & Preprocessing**
- Dataset merged from labour survey data and automation probability sources.  
- Cleaned, standardized, and prepared for analysis.
- Missing data handled using median imputation and category placeholders.

### 2. **Feature Engineering**
- Encoded categorical variables (industry, education, gender).  
- Created derived features: `High_Risk` and `Age_Band`.  
- Selected core predictors relevant to automation risk.

### 3. **Exploratory Data Analysis**
- Distribution and correlation analysis for automation probability.  
- Visual insights on automation risk by industry, education, and gender.

### 4. **Model Building**
- Trained a **Random Forest Classifier** to predict high automation risk.  
- Evaluated using accuracy, precision, recall, and F1-score metrics.  
- Interpreted model using feature importance analysis.

### 5. **Streamlit Dashboard**
An interactive decision-support tool with:
- Sidebar filters (industry, education, age range).  
- EDA view with plots and metrics.  
- Model performance metrics and confusion matrix.  
- Explainability view showing key feature influences.  
- “Policy Notes” summarizing findings in plain language.
