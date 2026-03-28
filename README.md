# Heart Disease Prediction ML Project

## Overview

This project is an end-to-end machine learning project that predicts whether a patient is likely to have heart disease based on medical attributes such as age, blood pressure, cholesterol, maximum heart rate, and other clinical features. The project covers the full data science workflow including data preprocessing, exploratory data analysis, model training, evaluation, and deployment using a Streamlit dashboard.

---

## Problem Statement

Heart disease is one of the leading causes of death worldwide. Early prediction of heart disease can help in timely medical intervention and treatment. The objective of this project is to build a machine learning model that can predict the presence of heart disease using patient health data.

---

## Dataset

The dataset used in this project is taken from publicly available heart disease datasets (Kaggle/UCI).
The dataset contains approximately 630,000 records and multiple medical attributes.

### Features include:

* Age
* Sex
* Chest pain type
* Blood pressure
* Cholesterol
* Fasting blood sugar
* ECG results
* Maximum heart rate
* Exercise induced angina
* ST depression
* Slope of ST
* Number of vessels
* Thallium
* Heart disease (Target)

---

## Project Structure

heart-disease-ml-project/
│
├── dashboards/
│   └── app.py
├── data/
│   ├── raw/
│   └── processed/
├── images/
├── models/
│   └── model.pkl
├── notebooks/
│   └── eda.ipynb
├── reports/
│   └── report.md
├── src/
│   ├── data_preprocessing.py
│   ├── train_model.py
│   ├── evaluate.py
│   └── predict.py
├── README.md
├── requirements.txt
└── .gitignore

---

## Exploratory Data Analysis

Exploratory Data Analysis was performed to understand the dataset, feature distributions, correlations, and outliers.

### Key Insights

* The risk of heart disease increases with age.
* Higher cholesterol levels are associated with higher heart disease risk.
* Lower maximum heart rate is associated with higher heart disease risk.
* Exercise induced angina shows strong relationship with heart disease.
* ST depression and number of vessels are important predictors.

### Visualizations Created

* Heart disease distribution
* Feature distribution plots
* Correlation heatmap
* Outlier boxplots
* Age vs Heart disease
* Cholesterol vs Heart disease

---

## Data Preprocessing

The following preprocessing steps were performed:

* Removed duplicate records
* Handled missing values
* Renamed column names
* Feature selection
* Data cleaning
* Saved cleaned data into processed folder

---

## Model Training

Machine learning models were trained on the processed dataset.
The final model selected for prediction was:

* Random Forest Classifier

The model was trained using the training dataset and saved for future predictions.

---

## Model Evaluation

The model performance was evaluated using classification metrics:

* Accuracy
* Precision
* Recall
* F1 Score
* Confusion Matrix
* ROC Curve

These metrics help measure the performance of the classification model and its ability to correctly predict heart disease cases.

---

## Streamlit Dashboard

A Streamlit web application was built to allow users to enter patient details and get heart disease predictions.

### Run the Streamlit App

streamlit run dashboards/app.py

The dashboard allows user input such as:

* Age
* Blood Pressure
* Cholesterol
* Maximum Heart Rate
* Exercise Angina
* Other medical features

The app then predicts whether the patient is at risk of heart disease.

---

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn
* Streamlit
* Power BI
* Git
* GitHub

---

## Project Workflow

Raw Data → Data Cleaning → EDA → Feature Engineering → Model Training → Model Evaluation → Model Saving → Streamlit App → Dashboard

---

## Future Improvements

* Try advanced models like XGBoost
* Hyperparameter tuning
* Deploy model using FastAPI
* Deploy project on cloud platform
* Add real-time data input
* Improve dashboard visualization

---

## Author

**Shubham Panchal**
Aspiring Data Analyst | Data Science and Machine Learning
Focused on building real-world data projects and improving practical skills.
LinkedIn: [www.linkedin.com/in/shubham-panchal-a100282a8](http://www.linkedin.com/in/shubham-panchal-a100282a8)

