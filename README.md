# Heart Disease Prediction — ML Project

---

## What This Project Does

Heart disease is one of the leading causes of death globally. The earlier it gets flagged, the better the chances of timely treatment. This project builds a machine learning model that takes a patient's medical data — things like age, blood pressure, cholesterol, and heart rate — and predicts whether they are likely to have heart disease.

The full pipeline is covered here: from raw data to a working Streamlit dashboard where anyone can enter patient details and get a prediction on the spot.

---

## The Dataset

Source: Kaggle / UCI Heart Disease Dataset
Records: ~630,000 patient entries

### Features used:

- Age
- Sex
- Chest pain type
- Resting blood pressure
- Cholesterol
- Fasting blood sugar
- ECG results
- Maximum heart rate achieved
- Exercise-induced angina
- ST depression
- Slope of the ST segment
- Number of major vessels (0–3)
- Thallium stress test result
- Heart disease (Target — 0 or 1)

---

## Project Structure

```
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
```

---

## Exploratory Data Analysis

EDA was done to get a clear picture of the data before touching any models — understanding distributions, spotting correlations, and catching outliers early.

### What the data showed:

- Heart disease risk goes up steadily with age
- Higher cholesterol levels tend to line up with more cases
- Patients with lower maximum heart rates show higher risk
- Exercise-induced angina has a strong link to the target variable
- ST depression and vessel count came out as important predictors

### Visualizations created:

- Heart disease distribution (target balance)
- Feature distribution plots
- Correlation heatmap
- Outlier detection boxplots
- Age vs. heart disease
- Cholesterol vs. heart disease

---

## Data Preprocessing

Before training, the raw data went through a cleanup process:

- Removed duplicate records
- Handled missing values
- Renamed columns to readable labels
- Selected relevant features
- Saved the cleaned dataset to the `/data/processed/` folder

---

## Model Training

Multiple models were tested on the processed data. The one that performed best and was selected for final predictions:

**Random Forest Classifier**

The trained model is saved as `models/model.pkl` and loaded by the Streamlit app at runtime.

---

## Model Evaluation

The model was evaluated on a held-out test set using standard classification metrics:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix
- ROC Curve

These metrics together give a solid read on how well the model catches actual heart disease cases versus flagging false positives.

---

## Streamlit Dashboard

A web app was built using Streamlit so anyone can interact with the model without touching the code.

### To run it locally:

```bash
streamlit run dashboards/app.py
```

### What the dashboard takes as input:

- Age
- Blood Pressure
- Cholesterol
- Maximum Heart Rate
- Exercise-induced Angina
- Other clinical features

The app returns a prediction — at risk or not at risk — based on the values entered.

---

## Tech Stack

| Category | Tools |
|---|---|
| Language | Python |
| Data handling | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine learning | Scikit-learn |
| Web app | Streamlit |
| BI Dashboard | Power BI |
| Version control | Git, GitHub |

---

## Workflow Summary

```
Raw Data → Cleaning → EDA → Feature Engineering → Model Training → Evaluation → Model Saving → Streamlit App
```

---

## What Could Be Better (Future Work)

- Test gradient boosting models like XGBoost and LightGBM
- Run hyperparameter tuning (GridSearchCV / RandomizedSearchCV)
- Wrap the model in a FastAPI backend for cleaner API access
- Deploy on a cloud platform (AWS / GCP / Render)
- Hook up real-time or live patient data input
- Improve dashboard visuals and layout

---

## Author

**Shubham Panchal**
Data Science & Machine Learning | Focused on practical, end-to-end projects
LinkedIn: [linkedin.com/in/shubham-panchal-a100282a8](https://www.linkedin.com/in/shubham-panchal-a100282a8)
