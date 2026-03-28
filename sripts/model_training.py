import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

print("Loading data...")

df = pd.read_csv('data/processed/train_cleaned.csv')

df.columns = [
    'id', 'age', 'sex', 'chest_pain_type', 'bp', 'cholesterol',
    'fbs_over_120', 'ekg_results', 'max_hr', 'exercise_angina',
    'st_depression', 'slope_st', 'num_vessels', 'thallium',
    'heart_disease'
]

X = df.drop(['heart_disease', 'id'], axis=1)
y = df['heart_disease']

print("Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training model...")

# FAST MODEL
model = RandomForestClassifier(
    n_estimators=50,
    max_depth=5,
    random_state=42
)

model.fit(X_train, y_train)

print("Testing model...")
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

print("Saving model...")
os.makedirs('models', exist_ok=True)
joblib.dump(model, 'models/model.pkl')

print("MODEL SAVED SUCCESSFULLY")