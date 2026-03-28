import os
import pandas as pd
import joblib

print("===================================")
print(" HEART DISEASE ML PROJECT CHECK ")
print("===================================\n")


# 1. Check Folder Structure

folders = [
    'data/raw',
    'data/processed',
    'models',
    'notebooks',
    'src',
    'dashboards',
    'reports'
]

print("Checking folders...")
for folder in folders:
    if os.path.exists(folder):
        print(f"Folder exists: {folder}")
    else:
        print(f"Missing folder: {folder}")


# 2. Check Important Files

files = [
    'data/raw/train.csv',
    'data/raw/test.csv',
    'data/processed/train_cleaned.csv',
    'data/processed/test_cleaned.csv',
    'models/model.pkl',
    'notebooks/eda.ipynb',
    'src/train_model.py',
    'src/predict.py',
    'src/evaluate.py',
    'dashboards/app.py',
    'README.md',
    'requirements.txt'
]

print("\nChecking files...")
for file in files:
    if os.path.exists(file):
        print(f"File exists: {file}")
    else:
        print(f"Missing file: {file}")


# 3. Test Data Loading

print("\nTesting data loading...")
try:
    df = pd.read_csv('data/processed/train_cleaned.csv')
    print("Processed data loaded successfully")
    print("Data shape:", df.shape)
except:
    print("Error loading processed data")

# 4. Test Model Loading

print("\nTesting model loading...")
try:
    model = joblib.load('models/model.pkl')
    print("Model loaded successfully")
except:
    print("Error loading model")

# 5. Test Prediction

print("\nTesting prediction...")
try:
    sample = df.drop(columns=['heart_disease']).iloc[0:1]
    pred = model.predict(sample)
    print("Prediction working")
    print("Sample Prediction:", pred)
except Exception as e:
    print("Prediction failed:", e)

print("\n===================================")
print(" PROJECT CHECK COMPLETE ")
print("===================================")