# src/data_preprocessing.py

import pandas as pd
import os

# Ensure processed folder exists
os.makedirs('data/processed', exist_ok=True)

# Load raw data
train_df = pd.read_csv('data/raw/train.csv')
test_df = pd.read_csv('data/raw/test.csv')

def clean(df):
    """
    Clean the dataset:
    - Remove duplicates
    - Fill missing numeric values with mean
    """
    df = df.copy()
    
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    
    # Fill missing numeric values with mean
    numeric_cols = df.select_dtypes(include='number').columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
    
    return df

# Clean datasets
train_cleaned = clean(train_df)
test_cleaned = clean(test_df)

# Save cleaned datasets
train_cleaned.to_csv('data/processed/train_cleaned.csv', index=False)
test_cleaned.to_csv('data/processed/test_cleaned.csv', index=False)

print("Data preprocessing completed successfully!")