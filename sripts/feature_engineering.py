import pandas as pd
from sklearn.preprocessing import StandardScaler

df = pd.read_csv('../data/cleaned_data.csv')

# Age Group
df['AgeGroup'] = pd.cut(df['Age'], bins=[20,40,60,80], labels=[0,1,2])

# Scale numeric
scaler = StandardScaler()
num_cols = ['BP','Cholesterol','MaxHR']

df[num_cols] = scaler.fit_transform(df[num_cols])

df.to_csv('../data/final_data.csv', index=False)
