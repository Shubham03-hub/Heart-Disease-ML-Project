import pandas as pd

def clean_data(path):
    df = pd.read_csv(path)

    df = df.drop_duplicates()

    df['HeartDisease'] = df['HeartDisease'].map({'Presence':1, 'Absence':0})

    df = df.dropna()

    return df

if __name__ == "__main__":
    df = clean_data('../data/train.csv')
    df.to_csv('../data/cleaned_data.csv', index=False)
