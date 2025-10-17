import pandas as pd

# Path ko apne folder ke hisab se set karein
df = pd.read_csv('../data/fake_or_real_news.csv')

print(df.head())  # Sample rows dekho
print(df.columns)  # Column names dekho
print(df['label'].value_counts())  # FAKE/REAL count dekho
