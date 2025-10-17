import pandas as pd

# Load both CSVs
df_true = pd.read_csv('../../data/True.csv')
df_fake = pd.read_csv('../../data/Fake.csv')

# Har file me 'label' column add karo
df_true['label'] = 'REAL'
df_fake['label'] = 'FAKE'

# Dono ko combine karo
df = pd.concat([df_true, df_fake], ignore_index=True)

# Bas ek relevant column (title ya text) + label rakh lo
df_final = df[['title', 'text', 'label']]

# Save as one CSV
df_final.to_csv('../../data/fake_or_real_news.csv', index=False)
print('Combined CSV saved as fake_or_real_news.csv')
