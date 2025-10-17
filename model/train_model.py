import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from joblib import dump

# Load dataset
df = pd.read_csv('../../data/fake_or_real_news.csv')

# Encode labels robustly
y = df['label'].str.strip().str.upper().map({'REAL': 1, 'FAKE': 0})
X = df['title']

# Stratified split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, random_state=42, stratify=y
)

# Build pipeline
model = Pipeline([
    ('tfidf', TfidfVectorizer(stop_words='english', max_df=0.7)),
    ('clf', LogisticRegression())
])

# Train
model.fit(X_train, y_train)

# Evaluate
from sklearn.metrics import classification_report
print(classification_report(y_test, model.predict(X_test)))

# Save model
dump(model, 'model.pkl')
print('Model trained and saved as model.pkl')
