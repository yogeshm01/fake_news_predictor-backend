import os
from joblib import load

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model.pkl')
model = load(MODEL_PATH)

def predict_news(news_text):
    prediction = model.predict([news_text])
    return 'REAL' if prediction[0] == 1 else 'FAKE'

if __name__ == "__main__":
    sample = "NASA launches new mission to Mars."
    print("Prediction:", predict_news(sample))
