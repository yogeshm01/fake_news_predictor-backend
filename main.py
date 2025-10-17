from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from model.predict import predict_news

app = FastAPI()

# CORS middleware setup (add this block AFTER app = FastAPI())
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],           # ["http://localhost:3000"] bhi likh sakte hain for safety
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class NewsRequest(BaseModel):
    text: str

class PredictionResponse(BaseModel):
    prediction: str

@app.post("/predict", response_model=PredictionResponse)
def get_prediction(request: NewsRequest):
    news_text = request.text
    result = predict_news(news_text)
    return {"prediction": result}
