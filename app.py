from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import os

app = FastAPI(title="SMS Spam Filter API")

# Allow frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the trained pipeline (using relative path for Render hosting)
model_path = os.path.join(os.path.dirname(__file__), "model", "spam_classifier.pkl")
model = joblib.load(model_path)

class MessageInput(BaseModel):
    message: str

@app.get("/")
def home():
    return {"status": "Spam Filter API is running!"}

@app.post("/predict")
def predict(data: MessageInput):
    prediction = int(model.predict([data.message])[0])
    probabilities = model.predict_proba([data.message])[0]

    return {
        "message": data.message,
        "prediction": "Spam" if prediction == 1 else "Ham",
        "spam_probability": round(float(probabilities[1]), 4),
    }
