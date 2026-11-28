import os

import torch
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer

LABELS = {0: "Negative", 1: "Neutral", 2: "Positive"}

# Use the local model folder if it exists, otherwise download from Hugging Face Hub.
LOCAL_DIR = "./roman-urdu-sentiment"
HF_REPO = os.getenv("HF_MODEL_REPO", "YOUR_HF_USERNAME/roman-urdu-sentiment")
SOURCE = LOCAL_DIR if os.path.isdir(LOCAL_DIR) else HF_REPO

# Load once at startup, not on every request.
tokenizer = AutoTokenizer.from_pretrained(SOURCE)
model = AutoModelForSequenceClassification.from_pretrained(SOURCE)
model.eval()

app = FastAPI(title="Jazbaat: Roman Urdu Sentiment Analyzer")


class TextIn(BaseModel):
    text: str = Field(min_length=1, max_length=1000)


@app.get("/health")
def health():
    return {"status": "ok", "model_source": SOURCE}


@app.post("/predict")
def predict(inp: TextIn):
    enc = tokenizer(inp.text, truncation=True, max_length=128, return_tensors="pt")
    with torch.no_grad():
        probs = torch.softmax(model(**enc).logits, dim=-1)[0]
    idx = int(probs.argmax())
    return {
        "label": LABELS[idx],
        "score": round(float(probs[idx]), 4),
        "probs": {LABELS[i]: round(float(probs[i]), 4) for i in range(3)},
    }


# Serve the web page from the same server (no CORS problems). Keep this last.
app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
