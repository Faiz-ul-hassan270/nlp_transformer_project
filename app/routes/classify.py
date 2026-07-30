from fastapi import APIRouter
import torch
from app.schemas import TextRequest, ClassificationResponse
from app.model_loader import sentiment_model, sentiment_tokenizer, device

router = APIRouter()

LABELS = {0: "Negative", 1: "Positive"}

@router.post("/classify", response_model=ClassificationResponse)
def classify_sentiment(request: TextRequest):
    inputs = sentiment_tokenizer(
        request.text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=64
    ).to(device)

    with torch.no_grad():
        outputs = sentiment_model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)
        confidence, predicted_class = torch.max(probs, dim=1)

    return ClassificationResponse(
        text=request.text,
        label=LABELS[predicted_class.item()],
        confidence=round(confidence.item(), 4)
    )