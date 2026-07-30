from fastapi import APIRouter
from app.schemas import TextRequest, NERResponse
from app.model_loader import ner_pipeline

router = APIRouter()

@router.post("/ner", response_model=NERResponse)
def extract_entities(request: TextRequest):
    results = ner_pipeline(request.text)

    entities = [
        {
            "entity": r["word"],
            "label": r["entity_group"],
            "confidence": round(float(r["score"]), 4)
        }
        for r in results
    ]

    return NERResponse(text=request.text, entities=entities)