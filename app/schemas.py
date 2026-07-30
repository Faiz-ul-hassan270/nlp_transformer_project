from pydantic import BaseModel
from typing import Optional

class TextRequest(BaseModel):
    text: str

class ClassificationResponse(BaseModel):
    text: str
    label: str
    confidence: float

class GenerationRequest(BaseModel):
    prompt: str
    strategy: str = "greedy"   # options: greedy, beam, top_k, top_p
    max_length: int = 50

class GenerationResponse(BaseModel):
    prompt: str
    generated_text: str
    strategy_used: str

class SummarizeRequest(BaseModel):
    text: str

class SummarizeResponse(BaseModel):
    original_text: str
    summary: str

class TranslateRequest(BaseModel):
    text: str
    target_language: str = "French"

class TranslateResponse(BaseModel):
    original_text: str
    translated_text: str

class NERResponse(BaseModel):
    text: str
    entities: list