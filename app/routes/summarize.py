from fastapi import APIRouter
from app.schemas import SummarizeRequest, SummarizeResponse, TranslateRequest, TranslateResponse
from app.model_loader import t5_model, t5_tokenizer, device

router = APIRouter()

@router.post("/summarize", response_model=SummarizeResponse)
def summarize_text(request: SummarizeRequest):
    input_text = "summarize: " + request.text
    inputs = t5_tokenizer(input_text, return_tensors="pt", max_length=512, truncation=True).to(device)

    summary_ids = t5_model.generate(**inputs, max_length=60, min_length=15, num_beams=4, early_stopping=True)
    summary = t5_tokenizer.decode(summary_ids[0], skip_special_tokens=True)

    return SummarizeResponse(original_text=request.text, summary=summary)


@router.post("/translate", response_model=TranslateResponse)
def translate_text(request: TranslateRequest):
    input_text = f"translate English to {request.target_language}: {request.text}"
    inputs = t5_tokenizer(input_text, return_tensors="pt").to(device)

    translation_ids = t5_model.generate(**inputs, max_length=60)
    translation = t5_tokenizer.decode(translation_ids[0], skip_special_tokens=True)

    return TranslateResponse(original_text=request.text, translated_text=translation)