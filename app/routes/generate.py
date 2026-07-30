from fastapi import APIRouter
from app.schemas import GenerationRequest, GenerationResponse
from app.model_loader import gpt2_model, gpt2_tokenizer, device

router = APIRouter()

@router.post("/generate", response_model=GenerationResponse)
def generate_text(request: GenerationRequest):
    input_ids = gpt2_tokenizer(request.prompt, return_tensors="pt").input_ids.to(device)

    if request.strategy == "greedy":
        output_ids = gpt2_model.generate(input_ids, max_length=request.max_length)

    elif request.strategy == "beam":
        output_ids = gpt2_model.generate(
            input_ids, max_length=request.max_length,
            num_beams=5, no_repeat_ngram_size=2, early_stopping=True
        )

    elif request.strategy == "top_k":
        output_ids = gpt2_model.generate(
            input_ids, max_length=request.max_length,
            do_sample=True, top_k=50, temperature=0.8
        )

    elif request.strategy == "top_p":
        output_ids = gpt2_model.generate(
            input_ids, max_length=request.max_length,
            do_sample=True, top_p=0.92, top_k=0, temperature=0.8
        )

    else:
        output_ids = gpt2_model.generate(input_ids, max_length=request.max_length)

    generated_text = gpt2_tokenizer.decode(output_ids[0], skip_special_tokens=True)

    return GenerationResponse(
        prompt=request.prompt,
        generated_text=generated_text,
        strategy_used=request.strategy
    )