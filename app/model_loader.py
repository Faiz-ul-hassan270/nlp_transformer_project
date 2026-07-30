import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    pipeline
)

device = torch.device("cpu")   # laptop pe CPU hi use karenge

print("Loading models... this happens only once when server starts.")

# ---- 1. Fine-tuned sentiment classifier (your own trained model) ----
SENTIMENT_MODEL_PATH = "saved_models/distilbert_sentiment_model"
sentiment_tokenizer = AutoTokenizer.from_pretrained(SENTIMENT_MODEL_PATH)
sentiment_model = AutoModelForSequenceClassification.from_pretrained(SENTIMENT_MODEL_PATH)
sentiment_model.to(device)
sentiment_model.eval()

# ---- 2. GPT-2 for text generation (downloads automatically from HuggingFace) ----
gpt2_tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2_model = AutoModelForCausalLM.from_pretrained("gpt2")
gpt2_model.to(device)
gpt2_model.eval()

# ---- 3. T5 for summarization + translation ----
t5_tokenizer = AutoTokenizer.from_pretrained("t5-small")
t5_model = AutoModelForSeq2SeqLM.from_pretrained("t5-small")
t5_model.to(device)
t5_model.eval()

# ---- 4. NER pipeline (pretrained BERT fine-tuned on NER) ----
ner_pipeline = pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple")

print("All models loaded successfully!")