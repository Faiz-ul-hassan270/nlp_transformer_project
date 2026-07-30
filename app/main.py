from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routes import classify, generate, summarize, ner

app = FastAPI(
    title="NLP Transformer API",
    description="Final Year Project - Sentiment Analysis, Text Generation, Summarization, Translation, NER",
    version="1.0"
)

# allows Streamlit (running on a different port) to call this API without being blocked
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(classify.router, tags=["Classification"])
app.include_router(generate.router, tags=["Generation"])
app.include_router(summarize.router, tags=["Summarization & Translation"])
app.include_router(ner.router, tags=["Named Entity Recognition"])

@app.get("/")
def home():
    return {"message": "NLP API is running. Visit /docs for interactive API documentation."}