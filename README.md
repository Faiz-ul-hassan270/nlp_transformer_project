<div align="center">

# 🧠 NLP Transformer System
### Text Understanding & Generation Powered by Transformer Architectures

*A full-stack Natural Language Processing system built from first principles — from a hand-coded transformer to a production-style API and web application.*

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/🤗%20Transformers-FFD21E?style=for-the-badge)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

</div>

---

## 📖 Overview

This project is an end-to-end **Natural Language Processing system** built around modern Transformer architectures. It covers the complete lifecycle of an applied NLP product — from implementing the attention mechanism *from scratch*, to fine-tuning pretrained language models, to serving predictions through a REST API with an interactive web front-end.

Rather than treating transformers as a black box imported from a library, this project builds the architecture layer by layer — multi-head attention, positional encoding, residual connections — before layering pretrained models like **BERT**, **DistilBERT**, **GPT-2**, and **T5** on top for real, task-specific results.

**In short:** this is not just a script that calls an API — it's a demonstration of understanding *why* each component exists, and *how* they compose into a working product.

---

## ✨ Key Features

| Capability | Description |
|---|---|
| 🔍 **Sentiment Analysis** | Fine-tuned DistilBERT classifier trained on SST-2, served with confidence scores |
| ✍️ **Text Generation** | GPT-2 powered generation with 4 decoding strategies (greedy, beam search, top-k, nucleus/top-p) |
| 📝 **Summarization** | Abstractive summarization using T5's text-to-text framework |
| 🌍 **Machine Translation** | English → French / German translation via T5 |
| 🏷️ **Named Entity Recognition** | Dual NER pipeline — spaCy (rule-based/statistical) vs. fine-tuned BERT (`dslim/bert-base-NER`) — compared side by side |
| ⚙️ **Custom Transformer** | A hand-built transformer encoder (multi-head attention, positional encoding, feed-forward layers) implemented from scratch in PyTorch |
| 🔤 **Custom Tokenizer** | A Byte-Pair Encoding (BPE) tokenizer trained from raw text, alongside WordPiece and SentencePiece comparisons |
| 📊 **Full Evaluation Suite** | Accuracy, F1, confusion matrices, BLEU score, and perplexity |
| ⚡ **Model Optimization** | Dynamic quantization benchmarking (size reduction & inference speedup) |
| 🌐 **REST API** | FastAPI backend exposing every capability as a documented, testable endpoint |
| 🎨 **Interactive Web App** | Streamlit front-end for live, no-code interaction with every model |

---

## 🏗️ System Architecture

```
┌─────────────────┐        HTTP/JSON        ┌──────────────────────┐
│  Streamlit UI    │ ──────────────────────▶ │   FastAPI Backend    │
│  (Frontend)      │ ◀────────────────────── │   (REST API)         │
└─────────────────┘                          └──────────┬───────────┘
                                                          │
                                          ┌───────────────┼───────────────┐
                                          ▼               ▼               ▼
                                  ┌──────────────┐ ┌─────────────┐ ┌─────────────┐
                                  │ DistilBERT    │ │   GPT-2      │ │   T5-small   │
                                  │ (fine-tuned)  │ │ (generation) │ │ (summ./tran.)│
                                  └──────────────┘ └─────────────┘ └─────────────┘
                                                          │
                                                          ▼
                                                 ┌─────────────────┐
                                                 │ spaCy + BERT-NER │
                                                 └─────────────────┘
```

---

## 🧩 Tech Stack

<table>
<tr>
<td valign="top" width="33%">

**Core & Modeling**
- Python 3.9+
- PyTorch
- HuggingFace Transformers
- HuggingFace Tokenizers
- HuggingFace Datasets

</td>
<td valign="top" width="33%">

**NLP Utilities**
- spaCy
- NLTK
- scikit-learn
- HuggingFace `evaluate`

</td>
<td valign="top" width="33%">

**Application Layer**
- FastAPI
- Uvicorn
- Pydantic
- Streamlit
- Requests

</td>
</tr>
</table>

---

## 🤖 Models Used

| Model | Architecture | Role in This Project |
|---|---|---|
| **DistilBERT** | Encoder-only (bidirectional) | Fine-tuned for sentiment classification on SST-2 |
| **BERT-base** | Encoder-only (bidirectional) | Baseline comparisons, NER via `dslim/bert-base-NER` |
| **GPT-2** | Decoder-only (unidirectional) | Text generation with multiple decoding strategies |
| **T5-small** | Encoder-decoder | Summarization and translation (text-to-text) |
| **Custom Mini-Transformer** | Encoder-only, built from scratch | Educational implementation proving architectural understanding |

---

## 📂 Project Structure

```
nlp_project/
│
├── saved_models/
│   └── distilbert_sentiment_model/     # Fine-tuned classifier (config, weights, tokenizer)
│
├── app/                                 # FastAPI backend
│   ├── main.py                          # Application entry point
│   ├── schemas.py                       # Pydantic request/response models
│   ├── model_loader.py                  # Loads all models once at startup
│   └── routes/
│       ├── classify.py                  # /classify — sentiment analysis
│       ├── generate.py                  # /generate — text generation
│       ├── summarize.py                 # /summarize, /translate
│       └── ner.py                       # /ner — named entity recognition
│
├── streamlit_app/
│   └── app.py                           # Interactive web frontend
│
├── notebooks/                           # Google Colab notebooks (Phases 1–9)
│
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone & set up the environment

```bash
git clone <your-repo-url>
cd nlp_project

python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # macOS/Linux

pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 2. Run the backend API

```bash
uvicorn app.main:app --reload --port 8000
```
Interactive API docs will be available at **http://127.0.0.1:8000/docs**

### 3. Run the frontend (in a new terminal)

```bash
streamlit run streamlit_app/app.py
```
Opens automatically at **http://localhost:8501**

> ⏳ **First run note:** GPT-2, T5, and the NER model download automatically from HuggingFace the first time the API starts (~1.2 GB total). Subsequent runs load instantly from local cache.

---

## 🔌 API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/classify` | `POST` | Returns sentiment label (Positive/Negative) with confidence score |
| `/generate` | `POST` | Generates text given a prompt and decoding strategy |
| `/summarize` | `POST` | Returns an abstractive summary of input text |
| `/translate` | `POST` | Translates English text to French or German |
| `/ner` | `POST` | Extracts named entities with confidence scores |

**Example request:**
```bash
curl -X POST http://127.0.0.1:8000/classify \
  -H "Content-Type: application/json" \
  -d '{"text": "This movie was absolutely fantastic!"}'
```

**Example response:**
```json
{
  "text": "This movie was absolutely fantastic!",
  "label": "Positive",
  "confidence": 0.9871
}
```

---

## 📊 Results Snapshot

| Metric | Value |
|---|---|
| Sentiment Classification Accuracy | ~90%+ on SST-2 validation subset |
| F1 Score | Comparable to accuracy, confirming balanced performance |
| Quantized Model Size Reduction | ~60–70% smaller than original |
| Inference Speedup (Quantized) | Noticeably faster CPU inference, minimal accuracy loss |

*(Exact numbers depend on training subset size and hardware — see the evaluation notebook for full figures and confusion matrices.)*

---

## 🎓 What This Project Demonstrates

- ✅ Implementing the **Transformer architecture from scratch** — attention, positional encoding, residual connections, layer normalization
- ✅ Training a **custom BPE tokenizer** and comparing it against WordPiece/SentencePiece
- ✅ **Fine-tuning** a pretrained transformer for a downstream task
- ✅ Applying **four distinct decoding strategies** for text generation
- ✅ Benchmarking **encoder-only vs. decoder-only vs. encoder-decoder** architectures on the tasks they're best suited for
- ✅ Rigorous **evaluation** using classification and generation-specific metrics
- ✅ **Model optimization** via quantization for deployment efficiency
- ✅ Shipping a model behind a **production-style REST API** with an interactive frontend

---

## 🔮 Future Enhancements

- [ ] Multilingual support (zero-shot & few-shot)
- [ ] Retrieval-Augmented Generation (RAG) integration
- [ ] Real-time streaming responses
- [ ] Model monitoring & drift detection
- [ ] Containerized deployment via Docker
- [ ] CI/CD pipeline for automated retraining

---

## 📄 License

This project was developed as a final year academic project for educational purposes.

---

<div align="center">

**Built with 🧠 and a lot of debugging — from raw attention math to a working web app.**

</div>
