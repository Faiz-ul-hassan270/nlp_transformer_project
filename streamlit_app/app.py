import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="NLP Transformer App", layout="centered")

st.title("🧠 NLP Transformer System")
st.write("Final Year Project - Sentiment Analysis, Generation, Summarization, Translation, NER")

task = st.sidebar.selectbox(
    "Choose a task",
    ["Sentiment Analysis", "Text Generation", "Summarization", "Translation", "Named Entity Recognition"]
)

# ---------------- SENTIMENT ANALYSIS ----------------
if task == "Sentiment Analysis":
    st.header("Sentiment Classification")
    user_text = st.text_area("Enter text to analyze:", "This movie was absolutely amazing!")

    if st.button("Analyze"):
        with st.spinner("Analyzing..."):
            response = requests.post(f"{API_URL}/classify", json={"text": user_text})
            result = response.json()

        st.success(f"**Sentiment:** {result['label']}")
        st.write(f"**Confidence:** {result['confidence']*100:.2f}%")
        st.progress(result['confidence'])

# ---------------- TEXT GENERATION ----------------
elif task == "Text Generation":
    st.header("GPT-2 Text Generation")
    prompt = st.text_area("Enter a prompt:", "The future of artificial intelligence is")
    strategy = st.selectbox("Generation strategy", ["greedy", "beam", "top_k", "top_p"])
    max_len = st.slider("Max length", 20, 150, 50)

    if st.button("Generate"):
        with st.spinner("Generating text..."):
            response = requests.post(
                f"{API_URL}/generate",
                json={"prompt": prompt, "strategy": strategy, "max_length": max_len}
            )
            result = response.json()

        st.write("**Generated Text:**")
        st.info(result["generated_text"])

# ---------------- SUMMARIZATION ----------------
elif task == "Summarization":
    st.header("Text Summarization (T5)")
    long_text = st.text_area("Enter text to summarize:", height=200)

    if st.button("Summarize"):
        with st.spinner("Summarizing..."):
            response = requests.post(f"{API_URL}/summarize", json={"text": long_text})
            result = response.json()

        st.write("**Summary:**")
        st.success(result["summary"])

# ---------------- TRANSLATION ----------------
elif task == "Translation":
    st.header("Machine Translation (T5)")
    text_to_translate = st.text_area("Enter English text:", "I am learning about transformers.")
    target_lang = st.selectbox("Translate to", ["French", "German"])

    if st.button("Translate"):
        with st.spinner("Translating..."):
            response = requests.post(
                f"{API_URL}/translate",
                json={"text": text_to_translate, "target_language": target_lang}
            )
            result = response.json()

        st.write(f"**Translation ({target_lang}):**")
        st.success(result["translated_text"])

# ---------------- NER ----------------
elif task == "Named Entity Recognition":
    st.header("Named Entity Recognition (BERT)")
    ner_text = st.text_area("Enter text:", "Elon Musk founded SpaceX in California.")

    if st.button("Extract Entities"):
        with st.spinner("Extracting entities..."):
            response = requests.post(f"{API_URL}/ner", json={"text": ner_text})
            result = response.json()

        st.write("**Entities Found:**")
        for entity in result["entities"]:
            st.write(f"🔹 **{entity['entity']}** — {entity['label']} (confidence: {entity['confidence']*100:.1f}%)")