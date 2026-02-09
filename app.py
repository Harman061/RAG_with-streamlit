import os
import streamlit as st
from src.loader import load_pdf
from src.chunker import chunk_text
from src.embedder import embed_text
from src.vectordb import add_to_db
from src.rag import rag_answer

st.title("📘 Gemini RAG App (ChromaDB + Streamlit)")

# ensure data directories exist
os.makedirs("data/uploaded", exist_ok=True)
os.makedirs("data/chroma", exist_ok=True)

uploaded = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded:
    path = f"data/uploaded/{uploaded.name}"
    with open(path, "wb") as f:
        f.write(uploaded.read())

    st.success("PDF uploaded!")

    # Process PDF
    text = load_pdf(path)
    chunks = chunk_text(text)
    embeddings = [embed_text(chunk) for chunk in chunks]
    add_to_db(chunks, embeddings)

    st.success("Document indexed into vector DB!")

query = st.text_input("Ask a question:")

if st.button("Ask"):
    if query:
        answer = rag_answer(query)
        st.write("### Answer:")
        st.write(answer)
