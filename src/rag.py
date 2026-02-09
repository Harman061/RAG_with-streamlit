from src.config import GENERATION_MODEL, DUMMY_MODE
from src.embedder import embed_text
from src.vectordb import query_db

if not DUMMY_MODE:
    import google.generativeai as genai


def rag_answer(query):
    query_emb = embed_text(query)

    docs = query_db(query_emb)

    # Make sure docs is a list
    if not isinstance(docs, list):
        docs = [docs]

    if DUMMY_MODE:
        # Simple offline behavior: return the most relevant document snippet
        if len(docs) == 0:
            return "I don't know."
        return docs[0]

    context = "\n\n".join(docs)

    prompt = f"""
Use ONLY the following context to answer the question.
If the answer is not contained in the context, reply with: "I don't know."

Context:
{context}

Question:
{query}

Answer:
"""

    model = genai.GenerativeModel(GENERATION_MODEL)
    response = model.generate_content(prompt)
    return response.text
