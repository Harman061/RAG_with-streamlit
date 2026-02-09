import os
import math

# Try to use chromadb when available; otherwise provide a simple in-memory
# fallback so the app can run offline for testing.
try:
    import chromadb
    from chromadb.config import Settings
    CHROMA_AVAILABLE = True
except Exception:
    CHROMA_AVAILABLE = False

if CHROMA_AVAILABLE:
    os.makedirs("data/chroma", exist_ok=True)
    try:
        client = chromadb.Client(
            Settings(chroma_db_impl="duckdb+parquet", persist_directory="data/chroma")
        )

        def get_collection():
            return client.get_or_create_collection(
                name="docs",
                metadata={"hnsw:space": "cosine"}
            )
    except Exception:
        # If client construction fails (breaking changes / migration),
        # disable chroma usage and fall back to the in-memory store.
        CHROMA_AVAILABLE = False
        client = None

# simple in-memory store (always available as a fallback)
_store = {"ids": [], "embeddings": [], "documents": []}

def add_to_db(texts, embeddings):
    if CHROMA_AVAILABLE:
        col = get_collection()
        ids = [f"chunk-{i}" for i in range(len(texts))]
        col.add(ids=ids, embeddings=embeddings, documents=texts)
        try:
            client.persist()
        except Exception:
            pass
    else:
        for t, emb in zip(texts, embeddings):
            _store["ids"].append(f"chunk-{len(_store['ids'])}")
            _store["embeddings"].append(emb)
            _store["documents"].append(t)

def _cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)

def query_db(query_embedding, n=3):
    if CHROMA_AVAILABLE:
        col = get_collection()
        result = col.query(query_embeddings=[query_embedding], n_results=n)
        return result["documents"][0]

    # in-memory search
    scores = []
    for doc, emb in zip(_store["documents"], _store["embeddings"]):
        try:
            score = _cosine(query_embedding, emb)
        except Exception:
            score = 0.0
        scores.append((score, doc))

    scores.sort(key=lambda x: x[0], reverse=True)
    return [doc for _, doc in scores[:n]]
