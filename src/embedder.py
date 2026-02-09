from src.config import EMBEDDING_MODEL, DUMMY_MODE

if not DUMMY_MODE:
    import google.generativeai as genai

import hashlib

def _dummy_embedding(text, dim=16):
    h = hashlib.md5(text.encode("utf-8")).digest()
    vec = [((b % 128) / 128.0) for b in h]
    # ensure deterministic length
    if len(vec) >= dim:
        return vec[:dim]
    # pad if needed
    vec += [0.0] * (dim - len(vec))
    return vec

def embed_text(texts):
    """Return an embedding vector for a single string `texts`.

    This function returns a list[float]. If the project is running without
    a GEMINI API key it falls back to a deterministic dummy embedding.
    """
    if DUMMY_MODE:
        if isinstance(texts, list):
            return [_dummy_embedding(t) for t in texts]
        return _dummy_embedding(texts)

    try:
        response = genai.embed_content(
            model=EMBEDDING_MODEL,
            content=texts
        )
        return response["embedding"]
    except Exception:
        # graceful fallback to deterministic local embedding
        if isinstance(texts, list):
            return [_dummy_embedding(t) for t in texts]
        return _dummy_embedding(texts)
