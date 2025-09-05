"""
Service for retrieving relevant documents and context for RAG.
"""
import os, pickle
from functools import lru_cache
from typing import List, Dict, Any
import faiss
from sentence_transformers import SentenceTransformer
from app.config import settings

class IndexNotReady(RuntimeError): ...

@lru_cache(maxsize=1)
def _load():
    idx = os.path.join(settings.INDICES_DIR, "faiss.index")
    meta = os.path.join(settings.INDICES_DIR, "faiss_meta.pkl")
    embn = os.path.join(settings.INDICES_DIR, "embedder_name.txt")
    if not (os.path.exists(idx) and os.path.exists(meta) and os.path.exists(embn)):
        raise IndexNotReady("Index not built. Run: python scripts/ingest.py")
    index = faiss.read_index(idx)
    with open(meta, "rb") as f: docs = pickle.load(f)
    with open(embn, "r", encoding="utf-8") as f: emb_model = f.read().strip()
    embedder = SentenceTransformer(emb_model)
    return index, docs, embedder

def retrieve(query: str, k: int = 5) -> List[Dict[str, Any]]:
    index, docs, embedder = _load()
    q = embedder.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(q)
    D, I = index.search(q, k)
    results: List[Dict[str, Any]] = []
    for idx, score in zip(I[0], D[0]):
        d = docs[int(idx)].copy()
        d["score"] = float(score)
        results.append(d)
    return results
