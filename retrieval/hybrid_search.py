"""
Hybrid search: combines BM25 (good for exact symbol/keyword matches, e.g.
"getWeather" or "JWT_SECRET") with dense vector search (good for conceptual
matches, e.g. "where do we validate the auth token") and fuses the two
ranked lists with Reciprocal Rank Fusion (RRF).

This is the single most-cited fix for naive RAG's weakest spot: vector-only
search regularly misses exact identifier matches because embeddings care
about *meaning*, not exact tokens.
"""
import re
from rank_bm25 import BM25Okapi
from retrieval.vector_store import dense_search
from config import TOP_K_SPARSE, TOP_K_DENSE, TOP_K_FINAL

_bm25_index = None
_bm25_corpus = None  # list of {"content":..., "metadata":...}


def _tokenize(text: str) -> list[str]:
    """Simple tokenizer good enough for code: splits on non-alphanumeric,
    but also splits camelCase / snake_case so 'getWeather' matches 'weather'."""
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)   # camelCase -> camel Case
    text = re.sub(r'[_\-/.]', ' ', text)                # snake_case, paths
    tokens = re.findall(r'[a-zA-Z0-9]+', text.lower())
    return tokens


def build_bm25_index(chunks: list[dict]):
    """Call this once after chunking (alongside build_vector_store) to keep
    the sparse index in sync with the dense index."""
    global _bm25_index, _bm25_corpus
    if not chunks:
        _bm25_index = None
        _bm25_corpus = []
        return None

    _bm25_corpus = chunks
    tokenized = [_tokenize(c["content"]) for c in chunks]
    _bm25_index = BM25Okapi(tokenized)
    return _bm25_index


def sparse_search(query: str, top_k: int = TOP_K_SPARSE) -> list[dict]:
    if _bm25_index is None:
        return []  # no sparse index built yet — caller should fall back to dense-only
    scores = _bm25_index.get_scores(_tokenize(query))
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [{"content": _bm25_corpus[i]["content"], "metadata": _bm25_corpus[i], "score": scores[i]}
            for i in ranked if scores[i] > 0]


def _reciprocal_rank_fusion(*ranked_lists, k: int = 60) -> list[dict]:
    """Combine multiple ranked lists into one, scoring each item by
    sum(1 / (k + rank)) across all the lists it appears in. Standard RRF."""
    scores: dict[str, float] = {}
    items: dict[str, dict] = {}
    for ranked_list in ranked_lists:
        for rank, item in enumerate(ranked_list):
            key = item["content"]
            scores[key] = scores.get(key, 0) + 1.0 / (k + rank + 1)
            items[key] = item
    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [items[key] for key, _ in fused]


def hybrid_search(query: str, top_k: int = TOP_K_FINAL) -> list[dict]:
    """The function your agent's `search_codebase` tool should call."""
    dense_hits = dense_search(query, top_k=TOP_K_DENSE)
    sparse_hits = sparse_search(query, top_k=TOP_K_SPARSE)
    fused = _reciprocal_rank_fusion(dense_hits, sparse_hits)
    return fused[:top_k]
