"""
Optional but high-impact: re-scores the top hybrid_search candidates with a
cross-encoder, which reads the (query, chunk) pair *together* — much more
accurate than the independent-embedding similarity used in dense_search,
just too slow to run over the whole codebase, so we only apply it to the
top ~20 candidates after hybrid search has already narrowed things down.

Add this once the basic agent is working end-to-end — it's a quality
upgrade, not a blocker for getting something running.
"""
from sentence_transformers import CrossEncoder

_reranker = None


def get_reranker():
    global _reranker
    if _reranker is None:
        # Small, fast, free, no API key needed.
        _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _reranker


def rerank(query: str, candidates: list[dict], top_k: int = 5) -> list[dict]:
    if not candidates:
        return []
    reranker = get_reranker()
    pairs = [(query, c["content"]) for c in candidates]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    return [c for c, _ in ranked[:top_k]]
