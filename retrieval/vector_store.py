"""
Builds and queries a Chroma vector store over code chunks, using the same
HuggingFace embedding model family from your earlier conversational RAG
notebook — no new concept here, just pointed at code chunks instead of docs.
"""
import chromadb
from langchain_huggingface import HuggingFaceEmbeddings
from config import CHROMA_DB_PATH, COLLECTION_NAME, EMBEDDING_MODEL, TOP_K_DENSE

_embeddings = None


def get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return _embeddings


def build_vector_store(chunks: list[dict]):
    """Embed all chunks and persist them to disk."""
    if not chunks:
        raise ValueError(
            "No chunks to index. Check that the repo path contains supported source files and that chunk_documents returned non-empty chunks."
        )

    valid_chunks = [c for c in chunks if c.get("content", "").strip()]
    if not valid_chunks:
        raise ValueError("No valid chunks to index after filtering out empty content.")

    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    collection = client.get_or_create_collection(COLLECTION_NAME)

    embeddings = get_embeddings()
    texts = [c["content"] for c in valid_chunks]
    vectors = embeddings.embed_documents(texts)

    ids = [f"{c['path']}::{c.get('symbol') or 'block'}::{c['start_line']}" for c in valid_chunks]
    metadatas = [{
        "path": c["path"],
        "language": c["language"],
        "symbol": c.get("symbol") or "",
        "start_line": c["start_line"],
        "end_line": c["end_line"],
    } for c in valid_chunks]

    # Chroma needs string IDs unique per item — dedupe just in case of collisions
    seen = set()
    final_ids, final_texts, final_vectors, final_meta = [], [], [], []
    for i, cid in enumerate(ids):
        if cid in seen:
            cid = f"{cid}_{i}"
        seen.add(cid)
        final_ids.append(cid)
        final_texts.append(texts[i])
        final_vectors.append(vectors[i])
        final_meta.append(metadatas[i])

    collection.upsert(
        ids=final_ids,
        embeddings=final_vectors,
        documents=final_texts,
        metadatas=final_meta,
    )
    return collection


def dense_search(query: str, top_k: int = TOP_K_DENSE) -> list[dict]:
    """Vector similarity search over the indexed codebase."""
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    collection = client.get_or_create_collection(COLLECTION_NAME)

    embeddings = get_embeddings()
    query_vector = embeddings.embed_query(query)

    results = collection.query(query_embeddings=[query_vector], n_results=top_k)

    hits = []
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]
    for doc, meta, dist in zip(docs, metas, distances):
        hits.append({"content": doc, "metadata": meta, "score": 1 - dist})
    return hits
