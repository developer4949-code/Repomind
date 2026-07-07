"""
Central settings for RepoMind. Keep every tunable value here instead of
scattered through the codebase, so you can tweak one place when comparing
pipeline versions in the eval harness.
"""
import os
from dotenv import load_dotenv

load_dotenv()

# --- API keys (loaded from .env) ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# --- Models ---
# Primary: Groq versatile only.
PRIMARY_MODEL = "llama-3.3-70b-versatile"

# Low temperature everywhere: this is a factual-answer tool, not a creative one.
# See the project notes: temperature must stay low for both (a) grounded answers
# and (b) reproducible eval scoring.
TEMPERATURE = 0.1

# --- Embeddings (same model family you already used in your earlier notebook) ---
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# --- Storage ---
CHROMA_DB_PATH = "./chroma_db"
COLLECTION_NAME = "repomind_chunks"

# --- Chunking ---
MAX_CHUNK_LINES = 60          # fallback chunk size for non-Python files
CHUNK_OVERLAP_LINES = 5

# --- Retrieval ---
TOP_K_DENSE = 10               # vector search candidates
TOP_K_SPARSE = 10              # BM25 candidates
TOP_K_FINAL = 5                # after fusion/reranking, how many go to the LLM

# --- Agent ---
MAX_RETRIES = 1                # fail fast instead of long silent backoff retries
REQUEST_TIMEOUT = 30            # seconds
RECURSION_LIMIT = 8             # caps agent tool-call loops

SYSTEM_PROMPT = """You are RepoMind, a codebase Q&A assistant.

Rules you must follow:
1. Use the supplied code snippets and file references to answer the question.
2. If the code snippet does not answer the question, say so clearly.
3. Always cite the file path (and line numbers if available) for any claim
   about the code.
4. Do not hallucinate code or make up file references.
"""
