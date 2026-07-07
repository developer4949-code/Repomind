"""
Chunks source files for embedding. This is the single biggest quality lever
for code RAG: splitting by function/class boundaries (instead of fixed
character windows) means a chunk is never "half a function" — the most
common cause of bad retrieval in naive RAG over code.

Python: uses the `ast` module to find real function/class boundaries.
Other languages (Java/JS/TS): falls back to a simple line-window chunker,
with a TODO to plug in a proper parser (tree-sitter) later — see notes below.
"""
import ast
from config import MAX_CHUNK_LINES, CHUNK_OVERLAP_LINES


def chunk_python_file(path: str, content: str) -> list[dict]:
    """Split a Python file into one chunk per top-level function/class.
    Falls back to whole-file chunking if the file fails to parse."""
    chunks = []
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return chunk_generic(path, content)

    lines = content.splitlines()
    nodes = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]

    if not nodes:
        return chunk_generic(path, content)

    for node in nodes:
        start = node.lineno - 1
        end = getattr(node, "end_lineno", start + 1)
        snippet = "\n".join(lines[start:end])
        chunks.append({
            "path": path,
            "language": "py",
            "symbol": node.name,
            "kind": type(node).__name__,
            "start_line": start + 1,
            "end_line": end,
            "content": snippet,
        })
    return chunks


def chunk_generic(path: str, content: str) -> list[dict]:
    """Fallback: sliding window over lines for languages without a parser
    plugged in yet (Java/JS/TS). Replace with tree-sitter chunking once you
    need higher quality on non-Python repos."""
    lines = content.splitlines()
    chunks = []
    step = MAX_CHUNK_LINES - CHUNK_OVERLAP_LINES
    for start in range(0, len(lines), step):
        end = min(start + MAX_CHUNK_LINES, len(lines))
        snippet = "\n".join(lines[start:end])
        if not snippet.strip():
            continue
        chunks.append({
            "path": path,
            "language": path.split(".")[-1],
            "symbol": None,
            "kind": "block",
            "start_line": start + 1,
            "end_line": end,
            "content": snippet,
        })
        if end == len(lines):
            break
    return chunks


def chunk_documents(docs: list[dict]) -> list[dict]:
    """Route each file to the right chunker based on language."""
    all_chunks = []
    for doc in docs:
        if doc["language"] == "py":
            all_chunks.extend(chunk_python_file(doc["path"], doc["content"]))
        else:
            all_chunks.extend(chunk_generic(doc["path"], doc["content"]))
    return all_chunks
