"""
Tools the agent can call. This is the direct application of the "Creating
Tools" / "Implementing Tools" lectures — each tool is a plain function with
a clear docstring (the LLM reads the docstring to decide when to use it).
"""
import os
from langchain_core.tools import tool
from retrieval.hybrid_search import hybrid_search


def search_codebase_impl(query: str) -> str:
    """Search the indexed codebase for code relevant to the query.
    Use this FIRST for any question about what the code does, where
    something is defined, or how something works. Returns the top
    matching code snippets along with their file paths and line numbers."""
    results = hybrid_search(query)
    if not results:
        return "No relevant code found for this query."

    formatted = []
    for r in results:
        meta = r["metadata"]
        path = meta.get("path", "unknown")
        start = meta.get("start_line", "?")
        end = meta.get("end_line", "?")
        formatted.append(f"--- {path} (lines {start}-{end}) ---\n{r['content']}")
    return "\n\n".join(formatted)


search_codebase = tool(search_codebase_impl)


@tool
def read_file(file_path: str, repo_root: str = ".") -> str:
    """Read the full contents of a specific file by its path relative to
    the repo root. Use this when search_codebase finds a relevant snippet
    but you need to see more of the surrounding file for full context."""
    full_path = os.path.join(repo_root, file_path)
    if not os.path.isfile(full_path):
        return f"File not found: {file_path}"
    try:
        with open(full_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    except OSError as e:
        return f"Error reading file: {e}"


@tool
def list_files(directory: str = ".", repo_root: str = ".") -> str:
    """List files and folders inside a given directory of the repo.
    Use this to understand the overall project structure when a question
    is about organization rather than a specific piece of logic."""
    full_path = os.path.join(repo_root, directory)
    if not os.path.isdir(full_path):
        return f"Directory not found: {directory}"
    entries = sorted(os.listdir(full_path))
    return "\n".join(entries) if entries else "(empty directory)"


ALL_TOOLS = [search_codebase, read_file, list_files]
