"""
Walks a repository and yields (file_path, source_code) pairs for supported
languages, skipping noise like .git, node_modules, build artifacts, etc.

Usage:
    python -m ingestion.loader --repo-path /path/to/repo
"""
import argparse
import os
import subprocess
import tempfile
import urllib.parse
from contextlib import contextmanager

SUPPORTED_EXTENSIONS = {".py", ".java", ".js", ".ts", ".jsx", ".tsx"}

IGNORE_DIRS = {
    ".git", "node_modules", "venv", "env", "__pycache__",
    "build", "dist", "target", ".idea", ".vscode", "chroma_db",
}


def is_git_url(repo_path: str) -> bool:
    """Detect git clone URLs or HTTP(S) repository URLs."""
    candidate = repo_path.strip()
    if candidate.startswith("git@"):
        return True
    parsed = urllib.parse.urlparse(candidate)
    return parsed.scheme in {"http", "https", "git", "ssh"} and parsed.netloc != ""


@contextmanager
def clone_repo_to_temp(repo_url: str):
    with tempfile.TemporaryDirectory(prefix="repomind_clone_") as tempdir:
        try:
            subprocess.run(
                ["git", "clone", repo_url, tempdir],
                check=True,
                capture_output=True,
                text=True,
            )
        except FileNotFoundError as exc:
            raise RuntimeError("Git is required to index GitHub URLs. Install Git and try again.") from exc
        except subprocess.CalledProcessError as exc:
            stderr = (exc.stderr or exc.stdout or "").strip()
            raise RuntimeError(
                f"Failed to clone '{repo_url}'. Git output:\n{stderr}"
            ) from exc
        yield tempdir


def _load_local_repo(repo_path: str):
    docs = []
    for path in find_source_files(repo_path):
        ext = os.path.splitext(path)[1]
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
        except OSError:
            continue
        if not content.strip():
            continue
        docs.append({
            "path": os.path.relpath(path, repo_path),
            "language": ext.lstrip("."),
            "content": content,
        })
    return docs


def load_repo(repo_path: str):
    """Return list of {path, language, content} dicts for the whole repo."""
    if is_git_url(repo_path):
        with clone_repo_to_temp(repo_path) as local_repo_path:
            return _load_local_repo(local_repo_path)
    return _load_local_repo(repo_path)


def find_source_files(repo_path: str):
    """Yield absolute paths to every source file worth indexing."""
    for root, dirs, files in os.walk(repo_path):
        dirs[:] = [d for d in dirs if d not in IGNORE_DIRS]
        for fname in files:
            ext = os.path.splitext(fname)[1]
            if ext in SUPPORTED_EXTENSIONS:
                yield os.path.join(root, fname)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-path", required=True, help="Path to the repo to index")
    args = parser.parse_args()

    from ingestion.chunker import chunk_documents
    from retrieval.vector_store import build_vector_store

    print(f"Scanning {args.repo_path} ...")
    docs = load_repo(args.repo_path)
    print(f"Found {len(docs)} source files.")

    chunks = chunk_documents(docs)
    print(f"Produced {len(chunks)} chunks.")

    build_vector_store(chunks)
    print("Indexing complete. Vector store saved to ./chroma_db")


if __name__ == "__main__":
    main()
