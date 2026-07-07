# RepoMind

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![GitHub](https://img.shields.io/badge/GitHub-Repomind-black?logo=github)](https://github.com/developer4949-code/Repomind)

RepoMind is a codebase question-answering assistant built around retrieval-augmented generation. It indexes a repository, builds searchable chunks from source files, and lets you ask questions about the codebase with grounded answers and file references.

## What this project does

RepoMind helps you explore a repository in natural language. The workflow is:

1. Scan a repository for supported source files.
2. Chunk the files into smaller, meaningful sections.
3. Build a vector and keyword search index.
4. Retrieve the most relevant context for a question.
5. Generate a grounded answer with citations to the referenced files.

This makes it useful for understanding unfamiliar code, locating implementation details, and quickly answering questions about how a project is structured.

## Core features

- Repository indexing from a local path or a GitHub URL
- Language-aware chunking for Python source and fallback chunking for other source files
- Hybrid retrieval using vector search and BM25 keyword search
- Structured answers with confidence and file references
- A simple Streamlit demo for interactive use
- A small evaluation harness to test answer quality over time

## Project structure

```text
repomind/
├── app.py                 # Streamlit demo interface
├── config.py              # Central configuration and environment settings
├── requirements.txt       # Python dependencies
├── .env.example           # Example environment file
├── agent/
│   ├── agent.py           # Main agent entry point
│   ├── schemas.py         # Structured output model for answers
│   └── tools.py           # Tools exposed to the agent
├── eval/
│   ├── eval_set.json      # Sample evaluation questions
│   └── run_eval.py        # Evaluation script
├── ingestion/
│   ├── loader.py          # Repository scanning and file loading
│   └── chunker.py         # Chunking logic
└── retrieval/
    ├── hybrid_search.py   # Hybrid retrieval logic
    ├── reranker.py        # Optional reranking logic
    └── vector_store.py    # Chroma-based vector store setup
```

## Quick start

### 1. Create and activate a virtual environment

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Copy the example env file and add your API key:

```bash
copy .env.example .env
```

Then update `.env` with your values, especially:

```env
GROQ_API_KEY=your_key_here
```

### 4. Index a repository

Index a local folder:

```bash
python -m ingestion.loader --repo-path .
```

You can also point it to a GitHub repository URL.

### 5. Ask a question from the terminal

```bash
python -m agent.agent --query "What does this repository do?"
```

### 6. Run the web demo

```bash
streamlit run app.py
```

## Evaluation

To run the built-in evaluation harness:

```bash
python -m eval.run_eval
```

This is useful when you change the retrieval or chunking pipeline and want to compare behavior over time.

## Notes

- The current agent implementation uses Groq through LangChain.
- The repository index is stored under the local Chroma database folder.
- Supported source extensions include Python, JavaScript, TypeScript, Java, and related JSX/TSX files.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
