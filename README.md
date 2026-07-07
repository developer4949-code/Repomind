# RepoMind v2 — Production-Grade Codebase Q&A Agent

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![GitHub](https://img.shields.io/badge/GitHub-Repomind-black?logo=github)](https://github.com/developer4949-code/Repomind)

A RAG **agent** (not a fixed chain) that answers questions about a codebase using
hybrid retrieval, language-aware chunking, tool calling, structured output, and
an eval harness — built on everything from the LangChain agents/tools/structured-output
curriculum, applied to one real project instead of separate toy notebooks.

## Why this design

| Problem with "naive RAG" (your earlier notebook) | Fix in this project |
|---|---|
| Fixed-size character chunking splits functions in half | `ingestion/chunker.py` — chunks by function/class for Python, falls back to logical blocks for other languages |
| Vector search alone misses exact symbol/function names | `retrieval/hybrid_search.py` — combines BM25 (keyword) + vector search, fused with Reciprocal Rank Fusion |
| Agent calls a tool but doesn't use the result in its answer | Explicit system prompt instructing grounded answers + low temperature (0.1) |
| No way to know if a change made retrieval better or worse | `eval/run_eval.py` — a fixed Q&A set scored every time you change the pipeline |
| Groq free tier rate limit (30 RPM) breaks the demo | `agent/agent.py` — currently uses Groq only; make sure your `GROQ_API_KEY` is available |
| Unstructured text answers can't be rendered nicely in a UI | `agent/schemas.py` — Pydantic `CodeAnswer` model with file references |

## Folder structure

```
repomind/
├── .env.example          # copy to .env and fill in your keys
├── requirements.txt
├── config.py             # central settings (model names, paths, temperature)
├── ingestion/
│   ├── loader.py         # walks a repo, reads source files
│   └── chunker.py        # AST-aware chunking (Python) + fallback chunking
├── retrieval/
│   ├── vector_store.py   # Chroma + HuggingFace embeddings (same as your notebook)
│   ├── hybrid_search.py  # BM25 + vector fusion (RRF)
│   └── reranker.py       # optional cross-encoder reranking
├── agent/
│   ├── tools.py          # search_codebase, read_file, list_files
│   ├── schemas.py        # Pydantic structured output models
│   └── agent.py          # create_agent + Groq/Gemini fallback
├── eval/
│   ├── eval_set.json     # sample Q&A pairs — REPLACE with real questions about YOUR repo
│   └── run_eval.py       # scores the pipeline against eval_set.json
└── app.py                # Streamlit demo UI
```

## Setup

```bash
cd repomind
python -m venv venv
source venv/bin/activate          # venv\Scripts\activate on Windows
pip install -r requirements.txt
cp .env.example .env              # then fill in GROQ_API_KEY
```

## Usage

**1. Index a codebase:**
```bash
python -m ingestion.loader --repo-path /path/to/your/repo
```
This chunks the repo and stores embeddings in `./chroma_db`.

**2. Ask questions from the terminal:**
```bash
python -m agent.agent --query "What does the get_weather function do?"
```

**3. Run the eval harness (do this after every pipeline change):**
```bash
python -m eval.run_eval
```

**4. Launch the demo UI:**
```bash
streamlit run app.py
```

## What to build first (matches your course progress)

1. `ingestion/` + `retrieval/vector_store.py` — you already know this part from your conversational RAG notebook. Just point it at a real repo instead of a few PDFs/docs.
2. `agent/tools.py` — apply the "Creating Tools" lecture directly: wrap your retriever in a `@tool` function.
3. `agent/agent.py` — apply `create_agent` + middleware lectures: build the agent, add the Groq→Gemini fallback.
4. `agent/schemas.py` — apply the structured-output lectures: Pydantic model for the final answer.
5. `eval/run_eval.py` — write 10 real questions about one of your own repos (e.g. CloudNest) and see what breaks. This step is the one most learners skip — don't skip it.
6. `retrieval/hybrid_search.py` and `reranker.py` — once the basic agent works end-to-end, come back and add these to fix retrieval quality.
7. `app.py` — wrap it in Streamlit last, once the underlying pipeline is solid, so you have something demo-able for your resume/interviews.

Build top-to-bottom in that order — each step gives you something runnable before moving to the next.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
