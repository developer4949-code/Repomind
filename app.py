"""
Minimal Streamlit demo for RepoMind. Run with:
    streamlit run app.py

This is intentionally simple — get the underlying agent pipeline solid
first (terminal testing via agent/agent.py + eval/run_eval.py), then come
back here for the demo-able wrapper.
"""
import streamlit as st
from agent.agent import ask
from ingestion.loader import load_repo
from ingestion.chunker import chunk_documents
from retrieval.vector_store import build_vector_store
from retrieval.hybrid_search import build_bm25_index

st.set_page_config(page_title="RepoMind", page_icon="🧭")
st.title("🧭 RepoMind — Codebase Q&A")

with st.sidebar:
    st.header("Index a repo")
    repo_path = st.text_input("Repo path", value=".")
    if st.button("Index this repo"):
        with st.spinner("Chunking and embedding..."):
            try:
                docs = load_repo(repo_path)
            except Exception as exc:
                st.error(f"Indexing failed: {exc}")
            else:
                if not docs:
                    st.warning("No supported source files found in the given repo path.")
                else:
                    chunks = chunk_documents(docs)
                    if not chunks:
                        st.warning("Repo scanning succeeded, but no chunks could be created from the repository files.")
                    else:
                        try:
                            build_vector_store(chunks)
                            build_bm25_index(chunks)
                            st.success(f"Indexed {len(docs)} files into {len(chunks)} chunks.")
                        except Exception as exc:
                            st.error(f"Indexing failed: {exc}")

st.markdown("Ask a question about the indexed codebase:")
query = st.text_input("Your question", placeholder="What does get_weather do?")

if st.button("Ask") and query:
    with st.spinner("Thinking..."):
        result = ask(query, repo_root=repo_path)

    st.markdown("### Answer")
    st.write(result.answer)

    st.markdown(f"**Confidence:** {result.confidence:.2f}")

    if result.needs_clarification:
        st.warning("The agent flagged this question as ambiguous — consider rephrasing.")

    if result.referenced_files:
        st.markdown("### Referenced files")
        for ref in result.referenced_files:
            st.code(f"{ref.path} (lines {ref.start_line}-{ref.end_line})")
