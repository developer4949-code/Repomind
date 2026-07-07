"""
Builds the RepoMind agent: direct Groq-guided code Q&A with retrieval context
and structured output.

Run directly for a quick terminal test:
    python -m agent.agent --query "What does the get_weather function do?"
"""
import argparse

from langchain_groq import ChatGroq

from agent.tools import search_codebase_impl
from agent.schemas import CodeAnswer
from config import (
    GROQ_API_KEY, PRIMARY_MODEL,
    TEMPERATURE, MAX_RETRIES, REQUEST_TIMEOUT, SYSTEM_PROMPT,
)


def build_primary_llm():
    return ChatGroq(
        model=PRIMARY_MODEL,
        groq_api_key=GROQ_API_KEY,
        temperature=TEMPERATURE,
        max_retries=MAX_RETRIES,   # fail fast instead of long silent backoff
        timeout=REQUEST_TIMEOUT,
    )


def ask(query: str, repo_root: str = ".") -> CodeAnswer:
    """Search the indexed repo and answer using the relevant code snippets."""
    search_results = search_codebase_impl(query)
    if search_results.startswith("No relevant code found"):
        context_text = "No relevant code snippets were found in the indexed repository."
    else:
        context_text = search_results

    llm = build_primary_llm()
    formatter_llm = llm.with_structured_output(CodeAnswer)

    user_prompt = (
        "Use the following relevant code snippets and file locations to answer the user question. "
        "Cite the exact file path and line numbers when you reference code. "
        "If the code does not answer the question, say so clearly and do not hallucinate.\n\n"
        f"Relevant code snippets:\n{context_text}\n\n"
        f"Question: {query}\n\n"
        "Provide the answer as a JSON-like structured object matching the CodeAnswer schema."
    )

    structured = formatter_llm.invoke(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
    )
    return structured


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True, help="Question about the codebase")
    args = parser.parse_args()

    answer = ask(args.query)
    print("\n--- Answer ---")
    print(answer.answer)
    print(f"\nConfidence: {answer.confidence}")
    if answer.referenced_files:
        print("\nReferenced files:")
        for ref in answer.referenced_files:
            print(f"  - {ref.path} (lines {ref.start_line}-{ref.end_line})")


if __name__ == "__main__":
    main()
