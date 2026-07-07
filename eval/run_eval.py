"""
Eval harness: runs a fixed set of questions through the agent and scores
whether the answer mentions the expected keywords/file. Crude on purpose —
this is meant to catch regressions, not replace human judgment. Run this
after every change to chunking, retrieval, or prompts.

IMPORTANT: eval_set.json currently has placeholder questions. Replace them
with ~10-50 real questions about one of your actual repos (e.g. CloudNest)
before this becomes genuinely useful. Write the questions BEFORE you tweak
the pipeline further, so you have a stable baseline to compare against.

Usage:
    python -m eval.run_eval
"""
import json
import os
from agent.agent import ask

EVAL_SET_PATH = os.path.join(os.path.dirname(__file__), "eval_set.json")


def load_eval_set():
    with open(EVAL_SET_PATH, "r") as f:
        return json.load(f)


def score_answer(answer_text: str, referenced_paths: list[str], case: dict) -> dict:
    answer_lower = answer_text.lower()
    keyword_hits = sum(1 for kw in case["expected_keywords"] if kw.lower() in answer_lower)
    keyword_score = keyword_hits / max(len(case["expected_keywords"]), 1)

    file_match = any(case["expected_file"] in p for p in referenced_paths)

    return {
        "keyword_score": round(keyword_score, 2),
        "file_match": file_match,
    }


def run_eval():
    cases = load_eval_set()
    results = []

    for case in cases:
        print(f"\nQ: {case['question']}")
        try:
            structured = ask(case["question"])
            referenced_paths = [ref.path for ref in structured.referenced_files]
            scores = score_answer(structured.answer, referenced_paths, case)
            results.append({**scores, "question": case["question"]})
            print(f"  -> keyword_score={scores['keyword_score']}, file_match={scores['file_match']}")
        except Exception as e:
            print(f"  -> ERROR: {e}")
            results.append({"question": case["question"], "error": str(e)})

    avg_keyword = sum(r.get("keyword_score", 0) for r in results) / len(results)
    file_match_rate = sum(1 for r in results if r.get("file_match")) / len(results)

    print("\n=== Summary ===")
    print(f"Average keyword score: {avg_keyword:.2f}")
    print(f"File match rate: {file_match_rate:.2f}")
    print(f"Cases run: {len(results)}")

    return results


if __name__ == "__main__":
    run_eval()
