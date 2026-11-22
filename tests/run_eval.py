import argparse
import csv
import os
import re
import sys
import time

# Add project root to sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Reconfigure stdout to UTF-8 for Windows console compatibility
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from langchain_google_genai import GoogleGenerativeAIEmbeddings

from src.cache import (
    calculate_file_hash,
    get_cached_vector_store,
    save_cached_vector_store,
)
import src.config as config
from src.chunker import split_documents
from src.config import EMBEDDING_MODEL, GEMINI_API_KEY, LANGUAGE, RETRIEVAL_K
from src.pdf_reader import extract_text_from_pdf
from src.rag_chain import answer_question
from src.vector_store import build_vector_store

QUESTIONS_CSV = os.path.join(PROJECT_ROOT, "tests", "eval_questions.csv")
RESULTS_CSV = os.path.join(PROJECT_ROOT, "tests", "eval_results.csv")
PDF_PATH = os.path.join(PROJECT_ROOT, "data", "sample_docs", "insurance policy.pdf")

RESULT_COLUMNS = [
    "id",
    "question",
    "type",
    "answer",
    "cited_pages",
    "refused",
    "citation_ok",
    "manual_correct",
]


def extract_cited_pages(answer_text: str) -> list[str]:
    """Extracts cited page numbers (e.g. from [Page 6], [Pages 6, 7], or [Page 5, Page 7]) in order of appearance."""
    if not answer_text:
        return []

    pages: list[str] = []
    # Find all bracketed segments mentioning Page/Pages
    bracket_matches = re.findall(r"\[([^\[\]]*Pages?[^\[\]]*)\]", answer_text, flags=re.IGNORECASE)
    for segment in bracket_matches:
        # Remove 'Page' / 'Pages' labels and normalize 'and'/'&' to commas
        cleaned = re.sub(r"\bPages?\b", ",", segment, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*(?:and|&)\s*", ",", cleaned, flags=re.IGNORECASE)
        parts = [p.strip() for p in cleaned.split(",") if p.strip()]
        for part in parts:
            range_match = re.match(r"^(\d+)\s*[\-–]\s*(\d+)$", part)
            if range_match:
                start, end = int(range_match.group(1)), int(range_match.group(2))
                if 0 <= end - start <= 10:
                    for p in range(start, end + 1):
                        p_str = str(p)
                        if p_str not in pages:
                            pages.append(p_str)
            elif part.isdigit():
                if part not in pages:
                    pages.append(part)

    return pages


def is_refused_answer(answer_text: str) -> bool:
    """Checks whether the answer indicates the information is not mentioned in the document."""
    lower = (answer_text or "").lower()
    return (
        "not mentioned in the document" in lower
        or "not mentioned in the provided document" in lower
    )


def load_or_build_index(pdf_path: str):
    """Loads the cached FAISS index for pdf_path or builds and caches it if missing."""
    file_hash = calculate_file_hash(pdf_path)
    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=GEMINI_API_KEY,
    )
    vector_store = get_cached_vector_store(file_hash, embeddings)
    if vector_store is not None:
        print(f"Loaded cached FAISS index for '{os.path.basename(pdf_path)}' ({file_hash[:16]}).")
        return vector_store

    print(f"Cached FAISS index not found. Building FAISS index for '{pdf_path}'...")
    documents = extract_text_from_pdf(pdf_path)
    chunks = split_documents(documents)
    vector_store = build_vector_store(chunks)
    save_cached_vector_store(file_hash, vector_store)
    print("FAISS index built and saved to cache.")
    return vector_store


def load_existing_results(results_csv_path: str) -> dict[str, dict]:
    """Reads already evaluated question IDs from eval_results.csv for resumability."""
    completed: dict[str, dict] = {}
    if not os.path.exists(results_csv_path):
        return completed

    with open(results_csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            qid = str(row.get("id", "")).strip()
            if qid:
                completed[qid] = row
    return completed


def append_result_row(results_csv_path: str, row: dict) -> None:
    """Appends a single result row to eval_results.csv, writing header if file is new/empty."""
    file_exists = os.path.exists(results_csv_path) and os.path.getsize(results_csv_path) > 0
    with open(results_csv_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
        f.flush()


def print_summary(results_csv_path: str) -> None:
    """Computes and prints citation accuracy over answerable and refusal accuracy over not_in_doc."""
    completed = load_existing_results(results_csv_path)
    rows = list(completed.values())

    answerable = [r for r in rows if str(r.get("type", "")).strip() == "answerable"]
    not_in_doc = [r for r in rows if str(r.get("type", "")).strip() == "not_in_doc"]

    citation_hits = sum(
        1 for r in answerable if str(r.get("citation_ok", "")).strip().lower() == "true"
    )
    refusal_hits = sum(
        1 for r in not_in_doc if str(r.get("refused", "")).strip().lower() == "true"
    )

    cit_acc = (citation_hits / len(answerable) * 100.0) if answerable else 0.0
    ref_acc = (refusal_hits / len(not_in_doc) * 100.0) if not_in_doc else 0.0

    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"Total evaluated questions in {os.path.basename(results_csv_path)}: {len(rows)}")
    print(
        f"Citation accuracy (answerable): {citation_hits}/{len(answerable)} ({cit_acc:.1f}%)"
    )
    print(
        f"Refusal accuracy (not_in_doc):  {refusal_hits}/{len(not_in_doc)} ({ref_acc:.1f}%)"
    )
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Run RAG evaluation on sample insurance policy.")
    parser.add_argument(
        "--questions",
        type=str,
        default="tests/eval_questions.csv",
        help="Path to questions CSV file (default: tests/eval_questions.csv).",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=None,
        help="Number of chunks to retrieve (defaults to config.RETRIEVAL_K).",
    )
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="Comma-separated list of question IDs to evaluate (e.g. 5,6,7,10).",
    )
    parser.add_argument(
        "--hybrid",
        action="store_true",
        help="Enable hybrid retrieval (FAISS + BM25 with Reciprocal Rank Fusion).",
    )
    args = parser.parse_args()

    questions_csv = (
        args.questions
        if os.path.isabs(args.questions)
        else os.path.abspath(os.path.join(PROJECT_ROOT, args.questions))
    )
    q_stem = os.path.splitext(os.path.basename(questions_csv))[0]

    if args.k is not None:
        config.RETRIEVAL_K = args.k
    if args.hybrid:
        config.USE_HYBRID = True

    if q_stem != "eval_questions":
        results_csv = os.path.join(PROJECT_ROOT, "tests", f"eval_results_{q_stem}.csv")
    elif args.hybrid:
        k_label = args.k if args.k is not None else config.RETRIEVAL_K
        results_csv = os.path.join(PROJECT_ROOT, "tests", f"eval_results_k{k_label}_hybrid.csv")
    elif args.k is not None:
        results_csv = os.path.join(PROJECT_ROOT, "tests", f"eval_results_k{args.k}.csv")
    else:
        results_csv = os.path.join(PROJECT_ROOT, "tests", f"eval_results_{q_stem}.csv")

    only_ids = (
        {x.strip() for x in args.only.split(",") if x.strip()}
        if args.only
        else None
    )

    if not os.path.exists(questions_csv):
        raise FileNotFoundError(f"Questions file not found: {questions_csv}")
    if not os.path.exists(PDF_PATH):
        raise FileNotFoundError(f"Sample PDF not found: {PDF_PATH}")

    vector_store = load_or_build_index(PDF_PATH)
    completed = load_existing_results(results_csv)

    with open(questions_csv, "r", encoding="utf-8-sig", newline="") as f:
        questions = list(csv.DictReader(f))

    if only_ids is not None:
        questions = [q for q in questions if str(q.get("id", "")).strip() in only_ids]

    print(
        f"Running evaluation with k={config.RETRIEVAL_K}, hybrid={config.USE_HYBRID} -> {os.path.basename(results_csv)} "
        f"({len(questions)} selected questions, {len(completed)} already completed in {os.path.basename(results_csv)})."
    )

    for q in questions:
        qid = str(q.get("id", "")).strip()
        question_text = str(q.get("question", "")).strip()
        qtype = str(q.get("type", "")).strip()
        expected_pages_raw = str(q.get("expected_pages", "") or "").strip()
        expected_pages = {p.strip() for p in expected_pages_raw.split(",") if p.strip()}

        if qid in completed:
            print(f"[{qid}] Skipping (already in {os.path.basename(results_csv)})")
            continue

        print(f"[{qid}] ({qtype}) {question_text}")
        answer = None
        last_exc = None
        for attempt in range(4):
            try:
                answer = answer_question(
                    vectorstore=vector_store,
                    question=question_text,
                    language=LANGUAGE,
                    chat_history=[],
                    k=config.RETRIEVAL_K,
                    use_hybrid=config.USE_HYBRID,
                )
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
                err_str = str(exc).lower()
                if ("503" in err_str or "unavailable" in err_str) and attempt < 3:
                    wait_s = 5 * (attempt + 1)
                    print(f" -> Transient 503 UNAVAILABLE, waiting {wait_s}s before retry {attempt + 1}/3...")
                    time.sleep(wait_s)
                    continue
                break

        if last_exc is not None:
            print(f"[{qid}] Stopped due to error: {last_exc}")
            print("Progress saved. Re-run tests/run_eval.py to resume from this question.")
            break

        cited_list = extract_cited_pages(answer)
        cited_pages_str = ",".join(cited_list)
        refused = is_refused_answer(answer)
        citation_ok = any(p in expected_pages for p in cited_list)

        result_row = {
            "id": qid,
            "question": question_text,
            "type": qtype,
            "answer": answer,
            "cited_pages": cited_pages_str,
            "refused": "true" if refused else "false",
            "citation_ok": "true" if citation_ok else "false",
            "manual_correct": "",
        }
        append_result_row(results_csv, result_row)
        completed[qid] = result_row
        print(
            f" -> cited_pages={cited_pages_str or 'none'} | "
            f"refused={result_row['refused']} | citation_ok={result_row['citation_ok']}"
        )

    print_summary(results_csv)


if __name__ == "__main__":
    main()
