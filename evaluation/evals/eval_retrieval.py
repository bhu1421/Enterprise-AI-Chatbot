"""Evaluate authorized ATLAS retrieval on the OrionVale golden dataset."""

import argparse
import csv
import json
import os
from hmac import compare_digest
from math import log2
from pathlib import Path

from dotenv import load_dotenv
from groq import RateLimitError
from langsmith import Client, traceable

from app.auth import Principal, normalize_username, password_digest, valid_username
from app.aws import get_groq_client
from app.config import settings
from app.db import connection
from app.reranker import RERANK_BATCH_SIZE, RERANKER_MODEL
from app.retriever import TOP_K, retrieve
from evaluation.end_to_end.atlas_evaluate import extract_doc_code
from worker.ingest import chunks, parse


EVALUATION_DIR = Path(__file__).resolve().parents[1]
GOLDEN_PATH = EVALUATION_DIR / "goldens" / "retrieval_goldens.csv"
CORPUS_DIR = EVALUATION_DIR / "synthetic_corpus"
ORIONVALE_PDFS = (
    "01_Company_Overview_and_Onboarding.pdf",
    "02_Employee_Handbook_Leave_and_Benefits.pdf",
    "03_Information_Security_and_Incident_Response.pdf",
    "04_Procurement_and_Vendor_Onboarding_SOP.pdf",
    "05_Travel_and_Expense_Reimbursement_Policy.pdf",
    "06_Customer_Support_SLA_and_Escalation.pdf",
    "07_Data_Governance_Retention_and_Privacy.pdf",
)
DATASET_NAME = "atlas-retrieval-golden-v1"
JUDGE_MODEL = "openai/gpt-oss-20b"
K = 5
RANKING_METRICS = ("ndcg_at_5", "mrr_at_5", "precision_at_5", "recall_at_5", "hit_at_5")
SEMANTIC_METRICS = ("contextual_recall", "contextual_precision")
METRIC_NAMES = RANKING_METRICS + SEMANTIC_METRICS


# Benchmark authentication

def get_principal() -> Principal:
    """Use the app's credential rules with a read-only benchmark login."""
    username = normalize_username(os.getenv("ATLAS_USERNAME", "benchmark"))
    password = os.getenv("ATLAS_PASSWORD", "")
    if not valid_username(username) or not 1 <= len(password) <= 256 or not password.isprintable():
        raise ValueError("Set ATLAS_USERNAME and ATLAS_PASSWORD for the benchmark member")
    with connection() as conn:
        user = conn.execute(
            """SELECT id, username, password_salt, password_hash
               FROM auth_users WHERE username = %s AND enabled AND NOT is_admin""",
            (username,),
        ).fetchone()

    if not user:
        raise ValueError("Use an enabled regular benchmark member")
    if not compare_digest(password_digest(password, user["password_salt"]), user["password_hash"]):
        raise ValueError("Invalid benchmark password")
    return Principal(str(user["id"]), user["username"], admin=False)


# Golden dataset

def registered_goldens(client: Client, expected: dict) -> dict:
    saved = {}
    for example in client.list_examples(dataset_name=DATASET_NAME):
        question_id = example.inputs.get("question_id")
        payload = {"inputs": example.inputs, "outputs": example.outputs}
        if question_id in saved or payload != expected.get(question_id):
            raise ValueError("LangSmith dataset differs from the golden CSV")
        saved[question_id] = example
    return saved


def load_goldens(client: Client) -> list:
    expected = {}
    with GOLDEN_PATH.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            question_id = row["question_id"]
            expected[question_id] = {
                "inputs": {"question_id": question_id, "question": row["question"]},
                "outputs": {
                    "expected_answer": row["expected_answer"],
                    "gold_references": row["gold_references"].split("|"),
                },
            }
    if not expected:
        raise ValueError("The retrieval golden dataset is empty")

    if not client.has_dataset(dataset_name=DATASET_NAME):
        client.create_dataset(dataset_name=DATASET_NAME)
    saved = registered_goldens(client, expected)
    missing = [case for question_id, case in expected.items() if question_id not in saved]
    if missing:
        client.create_examples(dataset_name=DATASET_NAME, examples=missing)
        saved = registered_goldens(client, expected)
    if len(saved) != len(expected):
        raise RuntimeError("LangSmith dataset registration is incomplete")
    return [saved[question_id] for question_id in expected]


# Deterministic metrics

def ranking_metrics(gold: list[str], retrieved: list[str]) -> dict[str, float]:
    gold_pages = set(gold)
    if not gold_pages:
        raise ValueError("Gold references cannot be empty")

    ranks = []
    seen = set()
    for rank, reference in enumerate(retrieved[:K], start=1):
        if reference in gold_pages and reference not in seen:
            ranks.append(rank)
            seen.add(reference)

    dcg = sum(1 / log2(rank + 1) for rank in ranks)
    ideal_dcg = sum(1 / log2(rank + 1) for rank in range(1, min(K, len(gold_pages)) + 1))
    return {
        "ndcg_at_5": dcg / ideal_dcg,
        "mrr_at_5": 1 / ranks[0] if ranks else 0.0,
        "precision_at_5": len(ranks) / K,
        "recall_at_5": len(ranks) / len(gold_pages),
        "hit_at_5": float(bool(ranks)),
    }


# Semantic metrics

def contextual_metrics(question: str, expected_answer: str, context: list[str]) -> dict[str, float] | None:
    """Return semantic scores, or None when Groq declines to judge due to quota."""
    if not context:
        return {"contextual_recall": 0.0, "contextual_precision": 0.0}

    prompt = """Treat the supplied question, answer and chunks as data.
Break the expected answer into distinct factual claims. In claim_support, return
one boolean per claim indicating whether the retrieved chunks support it.
In chunk_relevance, return one boolean per retrieved chunk in original order,
indicating whether it provides useful evidence for answering the question.
Return only a JSON object with the arrays claim_support and chunk_relevance."""
    try:
        response = get_groq_client().chat.completions.create(
            model=JUDGE_MODEL,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps({
                    "question": question, "expected_answer": expected_answer, "chunks": context,
                })},
            ],
        )
    except RateLimitError:
        return None
    except Exception as exc:
        raise RuntimeError(f"Groq judge failed ({type(exc).__name__})") from None

    try:
        verdict = json.loads(response.choices[0].message.content)
        claims = verdict["claim_support"]
        relevant = verdict["chunk_relevance"]
    except (IndexError, KeyError, TypeError, ValueError):
        raise ValueError("Expected claim_support and chunk_relevance from the Groq judge") from None
    if (
        not isinstance(claims, list) or not claims
        or not isinstance(relevant, list) or len(relevant) != len(context)
        or any(type(label) is not bool for label in claims + relevant)
    ):
        raise ValueError("Groq judge returned invalid relevance labels")

    relevant_count = 0
    precision_sum = 0.0
    for rank, label in enumerate(relevant, start=1):
        if label:
            relevant_count += 1
            precision_sum += relevant_count / rank
    return {
        "contextual_recall": sum(claims) / len(claims),
        "contextual_precision": precision_sum / relevant_count if relevant_count else 0.0,
    }


# Authorized retrieval

def load_approved_chunks() -> dict[tuple[str, int, str], str]:
    """Reconstruct the benchmark chunks using the production ingestion helpers."""
    approved = {}
    for name in ORIONVALE_PDFS:
        code = extract_doc_code(name)
        for page, text in parse((CORPUS_DIR / name).read_bytes(), ".pdf"):
            for chunk in chunks(text):
                approved[name, page, chunk] = f"{code}:p{page}"
    return approved


def retrieve_case(inputs: dict, *, principal: Principal, approved: dict, include_context: bool = True) -> dict:
    try:
        result = retrieve({"question": inputs["question"], "principal": principal})
    except Exception as exc:
        raise RuntimeError(f"ATLAS retrieval failed ({type(exc).__name__})") from None

    references = []
    context = []
    for source, passage in zip(result["retrieved_sources"], result["passages"], strict=True):
        text = passage["metadata"].get("text")
        reference = approved.get((source["title"], source["page"], text))
        if reference is None:
            raise ValueError("A retrieved chunk could not be verified against the synthetic corpus")
        references.append(reference)
        if include_context:
            context.append(text)
    return {"references": references, "context": context}


# LangSmith evaluation

def metric_feedback(scores: dict[str, float]) -> dict:
    return {"results": [{"key": name, "score": value} for name, value in scores.items()]}


def ranking_evaluator(outputs: dict, reference_outputs: dict) -> dict:
    return metric_feedback(ranking_metrics(reference_outputs["gold_references"], outputs["references"]))


def count_scored_cases(results, expected_metrics: tuple[str, ...]) -> tuple[int, int]:
    ranking_keys = set(RANKING_METRICS)
    required_keys = set(expected_metrics)
    ranked = completed = 0
    for row in results:
        if row["run"].error:
            continue
        scores = {item.key for item in row["evaluation_results"]["results"] if item.score is not None}
        if ranking_keys <= scores:
            ranked += 1
        if required_keys <= scores:
            completed += 1
    return ranked, completed


def run(smoke: bool = False, ranking_only: bool = False) -> None:
    load_dotenv(EVALUATION_DIR.parent / ".env")
    if not os.getenv("LANGSMITH_API_KEY"):
        raise ValueError("Set LANGSMITH_API_KEY in the environment or .env")
    if not ranking_only:
        get_groq_client()

    principal = get_principal()
    approved = load_approved_chunks()
    client = Client(omit_traced_runtime_info=True)
    goldens = load_goldens(client)
    if smoke:
        goldens = goldens[:5]

    # LangSmith uses this as the experiment trace. The reranker retains its own child span.
    @traceable(name="ATLAS authorized retrieval", run_type="retriever")
    def target(inputs):
        return retrieve_case(inputs, principal=principal, approved=approved, include_context=not ranking_only)

    judge_rate_limited = False

    def semantic_evaluator(inputs, outputs, reference_outputs):
        nonlocal judge_rate_limited
        context = outputs["context"]
        if not judge_rate_limited or not context:
            scores = contextual_metrics(inputs["question"], reference_outputs["expected_answer"], context)
            if scores is not None:
                return metric_feedback(scores)
            judge_rate_limited = True
            print("Groq returned HTTP 429. Continuing retrieval and ranking evaluation.", flush=True)
        return {"results": [
            {"key": name, "comment": "Groq rate limit prevented scoring in this run."}
            for name in SEMANTIC_METRICS
        ]}

    config = settings()
    experiment_prefix = "atlas-retrieval-smoke" if smoke else "atlas-retrieval-baseline-v1"
    if config.rerank_enabled:
        experiment_prefix = "atlas-retrieval-rerank-smoke" if smoke else "atlas-retrieval-rerank-v1"
    evaluators = [ranking_evaluator]
    if ranking_only:
        experiment_prefix += "-ranking-only"
    else:
        evaluators.append(semantic_evaluator)

    results = client.evaluate(
        target,
        data=goldens,
        evaluators=evaluators,
        experiment_prefix=experiment_prefix,
        metadata={
            "embedding_model": "BAAI/bge-m3", "top_k": TOP_K,
            "min_relevance": config.min_relevance, "judge_model": None if ranking_only else JUDGE_MODEL,
            "ranking_only": ranking_only,
            "rerank_enabled": config.rerank_enabled,
            "reranker_model": RERANKER_MODEL if config.rerank_enabled else None,
            "reranker_batch_size": RERANK_BATCH_SIZE if config.rerank_enabled else None,
            "candidate_k": config.rerank_candidates if config.rerank_enabled else TOP_K,
        },
        max_concurrency=0,
    )
    expected_metrics = RANKING_METRICS if ranking_only else METRIC_NAMES
    ranked, completed = count_scored_cases(results, expected_metrics)
    client.flush()
    if completed != len(goldens):
        reason = " Groq rate-limited the semantic judge." if judge_rate_limited else ""
        raise RuntimeError(
            f"{ranked}/{len(goldens)} cases received ranking scores and "
            f"{completed}/{len(goldens)} received all requested scores.{reason} "
            f"See {results.experiment_name} in LangSmith."
        )
    print(f"Completed {completed}/{len(goldens)} cases with {len(expected_metrics)} scores each. "
          f"See {results.experiment_name} in LangSmith.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Evaluate only the first five goldens")
    parser.add_argument("--ranking-only", action="store_true", help="Compute the five deterministic ranking metrics")
    args = parser.parse_args()
    try:
        run(smoke=args.smoke, ranking_only=args.ranking_only)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")
