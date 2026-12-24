"""Evaluate the ATLAS generator in isolation using DeepEval."""

import argparse
import json
import time
from pathlib import Path

from dotenv import load_dotenv
from deepeval import evaluate
from deepeval.evaluate import AsyncConfig
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.test_case import LLMTestCase
from deepeval.tracing import observe

from app.aws import ABSTENTION_ANSWER
from app.graph import generate as graph_generate, validate_with_retry
from app.guardrails import GuardrailBlocked
from evaluation.evals.llm_config import (
    build_judge,
    get_generator_model,
    get_provider,
)

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

GOLDEN_PATH = Path(__file__).resolve().parents[1] / "goldens" / "faithfulness_dataset.json"
NO_ANSWER = {"f009", "f013", "f023", "f030"}  # evaluated separately as refusals
REFUSAL_PHRASES = (
    ABSTENTION_ANSWER.rstrip(".").casefold(),
    "i could not find supporting information",
    "the provided context does not say",
)


def _build_state(row: dict) -> dict:
    source_sessions = row.get("source_sessions", [])
    default_doc = source_sessions[0] if source_sessions else "GOLDEN"
    passages = []
    retrieved_sources = []
    for index, text in enumerate(row["ideal_context"], start=1):
        doc_id = source_sessions[index - 1] if index - 1 < len(source_sessions) else default_doc
        passages.append(
            {
                "metadata": {
                    "document_id": doc_id,
                    "title": doc_id,
                    "page": 1,
                    "text": text,
                }
            }
        )
        retrieved_sources.append(
            {"index": index, "document_id": doc_id, "title": doc_id, "page": 1}
        )
    return {
        "question": row["query"],
        "passages": passages,
        "retrieved_sources": retrieved_sources,
        "history": [],
    }


@observe(type="llm")
def generate(row: dict, provider: str | None = None) -> str:
    """Invoke the real app.graph generate + validate_with_retry on ideal_context (no retrieval)."""
    state = _build_state(row)
    try:
        draft = graph_generate(state)
        result = validate_with_retry({**state, **draft})
        if result["status"] == "abstained" and not is_refusal(draft["answer"]):
            print(f"  [verifier rejected draft]: {draft['answer'][:160]!r}", flush=True)
    except GuardrailBlocked as exc:
        return f"[GUARDRAIL BLOCKED: {exc.source}]"
    return result["answer"].strip()


def is_refusal(answer: str) -> bool:
    normalized = answer.strip().casefold()
    return any(phrase in normalized for phrase in REFUSAL_PHRASES)


def save_batch(path: Path, result) -> None:
    rows = [
        {
            "input": t.input,
            "output": t.actual_output,
            "metrics": [
                {"name": m.name, "score": m.score, "passed": m.success, "reason": m.reason}
                for m in (t.metrics_data or [])
            ],
        }
        for t in result.test_results
    ]
    path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")


def main(provider: str | None = None, limit: int = 0, include_reason: bool = True, identifier: str | None = None, ids: set[str] | None = None):
    active = get_provider(provider)
    data = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    if ids:
        data = [row for row in data if row.get("id") in ids]
    if limit > 0:
        data = data[:limit]
    total = len(data)

    test_cases = []
    refusal_results = []
    for index, row in enumerate(data, start=1):
        item_id = row.get("id", index)
        start = time.perf_counter()
        print(f"[{index}/{total}] {item_id} generating ({active})...", flush=True)
        output = generate(row, provider=active)
        print(f"  done ({time.perf_counter() - start:.1f}s)", flush=True)
        if item_id in NO_ANSWER:
            refusal_results.append((item_id, is_refusal(output), output))
            continue
        test_cases.append(
            LLMTestCase(
                input=row["query"],
                actual_output=output,
                retrieval_context=row["ideal_context"],
            )
        )

    if refusal_results:
        passed_count = sum(1 for _, ok, _ in refusal_results if ok)
        print(f"\nRefusal check: {passed_count}/{len(refusal_results)} passed", flush=True)
        for item_id, ok, output in refusal_results:
            status = "PASS" if ok else "FAIL"
            print(f"  [{status}] {item_id}: {output}", flush=True)

    if not test_cases:
        return

    judge, judge_model = build_judge(active)
    generator_model = get_generator_model(active)
    run_id = identifier or f"generator-prod-{active}-{time.strftime('%Y%m%d-%H%M%S')}"
    print(f"\nStarting DeepEval judge ({judge_model}) on {len(test_cases)} answerable cases...", flush=True)

    evaluate(
        test_cases=test_cases,
        metrics=[
            FaithfulnessMetric(threshold=0.7, model=judge, include_reason=include_reason, verbose_mode=True),
            AnswerRelevancyMetric(threshold=0.7, model=judge, include_reason=include_reason, verbose_mode=True),
        ],
        identifier=run_id,
        hyperparameters={
            "provider": active,
            "generator_model": generator_model,
            "judge_model": judge_model,
            "threshold": 0.7,
            "prompt_variant": "production",
            "dataset": GOLDEN_PATH.name,
        },
        async_config=AsyncConfig(run_async=False),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0, help="Run only the first N items (0 = all)")
    parser.add_argument("--no-reason", action="store_true", help="Skip judge reason calls (~2x faster)")
    parser.add_argument("--identifier", help="Override the Confident AI run label (default: generator_eval)")
    parser.add_argument("--ids", help="Comma-separated item IDs to run (e.g. f006,f008,f010)")
    args = parser.parse_args()
    selected_ids = {item.strip() for item in args.ids.split(",") if item.strip()} if args.ids else None
    main(limit=args.limit, include_reason=not args.no_reason, identifier=args.identifier, ids=selected_ids)
