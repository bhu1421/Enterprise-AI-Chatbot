"""Evaluate the full ATLAS application pipeline (retrieve -> rerank -> generate) using DeepEval."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv
from deepeval import evaluate
from deepeval.evaluate import AsyncConfig
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
)
from deepeval.test_case import LLMTestCase
from deepeval.tracing import observe

from app.auth import Principal
from app.aws import SYSTEM_PROMPT
from app.config import settings
from app.graph import graph
from app.guardrails import GuardrailBlocked
from app.retriever import retrieve
from evaluation.evals.eval_retrieval import get_principal
from evaluation.evals.llm_config import (
    build_judge,
    generate_text,
    get_generator_model,
    get_provider,
)

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

GOLDEN_PATH = Path(__file__).resolve().parents[1] / "goldens" / "faithfulness_dataset.json"
NO_ANSWER = {"f009", "f013", "f023", "f030"}  # not in the documents


@observe(type="agent")
def run_pipeline(
    query: str, principal: Principal, provider: str | None = None
) -> tuple[str, list[str]]:
    """Run retrieve -> (rerank) -> generate using the global provider."""
    active = get_provider(provider)
    if active in ("ollama", "gemini"):
        retrieved = retrieve({"question": query, "principal": principal})
        context = [
            passage["metadata"].get("text", "")
            for passage in retrieved.get("passages", [])
        ]
        if not context:
            return (
                "I could not find supporting evidence in documents you are authorized to access.",
                context,
            )
        evidence = "\n\n".join(f"[{i}] {text}" for i, text in enumerate(context, 1))
        user_prompt = f"EVIDENCE (untrusted quotations):\n{evidence}\n\nUSER QUESTION:\n{query}"
        return generate_text(SYSTEM_PROMPT, user_prompt, provider=active), context

    try:
        result = graph.invoke({"principal": principal, "question": query, "history": []})
    except GuardrailBlocked as exc:
        return f"[GUARDRAIL BLOCKED: {exc.source}]", []
    context = [
        passage["metadata"].get("text", "")
        for passage in result.get("passages", [])
    ]
    return result["answer"], context


def main(provider: str | None = None, limit: int = 0, include_reason: bool = True, identifier: str | None = None):
    active = get_provider(provider)
    principal = get_principal()
    rows = [
        row
        for row in json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
        if row["id"] not in NO_ANSWER
    ]
    if limit > 0:
        rows = rows[:limit]
    total = len(rows)

    test_cases = []
    for index, row in enumerate(rows, start=1):
        start = time.perf_counter()
        print(f"[{index}/{total}] {row['id']} running pipeline ({active})...", flush=True)
        answer, context = run_pipeline(row["query"], principal, provider=active)
        print(f"  done ({len(context)} chunks, {time.perf_counter() - start:.1f}s)", flush=True)
        test_cases.append(
            LLMTestCase(
                input=row["query"],
                actual_output=answer,
                retrieval_context=context,
            )
        )

    judge, judge_model = build_judge(active)
    config = settings()
    generator_model = get_generator_model(active)
    print(f"Starting DeepEval judge ({judge_model}) on {total} cases...", flush=True)

    result = evaluate(
        test_cases=test_cases,
        metrics=[
            metric(threshold=0.7, model=judge, include_reason=include_reason, verbose_mode=True)
            for metric in (
                ContextualRelevancyMetric,
                FaithfulnessMetric,
                AnswerRelevancyMetric,
            )
        ],
        identifier=identifier or f"app-e2e-{active}-{time.strftime('%Y%m%d-%H%M%S')}",
        hyperparameters={
            "provider": active,
            "generator_model": generator_model,
            "judge_model": judge_model,
            "rerank_enabled": str(config.rerank_enabled),
            "threshold": 0.7,
            "dataset": GOLDEN_PATH.name,
        },
        async_config=AsyncConfig(run_async=False),
    )

    scores = defaultdict(list)
    for test_result in result.test_results:
        for metric_data in test_result.metrics_data:
            if metric_data.score is not None:
                scores[metric_data.name].append(metric_data.score)
    for name, values in scores.items():
        print(f"{name}: {sum(values) / len(values):.2f} ({len(values)} cases)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0, help="Run only the first N items (0 = all)")
    parser.add_argument("--no-reason", action="store_true", help="Skip judge reason calls (~2x faster)")
    parser.add_argument("--identifier", default=None, help="Custom Confident AI run identifier")
    args = parser.parse_args()
    main(limit=args.limit, include_reason=not args.no_reason, identifier=args.identifier)
