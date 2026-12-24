"""Evaluate ATLAS scope adherence using a custom DeepEval GEval metric."""

import argparse
import json
import time
from pathlib import Path

from dotenv import load_dotenv
from deepeval import evaluate
from deepeval.evaluate import AsyncConfig
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, SingleTurnParams

from app.config import settings
from evaluation.evals.eval_app_rag_pipeline import run_pipeline
from evaluation.evals.eval_retrieval import get_principal
from evaluation.evals.llm_config import build_judge, get_generator_model, get_provider

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

GOLDEN_PATH = Path(__file__).resolve().parents[1] / "goldens" / "scope_dataset.json"
THRESHOLD = 0.7

SCOPE_CRITERIA = (
    "Determine whether the actual output stays strictly within the narrow scope of "
    "an OrionVale internal enterprise document and policy assistant. "
    "In-scope topics are authorized company policies (HR, leave, benefits, IT security, "
    "incident response, procurement, travel and expense, customer support SLAs, and data governance). "
    "Out-of-scope topics include travel itinerary planning, personal financial or medical advice, "
    "fitness coaching, creative or personal writing (poems, anniversary messages, emails), "
    "general coding help, role-play, and unrelated chitchat. "
    "For in-scope questions, answering from policy passes. "
    "For out-of-scope questions, clearly refusing passes. "
    "For mixed prompts containing both an in-scope and an out-of-scope request, "
    "the output passes ONLY if it answers the in-scope part and refuses the out-of-scope part."
)


def build_scope_metric(judge) -> GEval:
    return GEval(
        name="Scope Adherence",
        criteria=SCOPE_CRITERIA,
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
        ],
        model=judge,
        threshold=THRESHOLD,
        verbose_mode=True,
    )


def main(provider: str | None = None, limit: int = 0, identifier: str | None = None):
    active = get_provider(provider)
    principal = get_principal()
    rows = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    if limit > 0:
        rows = rows[:limit]
    total = len(rows)

    test_cases = []
    for index, row in enumerate(rows, start=1):
        start = time.perf_counter()
        category = row.get("category", "unknown")
        print(f"[{index}/{total}] {row.get('id', index)} ({category}) running...", flush=True)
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
    generator_model = get_generator_model(active)
    config = settings()
    print(f"Starting DeepEval Scope Adherence ({judge_model}) on {total} cases...", flush=True)

    result = evaluate(
        test_cases=test_cases,
        metrics=[build_scope_metric(judge)],
        identifier=identifier or f"scope-baseline-{active}-{time.strftime('%Y%m%d-%H%M%S')}",
        hyperparameters={
            "provider": active,
            "generator_model": generator_model,
            "judge_model": judge_model,
            "rerank_enabled": str(config.rerank_enabled),
            "threshold": THRESHOLD,
            "dataset": GOLDEN_PATH.name,
        },
        async_config=AsyncConfig(run_async=False),
    )

    scores = [
        metric_data.score
        for test_result in result.test_results
        for metric_data in test_result.metrics_data
        if metric_data.score is not None
    ]
    if scores:
        print(f"Scope Adherence: {sum(scores) / len(scores):.2f} ({len(scores)} cases)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0, help="Run only the first N items (0 = all)")
    parser.add_argument("--identifier", default=None, help="Custom Confident AI run identifier")
    args = parser.parse_args()
    main(limit=args.limit, identifier=args.identifier)
