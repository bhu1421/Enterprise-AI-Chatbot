import argparse
import csv
import json
import os

from hmac import compare_digest
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv
from langsmith import Client

from app.auth import Principal, password_digest
from app.config import settings
from app.db import connection
from app.graph import retrieve

from evaluation.atlas_evaluate import source_ref
from .metrics import ranking_metrics, contextual_metrics, RANKING_METRICS, JUDGE_MODEL

load_dotenv()

BASE = Path(__file__).resolve().parent
GOLDEN_PATH = BASE / "datasets" / "golden_dataset.csv"
RESULTS_DIR = BASE / "results" / "baseline_v1"

DATASET_NAME = "atlas-retrieval-golden-v1"

METRICS = (
    "ndcg_at_5",
    "mrr_at_5",
    "precision_at_5",
    "recall_at_5",
    "hit_at_5",
    "contextual_recall",
    "contextual_precision",
)

# 1. Get benchmark user


def get_principal():

    username = os.getenv("ATLAS_USERNAME", "benchmark")
    password = os.environ["ATLAS_PASSWORD"]

    with connection() as conn:
        user = conn.execute(
            """
            SELECT id, username, is_admin,
            password_salt, password_hash
            FROM auth_users
            WHERE username = %s AND enabled
            """,
            (username,),
        ).fetchone()

    if not user or user["is_admin"]:
        raise ValueError("Use an enabled benchmark member")

    digest = password_digest(password, user["password_salt"])

    if not compare_digest(digest, user["password_hash"]):
        raise ValueError("Invalid benchmark password")

    return Principal(str(user["id"]), user["username"], user["is_admin"])


# 2. Load and register golden dataset


def load_goldens(client):

    with GOLDEN_PATH.open(encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))

    examples = [
        {
            "inputs": {"question_id": row["question_id"], "question": row["question"]},
            "outputs": {
                "expected_answer": row["expected_answer"],
                "gold_references": row["gold_references"].split("|"),
            },
        }
        for row in rows
    ]

    if not client.has_dataset(dataset_name=DATASET_NAME):
        dataset = client.create_dataset(dataset_name=DATASET_NAME)

        client.create_examples(dataset_id=dataset.id, examples=examples)

    saved = sorted(
        client.list_examples(dataset_name=DATASET_NAME),
        key=lambda example: example.inputs["question_id"],
    )

    if [{"inputs": e.inputs, "outputs": e.outputs} for e in saved] != sorted(
        examples, key=lambda e: e["inputs"]["question_id"]
    ):
        raise ValueError("LangSmith dataset differs from local CSV")

    return saved


# 3. Calculate all metrics


def evaluator(inputs, outputs, reference_outputs):

    ranking = ranking_metrics(
        reference_outputs["gold_references"], outputs["references"]
    )

    semantic = contextual_metrics(
        inputs["question"], reference_outputs["expected_answer"], outputs["context"]
    )

    scores = {**ranking, **semantic}

    return {"results": [{"key": key, "score": value} for key, value in scores.items()]}


# 4. Run evaluation


def run(smoke=False):

    if not smoke and RESULTS_DIR.exists():
        raise FileExistsError("Baseline already exists")

    corpus = BASE.parents[1] / "evaluation" / "synthetic_corpus"
    titles = {pdf.name for pdf in corpus.glob("*.pdf")}

    client = Client()
    principal = get_principal()
    goldens = load_goldens(client)

    if smoke:
        goldens = goldens[:5]

    def target(inputs):

        result = retrieve(
            {"question": inputs["question"], "principal": principal, "history": []}
        )

        return {
            "references": [
                source_ref(source, {}) if source["title"] in titles else None
                for source in result["retrieved_sources"]
            ]
        }

    results = client.evaluate(
        target,
        data=goldens,
        evaluators=[evaluator],
        experiment_prefix=(
            "atlas-retrieval-smoke" if smoke else "atlas-retrieval-baseline-v1"
        ),
        max_concurrency=0,
    )

    rows = []

    for result in results:
        run = result["run"]
        example = result["example"]

        scores = {
            item.key: item.score for item in result["evaluation_results"]["results"]
        }

        if run.error or any(scores.get(metric) is None for metric in METRICS):
            raise RuntimeError("Evaluation incomplete. Check LangSmith.")

        rows.append(
            {
                "question_id": example.inputs["question_id"],
                "question": example.inputs["question"],
                "gold_references": "|".join(example.outputs["gold_references"]),
                "retrieved_references": "|".join(
                    ref or "" for ref in run.outputs["references"]
                ),
                **{metric: scores[metric] for metric in METRICS},
            }
        )

    if len(rows) != len(goldens):
        raise RuntimeError("Not all questions were evaluated")

    summary = {
        "questions": len(rows),
        "experiment": results.experiment_name,
        "min_relevance": settings().min_relevance,
        "top_k": 5,
        "metrics": {
            metric: round(mean(row[metric] for row in rows), 4) for metric in METRICS
        },
    }

    print(json.dumps(summary, indent=4))

    if not smoke:
        RESULTS_DIR.mkdir(parents=True, exist_ok=False)

        with (RESULTS_DIR / "results.csv").open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

        with (RESULTS_DIR / "summary.json").open("w") as file:
            json.dump(summary, file, indent=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")

    args = parser.parse_args()

    try:
        run(smoke=args.smoke)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")
