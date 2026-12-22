import json
import math
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from groq import RateLimitError

from evaluation.evals import eval_retrieval as evaluation


class RankingTests(unittest.TestCase):
    def test_incorrect_ranking_uses_original_positions(self):
        scores = evaluation.ranking_metrics(["a", "b"], ["other", "a", "b"])
        self.assertAlmostEqual(scores["ndcg_at_5"], (1 / math.log2(3) + 0.5) / (1 + 1 / math.log2(3)))
        self.assertEqual(scores["mrr_at_5"], 0.5)
        self.assertEqual(scores["precision_at_5"], 0.4)
        self.assertEqual(scores["recall_at_5"], 1)
        self.assertEqual(scores["hit_at_5"], 1)

    def test_duplicate_pages_receive_credit_only_once(self):
        scores = evaluation.ranking_metrics(["a", "a", "b"], ["a", "a", "a"])
        self.assertEqual(scores["precision_at_5"], 0.2)
        self.assertEqual(scores["recall_at_5"], 0.5)

    def test_empty_unmatched_and_beyond_cutoff(self):
        for retrieved in ([], ["b"], ["b"] * 5 + ["a"]):
            with self.subTest(retrieved=retrieved):
                self.assertTrue(all(score == 0 for score in evaluation.ranking_metrics(["a"], retrieved).values()))


class SemanticTests(unittest.TestCase):
    @patch.object(evaluation, "get_groq_client")
    def test_one_request_scores_all_seven_metrics(self, get_client):
        create = get_client.return_value.chat.completions.create
        create.return_value = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content=json.dumps({"claim_support": [True, False], "chunk_relevance": [False, True, True]}),
        ))])
        result = evaluation.ranking_evaluator({"references": ["a", "b", "a"]}, {"gold_references": ["a"]})
        scores = {item["key"]: item["score"] for item in result["results"]}
        scores.update(evaluation.contextual_metrics(
            "Example question", "Example answer", ["one", "two", "three"],
        ))
        self.assertEqual(set(scores), set(evaluation.METRIC_NAMES))
        self.assertEqual(scores["contextual_recall"], 0.5)
        self.assertAlmostEqual(scores["contextual_precision"], (1 / 2 + 2 / 3) / 2)
        create.assert_called_once()
        self.assertEqual(create.call_args.kwargs["model"], "openai/gpt-oss-20b")

    @patch.object(evaluation, "get_groq_client")
    def test_empty_context_skips_the_judge(self, get_client):
        self.assertEqual(evaluation.contextual_metrics("q", "a", []), {
            "contextual_recall": 0.0, "contextual_precision": 0.0,
        })
        get_client.assert_not_called()

    @patch.object(evaluation, "get_groq_client")
    def test_malformed_judgments_fail_the_case(self, get_client):
        get_client.return_value.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(
                content='{"claim_support": [true], "chunk_relevance": [1]}',
            ))],
        )
        with self.assertRaisesRegex(ValueError, "invalid relevance labels"):
            evaluation.contextual_metrics("q", "a", ["chunk"])


class RetrievalTests(unittest.TestCase):
    @patch.object(evaluation, "retrieve")
    def test_rejects_text_that_does_not_match_the_synthetic_page(self, retrieve):
        retrieve.return_value = {
            "retrieved_sources": [{"title": "fictional.pdf", "page": 1}],
            "passages": [{"metadata": {"text": "unexpected text"}}],
        }
        with self.assertRaisesRegex(ValueError, "synthetic corpus"):
            evaluation.retrieve_case(
                {"question": "q"}, principal=Mock(),
                approved={("fictional.pdf", 1, "approved text"): "OV-CORP-001:p1"},
            )

    @patch.object(evaluation, "retrieve")
    def test_ranking_only_validates_chunks_but_omits_passage_text(self, retrieve):
        retrieve.return_value = {
            "retrieved_sources": [{"title": "fictional.pdf", "page": 1}],
            "passages": [{"metadata": {"text": "approved text"}}],
        }
        result = evaluation.retrieve_case(
            {"question": "q"}, principal=Mock(),
            approved={("fictional.pdf", 1, "approved text"): "OV-CORP-001:p1"},
            include_context=False,
        )
        self.assertEqual(result, {"references": ["OV-CORP-001:p1"], "context": []})


class RateLimitTests(unittest.TestCase):
    def test_rate_limit_preserves_ranking_scores_for_the_remaining_cases(self):
        response = httpx.Response(429, request=httpx.Request("POST", "https://example.test"))
        error = RateLimitError("rate limited", response=response, body=None)
        inputs = {"question": "example"}
        outputs = {"references": ["a"], "context": ["example passage"]}
        references = {"gold_references": ["a"], "expected_answer": "example answer"}
        captured = []

        class Batch(list):
            experiment_name = "mock-run"

        def evaluate(target, *, evaluators, **kwargs):
            rows = Batch()
            for _ in range(3):
                ranking, semantic = evaluators
                feedback = ranking(outputs, references)["results"] + semantic(inputs, outputs, references)["results"]
                captured.append(feedback)
                rows.append({
                    "run": SimpleNamespace(error=None),
                    "evaluation_results": {"results": [
                        SimpleNamespace(key=item["key"], score=item.get("score")) for item in feedback
                    ]},
                })
            return rows

        client = Mock()
        client.evaluate.side_effect = evaluate
        with (
            patch.dict("os.environ", {"LANGSMITH_API_KEY": "mock"}),
            patch.object(evaluation, "load_dotenv"),
            patch.object(evaluation, "get_groq_client") as get_client,
            patch.object(evaluation, "get_principal"),
            patch.object(evaluation, "load_approved_chunks"),
            patch.object(evaluation, "load_goldens", return_value=[None] * 3),
            patch.object(evaluation, "Client", return_value=client),
            redirect_stdout(StringIO()),
        ):
            judge = get_client.return_value.chat.completions.create
            judge.side_effect = error
            with self.assertRaisesRegex(RuntimeError, "3/3 cases received ranking scores.*0/3"):
                evaluation.run()

        judge.assert_called_once()
        client.flush.assert_called_once()
        for feedback in captured:
            self.assertEqual(
                {item["key"] for item in feedback if "score" in item}, set(evaluation.RANKING_METRICS)
            )
