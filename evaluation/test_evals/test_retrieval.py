import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from evaluation.evals import eval_retrieval as evaluation


class RetrieveContextTests(unittest.TestCase):
    @patch.object(evaluation, "retrieve")
    def test_extracts_passage_texts_in_order(self, mock_retrieve):
        mock_retrieve.return_value = {
            "passages": [
                {"metadata": {"text": "First passage."}},
                {"metadata": {"text": "Second passage."}},
            ]
        }
        principal = Mock()
        result = evaluation.retrieve_context("What is the policy?", principal)

        self.assertEqual(result, ["First passage.", "Second passage."])
        mock_retrieve.assert_called_once_with(
            {"question": "What is the policy?", "principal": principal}
        )

    @patch.object(evaluation, "retrieve", return_value={"passages": []})
    def test_empty_passages_returns_empty_list(self, mock_retrieve):
        self.assertEqual(evaluation.retrieve_context("q", Mock()), [])


class MainTests(unittest.TestCase):
    @patch.object(evaluation, "evaluate")
    @patch.object(evaluation, "retrieve_context", return_value=["Chunk text."])
    @patch.object(evaluation, "get_principal", return_value=Mock())
    def test_evaluates_only_contextual_precision_and_recall(
        self, mock_principal, mock_retrieve, mock_eval
    ):
        rows = [
            {
                "id": "r001",
                "query": "How big is the company's workforce?",
                "expected_output": "OrionVale had 248 employees as of 30 September 2026.",
                "expected_chunk_ids": [["OV-CORP-001:p1:c2"]],
            }
        ]
        with TemporaryDirectory() as tmp:
            golden = Path(tmp) / "retrieval_dataset_v2.json"
            golden.write_text(json.dumps(rows), encoding="utf-8")

            with patch.object(evaluation, "GOLDEN_PATH", golden):
                evaluation.main(provider="ollama")

        mock_principal.assert_called_once()
        mock_retrieve.assert_called_once_with(
            rows[0]["query"], mock_principal.return_value
        )
        mock_eval.assert_called_once()
        kwargs = mock_eval.call_args.kwargs
        self.assertTrue(kwargs["identifier"].startswith("retrieval_eval-ollama-"))
        self.assertEqual(len(kwargs["test_cases"]), 1)
        case = kwargs["test_cases"][0]
        self.assertEqual(case.input, rows[0]["query"])
        self.assertEqual(case.expected_output, rows[0]["expected_output"])
        self.assertEqual(case.retrieval_context, ["Chunk text."])

        metrics = kwargs["metrics"]
        self.assertEqual(len(metrics), 2)
        self.assertIsInstance(metrics[0], evaluation.ContextualPrecisionMetric)
        self.assertIsInstance(metrics[1], evaluation.ContextualRecallMetric)
        self.assertIs(metrics[1].evaluation_template, evaluation.ClaimRecallTemplate)
        self.assertEqual(metrics[0].threshold, 0.7)
        self.assertEqual(metrics[1].threshold, 0.7)


if __name__ == "__main__":
    unittest.main()
