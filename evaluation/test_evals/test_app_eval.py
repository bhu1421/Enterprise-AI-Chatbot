import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app.guardrails import GuardrailBlocked
from evaluation.evals import eval_app_rag_pipeline as evaluation


class RunPipelineTests(unittest.TestCase):
    @patch.object(evaluation, "generate_text", return_value="Ollama answer [1].")
    @patch.object(evaluation, "retrieve")
    def test_ollama_provider_retrieves_and_generates_locally(
        self, mock_retrieve, mock_gen
    ):
        mock_retrieve.return_value = {
            "passages": [{"metadata": {"text": "First chunk."}}]
        }
        principal = Mock()
        answer, context = evaluation.run_pipeline(
            "What are core hours?", principal, provider="ollama"
        )

        self.assertEqual(answer, "Ollama answer [1].")
        self.assertEqual(context, ["First chunk."])
        self.assertEqual(mock_gen.call_args.kwargs["provider"], "ollama")

    @patch.object(evaluation.graph, "invoke")
    def test_groq_provider_invokes_production_graph(self, mock_invoke):
        mock_invoke.return_value = {
            "answer": "Groq answer [1].",
            "passages": [{"metadata": {"text": "Chunk."}}],
        }
        principal = Mock()
        answer, context = evaluation.run_pipeline(
            "What are core hours?", principal, provider="groq"
        )

        self.assertEqual(answer, "Groq answer [1].")
        self.assertEqual(context, ["Chunk."])
        mock_invoke.assert_called_once_with(
            {"principal": principal, "question": "What are core hours?", "history": []}
        )

    @patch.object(evaluation.graph, "invoke", side_effect=GuardrailBlocked("INPUT"))
    def test_groq_provider_handles_guardrail_blocked(self, _mock_invoke):
        answer, context = evaluation.run_pipeline("q", Mock(), provider="groq")
        self.assertEqual(answer, "[GUARDRAIL BLOCKED: INPUT]")
        self.assertEqual(context, [])


class MainTests(unittest.TestCase):
    @patch.object(evaluation, "evaluate")
    @patch.object(evaluation, "run_pipeline", return_value=("Answer [1].", ["Chunk."]))
    @patch.object(evaluation, "get_principal", return_value=Mock())
    def test_skips_no_answer_items_and_runs_rag_triad(
        self, mock_principal, mock_pipeline, mock_eval
    ):
        rows = [
            {"id": "f001", "query": "Answerable?", "ideal_context": ["ctx"]},
            {"id": "f009", "query": "Unanswerable?", "ideal_context": ["ctx"]},
        ]
        mock_eval.return_value = SimpleNamespace(
            test_results=[
                SimpleNamespace(
                    metrics_data=[
                        SimpleNamespace(name="Contextual Relevancy", score=1.0),
                        SimpleNamespace(name="Faithfulness", score=0.9),
                        SimpleNamespace(name="Answer Relevancy", score=0.8),
                    ]
                )
            ]
        )
        with TemporaryDirectory() as tmp:
            golden = Path(tmp) / "faithfulness_dataset.json"
            golden.write_text(json.dumps(rows), encoding="utf-8")
            with patch.object(evaluation, "GOLDEN_PATH", golden):
                evaluation.main(provider="ollama")

        mock_pipeline.assert_called_once_with(
            "Answerable?", mock_principal.return_value, provider="ollama"
        )
        kwargs = mock_eval.call_args.kwargs
        self.assertTrue(kwargs["identifier"].startswith("app-e2e-ollama-"))
        self.assertEqual(len(kwargs["metrics"]), 3)
        self.assertIsInstance(kwargs["metrics"][0], evaluation.ContextualRelevancyMetric)
        self.assertIsInstance(kwargs["metrics"][1], evaluation.FaithfulnessMetric)
        self.assertIsInstance(kwargs["metrics"][2], evaluation.AnswerRelevancyMetric)


if __name__ == "__main__":
    unittest.main()
