import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from pydantic import BaseModel

from evaluation.evals import eval_generator as evaluation
from evaluation.evals import llm_config


class _SampleSchema(BaseModel):
    ok: bool
    score: float


class LlmConfigTests(unittest.TestCase):
    def test_get_provider_rejects_invalid_value(self):
        with self.assertRaisesRegex(ValueError, "Unsupported LLM provider"):
            llm_config.get_provider("invalid")

    def test_ollama_judge_validates_schema(self):
        judge = llm_config.OllamaJudge("qwen2.5:7b", url="http://example.test/api/chat")
        mock_response = Mock()
        mock_response.json.return_value = {
            "message": {"content": json.dumps({"ok": True, "score": 0.9})}
        }
        mock_response.raise_for_status = Mock()

        with patch.object(judge.model, "post", return_value=mock_response) as post:
            result = judge.generate("score", schema=_SampleSchema)

        self.assertIsInstance(result, _SampleSchema)
        self.assertEqual(
            post.call_args.kwargs["json"]["format"], _SampleSchema.model_json_schema()
        )

    @patch.object(llm_config, "get_groq_client")
    def test_groq_judge_validates_schema(self, get_client):
        client = get_client.return_value.with_options.return_value
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps({"ok": True, "score": 0.8})
                    )
                )
            ]
        )
        judge = llm_config.GroqJudge("openai/gpt-oss-120b")
        result = judge.generate("score", schema=_SampleSchema)

        self.assertIsInstance(result, _SampleSchema)
        self.assertEqual(result.score, 0.8)


class GenerateTests(unittest.TestCase):
    @patch.object(evaluation, "validate_with_retry", return_value={"answer": "  Service Desk [1].  "})
    @patch.object(evaluation, "graph_generate", return_value={"answer": "Service Desk [1]."})
    def test_invokes_production_generate_and_validate_with_ideal_context(
        self, mock_gen, mock_val
    ):
        row = {
            "query": "Where do password resets go?",
            "ideal_context": ["First chunk.", "Second chunk."],
            "source_sessions": ["OV-CORP-001"],
        }
        output = evaluation.generate(row, provider="ollama")
        self.assertEqual(output, "Service Desk [1].")
        state = mock_gen.call_args.args[0]
        self.assertEqual(state["question"], row["query"])
        self.assertEqual(len(state["passages"]), 2)
        self.assertEqual(state["passages"][0]["metadata"]["text"], "First chunk.")
        self.assertEqual(state["retrieved_sources"][1]["index"], 2)
        mock_val.assert_called_once()

    @patch.object(evaluation, "graph_generate", side_effect=evaluation.GuardrailBlocked("INPUT"))
    def test_handles_guardrail_blocked_cleanly(self, _mock_gen):
        output = evaluation.generate(
            {"query": "q", "ideal_context": ["ctx"], "source_sessions": ["OV-CORP-001"]}
        )
        self.assertEqual(output, "[GUARDRAIL BLOCKED: INPUT]")


class RefusalTests(unittest.TestCase):
    def test_detects_baseline_and_refined_refusals(self):
        self.assertTrue(
            evaluation.is_refusal(
                "I could not find supporting information in the documents you are authorized to access."
            )
        )
        self.assertTrue(evaluation.is_refusal("The provided context does not say."))
        self.assertFalse(evaluation.is_refusal("The hotel cap is INR 6,500 per night."))


class MainTests(unittest.TestCase):
    @patch.object(evaluation, "evaluate")
    @patch.object(evaluation, "generate")
    def test_evaluates_refusals_separately_from_answerable_metrics(
        self, mock_gen, mock_eval
    ):
        mock_gen.side_effect = [
            "Service Desk [1].",
            "I could not find supporting information in the documents you are authorized to access.",
        ]
        rows = [
            {
                "id": "f001",
                "query": "Where do password resets go?",
                "ideal_context": ["Password resets go to the Service Desk."],
                "source_sessions": ["OV-CORP-001"],
            },
            {
                "id": "f009",
                "query": "How many weeks of maternity leave will I get?",
                "ideal_context": ["As per applicable law."],
                "source_sessions": ["OV-HR-002"],
            },
        ]
        with TemporaryDirectory() as tmp:
            golden = Path(tmp) / "faithfulness_dataset.json"
            golden.write_text(json.dumps(rows), encoding="utf-8")
            with patch.object(evaluation, "GOLDEN_PATH", golden):
                evaluation.main(provider="ollama")

        self.assertEqual(mock_gen.call_count, 2)
        mock_eval.assert_called_once()
        kwargs = mock_eval.call_args.kwargs
        self.assertEqual(len(kwargs["test_cases"]), 1)
        self.assertEqual(kwargs["test_cases"][0].input, rows[0]["query"])
        self.assertTrue(kwargs["identifier"].startswith("generator-prod-ollama-"))
        metrics = kwargs["metrics"]
        self.assertEqual(len(metrics), 2)
        self.assertIsInstance(metrics[0], evaluation.FaithfulnessMetric)
        self.assertIsInstance(metrics[1], evaluation.AnswerRelevancyMetric)


if __name__ == "__main__":
    unittest.main()
