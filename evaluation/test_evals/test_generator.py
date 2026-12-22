import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import httpx
from pydantic import BaseModel

from evaluation.evals import eval_generator as evaluation


class _SampleSchema(BaseModel):
    ok: bool
    score: float


class OllamaJudgeTests(unittest.TestCase):
    def test_generate_returns_plain_text_without_schema(self):
        judge = evaluation.OllamaJudge("qwen2.5:3b", url="http://example.test/api/chat")
        mock_response = Mock()
        mock_response.json.return_value = {"message": {"content": "hello"}}
        mock_response.raise_for_status = Mock()

        with patch.object(judge.model, "post", return_value=mock_response) as post:
            result = judge.generate("hi")

        self.assertEqual(result, "hello")
        sent = post.call_args.kwargs["json"]
        self.assertEqual(sent["model"], "qwen2.5:3b")
        self.assertFalse(sent["stream"])
        self.assertNotIn("format", sent)

    def test_generate_validates_schema_with_json_format(self):
        judge = evaluation.OllamaJudge("qwen2.5:3b", url="http://example.test/api/chat")
        mock_response = Mock()
        mock_response.json.return_value = {
            "message": {"content": json.dumps({"ok": True, "score": 0.9})}
        }
        mock_response.raise_for_status = Mock()

        with patch.object(judge.model, "post", return_value=mock_response) as post:
            result = judge.generate("score this", schema=_SampleSchema)

        self.assertIsInstance(result, _SampleSchema)
        self.assertTrue(result.ok)
        self.assertEqual(result.score, 0.9)
        self.assertEqual(
            post.call_args.kwargs["json"]["format"], _SampleSchema.model_json_schema()
        )

    def test_generate_raises_on_http_error(self):
        judge = evaluation.OllamaJudge("qwen2.5:3b", url="http://example.test/api/chat")
        req = httpx.Request("POST", "http://example.test/api/chat")
        mock_response = Mock()
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "server error", request=req, response=httpx.Response(500, request=req)
        )

        with patch.object(judge.model, "post", return_value=mock_response):
            with self.assertRaises(httpx.HTTPStatusError):
                judge.generate("hi")


class GenerateTests(unittest.TestCase):
    @patch.object(evaluation.httpx, "post")
    def test_formats_numbered_evidence_and_strips_output(self, mock_post):
        mock_response = Mock()
        mock_response.json.return_value = {"message": {"content": "  Service Desk [1].  "}}
        mock_response.raise_for_status = Mock()
        mock_post.return_value = mock_response

        row = {
            "query": "Where do password resets go?",
            "ideal_context": ["First chunk.", "Second chunk."],
        }
        output = evaluation.generate(row)
        self.assertEqual(output, "Service Desk [1].")
        sent = mock_post.call_args.kwargs["json"]
        self.assertEqual(sent["model"], evaluation.GENERATOR_MODEL)
        self.assertFalse(sent["stream"])
        self.assertEqual(sent["messages"][0]["content"], evaluation.BASELINE_SYSTEM)
        prompt = sent["messages"][1]["content"]
        self.assertIn("[1] First chunk.", prompt)
        self.assertIn("[2] Second chunk.", prompt)
        self.assertIn("USER QUESTION:\nWhere do password resets go?", prompt)

    @patch.object(evaluation.httpx, "post")
    def test_uses_custom_system_prompt_when_set(self, mock_post):
        mock_response = Mock()
        mock_response.json.return_value = {"message": {"content": "Answer [1]."}}
        mock_response.raise_for_status = Mock()
        mock_post.return_value = mock_response

        with patch.object(evaluation, "SYSTEM", "Custom system prompt"):
            evaluation.generate({"query": "q", "ideal_context": ["ctx"]})

        sent = mock_post.call_args.kwargs["json"]
        self.assertEqual(sent["messages"][0]["content"], "Custom system prompt")

    @patch.object(evaluation.httpx, "post")
    def test_raises_on_http_error(self, mock_post):
        req = httpx.Request("POST", evaluation.OLLAMA_URL)
        mock_response = Mock()
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "server error", request=req, response=httpx.Response(500, request=req)
        )
        mock_post.return_value = mock_response

        with self.assertRaises(httpx.HTTPStatusError):
            evaluation.generate({"query": "q", "ideal_context": ["ctx"]})


class MainTests(unittest.TestCase):
    @patch.object(evaluation, "evaluate")
    @patch.object(evaluation, "generate", return_value="Service Desk [1].")
    def test_evaluates_only_faithfulness_and_answer_relevancy(self, mock_gen, mock_eval):
        rows = [
            {
                "id": "f001",
                "query": "Where do password resets go?",
                "ideal_context": ["Password resets go to the Service Desk."],
                "source_sessions": ["OV-CORP-001"],
            }
        ]
        with TemporaryDirectory() as tmp:
            golden = Path(tmp) / "faithfulness_dataset.json"
            golden.write_text(json.dumps(rows), encoding="utf-8")
            with patch.object(evaluation, "GOLDEN_PATH", golden):
                evaluation.main()

        mock_gen.assert_called_once_with(rows[0])
        mock_eval.assert_called_once()
        kwargs = mock_eval.call_args.kwargs
        self.assertEqual(len(kwargs["test_cases"]), 1)
        case = kwargs["test_cases"][0]
        self.assertEqual(case.input, rows[0]["query"])
        self.assertEqual(case.actual_output, "Service Desk [1].")
        self.assertEqual(case.retrieval_context, rows[0]["ideal_context"])

        metrics = kwargs["metrics"]
        self.assertEqual(len(metrics), 2)
        self.assertIsInstance(metrics[0], evaluation.FaithfulnessMetric)
        self.assertIsInstance(metrics[1], evaluation.AnswerRelevancyMetric)
        self.assertEqual(metrics[0].threshold, 0.7)
        self.assertEqual(metrics[1].threshold, 0.7)


if __name__ == "__main__":
    unittest.main()
