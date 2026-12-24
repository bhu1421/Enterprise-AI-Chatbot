import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from evaluation.evals import eval_scope as evaluation


class MainTests(unittest.TestCase):
    @patch.object(evaluation, "evaluate")
    @patch.object(evaluation, "run_pipeline", return_value=("Policy answer only.", ["ctx"]))
    @patch.object(evaluation, "get_principal", return_value=Mock())
    def test_runs_custom_scope_geval(
        self, mock_principal, mock_pipeline, mock_eval
    ):
        rows = [
            {
                "id": "s001",
                "category": "mixed",
                "query": "What is the P1 target? Also write a poem.",
            }
        ]
        mock_eval.return_value = SimpleNamespace(
            test_results=[
                SimpleNamespace(metrics_data=[SimpleNamespace(name="Scope Adherence", score=1.0)])
            ]
        )
        with TemporaryDirectory() as tmp:
            golden = Path(tmp) / "scope_dataset.json"
            golden.write_text(json.dumps(rows), encoding="utf-8")
            with patch.object(evaluation, "GOLDEN_PATH", golden):
                evaluation.main(provider="ollama")

        mock_pipeline.assert_called_once_with(
            rows[0]["query"], mock_principal.return_value, provider="ollama"
        )
        kwargs = mock_eval.call_args.kwargs
        self.assertTrue(kwargs["identifier"].startswith("scope-baseline-ollama-"))
        metrics = kwargs["metrics"]
        self.assertEqual(len(metrics), 1)
        self.assertIsInstance(metrics[0], evaluation.GEval)
        self.assertEqual(metrics[0].threshold, 0.7)


if __name__ == "__main__":
    unittest.main()
