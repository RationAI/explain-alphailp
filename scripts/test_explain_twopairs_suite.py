import json
import tempfile
import unittest
from pathlib import Path

from explain_twopairs_suite import load_expected_labels, load_result


class ExplainSuiteTests(unittest.TestCase):
    def test_load_expected_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "manifest.json").write_text(json.dumps({
                "images": [
                    {"file": "one.png", "expected_label": "positive"},
                    {"file": "two.png", "expected_label": "negative"},
                ]
            }))
            self.assertEqual(load_expected_labels(folder), {
                "one.png": "positive", "two.png": "negative"
            })

    def test_load_result_joins_decision_and_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "result.json").write_text(json.dumps({
                "status": "accepted", "text": "Explanation.",
                "fidelity": {"status": "accepted_by_llm_audit"},
            }))
            (folder / "evidence.json").write_text(json.dumps({
                "decision": {"label": "positive", "score": 0.8, "threshold": 0.3}
            }))
            result = load_result(folder)
            self.assertEqual(result["decision"], "positive")
            self.assertEqual(result["summary"], "Explanation.")
            self.assertEqual(result["fidelity"], "accepted_by_llm_audit")


if __name__ == "__main__":
    unittest.main()
