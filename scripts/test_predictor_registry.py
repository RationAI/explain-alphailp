import json
import tempfile
import unittest
from pathlib import Path

from predictor_registry import format_registry, resolve_predictor


class PredictorRegistryTests(unittest.TestCase):
    def test_resolves_paths_relative_to_registry(self):
        with tempfile.TemporaryDirectory() as temp_name:
            root = Path(temp_name)
            checkpoint = root / "checkpoints" / "model.pt"
            checkpoint.parent.mkdir()
            checkpoint.write_bytes(b"checkpoint")
            dataset = root / "dataset"
            dataset.mkdir()
            registry = root / "predictors.json"
            registry.write_text(json.dumps({
                "example": {
                    "checkpoint": "checkpoints/model.pt",
                    "dataset_dir": "dataset",
                    "description": "Example predictor",
                }
            }))
            result = resolve_predictor("example", registry)
            self.assertEqual(result["checkpoint"], checkpoint)
            self.assertEqual(result["dataset_dir"], dataset)
            self.assertIn("example: ready", format_registry(registry))

    def test_missing_named_checkpoint_has_actionable_error(self):
        with tempfile.TemporaryDirectory() as temp_name:
            registry = Path(temp_name) / "predictors.json"
            registry.write_text(json.dumps({
                "full": {"checkpoint": "missing.pt", "dataset_dir": None}
            }))
            with self.assertRaisesRegex(FileNotFoundError, "not available yet"):
                resolve_predictor("full", registry)


if __name__ == "__main__":
    unittest.main()
