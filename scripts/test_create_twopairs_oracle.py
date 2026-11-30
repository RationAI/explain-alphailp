import tempfile
import unittest
from pathlib import Path

import torch

from create_twopairs_oracle import (
    EXACT_RULE,
    find_exact_rule,
    make_oracle_checkpoint,
)


class Clause:
    def __init__(self, text):
        self.text = text

    def __str__(self):
        return self.text


class OracleCheckpointTests(unittest.TestCase):
    def test_exact_rule_must_be_unique(self):
        clause = Clause(EXACT_RULE)
        self.assertIs(find_exact_rule([Clause("other"), clause]), clause)
        with self.assertRaises(ValueError):
            find_exact_rule([Clause("other")])
        with self.assertRaises(ValueError):
            find_exact_rule([clause, Clause(EXACT_RULE)])

    def test_checkpoint_contains_only_manual_rule(self):
        with tempfile.TemporaryDirectory() as directory:
            source_path = Path(directory) / "source.pt"
            source_path.write_bytes(b"source")
            exact = Clause(EXACT_RULE)
            original_weights = torch.tensor([[1.0, 2.0]])
            source = {
                "format_version": 1,
                "alphailp_revision": "revision",
                "args": {"dataset": "twopairs"},
                "state_dict": {"im.W": original_weights, "other": torch.tensor([3.0])},
            }
            result = make_oracle_checkpoint(
                source, exact, source_path, {"kind": "test"}
            )

        self.assertEqual(result["checkpoint_kind"], "manually_specified_oracle")
        self.assertEqual(result["selected_clauses"], [EXACT_RULE])
        self.assertEqual(result["clauses"], [exact])
        self.assertEqual(tuple(result["state_dict"]["im.W"].shape), (1, 1))
        self.assertEqual(result["softmax_weights"].tolist(), [[1.0]])
        self.assertEqual(original_weights.tolist(), [[1.0, 2.0]])
        self.assertFalse(result["oracle"]["logic_was_trained"])


if __name__ == "__main__":
    unittest.main()
