import unittest

from train_twopairs_sweep import selection_key


class SweepSelectionTests(unittest.TestCase):
    def test_primary_metric_wins(self):
        lower = {"validation_balanced_accuracy": 0.8, "validation_bce": 0.1,
                 "run_index": 0, "epoch": 1}
        higher = {"validation_balanced_accuracy": 0.9, "validation_bce": 0.9,
                  "run_index": 1, "epoch": 2}
        self.assertGreater(selection_key(higher), selection_key(lower))

    def test_bce_then_earlier_run_break_ties(self):
        records = [
            {"validation_balanced_accuracy": 0.9, "validation_bce": 0.4,
             "run_index": 0, "epoch": 2},
            {"validation_balanced_accuracy": 0.9, "validation_bce": 0.3,
             "run_index": 2, "epoch": 2},
            {"validation_balanced_accuracy": 0.9, "validation_bce": 0.3,
             "run_index": 1, "epoch": 4},
        ]
        self.assertIs(max(records, key=selection_key), records[2])


if __name__ == "__main__":
    unittest.main()
