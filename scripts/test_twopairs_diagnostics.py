"""Verify the benchmark case that isolates cross-clause object reuse."""

import json
import unittest

import torch

from twopairs_diagnostics import (FIXTURES, component_pair, create_reasoner, export_case,
                                  reference, run_case)


class DiagnosticCompositionTests(unittest.TestCase):
    def test_identical_displayed_pairs_with_different_task_labels(self):
        scenes = json.loads((FIXTURES / 'scene_graphs.json').read_text())
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        model, background = create_reasoner('M2')
        reports = [export_case(model, background, run_case(model, scenes[scene_id]))
                   for scene_id in ('I4', 'I7')]
        self.assertEqual(model.im.I.shape[2], 1)
        for report in reports:
            self.assertEqual(report['decision']['label'], 'positive')
            self.assertEqual(component_pair(report, 'pair_a'), ('obj0', 'obj1'))
            self.assertEqual(component_pair(report, 'pair_b'), ('obj0', 'obj2'))
        self.assertAlmostEqual(reports[0]['decision']['score'], reports[1]['decision']['score'], places=6)
        self.assertFalse(reference(scenes['I4'])['joint'])
        self.assertIn((('obj0', 'obj1'), ('obj2', 'obj3')), reference(scenes['I7'])['joint'])
