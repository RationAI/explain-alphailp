import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from clause_accounting import account_clauses
from clause_formula import ClauseProvenance, admissible_rows
from explain_clauses import choose_occurrence, explain_occurrence, select_clauses, select_target, share
from grounded_facts import primitive_fact_definitions

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'alphailp' / 'src'))
from fol.language import DataType
from fol.logic import Atom, Clause, Const, NeuralPredicate, Predicate, Var


def soft_or_event(inputs, axis, gamma=0.1):
    raw = gamma * torch.logsumexp(inputs / gamma, dim=axis)
    denominator = max(1.0, float(raw.max()))
    return {
        'inputs': inputs, 'output': raw / denominator,
        'denominator': denominator, 'gamma': gamma,
    }


class AccountingTests(unittest.TestCase):
    def test_single_slot_still_has_update_smoothing(self):
        initial = torch.zeros((1, 1), dtype=torch.float64)
        clause = soft_or_event(initial.unsqueeze(-1), 2)
        slots = soft_or_event(initial.unsqueeze(0), 0)
        update = soft_or_event(torch.stack([initial, slots['output']], 1), 1)
        _, totals = account_clauses({
            'V0': initial, 'VT': update['output'], 'weights': torch.ones((1, 1)),
            'steps': [{'learned': [clause], 'slots': slots, 'update': update}],
        }, 0)
        self.assertAlmostEqual(totals['smoothing'], update['gamma'] * math.log(2))
        self.assertAlmostEqual(totals['prediction_score'], totals['smoothing'])

    def test_reconstructs_prediction_and_grounding_contributions(self):
        weights = torch.tensor([[0.8, 0.2], [0.3, 0.7]], dtype=torch.float64)
        initial = torch.tensor([[0., 1.]], dtype=torch.float64)
        valuation = initial
        steps = []
        for raw in ([[0.2, 0.5], [0.9, 0.6]], [[0.4, 0.65], [0.3, 0.9]]):
            learned = [
                soft_or_event(torch.tensor([[rows, [1., 1.]]], dtype=torch.float64), 2)
                for rows in raw
            ]
            clause_scores = torch.stack([event['output'][0] for event in learned])
            slots = soft_or_event((weights @ clause_scores).unsqueeze(1), 0)
            background = torch.tensor([[0.3, 1.]], dtype=torch.float64)
            update = soft_or_event(torch.stack([valuation, slots['output'], background], 1), 1)
            steps.append({'slots': slots, 'update': update, 'learned': learned})
            valuation = update['output']

        concepts, totals = account_clauses({
            'V0': initial, 'VT': valuation, 'weights': weights, 'steps': steps,
        }, 0)
        self.assertGreater(totals['background'], 0)
        self.assertGreater(totals['smoothing'], 0)
        reconstructed = sum(totals[key] for key in ('clause_sum', 'background', 'smoothing'))
        self.assertAlmostEqual(reconstructed, totals['prediction_score'], places=12)
        for concept in concepts:
            self.assertGreater(concept['occurrences'][0]['attribution'], 0)
            rows = math.fsum(value for step in concept['occurrences'] for value in step['row_contributions'])
            self.assertAlmostEqual(rows + concept['clause_smoothing'], concept['attribution'], places=12)

    def test_clause_selection_and_relative_denominator(self):
        concepts = [{'clause_id': k, 'attribution': score}
                    for k, score in enumerate((0.05, 0.8, 0.15))]
        self.assertEqual(select_clauses(concepts, 1.0, None, None), concepts)
        self.assertEqual(select_clauses(concepts, 1.0, 1, None), concepts[1:2])
        self.assertEqual(select_clauses(concepts, 1.0, None, 0.95), concepts[1:])
        self.assertEqual(share(0.0, 0.0), '—')
        self.assertEqual(share(0.2, 0.5), '40.00%')

    def test_occurrence_selection_uses_the_requested_view(self):
        concept = {'clause_id': 0, 'eligible_rows': (1, 2, 3), 'occurrences': [
            {'step': 0, 'body_scores': [1.0, 0.7, 0.6, 0.1],
             'row_contributions': [1.0, 0.3, 0.1, 0.02]},
            {'step': 1, 'body_scores': [1.0, 0.5, 0.8, 0.8],
             'row_contributions': [1.0, 0.01, 0.1, 0.1]},
        ]}
        provenance = SimpleNamespace(body=lambda k, a, r: [(0,), (5,), (4,), (3,)][r])
        final, row = choose_occurrence(concept, provenance, 0, 'final')
        self.assertEqual((final['step'], row), (1, 3))
        largest, row = choose_occurrence(concept, provenance, 0, 'contribution')
        self.assertEqual((largest['step'], row), (0, 1))

    def test_padding_is_excluded_from_symbolic_body(self):
        rows = torch.tensor([[0, 1], [1, 1], [2, 1], [2, 0], [2, 3]])
        self.assertEqual(admissible_rows(rows, 1).tolist(), [False, False, True, False, False])


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        obj = DataType('entity')
        false, true, constant = [Const(name, dtype=obj) for name in ('false', 'true', 'item')]
        padding = Predicate('reserved', 1, [obj])
        neural = NeuralPredicate('opaque_n21', 1, [obj])
        intermediate = Predicate('opaque_p17', 1, [obj])
        target = Predicate('opaque_q50', 1, [obj])
        self.atoms = [Atom(padding, [false]), Atom(padding, [true]), Atom(neural, [constant]),
                      Atom(intermediate, [constant]), Atom(target, [constant])]
        x = Var('X')
        mid = Atom(intermediate, [x])
        self.candidates = [Clause(Atom(target, [x]), [mid]), Clause(mid, [Atom(neural, [x])])]
        self.background = [Clause(mid, [mid])]
        self.indices = torch.zeros((2, 5, 1, 1), dtype=torch.long)
        self.indices[0, 4, 0, 0] = 3
        self.indices[1, 3, 0, 0] = 2
        self.background_indices = torch.zeros((1, 5, 1, 1), dtype=torch.long)
        self.background_indices[0, 3, 0, 0] = 3

    def provenance(self, neural_score=0.8, fixed=()):
        initial = torch.tensor([[0, 1, neural_score, int(self.atoms[3] in fixed), 0]])
        later = torch.tensor([[0, 1, neural_score, 0.75, 0.4]])
        steps = [{
            'V': v,
            'learned': [{'inputs': v[:, indices].prod(dim=-1)} for indices in self.indices],
            'background': [{'inputs': v[:, indices].prod(dim=-1)} for indices in self.background_indices],
        } for v in [initial, later, later]]
        return ClauseProvenance(self.atoms, self.candidates, self.background, fixed, {
            'V0': initial, 'I': self.indices, 'I_bk': self.background_indices, 'steps': steps,
        })

    def test_formula_preserves_fixed_persistence_and_recursive_rules(self):
        provenance = self.provenance(fixed=[self.atoms[3]])
        formula, roots = provenance.formula(0, 4, 2)
        self.assertIn('P[2](opaque_p17(item))', formula)
        self.assertEqual(roots, [{'row': 0, 'body': ['3:2']}])
        node = provenance.nodes['3:2']
        self.assertEqual(node['persistence'], '3:1')
        self.assertEqual(provenance.nodes['3:0']['source'], 'background')
        self.assertEqual([rule['program'] for rule in node['applications']], ['candidate', 'background'])
        self.assertEqual(node['applications'][1]['body'], ['3:1'])

    def test_witness_can_follow_a_learned_intermediate(self):
        provenance = self.provenance()
        witness = provenance.witness(3, 1)
        self.assertEqual(witness['program'], 'candidate')
        self.assertEqual(witness['step'], 0)
        self.assertEqual(witness['bindings'], {'X': 'item'})
        self.assertEqual(witness['children'][0]['time'], 0)
        self.assertAlmostEqual(witness['facts'][0]['value'], 0.8, places=6)
        persisted = provenance.witness(3, 2)
        self.assertEqual(persisted['kind'], 'rule')
        self.assertEqual(persisted['step'], 1)

    def test_boolean_support_equals_witness_existence(self):
        def evaluate(provenance, key):
            node = provenance.nodes[key]
            if node['time'] == 0:
                atom, _ = map(int, key.split(':'))
                return (node['source'] in ('true', 'background') or
                        (node['source'] == 'neural' and provenance.trace['V0'][0, atom] > 0))
            return evaluate(provenance, node['persistence']) or any(
                all(evaluate(provenance, child) for child in application['body'])
                for application in node['applications'])

        for score in (0.0, 1e-12, 0.8):
            for fixed in ([], [self.atoms[3]]):
                provenance = self.provenance(neural_score=score, fixed=fixed)
                for time in range(3):
                    for atom in range(2, 5):
                        key = provenance.node(atom, time)
                        self.assertEqual(bool(evaluate(provenance, key)),
                                         provenance.witness(atom, time) is not None)

    def test_occurrence_localizes_objects_from_nested_bindings(self):
        original = self.atoms[2]
        supporting = Atom(original.pred, [Const('support', dtype=original.terms[0].dtype)])
        self.atoms.append(supporting)
        extra = torch.zeros((2, 1, 1, 1), dtype=torch.long)
        self.indices = torch.cat([self.indices, extra], dim=1)
        self.background_indices = torch.cat([self.background_indices, extra[:1]], dim=1)
        self.indices[1, 3, 0, 0] = 5
        original_rule = self.candidates[1]
        self.candidates[1] = Clause(original_rule.head, [Atom(original.pred, [Var('Y')])])
        initial = torch.tensor([[0, 1, 0, 0, 0, 0.8]])
        later = torch.tensor([[0, 1, 0, 0.75, 0, 0.8]])
        steps = [{
            'V': v,
            'learned': [{'inputs': v[:, indices].prod(dim=-1)} for indices in self.indices],
            'background': [{'inputs': v[:, indices].prod(dim=-1)} for indices in self.background_indices],
        } for v in (initial, later)]
        provenance = ClauseProvenance(self.atoms, self.candidates, self.background, [], {
            'V0': initial, 'I': self.indices, 'I_bk': self.background_indices, 'steps': steps,
        })
        event = {'step': 1, 'body_scores': [0.75], 'row_contributions': [0.01],
                 'normalization_denominator': 1}
        locations = {name: {'id': name, 'is_padding': False} for name in ('item', 'support')}
        explained = explain_occurrence(provenance, {'clause_id': 0}, 4, event, 0, locations)
        self.assertEqual([record['id'] for record in explained['objects']], ['item', 'support'])
        self.assertEqual(explained['status'], 'complete')
        self.assertEqual(explained['scoped_bindings'], [
            {'path': [], 'bindings': {'X': 'item'}},
            {'path': [1], 'bindings': {'X': 'item', 'Y': 'support'}},
        ])

    def test_zero_perception_is_unresolved_even_with_positive_current_score(self):
        provenance = self.provenance(neural_score=0.0)
        self.assertIsNone(provenance.witness(2, 0))
        self.assertIsNone(provenance.witness(3, 2))
        event = {'step': 2, 'body_scores': [0.75], 'row_contributions': [0.01],
                 'normalization_denominator': 1}
        explained = explain_occurrence(provenance, {'clause_id': 0}, 4, event, 0, {})
        self.assertEqual(explained['status'], 'partial')
        self.assertEqual(explained['expanded_formula'], 'opaque_p17(item)')
        self.assertEqual(explained['unresolved_requirements'], [{'atom': 'opaque_p17(item)', 'time': 2}])
        self.assertEqual(explained['supporting_facts'], [])
        event['body_scores'][0] = 0
        inactive = explain_occurrence(provenance, {'clause_id': 0}, 4, event, 0, {})
        self.assertEqual(inactive['status'], 'inactive')

    def test_target_is_inferred_or_disambiguated(self):
        other = Atom(self.atoms[4].pred, [Const('item2', dtype=self.atoms[4].pred.dtypes[0])])
        self.assertEqual(select_target(self.atoms, self.candidates[:1]), 4)
        self.assertEqual(select_target(self.atoms + [other], self.candidates[:1], 'opaque_q50(item2)'), 5)
        with self.assertRaisesRegex(ValueError, '--target'):
            select_target(self.atoms + [other], self.candidates[:1])

    def test_primitive_definitions_extract_and_replay_model_operations(self):
        class Valuation(torch.nn.Module):
            def forward(self, vector):
                return vector[:, 1] * 2

        atom = self.atoms[2]
        vm = SimpleNamespace(
            vfs={atom.pred.name: Valuation()},
            ground_to_tensor=lambda term, z: z,
            lang=SimpleNamespace(get_by_dtype=lambda dtype: atom.terms),
        )
        trace = {'Z': torch.tensor([[0.0, 0.25]]), 'V0': torch.tensor([[0.5]])}
        definition, = primitive_fact_definitions([atom.pred], {}, vm, [atom], trace)
        self.assertEqual(definition['source'], 'neural')
        self.assertEqual(definition['replayed_facts'], 1)
        self.assertIn('return vector[:, 1] * 2', definition['code'])
        self.assertEqual(definition['argument_domains'], [['item']])
        trace['V0'][0, 0] = 0
        with self.assertRaisesRegex(ValueError, 'Primitive fact replay differs'):
            primitive_fact_definitions([atom.pred], {}, vm, [atom], trace)
