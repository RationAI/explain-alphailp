"""Test the boundaries and score accounting of the hierarchical explainer."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from cxai_evidence import build_evidence
from explain_cxai import render_report, run_agents


def cxai_report():
    fact = {'fact': 'shape(obj0,square)', 'value': 0.9, 'source': 'neural'}
    concept = {
        'clause_id': 0,
        'clause': 'target(X):-shape(O,square),linked(O,X).',
        'formula': '∃ (O : object) P[0](shape(O,square)) ∧ P[0](linked(O,img))',
        'formula_roots': [{'row': 0, 'body': ['2:0', '3:0']}],
        'attribution': 0.35, 'clause_score': 0.8, 'clause_smoothing': 0.05,
        'ineligible_contribution': 0, 'occurrence_coverage': 0.3 / 0.35, 'eligible_rows': [0],
        'occurrences': [{'step': 0, 'body_scores': [0.4], 'row_contributions': [0.3]}],
        'assignment': {
            'step': 0, 'row': 0, 'status': 'partial', 'score': 0.4, 'contribution': 0.3,
            'bindings': {'X': 'img', 'O': 'obj0'}, 'objects': [
                {'id': 'obj0', 'role': 'O', 'bbox_xyxy': [0.1, 0.2, 0.3, 0.4]},
            ],
            'supporting_facts': [fact], 'unresolved_requirements': [{'atom': 'linked(obj0,img)', 'time': 0}],
            'conditions': [
                {'fact': fact['fact'], 'time': 0, 'witness': {'kind': 'leaf', 'facts': [fact]}},
                {'fact': 'linked(obj0,img)', 'time': 0, 'witness': None},
            ],
            'expanded_formula': 'shape(obj0,square) ∧ linked(obj0,img)',
        },
    }
    return {
        'format_version': 8, 'box_coordinates': 'normalized xyxy', 'predictor': 'fixture',
        'decision': {'target': 'target(img)', 'score': 0.5, 'threshold': 0.5, 'label': 'negative',
                     'comparator': '>'},
        'aggregation': {'prediction_score': 0.5, 'clause_sum': 0.45, 'remaining': 0.1,
                        'background': 0.04, 'initial_target': 0, 'smoothing': 0.01,
                        'occurrence_selection': 'final'},
        'concepts': [concept, {'clause_id': 1, 'attribution': 0.1}],
        'displayed_clause_ids': [0],
        'provenance': {'2:0': {'atom': fact['fact'], 'source': 'neural'},
                       '3:0': {'atom': 'linked(obj0,img)', 'source': 'false'}},
        'primitive_fact_definitions': [
            {'predicate': 'shape', 'arity': 2, 'argument_types': ['object', 'shape'],
             'argument_domains': [['obj0'], ['square']], 'source': 'neural',
             'code': 'implementation does not go into the prompt'},
        ],
    }


def generated_stages():
    return {
        'label': {'concepts': [{
            'concept_id': 'clause-0', 'name': 'Linked square',
            'definition': {'text': 'A square with a link to the image.',
                           'evidence_ids': ['clause-0:formula']},
        }]},
        'context': {'concepts': [{
            'concept_id': 'clause-0', 'claims': [
                {'text': 'The selected occurrence uses obj0, which the detector marked as a square.',
                 'evidence_ids': ['clause-0:occurrence', 'clause-0:fact-1', 'clause-0:region-1']},
                {'text': 'The link to the image has unresolved support.',
                 'evidence_ids': ['clause-0:unresolved-1']},
            ],
        }]},
        'synthesis': {'claims': [
            {'text': 'The model classified the image as negative.', 'evidence_ids': ['decision']},
            {'text': 'The linked-square clause received the largest displayed contribution, '
                     'although its shown occurrence lacks support for the link.',
             'evidence_ids': ['clause-0:scores', 'clause-0:formula', 'clause-0:context-2']},
        ]},
        'audit': {'findings': []},
    }


class CxaiAgentsTests(unittest.TestCase):
    def test_agent_inputs_and_report_preserve_support(self):
        evidence = build_evidence(cxai_report())
        stages = generated_stages()
        inputs = {}

        def call(stage, payload, _schema):
            inputs[stage] = deepcopy(payload)
            return stages[stage]

        result = run_agents(evidence, call, 'simple', audit=True)
        self.assertEqual(list(inputs), ['label', 'context', 'synthesis', 'audit'])
        label_meaning = inputs['label']['concepts'][0]['meaning']
        self.assertEqual(set(label_meaning), {'id', 'formula', 'clause', 'initial_predicates', 'support_rules'})
        self.assertNotIn('code', label_meaning['initial_predicates'][0])
        self.assertNotIn('decision', inputs['context'])
        self.assertEqual(inputs['context']['concepts'][0]['occurrence']['status'], 'partial')
        self.assertNotIn('regions', inputs['synthesis']['concepts'][0])
        self.assertEqual(inputs['synthesis']['concepts'][0]['scores']['presence'], 0.8)
        self.assertEqual(inputs['synthesis']['concepts'][0]['scores']['attribution'], 0.35)

        with TemporaryDirectory() as folder:
            folder = Path(folder)
            render_report(folder, evidence, result, {'clause-0': 'occurrence.png'}, folder / 'xai.json')
            report = (folder / 'report.md').read_text()
        self.assertIn('**NEGATIVE**', report)
        self.assertIn(stages['synthesis']['claims'][0]['text'], report)
        self.assertIn('| Other clauses | 0.10000 | 20.00000% |', report)
        self.assertIn('linked(obj0,img)', report)
        self.assertIn('](occurrence.png)', report)

    def test_context_cannot_use_another_concepts_fact_or_skip_unresolved(self):
        evidence = build_evidence(cxai_report())
        stages = generated_stages()
        claims = stages['context']['concepts'][0]['claims']
        claims[0]['evidence_ids'].append('clause-1:fact-1')
        with self.assertRaisesRegex(ValueError, 'in-scope'):
            run_agents(evidence, lambda stage, *_: stages[stage], 'standard')
        claims[0]['evidence_ids'].pop()
        claims.pop()
        with self.assertRaisesRegex(ValueError, 'missing required'):
            run_agents(evidence, lambda stage, *_: stages[stage], 'standard')

    def test_rejects_inconsistent_accounting_at_threshold(self):
        report = cxai_report()
        report['decision']['label'] = 'positive'
        with self.assertRaisesRegex(ValueError, 'threshold'):
            build_evidence(report)
        report['decision']['label'] = 'negative'
        report['aggregation']['remaining'] = 0
        with self.assertRaisesRegex(ValueError, 'Omitted clauses'):
            build_evidence(report)

    def test_audit_finding_must_cite_original_evidence_in_its_scope(self):
        evidence = build_evidence(cxai_report())
        stages = generated_stages()
        finding = {'claim_id': 'clause-0:label', 'issue': 'Test finding.',
                   'evidence_ids': ['clause-0:fact-1']}
        stages['audit']['findings'].append(finding)
        with self.assertRaisesRegex(ValueError, 'audit: findings need'):
            run_agents(evidence, lambda stage, *_: deepcopy(stages[stage]), 'standard', audit=True)
        finding['evidence_ids'] = ['clause-0:formula']
        result = run_agents(evidence, lambda stage, *_: deepcopy(stages[stage]), 'standard', audit=True)
        self.assertEqual(result['stages']['audit']['findings'], [finding])
        self.assertEqual(len(result['stages']['synthesis']['claims']), 2)

    def test_legacy_report_recovers_missing_requirements(self):
        report = cxai_report()
        report['format_version'] = 7
        assignment = report['concepts'][0]['assignment']
        del assignment['unresolved_requirements']
        for condition in assignment['conditions']:
            del condition['time']
        unresolved = build_evidence(report)['concepts'][0]['occurrence']['unresolved']
        self.assertEqual(unresolved, [{'id': 'clause-0:unresolved-1', 'atom': 'linked(obj0,img)', 'time': 0}])
