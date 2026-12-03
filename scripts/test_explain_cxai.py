"""Test the boundaries and score accounting of the hierarchical explainer."""

from base64 import b64encode
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from jsonschema import ValidationError

from cxai_evidence import build_evidence
from explain_cxai import PROMPTS, make_stage_call, render_report, run_agents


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
            'concept_id': 'clause-0',
            'definition': {'text': 'A square with a link to the image.',
                           'evidence_ids': ['clause-0:formula']},
        }]},
        'context': {'concepts': [{
            'concept_id': 'clause-0', 'claims': [
                {'text': 'The selected occurrence uses obj0, which the detector marked as a square.',
                 'evidence_ids': ['clause-0:occurrence', 'clause-0:fact-1', 'clause-0:region-1']},
                {'text': 'The link to the image has unresolved support.',
                 'evidence_ids': ['clause-0:unresolved-1']},
            ]}]},
        'relation': {'concepts': [{
            'concept_id': 'clause-0',
            'contribution': {'text': 'The clause contributed most to the target score.',
                             'evidence_ids': ['clause-0:scores']},
        }]},
        'synthesis': {'claims': [
            {'text': 'The model classified the image as negative.', 'evidence_ids': ['decision']},
            {'text': 'The linked-square clause received the largest displayed contribution, '
                     'although its shown occurrence lacks support for the link.',
             'evidence_ids': ['clause-0:contribution', 'clause-0:context-2']},
        ]},
    }


class CxaiAgentsTests(unittest.TestCase):
    def test_agent_inputs_and_report_preserve_support(self):
        report_data = cxai_report()
        concept = report_data['concepts'][0]
        concept['formula'] = concept['formula'].replace('P[0]', 'P[1]')
        concept['formula_roots'][0]['body'] = ['2:1', '3:1']
        raw_rule = 'shape(O,square):-primitive_source(O).'
        report_data['provenance'].update({
            '2:1': {'atom': 'shape(obj0,square)', 'time': 1, 'persistence': '2:0',
                    'applications': [{'clause': raw_rule, 'body': ['4:0']}]},
            '3:1': {'atom': 'linked(obj0,img)', 'time': 1, 'persistence': '3:0',
                    'applications': []},
            '4:0': {'atom': 'primitive_source(obj0)', 'time': 0, 'source': 'background'},
        })
        assignment = concept['assignment']
        assignment['step'] = 1
        concept['occurrences'].append({**concept['occurrences'][0], 'step': 1})
        for condition in assignment['conditions']:
            condition['time'] = 1
        assignment['unresolved_requirements'][0]['time'] = 1
        condition = assignment['conditions'][0]
        leaf = condition['witness']
        condition['witness'] = {
            'kind': 'rule', 'clause': raw_rule, 'head': condition['fact'], 'step': 0,
            'bindings': {'O': 'obj0'}, 'children': [leaf], 'facts': leaf['facts'],
        }
        evidence = build_evidence(report_data)
        stages = generated_stages()
        inputs = {}
        assets = {}

        def call(stage, payload, _schema, **kwargs):
            inputs[stage] = deepcopy(payload)
            assets[stage] = kwargs
            return stages[stage]

        result = run_agents(evidence, call, 'simple',
                            overlays={'clause-0': Path('witness.png'), 'clause-1': Path('unselected.png')})
        self.assertEqual(list(inputs), ['label', 'context', 'relation', 'synthesis'])
        self.assertEqual(assets, {'label': {}, 'context': {'overlays': {'clause-0': Path('witness.png')}},
                                  'relation': {}, 'synthesis': {}})
        label_meaning = inputs['label']['concepts'][0]['meaning']
        self.assertEqual(label_meaning, {'id': 'clause-0:formula',
                                         'formula': {'all_of': ['2:1', '3:1']}})
        symbolic = inputs['label']['symbolic_support']
        self.assertEqual(symbolic['nodes']['2:1'],
                         {'any_of': [{'all_of': ['2:0']}, {'all_of': ['4:0']}]})
        self.assertEqual(symbolic['nodes']['3:0'], {'source': 'false'})
        self.assertNotIn('linked', str(inputs['label']))
        self.assertNotIn('code', symbolic['initial_predicates'][0])
        self.assertNotIn('decision', inputs['label'])
        self.assertNotIn('decision', inputs['context'])
        self.assertEqual(inputs['relation']['decision'], evidence['decision'])
        self.assertNotIn('symbolic_support', inputs['context'])
        context = inputs['context']['concepts'][0]
        occurrence = context['occurrence']
        definition = stages['label']['concepts'][0]['definition']
        self.assertEqual(context['definition'], definition)
        self.assertEqual(set(result['stages']['label']['concepts'][0]),
                         {'concept_id', 'definition'})
        self.assertNotIn('expanded_formula', occurrence)
        self.assertEqual(occurrence['status'], 'partial')
        self.assertEqual(occurrence['bindings']['O'], 'obj0')
        self.assertEqual(occurrence['regions'][0]['bbox_xyxy'], [0.1, 0.2, 0.3, 0.4])
        self.assertEqual(occurrence['supporting_facts'][0]['fact'], 'shape(obj0,square)')
        requirement = occurrence['requirements'][0]
        self.assertEqual(requirement['witness_bindings'], [
            {'path': [], 'atom': 'shape(obj0,square)', 'time': 1, 'bindings': {'O': 'obj0'}},
        ])
        self.assertNotIn('scores', context)
        self.assertEqual(inputs['relation']['concepts'][0]['scores']['attribution'], 0.35)
        contextualized = stages['context']['concepts'][0]
        statements = [{key: entry[key] for key in ('id', 'text')}
                      for entry in [*contextualized['claims'], stages['relation']['concepts'][0]['contribution']]]
        self.assertEqual(inputs['synthesis']['concepts'],
                         [{'concept_id': 'clause-0', 'statements': statements}])
        self.assertEqual(set(inputs['synthesis']['decision']), {'id', 'text'})
        for payload in inputs.values():
            self.assertNotIn(':-', str(payload))

        with TemporaryDirectory() as folder:
            folder = Path(folder)
            render_report(folder, evidence, result, {'clause-0': 'occurrence.png'}, folder / 'xai.json')
            report = (folder / 'report.md').read_text()
        self.assertIn('**NEGATIVE**', report)
        self.assertIn(stages['synthesis']['claims'][0]['text'], report)
        self.assertIn('## 1. Concept descriptions', report)
        self.assertIn('## 2. Contextualization', report)
        self.assertIn('## 3. Summary', report)
        self.assertIn(stages['relation']['concepts'][0]['contribution']['text'], report)
        self.assertIn('`clause-0:contribution` · `clause-0:scores`', report)
        self.assertIn(definition['text'], report)
        self.assertIn('| Other clauses | 0.10000 | 20.00000% |', report)
        self.assertIn('linked(obj0,img)', report)
        self.assertIn('](occurrence.png)', report)

    def test_description_output_rejects_a_generated_name(self):
        stages = generated_stages()
        stages['label']['concepts'][0]['name'] = 'Linked square'
        with self.assertRaisesRegex(ValidationError, 'name'):
            run_agents(build_evidence(cxai_report()), lambda stage, *_: stages[stage], 'simple')

    def test_context_request_attaches_the_overlay_for_each_provider(self):
        payload = {'concepts': [{'concept_id': 'clause-0'}]}
        with TemporaryDirectory() as folder:
            overlay = Path(folder) / 'witness.png'
            overlay.write_bytes(b'sample overlay')
            url = 'data:image/png;base64,' + b64encode(overlay.read_bytes()).decode('ascii')
            outputs = {
                'openai': {'status': 'completed', 'output': [{'type': 'message', 'content': [
                    {'type': 'output_text', 'text': '{}'}]}]},
                'compatible': {'choices': [{'message': {'content': '{}'}}]},
            }
            for provider, output in outputs.items():
                with self.subTest(provider=provider):
                    args = SimpleNamespace(seed=42, api_key_file=None, provider=provider, prompt_dir=PROMPTS,
                                           api_key_env='TEST_CXAI_KEY', model='test-vision',
                                           base_url='https://example.test/v1', max_output_tokens=500)
                    call = make_stage_call(args)
                    response = Mock(ok=True)
                    response.json.return_value = output
                    with patch('llm_api.requests.post', return_value=response) as post:
                        call('context', payload, None, overlays={'clause-0': overlay})
                        call('context', payload, None, overlays={'clause-0': overlay})
                        self.assertEqual(post.call_count, 2)
                        self.assertEqual(post.call_args_list[0], post.call_args_list[1])
                        if provider == 'compatible':
                            self.assertEqual(post.call_args.kwargs['json']['seed'], 42)
                        request = post.call_args.kwargs['json']
                    messages = request['input'] if provider == 'openai' else request['messages']
                    text, caption, image = messages[-1]['content']
                    self.assertEqual(json.loads(text['text']), payload)
                    self.assertIn('clause-0', caption['text'])
                    self.assertNotIn(str(overlay), str(messages))
                    if provider == 'openai':
                        self.assertEqual(text['type'], 'input_text')
                        self.assertEqual(image, {'type': 'input_image', 'image_url': url})
                    else:
                        self.assertEqual(text['type'], 'text')
                        self.assertEqual(image, {'type': 'image_url', 'image_url': {'url': url}})

    def test_conflicting_input_and_unfaithful_claim_reach_summary(self):
        report = cxai_report()
        report['decision']['label'] = 'positive'
        report['concepts'][0]['occurrence_coverage'] = 0.1
        evidence = build_evidence(report)
        self.assertEqual(evidence['concepts'][0]['occurrence']['coverage'], 0.1)
        stages = generated_stages()
        stages['synthesis']['claims'][0]['evidence_ids'] = []
        result = run_agents(evidence, lambda stage, *_: stages[stage], 'standard')
        self.assertIn('synthesis', result['stages'])

    def test_legacy_report_recovers_missing_requirements(self):
        report = cxai_report()
        report['format_version'] = 7
        assignment = report['concepts'][0]['assignment']
        del assignment['unresolved_requirements']
        for condition in assignment['conditions']:
            del condition['time']
        unresolved = build_evidence(report)['concepts'][0]['occurrence']['unresolved']
        self.assertEqual(unresolved, [{'id': 'clause-0:unresolved-1', 'atom': 'linked(obj0,img)', 'time': 0}])
