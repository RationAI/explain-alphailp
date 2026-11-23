"""Offline integration checks; model quality still needs human evaluation."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from audited_explainer import (PROMPTS, ROOT, configure_api,
                               print_terminal_result, run_pipeline)
from explanation_kit.orchestrator import explain, preflight, render


def fixture(name):
    return json.loads((ROOT / 'explanation_kit/examples' / (name + '.json')).read_text())


class PipelineTests(unittest.TestCase):
    def test_terminal_output_includes_summary(self):
        result = {'status': 'accepted', 'text': 'The learned rule drove the decision.',
                  'fidelity': {'status': 'accepted_by_llm_audit', 'findings': []}}
        with patch('builtins.print') as output:
            print_terminal_result(result, Path('/tmp/example/report.md'))
        rendered = '\n'.join(' '.join(str(a) for a in call.args) for call in output.call_args_list)
        self.assertIn('accepted: /tmp/example/report.md', rendered)
        self.assertIn('Summary:', rendered)
        self.assertIn(result['text'], rendered)
        self.assertIn('Fidelity: accepted by LLM audit', rendered)
        self.assertIn('not a guarantee', rendered)

    def run_scripted(self, responses, packet=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name) / 'report'
        cli = SimpleNamespace(prompt_dir=PROMPTS, model='offline-model', provider='openai',
                              base_url='https://api.openai.com/v1', max_output_tokens=8000,
                              run=True, api_key_file=None, api_key_env='TEST_LLM_KEY',
                              summary_level='standard', audit_policy='strict')
        with patch('audited_explainer.complete', side_effect=[(r, {'fixture': r}) for r in responses]) as api:
            result = run_pipeline(packet or fixture('evidence'), cli, folder)
        return result, api, folder

    def test_three_calls_exact_writer_text_and_original_evidence(self):
        plan, draft, audit = [fixture(n) for n in ('plan', 'draft', 'audit')]
        result, api, folder = self.run_scripted([plan, draft, audit])
        self.assertEqual(result['status'], 'accepted')
        self.assertEqual(api.call_count, 3)
        expected = render(draft)
        self.assertEqual((folder / 'summary.txt').read_text(), expected)
        self.assertEqual(json.loads((folder / 'manifest.json').read_text())['summary_level'], 'standard')
        report = (folder / 'report.md').read_text()
        self.assertIn(expected, report)
        self.assertIn('Model score: `0.79000`', report)
        self.assertNotIn('0.790000', report)
        for call in api.call_args_list:
            payload = json.loads(call.args[1][1]['content'])
            expected_packet = fixture('evidence')
            expected_packet['presentation']['detail_level'] = 'standard'
            expected_packet['presentation']['score_decimals'] = 5
            self.assertEqual(payload['packet'], expected_packet)
        audit_payload = json.loads(api.call_args_list[-1].args[1][1]['content'])
        self.assertEqual(audit_payload['draft'], draft)
        self.assertEqual(audit_payload['plan'], plan)
        self.assertTrue((folder / '03-audit.json').is_file())

    def revision(self, target):
        audit = fixture('audit')
        audit.update(verdict='revise', repair_target=target)
        audit['sentence_reviews'][0].update(status='overstated', issues=['Clarify wording.'])
        return audit

    def test_writer_repair_five_calls(self):
        p, d, a = [fixture(n) for n in ('plan', 'draft', 'audit')]
        result, api, _ = self.run_scripted([p, d, self.revision('writer'), d, a])
        self.assertEqual(result['status'], 'accepted')
        self.assertEqual(api.call_count, 5)

    def test_planner_repair_six_calls(self):
        p, d, a = [fixture(n) for n in ('plan', 'draft', 'audit')]
        result, api, _ = self.run_scripted([p, d, self.revision('planner'), p, d, a])
        self.assertEqual(result['status'], 'accepted')
        self.assertEqual(api.call_count, 6)

    def test_writer_block_routes_to_planner_then_audits_repaired_draft(self):
        p, d, a = [fixture(n) for n in ('plan', 'draft', 'audit')]
        blocked = {'run_id': p['run_id'], 'status': 'blocked', 'sentences': [],
                   'issues': ['The rule claim describes conditions from a different rule; replan.']}
        result, api, folder = self.run_scripted([p, blocked, p, d, a])
        self.assertEqual(result['status'], 'accepted')
        self.assertEqual(api.call_count, 5)
        repair = json.loads(api.call_args_list[2].args[1][1]['content'])
        self.assertEqual(repair['previous_plan'], p)
        self.assertEqual(repair['feedback']['source'], 'writer')
        expected_packet = fixture('evidence')
        expected_packet['presentation']['detail_level'] = 'standard'
        expected_packet['presentation']['score_decimals'] = 5
        self.assertEqual(repair['packet'], expected_packet)
        self.assertEqual(result['text'], render(d))
        self.assertTrue((folder / '05-audit.json').exists())

    def test_writer_block_cannot_start_a_second_repair_round(self):
        p = fixture('plan')
        blocked = {'run_id': p['run_id'], 'status': 'blocked', 'sentences': [],
                   'issues': ['Unsupported rule claim.']}
        result, api, folder = self.run_scripted([p, blocked, p, blocked])
        self.assertEqual(result['status'], 'fallback')
        self.assertEqual(api.call_count, 4)
        self.assertIn('writer', result['fallback_reason'])
        self.assertIn('Unsupported rule claim.', (folder / 'report.md').read_text())

    def test_writer_block_after_audit_repair_does_not_repair_again(self):
        p, d = [fixture(n) for n in ('plan', 'draft')]
        blocked = {'run_id': p['run_id'], 'status': 'blocked', 'sentences': [],
                   'issues': ['A changed claim would be required.']}
        result, api, _ = self.run_scripted([p, d, self.revision('writer'), blocked])
        self.assertEqual(result['status'], 'fallback')
        self.assertEqual(api.call_count, 4)

    def test_retry_exhaustion_never_renders_rejected_draft(self):
        p, d = [fixture(n) for n in ('plan', 'draft')]
        result, api, folder = self.run_scripted([p, d, self.revision('writer'), d, self.revision('writer')])
        self.assertEqual(result['status'], 'fallback')
        self.assertEqual(api.call_count, 5)
        self.assertNotEqual(result['text'], render(d))
        self.assertNotIn(render(d), (folder / 'report.md').read_text())

    def test_flagged_policy_keeps_draft_and_audit_findings(self):
        packet, plan, draft = [fixture(n) for n in ('evidence', 'plan', 'draft')]
        audit = self.revision('writer')
        responses = iter([plan, draft, audit, draft, audit])
        calls = []

        def llm(*args):
            calls.append(args)
            return next(responses)

        result = explain(packet, llm, max_repairs=1, allow_flagged=True)
        self.assertEqual(result['status'], 'flagged')
        self.assertEqual(result['text'], render(draft))
        self.assertEqual(result['fidelity']['status'], 'needs_revision')
        self.assertTrue(result['fidelity']['self_reported'])
        self.assertTrue(result['fidelity']['findings'])
        self.assertEqual(len(calls), 5)

    def test_strict_policy_replaces_rejected_draft(self):
        packet, plan, draft = [fixture(n) for n in ('evidence', 'plan', 'draft')]
        audit = self.revision('writer')
        responses = iter([plan, draft, audit, draft, audit])
        result = explain(packet, lambda *args: next(responses), max_repairs=1,
                         allow_flagged=False)
        self.assertEqual(result['status'], 'fallback')
        self.assertNotEqual(result['text'], render(draft))

    def test_inconsistent_decision_blocks_before_api(self):
        packet = fixture('evidence')
        packet['decision']['label'] = 'negative'
        result, api, folder = self.run_scripted([], packet)
        self.assertEqual(result['status'], 'blocked')
        self.assertEqual(api.call_count, 0)
        self.assertNotIn('## Decision', (folder / 'report.md').read_text())

    def test_inconsistent_bindings_rejected(self):
        packet = fixture('evidence')
        grounding = next(r for r in packet['records'] if r['kind'] == 'grounding')
        grounding['data']['bindings']['A'] = 'o2'
        with self.assertRaisesRegex(ValueError, 'bindings disagree'):
            preflight(packet)

    def test_nonfinite_decision_reports_validation_failure(self):
        packet = fixture('evidence')
        packet['decision']['score'] = float('nan')
        result, api, folder = self.run_scripted([], packet)
        self.assertEqual(result['status'], 'blocked')
        self.assertEqual(api.call_count, 0)
        self.assertTrue((folder / 'report.md').exists())

    def test_compatible_provider_does_not_default_to_openai_key_file(self):
        args = SimpleNamespace(provider='compatible', base_url=None, api_key_env=None,
                               max_output_tokens=8000, summary_level='simple')
        configure_api(args)
        self.assertIsNone(args.api_key_file)
        self.assertEqual(args.api_key_env, 'LLM_API_KEY')

    def test_requested_detail_level_is_sent_and_recorded(self):
        plan = fixture('plan')
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name) / 'report'
        cli = SimpleNamespace(prompt_dir=PROMPTS, model='offline-model', provider='openai',
                              base_url='https://api.openai.com/v1', max_output_tokens=8000,
                              run=True, api_key_file=None, api_key_env='TEST_LLM_KEY',
                              summary_level='technical', audit_policy='strict')
        with patch('audited_explainer.complete', return_value=(plan, {'fixture': plan})) as api:
            result = run_pipeline(fixture('evidence'), cli, folder)
        self.assertEqual(result['status'], 'fallback')
        payload = json.loads(api.call_args.args[1][1]['content'])
        self.assertEqual(payload['packet']['presentation']['detail_level'], 'technical')
        self.assertEqual(payload['packet']['presentation']['score_decimals'], 5)
        self.assertEqual(json.loads((folder / 'manifest.json').read_text())['summary_level'], 'technical')

    def test_inconsistent_products_rejected(self):
        packet = fixture('evidence')
        next(r for r in packet['records'] if r['kind'] == 'grounding')['data']['body_product'] = .1
        with self.assertRaisesRegex(ValueError, 'product disagrees'):
            preflight(packet)

    def test_threshold_comparison_preserves_equality(self):
        packet = fixture('evidence')
        packet['decision'].update(score=.5, threshold=.5, comparator='gt', label='negative')
        preflight(packet)
        packet['decision'].update(comparator='gte', label='positive')
        preflight(packet)

    def test_provider_error_falls_back_without_exception_secrets(self):
        def client(*args):
            raise RuntimeError('secret-provider-detail')
        result = explain(fixture('evidence'), client)
        self.assertEqual(result['status'], 'fallback')
        self.assertNotIn('secret-provider-detail', json.dumps(result))

    def test_invalid_json_result_falls_back(self):
        result, api, _ = self.run_scripted([{'unexpected': 'output'}])
        self.assertEqual(result['status'], 'fallback')
        self.assertEqual(api.call_count, 1)

    def test_incomplete_audit_is_not_accepted(self):
        p, d, a = [fixture(n) for n in ('plan', 'draft', 'audit')]
        a['sentence_reviews'].pop()
        result, _, _ = self.run_scripted([p, d, a])
        self.assertEqual(result['status'], 'fallback')

    def test_presentation_note_never_changes_accepting_verdict(self):
        from explanation_kit.orchestrator import check_audit
        packet, draft, audit = [fixture(n) for n in ('evidence', 'draft', 'audit')]
        audit['presentation_notes'] = [
            'A more technical version could include exact weights and inference steps.'
        ]
        check_audit(packet, draft, audit)
        responses = iter([fixture('plan'), draft, audit])
        result = explain(packet, lambda *args: next(responses))
        self.assertEqual(result['status'], 'accepted')
        self.assertEqual(result['fidelity']['findings'], [])
        self.assertEqual(result['fidelity']['presentation_notes'], audit['presentation_notes'])

    def test_plan_can_scope_match_without_separate_coverage_claim(self):
        packet, plan = fixture('evidence'), fixture('plan')
        packet['presentation']['detail_level'] = 'simple'
        plan['claims'] = [claim for claim in plan['claims'] if claim['kind'] != 'limitation']
        plan['summary_order'] = [claim['id'] for claim in plan['claims']]
        from explanation_kit.orchestrator import check_plan
        check_plan(packet, plan)
        packet['presentation']['detail_level'] = 'technical'
        check_plan(packet, plan)

    def test_simple_draft_is_limited_to_three_sentences(self):
        from explanation_kit.orchestrator import check_draft
        packet, plan, draft = [fixture(n) for n in ('evidence', 'plan', 'draft')]
        packet['presentation']['detail_level'] = 'simple'
        with self.assertRaisesRegex(ValueError, 'exceeds three sentences'):
            check_draft(packet, plan, draft)

    def test_only_one_repair_round_allowed(self):
        with self.assertRaises(ValueError):
            explain(fixture('evidence'), None, max_repairs=2)


class CaptureTests(unittest.TestCase):
    def test_actual_forward_replay_multiple_slots_and_background(self):
        import torch
        sys.path.insert(0, str(ROOT / 'alphailp/src'))
        import infer
        from capture_inference import capture_forward

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.pm = torch.nn.Identity()
                self.fc = torch.nn.Identity()
                indices = torch.zeros((2, 4, 2, 2), dtype=torch.long)
                indices[0, 3, 0] = torch.tensor([1, 2])
                indices[1, 3, 0] = torch.tensor([2, 2])
                self.im = infer.InferModule(indices, 3, train=True, m=2, I_bk=indices[:1])
                self.atoms = ['false', 'true', 'property', 'target']
                self.clauses = ['first', 'second']

            def forward(self, image):
                return self.im(self.fc(self.pm(image)))

        model = Model().eval()
        x = torch.tensor([[0., 1., .8, 0.]])
        original = infer.softor
        with torch.no_grad():
            reference = model(x)
        result, trace = capture_forward(model, x)
        self.assertTrue(torch.equal(result, reference))
        self.assertTrue(trace['numerical_trace_verified'])
        self.assertEqual(len(trace['steps']), 3)
        self.assertEqual(trace['steps'][0]['slots']['inputs'].shape[0], 2)
        self.assertIs(infer.softor, original)
        model.im.I_bk = None
        result, trace = capture_forward(model, x)
        self.assertNotIn('background_or', trace['steps'][0])
        self.assertIs(infer.softor, original)


if __name__ == '__main__':
    unittest.main()
