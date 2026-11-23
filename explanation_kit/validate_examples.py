"""Offline checks of contracts and control flow. No LLM or alphaILP execution."""
from copy import deepcopy
import json
from pathlib import Path

from orchestrator import explain, preflight, check_plan, check_draft, check_audit

ROOT = Path(__file__).resolve().parent


def load(name):
    return json.loads((ROOT / 'examples' / f'{name}.json').read_text())


class SequenceClient:
    def __init__(self, responses):
        self.responses = deepcopy(responses)
        self.calls = 0

    def __call__(self, system, payload, schema):
        self.calls += 1
        assert system and payload['packet'] and schema
        return self.responses.pop(0)


def main():
    packet, plan, draft, audit = [load(n) for n in ('evidence', 'plan', 'draft', 'audit')]
    preflight(packet)
    check_plan(packet, plan)
    check_draft(packet, plan, draft)
    check_audit(packet, draft, audit)

    client = SequenceClient([plan, draft, audit])
    result = explain(packet, client)
    assert result['status'] == 'accepted' and client.calls == 3
    assert result['text'] == (ROOT / 'examples' / 'summary.txt').read_text().strip()

    invalid = deepcopy(packet)
    invalid['decision']['label'] = 'negative'
    client = SequenceClient([])
    assert explain(invalid, client)['status'] == 'blocked' and client.calls == 0

    bad_plan = deepcopy(plan)
    bad_plan['claims'][0]['evidence_ids'] = ['invented-evidence']
    client = SequenceClient([bad_plan])
    result = explain(packet, client)
    assert result['status'] == 'fallback' and client.calls == 1

    unverified_plan = deepcopy(plan)
    unverified_plan['claims'][2]['kind'] = 'aggregation'
    client = SequenceClient([unverified_plan])
    assert explain(packet, client)['status'] == 'fallback'

    rejection = deepcopy(audit)
    rejection['verdict'] = 'revise'
    rejection['repair_target'] = 'writer'
    rejection['sentence_reviews'][2].update(status='ambiguous', issues=['Clarify scope.'], repair_hint='Keep the assignment qualification.')
    client = SequenceClient([plan, draft, rejection, draft, audit])
    assert explain(packet, client)['status'] == 'accepted' and client.calls == 5

    client = SequenceClient([plan, draft, rejection, draft, rejection])
    result = explain(packet, client)
    assert result['status'] == 'fallback' and client.calls == 5
    assert result['text'] != (ROOT / 'examples' / 'summary.txt').read_text().strip()

    replan = deepcopy(rejection)
    replan['repair_target'] = 'planner'
    client = SequenceClient([plan, draft, replan, plan, draft, audit])
    assert explain(packet, client)['status'] == 'accepted' and client.calls == 6

    incomplete_audit = deepcopy(audit)
    incomplete_audit['sentence_reviews'].pop()
    client = SequenceClient([plan, draft, incomplete_audit])
    assert explain(packet, client)['status'] == 'fallback'

    negative = deepcopy(packet)
    negative['decision'].update(score=.49, label='negative')
    blocked_plan = {'run_id':negative['run']['id'], 'status':'blocked', 'claims':[],
                    'summary_order':[], 'issues':['Cannot explain the negative from a partial trace.']}
    client = SequenceClient([blocked_plan])
    result = explain(negative, client)
    assert result['status'] == 'fallback' and 'negative' in result['text']

    print('PASS: fixture contracts and 9 control-flow/validation scenarios; no live models used.')


if __name__ == '__main__':
    main()
