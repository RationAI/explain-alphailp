"""Reference orchestration; supply an alphaILP exporter and an LLM adapter.

Local validation checks structure/references and selected arithmetic. It cannot
prove semantic faithfulness or replay alphaILP from a partial evidence packet.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Callable

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parent
LLM = Callable[[str, dict, dict], dict]


def schema(name):
    return json.loads((ROOT / 'schemas' / f'{name}.schema.json').read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(name, value):
    Draft202012Validator(schema(name)).validate(value)
    # Reject non-JSON floats such as NaN even if a parser allowed them.
    json.dumps(value, allow_nan=False)


def index(packet):
    return {r['id']: r for r in packet['records']}


def preflight(packet):
    validate('evidence', packet)
    ids = [packet['decision']['id']] + [r['id'] for r in packet['records']]
    require(len(ids) == len(set(ids)), 'Duplicate evidence IDs')
    records = index(packet)

    def ref(rid, kind=None):
        require(rid in records, f'Missing record: {rid}')
        if kind:
            require(records[rid]['kind'] == kind, f'Wrong record kind: {rid}')
        return records[rid]

    coverage = ref(packet['coverage_id'], 'coverage')['data']
    if coverage['total_groundings'] is not None:
        require(coverage['shown_groundings'] <= coverage['total_groundings'],
                'Shown grounding count exceeds total')
    if coverage['complete']:
        require(not coverage['omitted_scope'], 'Complete coverage has omissions')
    d = packet['decision']
    positive = d['score'] > d['threshold'] if d['comparator'] == 'gt' else d['score'] >= d['threshold']
    require(d['label'] == ('positive' if positive else 'negative'),
            'Decision label disagrees with score, comparator and threshold')
    for r in records.values():
        for rid in r['depends_on']:
            ref(rid)
        require(r['scope']['step'] is None or r['scope']['step'] <= packet['run']['inference_steps'],
                'Evidence step exceeds configured inference steps')
        data = r['data']
        if r['kind'] == 'object':
            for rid in data['attribute_fact_ids']:
                ref(rid, 'fact')
        elif r['kind'] == 'rule':
            for rid in data['predicate_ids']:
                ref(rid, 'predicate')
        elif r['kind'] == 'fact':
            ref(data['predicate_id'], 'predicate')
            for rid in data['object_ids']:
                ref(rid, 'object')
        elif r['kind'] == 'grounding':
            rule = ref(data['rule_id'], 'rule')['data']
            facts = [ref(rid, 'fact') for rid in data['body_fact_ids']]
            require(all(f['scope']['step'] == r['scope']['step'] for f in facts),
                    'Grounding body values use different inference steps')
            require(math.isclose(math.prod(f['data']['value'] for f in facts),
                                 data['body_product'], rel_tol=1e-5, abs_tol=1e-7),
                    'Grounding product disagrees with recorded body values')
            def instantiate(atom):
                return re.sub(r'\b[A-Za-z_][A-Za-z_0-9]*\b',
                              lambda match: data['bindings'].get(match[0], match[0]), atom).replace(' ', '')
            require(instantiate(rule['head']) == r['scope']['target_atom'],
                    'Grounding bindings disagree with head')
            actual = Counter(f['data']['atom'].replace(' ', '') for f in facts
                             if f['data']['source'] != 'placeholder')
            require(actual == Counter(instantiate(a) for a in rule['body']),
                    'Grounding bindings disagree with body conditions')
        elif r['kind'] == 'aggregation':
            for rid in data['input_ids']:
                ref(rid)
            if data['operation'] == 'readout':
                require(len(data['input_ids']) == 1, 'Readout needs one input')
                source = ref(data['input_ids'][0], 'fact')
                require(source['data']['atom'] == r['scope']['target_atom'] and
                        source['scope']['step'] == r['scope']['step'] and
                        math.isclose(source['data']['value'], data['output_value'], abs_tol=1e-7),
                        'Readout disagrees with source fact')
                if r['scope']['target_atom'] == d['target_atom']:
                    require(r['scope']['step'] == packet['run']['inference_steps'] and
                            math.isclose(data['output_value'], d['score'], abs_tol=1e-7),
                            'Final readout disagrees with decision')
            params = data['parameters']
            if data['operation'] == 'weighted_sum' and 'weighted_terms' in params:
                terms = params['weighted_terms']
                weights = params['normalized_weights']
                require(len(terms) == len(weights) == len(data['input_ids']), 'Weighted sum lengths disagree')
                for rid, weight, term in zip(data['input_ids'], weights, terms):
                    require(0 <= weight <= 1 and math.isclose(
                        ref(rid, 'aggregation')['data']['output_value'] * weight, term,
                        rel_tol=1e-5, abs_tol=1e-7), 'Weighted term arithmetic disagrees')
                require(params['omitted_terms_sum'] >= -1e-7 and math.isclose(
                    sum(terms) + params['omitted_terms_sum'], data['output_value'],
                    rel_tol=1e-5, abs_tol=1e-7), 'Weighted sum arithmetic disagrees')
    shown = sum(r['kind'] == 'grounding' for r in records.values())
    require(shown == coverage['shown_groundings'], 'Shown grounding count disagrees with packet')


def check_plan(packet, plan):
    validate('plan', plan)
    require(plan['run_id'] == packet['run']['id'], 'Plan run mismatch')
    claims = plan['claims']
    ids = [c['id'] for c in claims]
    require(len(ids) == len(set(ids)), 'Duplicate claim IDs')
    require(len(plan['summary_order']) == len(ids) and set(plan['summary_order']) == set(ids),
            'Summary order must contain each claim once')
    if plan['status'] == 'blocked':
        require(not claims and bool(plan['issues']), 'Blocked plan must explain its issue')
        return
    records = index(packet)
    evidence_ids = set(records) | {packet['decision']['id']}
    require(any(c['kind'] == 'decision' and c['required'] for c in claims),
            'Required decision claim missing')
    for c in claims:
        require(bool(c['evidence_ids']) and set(c['evidence_ids']) <= evidence_ids,
                'Missing or invalid claim evidence references')
        if c['kind'] == 'decision':
            require(packet['decision']['id'] in c['evidence_ids'], 'Decision claim lacks decision record')
        if c['kind'] == 'rule':
            cited_rules = [records[e] for e in c['evidence_ids'] if e in records and records[e]['kind'] == 'rule']
            require(bool(cited_rules) and all(r['data']['active'] for r in cited_rules),
                    'Rule claim must cite active rules')
        if c['kind'] == 'aggregation':
            require(packet['run']['numerical_trace_verified'], 'Aggregation trace was not verified')
            require(any(e in records and records[e]['kind'] == 'aggregation' and
                        records[e]['evaluation_context'] == 'actual_forward' for e in c['evidence_ids']),
                    'Aggregation claim lacks actual-forward aggregation evidence')
    # Coverage qualifications may be expressed directly in an instance's scope or
    # wording. The sentence-level auditor checks overgeneralization; requiring a
    # separate limitation claim here rejected otherwise valid, explicitly scoped plans.


def check_draft(packet, plan, draft):
    validate('draft', draft)
    require(draft['run_id'] == packet['run']['id'], 'Draft run mismatch')
    if draft['status'] == 'blocked':
        require(not draft['sentences'] and bool(draft['issues']), 'Invalid blocked draft')
        return
    require(bool(draft['sentences']), 'Empty draft')
    detail_level = packet['presentation'].get('detail_level', 'standard')
    if detail_level == 'simple':
        require(len(draft['sentences']) <= 3, 'Simple draft exceeds three sentences')
    elif detail_level == 'standard':
        require(len(draft['sentences']) <= 5, 'Standard draft exceeds five sentences')
    claims = {c['id']: c for c in plan['claims']}
    seen, covered, last_paragraph = set(), set(), 0
    for position, sentence in enumerate(draft['sentences']):
        require(sentence['sentence_id'] not in seen, 'Duplicate sentence ID')
        seen.add(sentence['sentence_id'])
        require(bool(sentence['claim_ids']) and set(sentence['claim_ids']) <= set(claims),
                'Invalid sentence claim references')
        require('\n' not in sentence['text'], 'Sentence text must not contain newlines')
        paragraph = sentence['paragraph_index']
        require((position != 0 or paragraph == 0) and paragraph in (last_paragraph, last_paragraph + 1),
                'Invalid paragraph sequence')
        last_paragraph = paragraph
        covered.update(sentence['claim_ids'])
    require({c['id'] for c in claims.values() if c['required']} <= covered,
            'Draft omits required claims')


def check_audit(packet, draft, audit):
    validate('audit', audit)
    require(audit['run_id'] == packet['run']['id'], 'Audit run mismatch')
    reviews = audit['sentence_reviews']
    ids = [r['sentence_id'] for r in reviews]
    expected = {s['sentence_id'] for s in draft['sentences']}
    require(len(ids) == len(set(ids)) and set(ids) == expected, 'Audit must cover each sentence exactly once')
    valid_refs = set(index(packet)) | {packet['decision']['id']}
    for r in reviews:
        require(set(r['evidence_ids']) <= valid_refs, 'Audit cites nonexistent evidence')
        if r['status'] == 'supported':
            require(bool(r['evidence_ids']) and not r['issues'], 'Supported review needs evidence and no issues')
    if audit['verdict'] == 'accept':
        require(audit['repair_target'] == 'none' and not audit['global_issues'] and
                all(r['status'] == 'supported' for r in reviews), 'Invalid accepting audit')
    elif audit['verdict'] == 'revise':
        require(audit['repair_target'] in ('writer', 'planner'), 'Invalid repair target')
    else:
        require(audit['repair_target'] == 'exporter', 'Blocked audit must target exporter')


def render(draft):
    paragraphs = []
    for sentence in draft['sentences']:
        if len(paragraphs) <= sentence['paragraph_index']:
            paragraphs.append([])
        paragraphs[-1].append(sentence['text'])
    return '\n\n'.join(' '.join(p) for p in paragraphs)


def fallback(packet):
    """English deterministic fallback; localize fixed templates in your application."""
    d = packet['decision']
    decimals = packet['presentation'].get('score_decimals', 5)
    relation = ('greater than' if d['comparator'] == 'gt' else 'at least')
    return (f"The recorded classification for '{d['positive_meaning']}' is {d['label']}. "
            f"The model score is {d['score']:.{decimals}f}; a positive decision requires a score "
            f"{relation} {d['threshold']:g}. "
            'A verified rule-level explanation is unavailable for this record.')


def audit_fidelity(audit, status):
    findings = list(audit.get('global_issues', []))
    for review in audit.get('sentence_reviews', []):
        for issue in review.get('issues', []):
            findings.append(f'{review["sentence_id"]}: {issue}')
    return {'status': status, 'audit_verdict': audit.get('verdict'),
            'repair_target': audit.get('repair_target'), 'findings': findings,
            'presentation_notes': audit.get('presentation_notes', []),
            'self_reported': True,
            'note': 'This categorical result comes from an LLM audit and is not a guarantee of faithfulness.'}


def explain(packet: dict, llm: LLM, max_repairs: int = 1, prompt_dir=None,
            allow_flagged=False) -> dict:
    """No LLM calls for an invalid input. At most 3 + 3*max_repairs calls otherwise."""
    require(type(max_repairs) is int and 0 <= max_repairs <= 1, 'max_repairs must be 0 or 1')
    artifacts = []
    plan = draft = audit = None
    try:
        preflight(packet)
    except Exception as error:
        return {'status': 'blocked', 'text': 'The decision record failed validation; no explanation was generated.',
                'artifacts': artifacts, 'error_type': type(error).__name__, 'validation_detail': str(error)}
    packet_hash = hashlib.sha256(json.dumps(packet, sort_keys=True, allow_nan=False).encode()).hexdigest()
    prompt_dir = Path(prompt_dir) if prompt_dir is not None else ROOT / 'prompts'
    shared = (prompt_dir / '00_shared_system.txt').read_text()
    filenames = {'plan': '01_plan_system.txt', 'draft': '02_write_system.txt', 'audit': '03_audit_system.txt'}

    def call(stage, payload):
        system = shared + '\n\n' + (prompt_dir / filenames[stage]).read_text()
        result = llm(system, payload, schema(stage))
        artifacts.append({'stage': stage, 'packet_sha256': packet_hash,
                          'prompt_sha256': hashlib.sha256(system.encode()).hexdigest(), 'output': result})
        return result

    try:
        plan = call('plan', {'packet': packet})
        check_plan(packet, plan)
        if plan['status'] == 'blocked':
            return {'status': 'fallback', 'text': fallback(packet), 'artifacts': artifacts,
                    'fallback_reason': 'The planner could not form a supported explanation.',
                    'issues': plan['issues']}
        draft = None
        feedback = None
        fallback_reason = 'An accepted explanation could not be produced.'
        issues = []
        for attempt in range(max_repairs + 1):
            draft = call('draft', {'packet': packet, 'plan': plan, 'previous_draft': draft, 'feedback': feedback})
            check_draft(packet, plan, draft)
            if draft['status'] == 'blocked':
                fallback_reason = 'The writer could not faithfully express the plan.'
                issues = draft['issues']
                if attempt == max_repairs:
                    break
                # A writer can discover an unsupported claim before any draft
                # exists to audit. Replan once; never render the blocked draft.
                feedback = {'source': 'writer', 'repair_target': 'planner',
                            'issues': issues}
                plan = call('plan', {'packet': packet, 'previous_plan': plan, 'feedback': feedback})
                check_plan(packet, plan)
                if plan['status'] == 'blocked':
                    fallback_reason = 'The planner could not repair the unsupported claims.'
                    issues = plan['issues']
                    break
                continue
            audit = call('audit', {'packet': packet, 'plan': plan, 'draft': draft})
            check_audit(packet, draft, audit)
            if audit['verdict'] == 'accept':
                return {'status': 'accepted', 'text': render(draft), 'artifacts': artifacts,
                        'fidelity': audit_fidelity(audit, 'accepted_by_llm_audit')}
            fallback_reason = 'The auditor did not accept the explanation within the repair limit.'
            issues = audit['global_issues'] + [issue for review in audit['sentence_reviews']
                                              for issue in review['issues']]
            if audit['verdict'] == 'blocked':
                break
            if attempt == max_repairs:
                if allow_flagged:
                    return {'status': 'flagged', 'text': render(draft), 'artifacts': artifacts,
                            'fidelity': audit_fidelity(audit, 'needs_revision')}
                break
            feedback = audit
            if audit['repair_target'] == 'planner':
                plan = call('plan', {'packet': packet, 'previous_plan': plan, 'feedback': feedback})
                check_plan(packet, plan)
                if plan['status'] == 'blocked':
                    fallback_reason = 'The planner could not repair the unsupported claims.'
                    issues = plan['issues']
                    break
    except Exception as error:
        # Do not expose provider exception text (which can contain request data/secrets).
        artifacts.append({'stage': 'failure', 'error_type': type(error).__name__})
        fallback_reason = 'A provider response or local validation failed; see the saved stage artifacts.'
        issues = []
        if allow_flagged and draft is not None and draft.get('status') == 'draft':
            return {'status': 'flagged', 'text': render(draft), 'artifacts': artifacts,
                    'fidelity': {'status': 'audit_unavailable', 'audit_verdict': None,
                                 'repair_target': None, 'findings': [fallback_reason],
                                 'self_reported': True,
                                 'note': 'The draft passed structural checks but did not receive a valid accepting audit.'}}
    return {'status': 'fallback', 'text': fallback(packet), 'artifacts': artifacts,
            'fallback_reason': fallback_reason, 'issues': issues}
