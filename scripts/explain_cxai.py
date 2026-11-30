#!/usr/bin/env python3
"""Generate a hierarchical LLM explanation from a standalone clause CXAI report."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
from urllib.parse import quote

from jsonschema import validate, ValidationError
from requests import RequestException

from cxai_evidence import build_evidence
from llm_api import add_connection_args, complete, configure_api, load_key_file


PROMPTS = Path(__file__).resolve().parents[1] / 'explanation_kit/prompts/cxai'
STRING = {'type': 'string'}


def array(item):
    return {'type': 'array', 'items': item}


def record(**fields):
    return {'type': 'object', 'properties': fields, 'required': list(fields),
            'additionalProperties': False}


CLAIM = record(text=STRING, evidence_ids=array(STRING))
SCHEMAS = {
    'label': record(concepts=array(record(concept_id=STRING, name=STRING, definition=CLAIM))),
    'context': record(concepts=array(record(concept_id=STRING, claims=array(CLAIM)))),
    'synthesis': record(claims=array(CLAIM)),
    'audit': record(findings=array(record(claim_id=STRING, issue=STRING, evidence_ids=array(STRING)))),
}


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + '\n',
                    encoding='utf-8')


def check_claims(claims, allowed, stage, required=(), claim_limit=None):
    if not claims or (claim_limit is not None and len(claims) > claim_limit):
        raise ValueError(f'{stage}: invalid number of claims')
    used = set()
    for claim in claims:
        refs = claim['evidence_ids']
        if not claim['text'].strip() or not refs or set(refs) - allowed:
            raise ValueError(f'{stage}: each claim needs text and in-scope evidence IDs')
        used.update(refs)
    if set(required) - used:
        raise ValueError(f'{stage}: missing required evidence references')


def check_concepts(output, concepts, stage):
    records = {item['concept_id']: item for item in output['concepts']}
    if set(records) != {c['id'] for c in concepts} or len(records) != len(output['concepts']):
        raise ValueError(f'{stage}: expected one result per displayed clause')
    return records


def run_agents(evidence, call, level, *, audit=False, persist=lambda result: None):
    """Run three constrained stages, optionally followed by a semantic audit."""
    concepts = evidence['concepts']
    result = {'summary_level': level, 'stages': {}}

    def stage(name, payload):
        result['active_stage'] = name
        persist(result)
        response = call(name, payload, SCHEMAS[name])
        validate(response, SCHEMAS[name])
        return response

    def accept(name, output):
        result['stages'][name] = output
        persist(result)

    label_input = [{'concept_id': c['id'], 'meaning': c['meaning']} for c in concepts]
    labeled = stage('label', {'concepts': label_input}) if concepts else {'concepts': []}
    labels = check_concepts(labeled, concepts, 'label')
    for concept in concepts:
        item = labels[concept['id']]
        if not item['name'].strip():
            raise ValueError('label: concept name is empty')
        check_claims([item['definition']], {concept['meaning']['id']}, 'label')
    accept('label', labeled)

    context_input = [{'concept_id': c['id'], 'label': labels[c['id']],
                      'occurrence': c['occurrence']} for c in concepts]
    source = {'input_source': evidence['input_source']} if 'input_source' in evidence else {}
    contextualized = (stage('context', {'concepts': context_input, 'detail': level, **source})
                      if concepts else {'concepts': []})
    contexts = check_concepts(contextualized, concepts, 'context')
    review_refs = {}
    for concept in concepts:
        identifier = concept['id']
        occurrence = concept['occurrence']
        formula_id = concept['meaning']['id']
        required = {occurrence['id']}
        if occurrence['status'] == 'partial':
            required.update(item['id'] for item in occurrence['unresolved'])
        allowed = {occurrence['id'], formula_id}
        for field in ('supporting_facts', 'regions', 'requirements', 'unresolved'):
            allowed.update(item['id'] for item in occurrence.get(field, []))
        check_claims(contexts[identifier]['claims'], allowed, f'context {identifier}',
                     required=required, claim_limit=4)
        review_refs[f'{identifier}:label'] = {formula_id}
        for i, claim in enumerate(contexts[identifier]['claims'], 1):
            claim['id'] = f'{identifier}:context-{i}'
            review_refs[claim['id']] = allowed
    accept('context', contextualized)

    synthesis_input = {
        'detail': level, 'decision': evidence['decision'], 'score_terms': evidence['score_terms'],
        **source,
        'concept_count': evidence['concept_count'],
        'concepts': [{'concept_id': c['id'], 'label': labels[c['id']],
                      'scores': c['scores'], 'context': contexts[c['id']], 'support': {
                          'id': c['occurrence']['id'], 'status': c['occurrence']['status'],
                          'coverage': c['occurrence'].get('coverage'),
                      }} for c in concepts],
    }
    synthesized = stage('synthesis', synthesis_input)
    required = {'decision'}
    largest = concepts[0]['scores'] if concepts else None
    if largest and largest['attribution'] > 0:
        required.add(largest['id'])
    allowed = {*required, *(term['id'] for term in evidence['score_terms'])}
    for c in concepts:
        allowed.update((c['scores']['id'], c['meaning']['id'], c['occurrence']['id']))
        allowed.update(claim['id'] for claim in contexts[c['id']]['claims'])
    check_claims(synthesized['claims'], allowed, 'synthesis', required=required, claim_limit=6)
    for i, claim in enumerate(synthesized['claims'], 1):
        claim['id'] = f'summary-{i}'
    accept('synthesis', synthesized)

    if audit:
        summary_refs = allowed.union(*review_refs.values())
        review_refs.update({claim['id']: summary_refs for claim in synthesized['claims']})
        audited = stage('audit', {'evidence': evidence, 'explanation': result['stages'],
                                  'review_index': {key: sorted(ids) for key, ids in review_refs.items()}})
        for finding in audited['findings']:
            cited = finding['evidence_ids']
            if not finding['issue'].strip() or not cited or set(cited) - review_refs.get(finding['claim_id'], set()):
                raise ValueError(f'audit: findings need a valid claim, issue, and in-scope evidence '
                                 f'({finding["claim_id"]!r}, {cited!r})')
        accept('audit', audited)

    del result['active_stage']
    return result


def markdown(value):
    value = re.sub(r'[\r\n]+', ' ', value).strip()
    value = value.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
    return re.sub(r'([\\`*_\[\]#|!~$])', r'\\\1', value)


def number(value):
    return f'{value:.5g}' if 0 < value < 0.00001 else f'{value:.5f}'


def render_report(folder, evidence, result, overlays, source):
    stages = result['stages']
    decision = evidence['decision']
    verdict = decision['label'].upper()
    label_by_id = {c['concept_id']: c for c in stages['label']['concepts']}
    context_by_id = {c['concept_id']: c for c in stages['context']['concepts']}

    lines = ['# Model decision', '', '![Input image](input.png)', '']
    if evidence['predictor']:
        lines += [f'**Predictor** · {markdown(evidence["predictor"])}', '']
    if evidence.get('input_source'):
        lines += [f'**Input facts** · {markdown(evidence["input_source"])}', '']
    lines += [
        f'**{verdict}** · score **{number(decision["score"])}** · '
        f'positive when score &gt; **{number(decision["threshold"])}**', '',
        '## Summary', '',
        ' '.join(markdown(c['text']) for c in stages['synthesis']['claims']), '',
    ]
    if 'audit' in stages:
        findings = stages['audit']['findings']
        status = 'Needs revision' if findings else 'No issues flagged by the LLM audit'
        lines += [f'**Fidelity review:** {status}', '']
        lines += [f'- `{finding["claim_id"]}` · {markdown(finding["issue"])}' for finding in findings]
        if findings:
            lines.append('')
    elif 'audit_error' in result:
        lines += ['**Fidelity review:** Unavailable. See the saved stage diagnostics.', '']
    score = decision['score']

    def share(value):
        return f'{value / score:.5%}' if score else '—'

    lines += ['## Score breakdown', '', '| Source | Assigned contribution | Share of score |',
              '| --- | ---: | ---: |']
    for concept in evidence['concepts']:
        identifier = concept['id']
        value = concept['scores']['attribution']
        name = markdown(label_by_id[identifier]['name'])
        lines.append(f'| [{name}](#{identifier}) | {number(value)} | {share(value)} |')
    for term in evidence['score_terms']:
        lines.append(f'| {term["label"]} | {number(term["attribution"])} | {share(term["attribution"])} |')
    lines += [f'| **Prediction score** | **{number(score)}** | {share(score)} |', '']
    for concept in evidence['concepts']:
        identifier = concept['id']
        label = label_by_id[identifier]
        scores, occurrence = concept['scores'], concept['occurrence']
        lines += [
            f'<a id="{identifier}"></a>', '', f'## {markdown(label["name"])}', '',
            f'**Concept meaning** · {markdown(label["definition"]["text"])}', '',
            f'**Presence** {number(scores["presence"])} · '
            f'**Assigned contribution** {number(scores["attribution"])}', '',
            '**In this image** · ' + ' '.join(markdown(c['text'])
                                             for c in context_by_id[identifier]['claims']), '',
            f'**Occurrence support** · {occurrence["status"].capitalize()}', '',
        ]
        if occurrence.get('coverage') is not None:
            lines += [f'The shown occurrence accounts for {occurrence["coverage"]:.2%} '
                      'of this clause’s assigned contribution.', '']
        if result['summary_level'] == 'technical':
            if 'body_score' in occurrence:
                lines += [f'**Occurrence body score** {number(occurrence["body_score"])} · '
                          f'**Assigned contribution** {number(occurrence["contribution"])}', '']
            lines += [f'**Clause-local smoothing** {number(scores["clause_smoothing"])} · '
                      f'**Ineligible rows** {number(scores["ineligible_contribution"])}', '']
        if identifier in overlays:
            lines += [f'![Localized objects for {identifier}]({overlays[identifier]})', '']
        if occurrence.get('unresolved'):
            atoms = ', '.join(markdown(u['atom']) for u in occurrence['unresolved'])
            lines += [f'**Unresolved requirements** · {atoms}', '']

    lines += [
        f'[Original CXAI output]({quote(os.path.relpath(source, folder))}) · '
        '[Evidence records](evidence.json) · [Claims and their evidence IDs](explanation.json)', '',
    ]
    (folder / 'report.md').write_text('\n'.join(lines), encoding='utf-8')


def bundle_asset(source, name):
    asset = (source.parent / name).resolve()
    if asset.parent != source.parent or not asset.is_file() or asset.suffix.lower() != '.png':
        raise ValueError(f'Missing or invalid CXAI image asset {name!r}')
    return asset


def make_stage_call(args):
    names = ('label', 'context', 'synthesis', 'audit') if args.audit else ('label', 'context', 'synthesis')
    shared = (args.prompt_dir / 'shared.txt').read_text(encoding='utf-8')
    prompts = {name: (args.prompt_dir / f'{name}.txt').read_text(encoding='utf-8') for name in names}

    def call(stage, payload, schema):
        messages = [{'role': 'system', 'content': shared + '\n\n' + prompts[stage]},
                    {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False, allow_nan=False)}]
        return complete(args, messages, schema)[0]

    return call


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('xai_json', type=Path, help='xai.json produced by explain_clauses.py')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--summary-level', choices=('simple', 'standard', 'technical'), default='standard')
    parser.add_argument('--prompt-dir', type=Path, default=PROMPTS)
    parser.add_argument('--audit', action='store_true', help='Add a separate LLM fidelity review')
    parser.add_argument('--dry-run', action='store_true', help='Validate and export agent evidence locally')
    add_connection_args(parser)
    args = parser.parse_args()
    source = args.xai_json.resolve()
    folder = args.output.resolve()
    try:
        report = json.loads(source.read_text(encoding='utf-8'))
        evidence = build_evidence(report)
        if not args.dry_run:
            configure_api(args)
            call = make_stage_call(args)
            image = bundle_asset(source, report['input_image'])
            assets = {}
            for concept in report['concepts']:
                if concept['clause_id'] not in report['displayed_clause_ids']:
                    continue
                assignment = concept.get('assignment')
                if assignment and assignment.get('highlighted_image'):
                    assets[f'clause-{concept["clause_id"]}'] = bundle_asset(source, assignment['highlighted_image'])
        folder.mkdir(parents=True)
    except (IndexError, KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))

    save(folder / 'evidence.json', evidence)
    if args.dry_run:
        print(folder / 'evidence.json')
        return

    try:
        if args.api_key_file and not os.environ.get(args.api_key_env):
            load_key_file(args.api_key_file, args.api_key_env)
    except OSError as error:
        parser.exit(1, f'Could not load the API key: {error}\n')

    result_file = folder / 'explanation.json'
    metadata = {'model': args.model, 'provider': args.provider}

    def persist(result):
        save(result_file, {**metadata, **result})

    try:
        result = run_agents(evidence, call, args.summary_level, audit=args.audit, persist=persist)
    except (IndexError, KeyError, OSError, TypeError, ValueError, ValidationError, RequestException) as error:
        saved = json.loads(result_file.read_text(encoding='utf-8'))
        message = error.message if isinstance(error, ValidationError) else str(error)
        if saved['active_stage'] != 'audit':
            persist({**saved, 'error': message})
            parser.exit(1, f'CXAI explanation failed at {saved["active_stage"]}: {message}\n{result_file}\n')
        del saved['active_stage']
        result = {**saved, 'audit_error': message}

    persist(result)
    shutil.copyfile(image, folder / 'input.png')
    overlays = {}
    for identifier, path in assets.items():
        name = f'{identifier}-occurrence.png'
        shutil.copyfile(path, folder / name)
        overlays[identifier] = name
    render_report(folder, evidence, result, overlays, source)
    print(folder / 'report.md')
    if 'audit' in result['stages']:
        status = 'needs revision' if result['stages']['audit']['findings'] else 'no issues flagged'
        print(f'Fidelity review: {status}')
    elif 'audit_error' in result:
        print(f'Fidelity review unavailable: {result["audit_error"]}')
    print('\nSummary:\n' + ' '.join(c['text'] for c in result['stages']['synthesis']['claims']))


if __name__ == '__main__':
    main()
