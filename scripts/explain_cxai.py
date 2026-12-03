#!/usr/bin/env python3
"""Generate a hierarchical LLM explanation from a standalone clause CXAI report."""

import argparse
from base64 import b64encode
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
    'label': record(concepts=array(record(concept_id=STRING, definition=CLAIM))),
    'context': record(concepts=array(record(concept_id=STRING, claims=array(CLAIM)))),
    'relation': record(concepts=array(record(concept_id=STRING, contribution=CLAIM))),
    'synthesis': record(claims=array(CLAIM)),
}


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + '\n',
                    encoding='utf-8')


def check_concepts(output, concepts, stage):
    records = {item['concept_id']: item for item in output['concepts']}
    if set(records) != {c['id'] for c in concepts} or len(records) != len(output['concepts']):
        raise ValueError(f'{stage}: expected one result per displayed clause')
    return records


def formula_example(formula, nodes):
    """Illustrate a symbolic alternative, independently of image and prediction."""
    from functools import lru_cache

    @lru_cache(None)
    def leaves(ref):
        node = nodes[ref]
        if 'source' in node:
            if node['source'] == 'false':
                return None
            return (node['atom'],) if 'atom' in node else ()
        for branch in node.get('any_of', [node]):
            parts = [leaves(child) for child in branch['all_of']]
            if all(part is not None for part in parts):
                return tuple(atom for part in parts for atom in part)
        return None

    for branch in formula.get('any_of', [formula]):
        parts = [leaves(ref) for ref in branch['all_of']]
        if all(part is not None for part in parts):
            return parts
    return []


def run_agents(evidence, call, level, *, overlays=None, persist=lambda result: None):
    """Run four scoped stages over the CXAI evidence."""
    concepts = evidence['concepts']
    result = {'summary_level': level, 'stages': {}}

    def stage(name, payload, **kwargs):
        result['active_stage'] = name
        persist(result)
        response = call(name, payload, SCHEMAS[name], **kwargs)
        validate(response, SCHEMAS[name])
        return response

    def accept(name, output):
        result['stages'][name] = output
        persist(result)

    label_input = [{'concept_id': c['id'], 'meaning': c['meaning'],
                    'example_conjuncts': formula_example(c['meaning']['formula'],
                                                         evidence['symbolic_support']['nodes'])}
                   for c in concepts]
    labeled = (stage('label', {'concepts': label_input,
                               'symbolic_support': evidence['symbolic_support']})
               if concepts else {'concepts': []})
    definitions = check_concepts(labeled, concepts, 'label')
    accept('label', labeled)

    decision = evidence['decision']
    context_input = [{'concept_id': c['id'], 'definition': definitions[c['id']]['definition'],
                      'occurrence': c['occurrence']} for c in concepts]
    source = {'input_source': evidence['input_source']} if 'input_source' in evidence else {}
    context_assets = {c['id']: overlays[c['id']] for c in concepts if overlays and c['id'] in overlays}
    context_args = {'overlays': context_assets} if context_assets else {}
    contextualized = (stage('context', {'concepts': context_input,
                                        'detail': level, **source}, **context_args)
                      if concepts else {'concepts': []})
    contexts = check_concepts(contextualized, concepts, 'context')
    synthesis_concepts = []
    for concept in concepts:
        identifier = concept['id']
        context = contexts[identifier]
        for i, claim in enumerate(context['claims'], 1):
            claim['id'] = f'{identifier}:context-{i}'
    accept('context', contextualized)
    relation_input = [{'concept_id': c['id'],
                       'claims': [{'id': claim['id'], 'text': claim['text']}
                                  for claim in contexts[c['id']]['claims']],
                       'scores': c['scores']} for c in concepts]
    related = (stage('relation', {'concepts': relation_input, 'decision': decision, 'detail': level})
               if concepts else {'concepts': []})
    relations = check_concepts(related, concepts, 'relation')
    for concept in concepts:
        identifier = concept['id']
        context = contexts[identifier]
        contribution = relations[identifier]['contribution']
        contribution['id'] = f'{identifier}:contribution'
        synthesis_concepts.append({'concept_id': identifier, 'statements': [
            {'id': claim['id'], 'text': claim['text']}
            for claim in [*context['claims'], contribution]
        ]})
    accept('relation', related)

    synthesis_input = {
        'detail': level,
        'decision': {
            'id': decision['id'],
            'text': f'The model gave a {decision["label"]} decision at score {decision["score"]}. '
                    f'A positive decision requires a score greater than {decision["threshold"]}.',
        },
        'score_terms': [
            {'id': term['id'],
             'text': f'{term["label"]} contributed {term["attribution"]} to the target score.'}
            for term in evidence['score_terms']
        ],
        'concepts': synthesis_concepts,
    }
    synthesized = stage('synthesis', synthesis_input)
    for i, claim in enumerate(synthesized['claims'], 1):
        claim['id'] = f'summary-{i}'
    accept('synthesis', synthesized)

    del result['active_stage']
    return result


def markdown(value):
    value = re.sub(r'[\r\n]+', ' ', value).strip()
    value = value.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
    return re.sub(r'([\\`*_\[\]#|!~$])', r'\\\1', value)


def number(value):
    return f'{value:.5g}' if 0 < value < 0.00001 else f'{value:.5f}'


def citations(claim):
    refs = ', '.join(f'`{ref}`' for ref in claim['evidence_ids'])
    label = f'`{claim["id"]}`' if 'id' in claim else 'Evidence'
    return f'{label} · {refs}'


def render_report(folder, evidence, result, overlays, source):
    stages = result['stages']
    decision = evidence['decision']
    verdict = decision['label'].upper()
    definitions = {c['concept_id']: c['definition'] for c in stages['label']['concepts']}
    context_by_id = {c['concept_id']: c for c in stages['context']['concepts']}
    relations = {c['concept_id']: c for c in stages.get('relation', {}).get('concepts', [])}

    lines = ['# Model decision', '', '![Input image](input.png)', '']
    if evidence['predictor']:
        lines += [f'**Predictor** · {markdown(evidence["predictor"])}', '']
    if evidence.get('input_source'):
        lines += [f'**Input facts** · {markdown(evidence["input_source"])}', '']
    lines += [
        f'**{verdict}** · score **{number(decision["score"])}** · '
        f'positive when score &gt; **{number(decision["threshold"])}**', '',
    ]
    score = decision['score']

    def share(value):
        return f'{value / score:.5%}' if score else '—'

    lines += ['## Score breakdown', '', '| Source | Assigned contribution | Share of score |',
              '| --- | ---: | ---: |']
    for concept in evidence['concepts']:
        identifier = concept['id']
        value = concept['scores']['attribution']
        lines.append(f'| [`{identifier}`](#{identifier}) | {number(value)} | {share(value)} |')
    for term in evidence['score_terms']:
        lines.append(f'| {term["label"]} | {number(term["attribution"])} | {share(term["attribution"])} |')
    lines += [f'| **Prediction score** | **{number(score)}** | {share(score)} |', '']

    lines += ['## 1. Concept descriptions', '']
    for identifier, definition in definitions.items():
        lines += [f'**`{identifier}`**', '', markdown(definition['text']), '',
                  citations(definition), '']

    lines += ['## 2. Contextualization', '']
    if not definitions:
        lines += ['The CXAI report displays no concepts.', '']
    for concept in evidence['concepts']:
        identifier = concept['id']
        context = context_by_id[identifier]
        scores, occurrence = concept['scores'], concept['occurrence']
        lines += [
            f'<a id="{identifier}"></a>', '', f'### Selected occurrence for `{identifier}`', '',
            f'**Presence** {number(scores["presence"])} · '
            f'**Assigned contribution** {number(scores["attribution"])}', '',
            f'**Occurrence support** · {occurrence["status"].capitalize()}', '',
        ]
        if identifier in overlays:
            lines += [f'![Localized objects for {identifier}]({overlays[identifier]})', '']
        lines += ['**In this image**', '']
        for claim in context['claims']:
            lines += [markdown(claim['text']), '', citations(claim), '']
        contribution = relations.get(identifier, context).get('contribution')
        if contribution:
            lines += ['**Relation to the prediction**', '', markdown(contribution['text']), '',
                      citations(contribution), '']
        if occurrence.get('coverage') is not None:
            lines += [f'The shown occurrence accounts for {occurrence["coverage"]:.2%} '
                      'of this clause’s assigned contribution.', '']
        if result['summary_level'] == 'technical':
            if 'body_score' in occurrence:
                lines += [f'**Occurrence body score** {number(occurrence["body_score"])} · '
                          f'**Assigned contribution** {number(occurrence["contribution"])}', '']
            lines += [f'**Clause-local smoothing** {number(scores["clause_smoothing"])} · '
                      f'**Ineligible rows** {number(scores["ineligible_contribution"])}', '']
        if occurrence.get('unresolved'):
            atoms = ', '.join(markdown(u['atom']) for u in occurrence['unresolved'])
            lines += [f'**Unresolved requirements** · {atoms}', '']

    summary = stages['synthesis']['claims']
    lines += ['## 3. Summary', '', ' '.join(markdown(c['text']) for c in summary), '']
    lines.extend(f'- {citations(claim)}' for claim in summary)
    lines.append('')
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


def localization_assets(source, report):
    displayed = set(report['displayed_clause_ids'])
    assets = {}
    for concept in report['concepts']:
        if concept['clause_id'] in displayed:
            assignment = concept.get('assignment')
            if assignment and assignment.get('highlighted_image'):
                assets[f'clause-{concept["clause_id"]}'] = bundle_asset(source, assignment['highlighted_image'])
    return assets


def make_stage_call(args):
    shared = (args.prompt_dir / 'shared.txt').read_text(encoding='utf-8')
    prompts = {name: (args.prompt_dir / f'{name}.txt').read_text(encoding='utf-8') for name in SCHEMAS}

    def call(stage, payload, schema, *, overlays=None):
        content = json.dumps(payload, ensure_ascii=False, allow_nan=False, sort_keys=True)
        if stage == 'context' and overlays:
            openai = args.provider == 'openai'
            text_type = 'input_text' if openai else 'text'
            parts = [{'type': text_type, 'text': content}]
            for concept_id, asset in sorted(overlays.items()):
                uri = 'data:image/png;base64,' + b64encode(asset.read_bytes()).decode('ascii')
                parts.append({'type': text_type, 'text': f'CXAI localization overlay for {concept_id}.'})
                if openai:
                    parts.append({'type': 'input_image', 'image_url': uri})
                else:
                    parts.append({'type': 'image_url', 'image_url': {'url': uri}})
            content = parts
        messages = [{'role': 'system', 'content': shared + '\n\n' + prompts[stage]},
                    {'role': 'user', 'content': content}]
        if args.api_key_file and not os.environ.get(args.api_key_env):
            load_key_file(args.api_key_file, args.api_key_env)
        return complete(args, messages, schema)[0]

    return call


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('xai_json', type=Path, help='xai.json produced by explain_clauses.py')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--summary-level', choices=('simple', 'standard', 'technical'), default='standard')
    parser.add_argument('--prompt-dir', type=Path, default=PROMPTS)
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
            assets = localization_assets(source, report)
        folder.mkdir(parents=True, exist_ok=True)
    except (IndexError, KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))

    save(folder / 'evidence.json', evidence)
    if args.dry_run:
        print(folder / 'evidence.json')
        return

    result_file = folder / 'explanation.json'
    metadata = {'model': args.model, 'provider': args.provider}

    def persist(result):
        save(result_file, {**metadata, **result})

    try:
        result = run_agents(evidence, call, args.summary_level, overlays=assets, persist=persist)
    except (IndexError, KeyError, OSError, RuntimeError, TypeError, ValueError, ValidationError, RequestException) as error:
        saved = json.loads(result_file.read_text(encoding='utf-8'))
        message = error.message if isinstance(error, ValidationError) else str(error)
        persist({**saved, 'error': message})
        parser.exit(1, f'CXAI explanation failed at {saved["active_stage"]}: {message}\n{result_file}\n')

    persist(result)
    shutil.copyfile(image, folder / 'input.png')
    overlays = {}
    for identifier, path in assets.items():
        name = f'{identifier}-occurrence.png'
        shutil.copyfile(path, folder / name)
        overlays[identifier] = name
    render_report(folder, evidence, result, overlays, source)
    print(folder / 'report.md')
    print('\nSummary:\n' + ' '.join(c['text'] for c in result['stages']['synthesis']['claims']))


if __name__ == '__main__':
    main()
