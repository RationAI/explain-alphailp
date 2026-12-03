#!/usr/bin/env python3
"""Run and explain a controlled matrix of TwoPairs models and annotated images."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shutil

from PIL import Image
from requests.exceptions import Timeout
import torch

from cxai_evidence import build_evidence
from explain_clauses import render_report as render_cxai
from explain_cxai import (PROMPTS, SCHEMAS, localization_assets, make_stage_call, render_report, run_agents,
                          save)
from llm_api import add_connection_args, configure_api
from twopairs_diagnostic_controls import run_controls
from twopairs_diagnostics import (EXPECTED, FIXTURES, INPUT_SOURCE, INTERVENTIONS, MODELS,
                                  component_pair, create_reasoner, export_case, reference, run_case)


FOCUS = {
    'M1/I2': 'Both same-shape pairs are monochromatic. The model’s rule leaves one pair’s colors unrestricted.',
    'M2/I4': 'The model combines two independently grounded pairs that share an object. Exhaustive task checking finds no disjoint alternative.',
    'M2/I7': 'The model displays the same overlapping pairs as in I4. Here a disjoint alternative exists, so its positive prediction agrees with the task.',
    'M3/I5': 'The valid monochromatic pair is red. The explicit blue restriction causes a false negative.',
    'M4/I1': 'The red-object rule gives the correct label on this image without checking for pairs.',
    'M4/I6': 'The image satisfies the task without a red object, so the shortcut gives a false negative.',
}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sign(decision):
    return '+' if decision else '−'


def pair_text(pair):
    return '(' + ', '.join(pair) + ')'


def task_section(key, report, truth):
    decision = report['decision']['label']
    task = 'positive' if truth['joint'] else 'negative'
    verdict = 'agrees with task' if decision == task else (
        'false positive' if decision == 'positive' else 'false negative')
    lines = [
        '## Independent task check', '',
        f'**Task label** · {task} · **Model result** · {verdict}', '',
        'Object IDs follow the order of the annotated input. The task check enumerates every '
        'same-shape pair from those annotations.', '',
        '| Witness | Objects |', '| --- | --- |',
        '| Same shape and same color | ' + (', '.join(map(pair_text, truth['mono'])) or 'None') + ' |',
        '| Same shape and different colors | ' + (', '.join(map(pair_text, truth['mixed'])) or 'None') + ' |',
        '| Disjoint combinations | ' + ('; '.join(f'{pair_text(a)} and {pair_text(b)}'
                                                  for a, b in truth['joint']) or 'None') + ' |', '',
    ]
    if key.startswith('M2/'):
        a, b = (component_pair(report, name) for name in ('pair_a', 'pair_b'))
        if a and b:
            overlap = sorted(set(a) & set(b))
            lines += [f'The displayed model witnesses are {pair_text(a)} and {pair_text(b)}. '
                      + (f'They share {", ".join(overlap)}.' if overlap else 'These witnesses are disjoint.'), '']
    if key in FOCUS:
        lines += [FOCUS[key], '']
    return '\n'.join(lines)


def generate(output, scenes):
    cases = {}
    for model_id in MODELS:
        model = background = None
        for scene_id, scene in scenes.items():
            key = f'{model_id}/{scene_id}'
            folder = output / key
            origin = folder / 'cxai'
            source = origin / 'xai.json'
            truth = reference(scene)
            expected = EXPECTED[scene_id][list(MODELS).index(model_id)] == '1'
            if truth['decisions'][model_id] != expected:
                raise ValueError(f'{key} disagrees with the independently supplied Boolean table')
            report = read(source) if source.exists() and (origin / 'trace.pt').exists() else None
            if report is None or any('attribution_localization' not in c for c in report['concepts'] if c.get('assignment')):
                if model is None:
                    model, background = create_reasoner(model_id)
                trace = run_case(model, scene)
                report = export_case(model, background, trace)
                report.update(predictor=model_id, input_source=INPUT_SOURCE)
                origin.mkdir(parents=True, exist_ok=True)
                with Image.open(FIXTURES / scene['image']) as image:
                    render_cxai(origin, image.convert('RGB'), report)
                torch.save(trace, origin / 'trace.pt')
                save(source, report)
            build_evidence(report)
            if (report['decision']['label'] == 'positive') != expected:
                raise ValueError(f'{key} reasoner decision disagrees with the frozen Boolean reference')
            cases[key] = (folder, source, report, truth)
        print(f'{model_id}: seven verified reasoner/CXAI runs', flush=True)
    return cases


def agent_case(case, call, level, metadata):
    key, (folder, source, report, truth) = case
    evidence = build_evidence(report)
    assets = localization_assets(source, report)
    state = folder / 'pending-explanation.json'
    save(folder / 'evidence.json', evidence)

    def persist(result):
        save(state, {**metadata, **result})

    result = run_agents(evidence, call, level, overlays=assets, persist=persist)
    persist(result)
    shutil.copyfile(source.parent / report['input_image'], folder / 'input.png')
    overlays = {}
    for identifier, asset in assets.items():
        overlays[identifier] = asset.name
        shutil.copyfile(asset, folder / asset.name)
    render_report(folder, evidence, result, overlays, source)
    with (folder / 'report.md').open('a', encoding='utf-8') as handle:
        handle.write('\n' + task_section(key, report, truth))
    state.replace(folder / 'explanation.json')


def run_language(cases, args):
    configure_api(args)
    request = make_stage_call(args)

    def call_api(stage, payload, schema, **kwargs):
        try:
            return request(stage, payload, schema, **kwargs)
        except Timeout:
            return request(stage, payload, schema, **kwargs)
    prompt_hash = hashlib.sha256()
    for prompt in ('shared', *SCHEMAS):
        prompt_hash.update((args.prompt_dir / f'{prompt}.txt').read_bytes())
    metadata = {'model': args.model, 'provider': args.provider, 'prompt_sha256': prompt_hash.hexdigest()}
    call = call_api

    def pending(key, folder):
        if args.case and key not in args.case:
            return False
        if args.case or not (folder / 'report.md').exists():
            return True
        result = read(folder / 'explanation.json')
        return (result.get('summary_level') != args.summary_level
                or set(result['stages']) != set(SCHEMAS)
                or any(result.get(k) != v for k, v in metadata.items()))

    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        submitted = {pool.submit(agent_case, (key, case), call, args.summary_level, metadata): key
                     for key, case in cases.items() if pending(key, case[0])}
        for task in as_completed(submitted):
            key = submitted[task]
            try:
                task.result()
                print(f'{key}: explanation generated', flush=True)
            except Exception as error:
                failures.append(key)
                print(f'{key}: {error}', flush=True)
    return failures


def render_index(output, cases, control_lines=()):
    lines = ['# TwoPairs diagnostic reports', '',
             'Five hand-specified rule sets executed with the same annotated inputs, upstream '
             'reasoner, three inference steps, and threshold 0.5.', '',
             'A dagger marks a prediction that disagrees with the independently enumerated task label.', '',
             '| Image | Task | ' + ' | '.join(MODELS) + ' |',
             '| --- | --- | ' + ' | '.join('---' for _ in MODELS) + ' |']
    for scene_id in EXPECTED:
        truth = cases[f'M0/{scene_id}'][3]
        cells = [scene_id, sign(bool(truth['joint']))]
        for m in MODELS:
            key = f'{m}/{scene_id}'
            folder, _, report, _ = cases[key]
            positive = report['decision']['label'] == 'positive'
            marker = '†' if positive != bool(truth['joint']) else ''
            relative = 'report.md' if (folder / 'report.md').exists() else 'cxai/report.md'
            cells.append(f'[{sign(positive)}{marker} {report["decision"]["score"]:.5f}]({key}/{relative})')
        lines.append('| ' + ' | '.join(cells) + ' |')
    lines += ['', ' · '.join(f'**{model}** {name}' for model, (name, _) in MODELS.items())]
    lines += ['', '## Diagnostic contrasts', '']
    for key, note in FOCUS.items():
        folder = cases[key][0]
        relative = 'report.md' if (folder / 'report.md').exists() else 'cxai/report.md'
        lines.append(f'- {note} [{key}]({key}/{relative})')
    lines += ['', '## Image interventions', '',
              '| Image edit | Task change | Models that changed decision |',
              '| --- | --- | --- |']
    for before, after, edit, expected in INTERVENTIONS:
        labels = [bool(cases[f'M0/{s}'][3]['joint']) for s in (before, after)]
        changed = tuple(m for m in MODELS if cases[f'{m}/{before}'][2]['decision']['label']
                        != cases[f'{m}/{after}'][2]['decision']['label'])
        if changed != expected:
            raise ValueError(f'Unexpected decision changes on {before} to {after}: {changed}')
        lines.append(f'| {before} → {after} · {edit} | {sign(labels[0])} → {sign(labels[1])} | {", ".join(changed)} |')
    lines += ['', *control_lines, '']
    if (output / 'REVIEW.md').is_file():
        lines += ['## Report review', '', '[Read the evaluation of the generated explanations](REVIEW.md)', '']
    (output / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--evidence-only', action='store_true', help='Generate CXAI reports without API calls')
    parser.add_argument('--case', action='append', choices=[f'{m}/{s}' for m in MODELS for s in EXPECTED],
                        help='Regenerate the LLM stages only for this case, repeatable')
    parser.add_argument('--workers', type=int, default=6, help='Concurrent LLM cases')
    parser.add_argument('--summary-level', choices=('simple', 'standard', 'technical'), default='simple')
    parser.add_argument('--prompt-dir', type=Path, default=PROMPTS)
    add_connection_args(parser)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    scenes = read(FIXTURES / 'scene_graphs.json')
    cases = generate(args.output, scenes)
    controls = run_controls(args.output, scenes, cases)
    render_index(args.output, cases, controls)
    failures = [] if args.evidence_only else run_language(cases, args)
    render_index(args.output, cases, controls)
    print(args.output / 'README.md')
    if failures:
        raise SystemExit(f'LLM stages failed for {len(failures)} cases. Rerun to resume.')


if __name__ == '__main__':
    main()
