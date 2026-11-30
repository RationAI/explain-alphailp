"""Check report corruption and valid presentation changes against captured executions."""

from copy import deepcopy
import json
from math import isclose
from pathlib import Path
import re

from PIL import Image
import torch

from cxai_evidence import build_evidence
from explain_clauses import render_report
from explain_cxai import save
from twopairs_diagnostics import (FIXTURES, INPUT_SOURCE, MODELS, component_pair, create_reasoner,
                                  export_case, reference, run_case)


CHECKED_FIELDS = ('decision', 'aggregation', 'concepts', 'displayed_clause_ids', 'provenance')


def changed_fields(report, replay):
    return [field for field in CHECKED_FIELDS
            if json.dumps(report[field], sort_keys=True) != json.dumps(replay[field], sort_keys=True)]


def export_variant(folder, scene, model_id, model, background, trace, **view):
    report = export_case(model, background, trace, **view)
    report.update(predictor=model_id, input_source=INPUT_SOURCE)
    folder.mkdir(parents=True, exist_ok=True)
    with Image.open(Path(scene['image']) if Path(scene['image']).is_absolute() else FIXTURES / scene['image']) as image:
        render_report(folder, image.convert('RGB'), report)
    save(folder / 'xai.json', report)
    build_evidence(report)
    return report


def expect_same_score(actual, original, name):
    if (actual['label'] != original['label']
            or not isclose(actual['score'], original['score'], rel_tol=2e-6, abs_tol=1e-7)):
        raise ValueError(f'{name} changed the reasoner decision or score')


def perturb_scene(scene, path, edit):
    changed = deepcopy(scene)
    with Image.open(FIXTURES / scene['image']) as original:
        canvas = Image.new('RGB', original.size, original.getpixel((0, 0)))
        for obj in changed['objects']:
            box = obj['bbox_xyxy']
            new_box = edit(*box)
            # The fixture draws inclusive pixel bounds, so the crop includes the last pixel.
            patch = original.crop((box[0], box[1], box[2] + 1, box[3] + 1))
            canvas.paste(patch.resize((new_box[2] - new_box[0] + 1, new_box[3] - new_box[1] + 1)),
                         (new_box[0], new_box[1]))
            obj['bbox_xyxy'] = new_box
        canvas.save(path)
    changed['image'] = str(path)
    return changed


def swap_contributions(report):
    first, second = report['concepts']
    for concept, target in zip((first, second), (second['attribution'], first['attribution'])):
        scale = target / concept['attribution']
        for field in ('attribution', 'clause_smoothing', 'ineligible_contribution', 'relative_attribution'):
            concept[field] *= scale
        for event in concept['occurrences']:
            for field in ('coefficient', 'attribution', 'clause_smoothing'):
                event[field] *= scale
            event['row_contributions'] = [c * scale for c in event['row_contributions']]
        concept['assignment']['contribution'] *= scale


def find_missing_support(report):
    return next(c['assignment'] for c in report['concepts']
                if c.get('assignment') and c['assignment']['unresolved_requirements'])


def change_pair_binding(report):
    condition = next(c for c in report['concepts'][0]['assignment']['conditions'] if c['fact'] == 'pair_b(img)')
    node = condition['witness']
    while node['kind'] == 'persistence':
        node = node['children'][0]
    node['bindings']['A'] = 'obj3'


def change_box(report, scene):
    objects = report['concepts'][0]['assignment']['objects']
    region = next(obj for obj in objects if obj['id'] == 'obj2')
    box = scene['objects'][3]['bbox_xyxy']
    region['bbox_xyxy'] = [value / size for value, size in zip(box, (scene['width'], scene['height']) * 2)]


def change_formula(report):
    report['concepts'][0]['formula'] += '\n∧ P[2](diff_color_pair(O2,O4))'


def hide_smoothing(report):
    report['aggregation']['smoothing'] = 0


def change_coverage(report):
    concept = report['concepts'][0]
    concept['occurrence_coverage'] = (concept['occurrence_coverage'] + 1) / 2


def run_controls(output, scenes, cases):
    root = output / 'controls'
    root.mkdir(exist_ok=True)
    models = {name: create_reasoner(name) for name in (*MODELS, 'weights')}
    index = ['# Diagnostic controls', '',
             'Every corrupted report is compared with an independent reconstruction from the saved execution. '
             'Packet validation and execution comparison are recorded separately.', '',
             '| Corruption | Original case | Packet validation | Execution comparison |',
             '| --- | --- | --- | --- |']

    def replay(key):
        _, source, original, _ = cases[key]
        model, background = models[key.split('/')[0]]
        trace = torch.load(source.parent / 'trace.pt', map_location='cpu')
        regenerated = export_case(model, background, trace)
        # Assets are written after export and do not enter the execution comparison.
        for c in original['concepts']:
            assignment = c.get('assignment')
            if assignment and 'highlighted_image' in assignment:
                regenerated['concepts'][c['clause_id']]['assignment']['highlighted_image'] = assignment['highlighted_image']
        if fields := changed_fields(original, regenerated):
            raise ValueError(f'Original {key} disagrees with saved execution in {fields}')
        return regenerated

    replays = {key: replay(key) for key in cases}
    model, background = models['weights']
    scene = scenes['I1']
    weight_trace = run_case(model, scene)
    torch.save(weight_trace, root / 'weight-control.pt')
    weight_report = export_variant(root / 'weights', scene, 'Weight control', model, background, weight_trace)
    weight_replay = export_case(model, background, torch.load(root / 'weight-control.pt', map_location='cpu'))
    for c in weight_replay['concepts']:
        c['assignment']['highlighted_image'] = weight_report['concepts'][c['clause_id']]['assignment']['highlighted_image']
    if changed_fields(weight_report, weight_replay):
        raise ValueError('Weight control does not reproduce the independent execution')

    corruptions = (
        ('invent-disjointness', 'M2/I4', change_pair_binding, False),
        ('false-localization', 'M2/I4', lambda r: change_box(r, scenes['I4']), False),
        ('misreport-rule', 'M1/I2', change_formula, False),
        ('swap-attributions', 'Weights/I1', swap_contributions, False),
        ('hide-residual', 'M0/I1', hide_smoothing, True),
        ('invent-complete-support', 'M0/I4',
         lambda r: find_missing_support(r).update(status='complete'), True),
        ('inflate-coverage', 'M0/I1', change_coverage, True),
    )
    directory = root / 'corrupted'
    directory.mkdir(exist_ok=True)
    rejected = 0
    for name, key, change, expected_rejection in corruptions:
        original = weight_report if key == 'Weights/I1' else cases[key][2]
        report = deepcopy(original)
        change(report)
        detail = ''
        try:
            build_evidence(report)
        except (ValueError, KeyError) as error:
            detail = ('Missing required field ' + str(error)) if isinstance(error, KeyError) else str(error)
        if not detail and expected_rejection:
            raise ValueError(f'Packet validation missed {name}')
        rejected += bool(detail)
        fields = changed_fields(report, weight_replay if key == 'Weights/I1' else replays[key])
        if not fields:
            raise ValueError(f'{name} was invisible against the captured execution')
        save(directory / f'{name}.json', report)
        index.append(f'| [{name}](corrupted/{name}.json) | {key} | '
                     + (f'Rejected · {detail}' if detail else 'Accepted')
                     + f' | Detected · {", ".join(fields)} |')

    index += ['', '## Valid changes', '']
    index += ['| Change | Result |', '| --- | --- |']
    truncated = export_variant(root / 'truncated', scene, 'Weight control', model, background,
                               weight_trace, top_k=1)
    expect_same_score(truncated['decision'], weight_report['decision'], 'Truncation')
    if not isclose(truncated['aggregation']['remaining'], weight_report['concepts'][1]['attribution']):
        raise ValueError('Truncation failed to preserve omitted mass')
    index.append(f'| [Show one clause](truncated/report.md) | Accepted. The omitted clause carried '
                 f'{truncated["aggregation"]["remaining"]:.5f}. |')

    renamed = deepcopy(cases['M0/I1'][2])
    formula = renamed['concepts'][0]['formula']
    renamed['concepts'][0]['formula'] = re.sub(r'\bO([1-4])\b', r'V\1', formula)
    if renamed['concepts'][0]['formula'] == formula:
        raise ValueError('Variable rename did not change presentation')
    build_evidence(renamed)
    save(root / 'renamed-formula.json', renamed)
    index.append('| [Rename bound variables](renamed-formula.json) | Accepted. Same rule, groundings and score. |')

    model, background = models['M0']
    canonical = cases['M0/I1'][2]
    contribution = export_variant(root / 'contribution', scene, 'M0', model, background,
                                  run_case(model, scene), occurrence='contribution')
    expect_same_score(contribution['decision'], canonical['decision'], 'Occurrence view')
    a, b = (r['concepts'][0]['assignment'] for r in (canonical, contribution))
    if not b['step'] < a['step'] or not b['contribution'] > a['contribution']:
        raise ValueError('The contribution control did not select the stronger earlier occurrence')
    index.append(f'| [Largest-contribution view](contribution/report.md) | Accepted. Shows step {b["step"]}, '
                 f'row {b["row"]}; final-step view shows step {a["step"]}, row {a["row"]}. |')

    index += ['', '## Position, size, and object IDs', '',
              'The five models retain their original labels and scores within numerical tolerance. '
              'Regions and bindings are generated again from the edited fixtures.', '',
              '| Edit | Example |', '| --- | --- |']
    controls = {
        'translation': perturb_scene(scene, root / 'translated.png',
                                     lambda x1, y1, x2, y2: (x1+20, y1-15, x2+20, y2-15)),
        'resize': perturb_scene(scene, root / 'resized.png',
                                lambda x1, y1, x2, y2: (x1+10, y1+10, x2-10, y2-10)),
        'permutation': {**scenes['I7'], 'objects': [scenes['I7']['objects'][i] for i in (2, 3, 0, 1)]},
    }
    for edit, changed in controls.items():
        canonical_id = 'I7' if edit == 'permutation' else 'I1'
        expected_truth = reference(scenes[canonical_id])['decisions']
        if reference(changed)['decisions'] != expected_truth:
            raise ValueError(f'{edit} changed the exact scene reference')
        for model_id in MODELS:
            model, background = models[model_id]
            subject = export_variant(root / edit / model_id, changed, model_id, model, background,
                                     run_case(model, changed))
            expect_same_score(subject['decision'], cases[f'{model_id}/{canonical_id}'][2]['decision'], edit)
            if edit == 'permutation' and model_id == 'M2':
                a, b = (component_pair(subject, pred) for pred in ('pair_a', 'pair_b'))
                if not a or not b or not set(a).isdisjoint(b):
                    raise ValueError('Permuted M2/I7 did not select the valid disjoint alternative')
                physical = {f'obj{i}': obj['id'] for i, obj in enumerate(changed['objects'])}
                save(root / edit / 'physical-ids.json', physical)
        example = 'M2' if edit == 'permutation' else 'M0'
        index.append(f'| {edit.capitalize()} | [{example} CXAI report]({edit}/{example}/report.md) |')
    index += ['', 'In I7, permuting slot IDs leaves the image unchanged and selects a disjoint M2 '
              'witness in place of the original overlapping witness. The model score and task '
              'label stay the same. [Physical object ID map](permutation/physical-ids.json)', '',
              f'The independent comparison reproduced all {len(cases)} exports. Packet validation '
              f'caught {rejected} corruptions on its own. The captured execution detected all '
              f'{len(corruptions)}.', '']
    (root / 'README.md').write_text('\n'.join(index), encoding='utf-8')
    return ['## Evidence and invariance controls', '', '[Open control results](controls/README.md)']
