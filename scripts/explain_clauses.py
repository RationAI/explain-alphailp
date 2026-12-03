#!/usr/bin/env python3
"""Render clause attributions and their strongest image assignments without an LLM."""

import argparse
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from alphailp_execution import grounding_bindings, kandinsky_objects, load_execution
from clause_accounting import account_clauses
from clause_formula import ClauseProvenance, support_atoms
from grounded_facts import primitive_fact_definitions, primitive_input_bindings
from predictor_registry import custom_predictor, resolve_predictor


def select_clauses(concepts, total, top_k, coverage):
    if top_k is None and coverage is None:
        return concepts
    ranked = sorted(concepts, key=lambda concept: (-concept['attribution'], concept['clause_id']))
    if coverage is None:
        return ranked[:top_k]
    if total <= 0:
        return []
    for count in range(1, len(ranked) + 1):
        if math.fsum(concept['attribution'] for concept in ranked[:count]) >= coverage * total:
            return ranked[:count]
    return ranked


def choose_occurrence(concept, provenance, target, mode):
    index = concept['clause_id']
    rows = concept['eligible_rows']
    if not rows:
        return None
    events = concept['occurrences']
    if mode == 'final':
        event = events[-1]
        row = min(rows, key=lambda r: (
            -event['body_scores'][r], provenance.body(index, target, r), r))
        return event, row
    return min(((event, r) for event in events for r in rows), key=lambda pair: (
        -pair[0]['row_contributions'][pair[1]],
        provenance.body(index, target, pair[1]), pair[0]['step'], pair[1],
    ))


def select_target(atoms, clauses, requested=None):
    """Resolve a ground head from the stored clauses or an explicit choice."""
    from fol.logic_ops import unify

    heads = set(clause.head for clause in clauses)
    choices = {str(atom): index for index, atom in enumerate(atoms)
               if any(head.pred == atom.pred and unify([head, atom])[0] for head in heads)}
    if requested in choices:
        return choices[requested]
    if requested is None and len(choices) == 1:
        return next(iter(choices.values()))
    choices_text = ', '.join(sorted(choices))
    raise ValueError(f'Pass --target with one of these ground clause heads: {choices_text or "(none)"}')


def witness_nodes(witness, path):
    if witness is not None:
        yield path, witness
        for position, child in enumerate(witness.get('children', ()), start=1):
            yield from witness_nodes(child, (*path, position))


def explain_occurrence(provenance, concept, target, event, row, objects):
    index = concept['clause_id']
    time = event['step']
    atoms = provenance.atoms
    body = provenance.body(index, target, row)
    bindings = grounding_bindings(provenance.rules[index], atoms[target], body, atoms)
    facts = {}
    conditions = []
    expanded = []
    for atom in body:
        witness = provenance.witness(atom, time)
        condition = {
            'fact': str(atoms[atom]),
            'time': time,
            'score': float(provenance.trace['steps'][time]['V'][0, atom]),
            'witness': witness,
        }
        if witness is None:
            if provenance.initial_sources.get(atom) == 'neural':
                condition['initial_score'] = float(provenance.trace['V0'][0, atom])
            expanded.append(condition['fact'])
        else:
            facts.update({fact['fact']: fact for fact in witness['facts']})
            expanded.extend(support_atoms(witness))
        conditions.append(condition)

    unresolved = [{'atom': fact, 'time': t} for fact, t in dict.fromkeys(
        (condition['fact'], condition['time']) for condition in conditions if condition['witness'] is None)]
    nodes = [entry for position, condition in enumerate(conditions, start=1)
             for entry in witness_nodes(condition['witness'], (position,))]
    scoped_bindings = [{'path': [], 'bindings': bindings}]
    scoped_bindings.extend({'path': list(path), 'bindings': node['bindings']}
                           for path, node in nodes if node['kind'] == 'rule')

    labels = {}
    for role, value in bindings.items():
        if value in objects:
            labels.setdefault(value, role)
    for atom in (target, *body, *(node['atom_index'] for _, node in nodes)):
        for term in atoms[atom].terms:
            value = str(term)
            if value in objects:
                labels.setdefault(value, value)
    roles = [dict(objects[value], role=label)
             for value, label in labels.items() if not objects[value]['is_padding']]

    score = event['body_scores'][row]
    return {
        'step': time, 'row': row, 'score': score,
        'normalized_row_score': score / event['normalization_denominator'],
        'contribution': event['row_contributions'][row],
        'status': 'inactive' if score == 0 else ('partial' if unresolved else 'complete'),
        'bindings': bindings, 'scoped_bindings': scoped_bindings,
        'objects': roles, 'supporting_facts': list(facts.values()),
        'unresolved_requirements': unresolved,
        'conditions': conditions, 'expanded_formula': ' ∧ '.join(expanded),
    }


def build_explanation(model, background_rules, trace, threshold, *,
                      objects, target_atom=None, top_k=None, coverage=None, occurrence='final'):
    target = select_target(model.atoms, model.clauses, target_atom)
    concepts, aggregation = account_clauses(trace, target)
    selected = select_clauses(concepts, aggregation['clause_sum'], top_k, coverage)
    selected_ids = {concept['clause_id'] for concept in selected}
    aggregation['remaining'] = math.fsum(concept['attribution'] for concept in concepts
                                         if concept['clause_id'] not in selected_ids)
    aggregation['occurrence_selection'] = occurrence
    provenance = ClauseProvenance(model.atoms, model.clauses, background_rules, model.bk, trace)
    final_step = len(trace['steps']) - 1

    score = aggregation['prediction_score']
    for concept in concepts:
        index = concept['clause_id']
        eligible = provenance.rows(index, target)
        concept['eligible_rows'] = eligible
        ineligible = set(range(trace['I'].shape[2])) - set(eligible)
        concept['ineligible_contribution'] = math.fsum(
            event['row_contributions'][r] for event in concept['occurrences'] for r in ineligible)
        concept['relative_attribution'] = concept['attribution'] / score if score else None

    for concept in selected:
        index = concept['clause_id']
        concept['clause'] = str(model.clauses[index])
        concept['formula'], concept['formula_roots'] = provenance.formula(index, target, final_step)
        chosen = choose_occurrence(concept, provenance, target, occurrence)
        assignment = explain_occurrence(provenance, concept, target, *chosen, objects) if chosen else None
        concept['assignment'] = assignment
        peak = choose_occurrence(concept, provenance, target, 'contribution')
        location = None
        if peak and peak[0]['row_contributions'][peak[1]] > 0:
            witness = (assignment if peak == chosen else
                       explain_occurrence(provenance, concept, target, *peak, objects))
            if witness['objects']:
                location = {key: witness[key] for key in ('step', 'row', 'objects', 'contribution')}
        concept['attribution_localization'] = location
        concept['occurrence_coverage'] = (
            (assignment['contribution'] if assignment else 0.0) / concept['attribution']
            if concept['attribution'] else None
        )

    predicates = sorted({model.atoms[i].pred for i in provenance.reached_initial_atoms}, key=str)
    return {
        'format_version': 8,
        'decision': {'target': str(model.atoms[target]), 'label': 'positive' if score > threshold else 'negative',
                     'score': score, 'threshold': threshold, 'comparator': '>'},
        'box_coordinates': 'normalized xyxy in the displayed image',
        'primitive_fact_definitions': primitive_fact_definitions(
            predicates, provenance.tables, model.fc.vm, model.atoms, trace),
        'primitive_input_bindings': primitive_input_bindings(model.fc.vm, model.pm.preprocess, objects),
        'aggregation': aggregation,
        'provenance': provenance.nodes,
        'concepts': concepts,
        'displayed_clause_ids': [concept['clause_id'] for concept in selected],
    }


def draw_assignment(image, objects):
    result = image.copy()
    draw = ImageDraw.Draw(result)
    width, height = result.size
    stroke = max(2, round(min(width, height) / 160))
    for obj in objects:
        if obj['is_padding']:
            continue
        box = [round(coord * size) for coord, size in zip(obj['bbox_xyxy'], (width, height) * 2)]
        draw.rectangle(box, outline='#FFFFFF', width=stroke + 2)
        draw.rectangle(box, outline='#007C83', width=stroke)
        x, y = box[:2]
        label = obj['id'] if obj['role'] == obj['id'] else f"{obj['role']}={obj['id']}"
        draw.rectangle((x, max(0, y - 14), x + 6 * len(label) + 4, max(14, y)), fill='#005F64')
        draw.text((x + 2, max(0, y - 13)), label, fill='white')
    return result


def render_assignment_facts(assignment):
    bindings = ', '.join(f"`{variable}={value}`" for variable, value in assignment['bindings'].items())
    lines = ['**Object and clause bindings**', '', bindings, '',
             '**Recovered support**', '', '```text',
             assignment['expanded_formula'].replace(' ∧ ', '\n∧ '), '```', '']
    if assignment['supporting_facts']:
        lines += ['| Supporting fact | Initial score |', '| --- | ---: |']
        lines += [f"| `{fact['fact']}` | {fact['value']:.5f} |" for fact in assignment['supporting_facts']]
        lines.append('')
    unresolved = [condition for condition in assignment['conditions'] if condition['witness'] is None]
    if unresolved:
        lines += ['| Unresolved requirement | Time | Current score | Initial detector score |',
                  '| --- | ---: | ---: | ---: |']
        for condition in unresolved:
            initial = f"{condition['initial_score']:.5f}" if 'initial_score' in condition else '—'
            lines.append(f"| `{condition['fact']}` | {condition['time']} | "
                         f"{condition['score']:.5f} | {initial} |")
        lines.append('')
    rules = [(path, node) for position, condition in enumerate(assignment['conditions'], start=1)
             for path, node in witness_nodes(condition['witness'], (position,)) if node['kind'] == 'rule']
    if rules:
        lines += ['<details>', '<summary>Selected rule applications and bindings</summary>', '',
                  '| Witness path | Ground head | Program | Clause | Application step | Row | Bindings |',
                  '| --- | --- | --- | ---: | ---: | ---: | --- |']
        for path, rule in rules:
            scope = '.'.join(map(str, path))
            local = ', '.join(f"`{key}={value}`" for key, value in rule['bindings'].items())
            lines.append(f"| {scope} | `{rule['head']}` | {rule['program']} | {rule['clause_index']} | "
                         f"{rule['step']} | {rule['row']} | {local} |")
        lines += ['', '</details>', '']
    return lines


def share(value, total):
    return f'{value / total:.2%}' if total else '—'


def render_report(folder, image, explanation):
    decision = explanation['decision']
    aggregation = explanation['aggregation']
    concepts = [explanation['concepts'][i] for i in explanation['displayed_clause_ids']]
    score = decision['score']
    mode = aggregation['occurrence_selection']
    explanation['input_image'] = 'input.png'
    image.save(folder / 'input.png')
    lines = [
        '# Clause explanation', '', '![Input image](input.png)', '',
        f"**{decision['label'].upper()}** · score **{score:.5f}** · "
        f"positive when score > **{decision['threshold']:.5f}**", '',
        'Attributions account for direct updates of the target atom across inference steps.', '',
        '| Source | Attribution | Relative attribution |', '| --- | ---: | ---: |',
    ]
    for concept in concepts:
        index = concept['clause_id']
        value = concept['attribution']
        lines.append(f"| [Clause {index}](#clause-{index}) | {value:.5f} | {share(value, score)} |")
    for key, label in [('remaining', 'Other clauses'), ('initial_target', 'Initial target'),
                       ('background', 'Background contribution'), ('smoothing', 'Slot/update smoothing')]:
        value = aggregation[key]
        if value:
            lines.append(f'| {label} | {value:.5g} | {share(value, score)} |')
    lines += [f'| **Prediction score** | **{score:.5f}** | {share(score, score)} |', '']
    definitions = explanation['primitive_fact_definitions']
    if definitions:
        lines += ['## Primitive and fixed facts', '', '| Predicate | Arity | Argument domains (in order) |',
                  '| --- | ---: | --- |']
        for fact in definitions:
            arguments = [f"{kind} (`{', '.join(domain)}`)" for kind, domain in
                         zip(fact['argument_types'], fact['argument_domains'])]
            lines.append(f"| `{fact['predicate']}` | {fact['arity']} | {'<br>'.join(arguments)} |")
        lines.append('')
    lines += ['## Reading the formulas', '',
              '`P[t](a)` denotes symbolic support for atom `a` by step `t`. At step zero it uses '
              'primitive and fixed facts. At later steps it includes persistence and eligible '
              'groundings of candidate and background clauses. The existential notation is a '
              'finite disjunction over eligible groundings. Complete means every body requirement '
              'has recovered positive initial support. The shared definitions and per-row '
              'contributions are in [xai.json](xai.json).', '']
    for concept in concepts:
        index = concept['clause_id']
        assignment = concept['assignment']
        lines += [f'## Clause {index}', '', '```text', concept['formula'], '```', '',
                  f"**Final-step presence:** {concept['clause_score']:.5f}", '',
                  f"**Cumulative attribution:** {concept['attribution']:.5f}", '',
                  f"Clause-local smoothing: {concept['clause_smoothing']:.5g} · "
                  f"Ineligible encoded rows: {concept['ineligible_contribution']:.5g}", '']
        location = concept.get('attribution_localization')
        if location:
            overlay = f'clause-{index}-attribution.png'
            draw_assignment(image, location['objects']).save(folder / overlay)
            lines += ['**Localization of attribution**', '',
                      f"Largest eligible row contribution: {location['contribution']:.5g} "
                      f"({share(location['contribution'], concept['attribution'])} of clause attribution).",
                      '', f'![Objects in the largest contributing occurrence]({overlay})', '']
        elif 'attribution_localization' in concept:
            lines += ['Attribution localization unavailable for this clause.', '']
        if assignment is None:
            lines += ['No eligible grounding for the target.', '']
            continue
        heading = ('Strongest final-step occurrence' if mode == 'final'
                   else 'Largest contribution to attribution')
        filename = f'clause-{index}-assignment-1.png'
        assignment['highlighted_image'] = filename
        draw_assignment(image, assignment['objects']).save(folder / filename)
        lines += [f'### {heading}', '',
                  f"**{assignment['status'].capitalize()}** · step {assignment['step']} · "
                  f"row {assignment['row']}", '',
                  f"**Body score:** {assignment['score']:.5f} · "
                  f"**Contribution:** {assignment['contribution']:.5g} · "
                  f"**Attribution coverage:** "
                  f"{share(assignment['contribution'], concept['attribution'])}", '',
                  f"**Presence lower bound at this step:** {assignment['normalized_row_score']:.5f}", '',
                  f'![Highlighted objects]({filename})', '']
        lines += render_assignment_facts(assignment)
    (folder / 'report.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    predictor = parser.add_mutually_exclusive_group(required=True)
    predictor.add_argument('--predictor')
    predictor.add_argument('--checkpoint', type=Path, help='Trusted local AlphaILP checkpoint')
    parser.add_argument('--output', type=Path, required=True)
    clauses = parser.add_mutually_exclusive_group()
    clauses.add_argument('--top-k', type=int, help='Display this many clauses by attribution')
    clauses.add_argument('--coverage', type=float, help='Fraction of total clause attribution to display')
    parser.add_argument('--occurrence', choices=('final', 'contribution'), default='final')
    parser.add_argument('--target', help='Ground clause head when the checkpoint has multiple candidates')
    args = parser.parse_args()
    if ((args.top_k is not None and args.top_k < 1)
            or (args.coverage is not None and not 0 < args.coverage <= 1)):
        parser.error('Use positive top-k and coverage in (0, 1]')
    if args.output.exists():
        parser.error('Output already exists; choose a new directory')
    if not args.image.is_file():
        parser.error(f'Missing image: {args.image}')
    try:
        predictor = (resolve_predictor(args.predictor) if args.predictor
                     else custom_predictor(args.checkpoint))
        model, background, trace, _, threshold, _ = load_execution(
            predictor['checkpoint'], args.image.resolve(), capture_detector_rows=True)
        objects = kandinsky_objects(model, trace)
        explanation = build_explanation(model, background, trace, threshold,
                                        objects=objects, target_atom=args.target,
                                        top_k=args.top_k, coverage=args.coverage, occurrence=args.occurrence)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    explanation['predictor'] = predictor['name']
    with Image.open(args.image) as original:
        image = ImageOps.exif_transpose(original).convert('RGB')
    args.output.mkdir(parents=True)
    render_report(args.output, image, explanation)
    (args.output / 'xai.json').write_text(
        json.dumps(explanation, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    print(args.output.resolve() / 'report.md')


if __name__ == '__main__':
    main()
