"""Project a clause CXAI report into evidence for the language agents."""

import math


SCORE_TERMS = {
    'remaining': 'Other clauses',
    'initial_target': 'Initial target',
    'background': 'Background contribution',
    'smoothing': 'Slot/update smoothing',
}


def check_score(actual, expected, name):
    if not math.isclose(actual, expected, rel_tol=2e-6, abs_tol=1e-7):
        raise ValueError(f'{name} does not match the CXAI accounting')


def unit_score(value):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError('Expected a finite CXAI score in [0, 1]')
    return value


def with_ids(items, prefix):
    return [{'id': f'{prefix}-{i}', **item} for i, item in enumerate(items, 1)]


def formula_evidence(concept, nodes, definitions):
    """Collect reachable rule definitions from the symbolic graph, independent of scores."""
    pending = [node for row in concept['formula_roots'] for node in row['body']]
    seen = set()
    initial_predicates = set()
    rules = {}
    while pending:
        key = pending.pop()
        if key in seen:
            continue
        seen.add(key)
        node = nodes[key]
        if node.get('source') in ('neural', 'background'):
            initial_predicates.add(node['atom'].partition('(')[0])
        if 'persistence' in node:
            pending.append(node['persistence'])
        for application in node.get('applications', []):
            index = application['clause_index']
            rule = rules.setdefault(index, {
                'program': application['program'], 'clause': application['clause'],
                'available_at_body_steps': set(),
            })
            rule['available_at_body_steps'].add(application['step'])
            pending.extend(application['body'])
    for rule in rules.values():
        rule['available_at_body_steps'] = sorted(rule['available_at_body_steps'])
    fields = ('predicate', 'arity', 'argument_types', 'argument_domains',
              'source', 'true_tuples')
    return {
        'formula': concept['formula'],
        'clause': concept['clause'],
        'support_rules': [rules[index] for index in sorted(rules)],
        'initial_predicates': [
            {key: definition[key] for key in fields if key in definition}
            for definition in definitions if definition['predicate'] in initial_predicates
        ],
    }


def witness_rules(witness):
    if witness is None:
        return
    if witness['kind'] == 'rule':
        fields = ('program', 'clause', 'head', 'bindings', 'step')
        yield {key: witness[key] for key in fields}
    for child in witness.get('children', []):
        yield from witness_rules(child)


def occurrence_evidence(concept, prefix, mode, coordinates):
    assignment = concept['assignment']
    occurrence = {'id': f'{prefix}:occurrence', 'selection': mode, 'status': 'unavailable'}
    if assignment is None:
        return occurrence
    step, row = assignment['step'], assignment['row']
    if row not in concept['eligible_rows']:
        raise ValueError(f'{prefix} occurrence is outside the eligible rows')
    event = concept['occurrences'][step]
    if event['step'] != step or (mode == 'final' and step != len(concept['occurrences']) - 1):
        raise ValueError(f'{prefix} occurrence is outside the expected inference step')
    score = unit_score(assignment['score'])
    contribution = unit_score(assignment['contribution'])
    check_score(score, event['body_scores'][row], f'{prefix} body score')
    check_score(contribution, event['row_contributions'][row], f'{prefix} occurrence contribution')
    coverage = concept['occurrence_coverage']
    if concept['attribution']:
        check_score(unit_score(coverage), contribution / concept['attribution'], f'{prefix} occurrence coverage')
    elif coverage is not None:
        raise ValueError(f'{prefix} coverage is undefined for zero attribution')

    conditions = assignment['conditions']
    missing = dict.fromkeys((c['fact'], c.get('time', step))
                            for c in conditions if c['witness'] is None)
    # Format 7 records unresolved requirements as conditions without a witness.
    unresolved = assignment.get('unresolved_requirements',
                                [{'atom': atom, 'time': time} for atom, time in missing])
    expected_status = 'inactive' if not score else ('partial' if missing else 'complete')
    if (assignment['status'] != expected_status
            or {(u['atom'], u['time']) for u in unresolved} != missing.keys()):
        raise ValueError(f'{prefix} has inconsistent occurrence support')
    facts = with_ids(assignment['supporting_facts'], f'{prefix}:fact')
    fact_ids = {fact['fact']: fact['id'] for fact in facts}
    for fact in facts:
        if unit_score(fact['value']) == 0:
            raise ValueError(f'{prefix} supporting facts must have positive initial scores')
    requirements = with_ids([
        {
            'atom': condition['fact'],
            'time': condition.get('time', step),
            **({'initial_score': unit_score(condition['initial_score'])}
               if 'initial_score' in condition else {}),
            'witness_rules': list(witness_rules(condition['witness'])),
            'supporting_fact_ids': [
                fact_ids[fact['fact']] for fact in (condition['witness'] or {}).get('facts', [])
            ],
        }
        for condition in conditions
    ], f'{prefix}:requirement')
    regions = [
        {'object': obj['id'], 'role': obj['role'], 'bbox_xyxy': obj['bbox_xyxy']}
        for obj in assignment['objects']
    ]
    return {
        **occurrence, 'status': expected_status, 'step': step, 'row': row,
        'body_score': score, 'contribution': contribution, 'coverage': coverage,
        'bindings': assignment['bindings'], 'expanded_formula': assignment['expanded_formula'],
        'coordinates': coordinates, 'regions': with_ids(regions, f'{prefix}:region'),
        'requirements': requirements, 'supporting_facts': facts,
        'unresolved': with_ids(unresolved, f'{prefix}:unresolved'),
    }


def build_evidence(report):
    if report.get('format_version') not in (7, 8):
        raise ValueError('Expected xai.json from the clause CXAI report (format 7 or 8)')
    decision, aggregation = report['decision'], report['aggregation']
    score, threshold = unit_score(decision['score']), unit_score(decision['threshold'])
    if decision['comparator'] != '>' or decision['label'] != ('positive' if score > threshold else 'negative'):
        raise ValueError('CXAI decision is inconsistent with its score and threshold')
    check_score(score, aggregation['prediction_score'], 'Prediction score')

    concepts = {c['clause_id']: c for c in report['concepts']}
    displayed = report['displayed_clause_ids']
    if (any(type(index) is not int or index < 0 for index in concepts)
            or len(concepts) != len(report['concepts']) or len(set(displayed)) != len(displayed)
            or any(index not in concepts for index in displayed)):
        raise ValueError('CXAI clause identifiers are inconsistent')
    attribution = {index: unit_score(c['attribution']) for index, c in concepts.items()}
    terms = {key: unit_score(aggregation[key]) for key in SCORE_TERMS}
    check_score(math.fsum(attribution.values()), aggregation['clause_sum'], 'Clause total')
    check_score(math.fsum(v for i, v in attribution.items() if i not in displayed),
                terms['remaining'], 'Omitted clauses')
    check_score(math.fsum([*(attribution[i] for i in displayed), *terms.values()]), score,
                'Prediction breakdown')
    mode = aggregation['occurrence_selection']
    if mode not in ('final', 'contribution'):
        raise ValueError('Unrecognized CXAI occurrence selection')

    selected = []
    for index in sorted(displayed, key=lambda i: -attribution[i]):
        concept = concepts[index]
        prefix = f'clause-{index}'
        selected.append({
            'id': prefix,
            'meaning': {'id': f'{prefix}:formula', **formula_evidence(
                concept, report['provenance'], report['primitive_fact_definitions'])},
            'scores': {'id': f'{prefix}:scores', 'presence': unit_score(concept['clause_score']),
                       'attribution': attribution[index],
                       'clause_smoothing': unit_score(concept['clause_smoothing']),
                       'ineligible_contribution': unit_score(concept['ineligible_contribution'])},
            'occurrence': occurrence_evidence(concept, prefix, mode, report['box_coordinates']),
        })
    evidence = {
        'predictor': report.get('predictor'),
        'decision': {'id': 'decision', **decision},
        'score_terms': [{'id': key, 'label': SCORE_TERMS[key], 'attribution': value}
                        for key, value in terms.items() if value],
        'concepts': selected,
        'concept_count': len(concepts),
    }
    if 'input_source' in report:
        evidence['input_source'] = report['input_source']
    return evidence
