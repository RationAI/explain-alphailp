"""Project a clause CXAI report into evidence for the language agents."""



SCORE_TERMS = {
    'remaining': 'Other clauses',
    'initial_target': 'Initial target',
    'background': 'Background contribution',
    'smoothing': 'Slot/update smoothing',
}


def unit_score(value):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError('Expected a finite CXAI score in [0, 1]')
    return value


def with_ids(items, prefix):
    return [{'id': f'{prefix}-{i}', **item} for i, item in enumerate(items, 1)]


def disjunction(bodies):
    if len(bodies) == 1:
        return {'all_of': bodies[0]}
    return {'any_of': [{'all_of': body} for body in bodies]}


def formula_evidence(groundings, nodes, definitions):
    """Export the reachable finite support formulas with shared subexpressions."""
    pending = [key for body in groundings for key in body]
    support = {}
    initial_predicates = set()
    while pending:
        key = pending.pop()
        if key in support:
            continue
        node = nodes[key]
        if 'source' in node:
            source = node['source']
            definition = {'source': source}
            if source in ('neural', 'background'):
                atom = node['atom']
                definition['atom'] = atom
                initial_predicates.add(atom.partition('(')[0])
        else:
            alternatives = [[node['persistence']], *(application['body']
                             for application in node['applications'])]
            definition = disjunction(alternatives)
            pending.extend(child for body in alternatives for child in body)
        support[key] = definition
    fields = ('predicate', 'arity', 'argument_types', 'argument_domains',
              'source', 'true_tuples')
    return {
        'nodes': support,
        'initial_predicates': [
            {key: definition[key] for key in fields if key in definition}
            for definition in definitions if definition['predicate'] in initial_predicates
        ],
    }


def witness_bindings(witness, path=()):
    if witness is None:
        return
    if witness['kind'] == 'rule':
        yield {'path': list(path), 'atom': witness['head'], 'time': witness['step'] + 1,
               'bindings': witness['bindings']}
    for position, child in enumerate(witness.get('children', ()), start=1):
        yield from witness_bindings(child, (*path, position))


def occurrence_evidence(concept, prefix, mode, coordinates):
    assignment = concept['assignment']
    occurrence = {'id': f'{prefix}:occurrence', 'selection': mode, 'status': 'unavailable'}
    if assignment is None:
        return occurrence
    step, row = assignment['step'], assignment['row']
    score = unit_score(assignment['score'])
    contribution = unit_score(assignment['contribution'])
    coverage = concept['occurrence_coverage']
    conditions = assignment['conditions']
    missing = dict.fromkeys((c['fact'], c.get('time', step))
                            for c in conditions if c['witness'] is None)
    # Format 7 records unresolved requirements as conditions without a witness.
    unresolved = assignment.get('unresolved_requirements',
                                [{'atom': atom, 'time': time} for atom, time in missing])
    facts = with_ids([
        {key: fact[key] for key in ('fact', 'value', 'source')}
        for fact in assignment['supporting_facts']
    ], f'{prefix}:fact')
    fact_ids = {fact['fact']: fact['id'] for fact in facts}
    requirements = with_ids([
        {
            'atom': condition['fact'],
            'time': condition.get('time', step),
            **({'initial_score': unit_score(condition['initial_score'])}
               if 'initial_score' in condition else {}),
            'witness_bindings': list(witness_bindings(condition['witness'])),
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
        **occurrence, 'status': assignment['status'], 'step': step, 'row': row,
        'body_score': score, 'contribution': contribution, 'coverage': coverage,
        'bindings': assignment['bindings'],
        'coordinates': coordinates, 'regions': with_ids(regions, f'{prefix}:region'),
        'requirements': requirements, 'supporting_facts': facts,
        'unresolved': with_ids([{'atom': u['atom'], 'time': u['time']} for u in unresolved],
                               f'{prefix}:unresolved'),
    }


def build_evidence(report):
    if report.get('format_version') not in (7, 8):
        raise ValueError('Expected xai.json from the clause CXAI report (format 7 or 8)')
    decision, aggregation = report['decision'], report['aggregation']
    concepts = {c['clause_id']: c for c in report['concepts']}
    displayed = report['displayed_clause_ids']
    if (any(type(index) is not int or index < 0 for index in concepts)
            or len(concepts) != len(report['concepts']) or len(set(displayed)) != len(displayed)
            or any(index not in concepts for index in displayed)):
        raise ValueError('CXAI clause identifiers are inconsistent')
    attribution = {index: unit_score(c['attribution']) for index, c in concepts.items()}
    terms = {key: unit_score(aggregation[key]) for key in SCORE_TERMS}
    mode = aggregation['occurrence_selection']
    if mode not in ('final', 'contribution'):
        raise ValueError('Unrecognized CXAI occurrence selection')

    selected = []
    for index in sorted(displayed, key=lambda i: -attribution[i]):
        concept = concepts[index]
        prefix = f'clause-{index}'
        selected.append({
            'id': prefix,
            'meaning': {'id': f'{prefix}:formula',
                        'formula': disjunction([row['body'] for row in concept['formula_roots']])},
            'scores': {'id': f'{prefix}:scores', 'presence': unit_score(concept['clause_score']),
                       'attribution': attribution[index],
                       'clause_smoothing': unit_score(concept['clause_smoothing']),
                       'ineligible_contribution': unit_score(concept['ineligible_contribution'])},
            'occurrence': occurrence_evidence(concept, prefix, mode, report['box_coordinates']),
        })
    evidence = {
        'predictor': report.get('predictor'),
        'decision': {'id': 'decision', **{key: decision[key] for key in (
            'target', 'label', 'score', 'threshold', 'comparator')}},
        'score_terms': [{'id': key, 'label': SCORE_TERMS[key], 'attribution': value}
                        for key, value in terms.items() if value],
        'concepts': selected,
        'concept_count': len(concepts),
        'symbolic_support': formula_evidence(
            (row['body'] for index in displayed for row in concepts[index]['formula_roots']),
            report['provenance'], report['primitive_fact_definitions']),
    }
    if 'input_source' in report:
        evidence['input_source'] = report['input_source']
    return evidence
