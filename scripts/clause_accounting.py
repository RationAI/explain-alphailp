"""Decompose the captured target score and each clause's row contributions."""

import math

import torch


def smooth_or_parts(inputs, event):
    log_weights = torch.log_softmax(inputs.double() / event['gamma'], dim=0)
    weights = log_weights.exp()
    denominator = event['denominator']
    smoothing = float(-(weights * log_weights).sum() * event['gamma'] / denominator)
    return weights / denominator, smoothing


def check_score(total, expected, label):
    if not math.isclose(total, float(expected), rel_tol=2e-6, abs_tol=1e-7):
        raise ValueError(f'{label} accounting does not reproduce the captured score')


def account_clauses(trace, target):
    """Use the actual normalizers and propagate each update to the final target."""
    weights = trace['weights'].double()
    steps = trace['steps']
    final = steps[-1]
    concepts = [{
        'clause_id': k,
        'clause_score': float(event['output'][0, target]),
        'occurrences': [],
    } for k, event in enumerate(final['learned'])]
    background = smoothing = 0.0
    initial = float(trace['V0'][0, target])
    carry = 1.0

    for t in reversed(range(len(steps))):
        step = steps[t]
        update = step['update']
        sources = update['inputs'][0, :, target]
        update_weights, update_smoothing = smooth_or_parts(sources, update)
        slot_event = step['slots']
        slot_weights, slot_smoothing = smooth_or_parts(slot_event['inputs'][:, 0, target], slot_event)
        learned = carry * float(update_weights[1])
        smoothing += carry * update_smoothing + learned * slot_smoothing
        if len(sources) == 3:
            background += carry * float(update_weights[2] * sources[2])

        clause_weights = learned * (slot_weights @ weights)
        for concept, event, coefficient in zip(concepts, step['learned'], clause_weights.tolist()):
            raw = event['inputs'][0, target]
            row_weights, row_smoothing = smooth_or_parts(raw, event)
            terms = (coefficient * row_weights * raw.double()).tolist()
            attribution = coefficient * float(event['output'][0, target])
            smoothing_in_clause = coefficient * row_smoothing
            check_score(math.fsum(terms) + smoothing_in_clause, attribution, 'Grounding')
            concept['occurrences'].append({
                'step': t,
                'coefficient': coefficient,
                'clause_score': float(event['output'][0, target]),
                'attribution': attribution,
                'clause_smoothing': smoothing_in_clause,
                'body_scores': raw.tolist(),
                'row_contributions': terms,
                'gamma': event['gamma'],
                'normalization_denominator': event['denominator'],
            })
        carry *= float(update_weights[0])

    for concept in concepts:
        concept['occurrences'].reverse()
        concept['attribution'] = math.fsum(event['attribution'] for event in concept['occurrences'])
        concept['clause_smoothing'] = math.fsum(event['clause_smoothing'] for event in concept['occurrences'])

    initial_contribution = carry * initial
    clause_sum = math.fsum(concept['attribution'] for concept in concepts)
    score = float(trace['VT'][0, target])
    check_score(math.fsum((clause_sum, background, smoothing, initial_contribution)), score, 'Prediction')
    return concepts, {
        'operator': 'cumulative_target_attribution',
        'prediction_score': score,
        'clause_sum': clause_sum,
        'background': background,
        'smoothing': smoothing,
        'initial_target': initial_contribution,
    }
