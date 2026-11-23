"""Build a compact, explicitly partial view of a captured AlphaILP execution."""

import hashlib
import json

import torch


def build_packet(model, background_clauses, trace, dictionary, metadata,
                 threshold, top_rules=5, top_groundings=2):
    from fol.logic import NeuralPredicate
    from fol.logic_ops import subs_list, unify

    if top_rules < 1 or top_groundings < 1:
        raise ValueError('Selection limits must be positive')
    atoms, steps = model.atoms, trace['steps']
    target = next(i for i, a in enumerate(atoms) if str(a) == 'kp(img)')
    records = {}
    weights, raw = trace['weights'], trace['W']
    selected_rule_indices = {ci for ci in range(weights.shape[1])
                             if bool((weights[:, ci] >= 1.0 - 1e-6).any())}
    objects = {str(term): model.fc.lang.term_index(term)
               for term in model.fc.lang.get_by_dtype_name('object')}
    t_final = len(steps)
    valuations = [trace['V0']] + [s['update']['output'] for s in steps]
    score = float(trace['VT'][0, target])

    def add(rid, kind, data, step=None, head=None, slot=None, depends=(), static=False):
        records[rid] = {'id': rid, 'kind': kind,
                        'scope': {'target_atom': head, 'step': step, 'slot': slot},
                        'evaluation_context': 'static' if static else 'actual_forward',
                        'depends_on': list(depends), 'data': data}
        return rid

    def predicate(atom):
        name = atom.pred.name
        rid = 'predicate:' + name
        if rid not in records:
            if name not in dictionary:
                raise ValueError('Missing supplied predicate definition: ' + name)
            definition = dictionary[name]
            if len(definition['argument_roles']) != len(atom.terms):
                raise ValueError('Predicate dictionary arity mismatch: ' + name)
            add(rid, 'predicate', dict(name=name, **definition), static=True)
        return rid

    def rule(kind, ci):
        rid = f'rule:{kind}:{ci}'
        clauses = model.clauses if kind == 'learned' else background_clauses
        clause = clauses[ci]
        if rid not in records:
            pids = sorted({predicate(a) for a in [clause.head] + clause.body})
            add(rid, 'rule', {
                'active': True,
                'role': ('selected' if kind == 'learned' and ci in selected_rule_indices else
                         'candidate' if kind == 'learned' else 'background'),
                'head': str(clause.head), 'body': [str(a) for a in clause.body],
                'meaning': ('Active weighted clause, not an extracted argmax program. ' if kind == 'learned'
                            else 'Fixed background clause. ') +
                           'All body conditions under one assignment support the head.',
                'predicate_ids': pids,
                'constraints': ['After head unification, remaining body variables are assigned '
                                'distinct constants of their type by permutations. This does not '
                                'impose additional distinctness on variables already bound by the head.'],
                'slot_weights': ([{'slot': m, 'raw_logit': float(raw[m, ci]),
                                   'normalized_weight': float(weights[m, ci])}
                                  for m in range(len(weights))] if kind == 'learned' else []),
            }, depends=pids, static=True)
        return rid

    def aggregation(rid, op, inputs, value, t, j, parameters, slot=None):
        return add(rid, 'aggregation', {'operation': op, 'input_ids': inputs,
                                      'output_value': float(value), 'parameters': parameters},
                   step=t, head=str(atoms[j]), slot=slot, depends=inputs)

    def sor_parameters(event, **extra):
        return dict(gamma=event['gamma'], reduction_axis=event['axis'],
                    normalization_denominator=event['denominator'],
                    normalization_scope='All output entries of the original tensor call, including batch.',
                    original_input_shape=list(event['inputs'].shape), **extra)

    def grounding_bindings(clause, j, row):
        ok, theta = unify([clause.head, atoms[j]])
        if not ok:
            raise ValueError('Grounding head does not match')
        grounded_head_clause = subs_list(clause, theta)
        bindings = {str(var): str(const) for var, const in theta}
        existential = set()
        for body_atom, ai in zip(grounded_head_clause.body, row):
            actual = atoms[ai]
            if body_atom.pred != actual.pred:
                raise ValueError('Grounding predicate mismatch')
            for variable, constant in zip(body_atom.terms, actual.terms):
                if variable.is_var():
                    key, value = str(variable), str(constant)
                    if key in bindings and bindings[key] != value:
                        raise ValueError('Inconsistent grounding assignment')
                    bindings[key] = value
                    existential.add(key)
                elif variable != constant:
                    raise ValueError('Grounding constant mismatch')
        if len({bindings[k] for k in existential}) != len(existential):
            raise ValueError('Grounding violates permutation constraint')
        return bindings

    def clause_output(kind, ci, t, j):
        rid = f'clause:{kind}:{ci}:{t}:{j}'
        if rid in records:
            return rid
        step = steps[t]
        event = step[kind][ci]
        indices = trace['I' if kind == 'learned' else 'I_bk'][ci, j]
        valid = [s for s, row in enumerate(indices) if bool((row != 0).all())]
        ordered = sorted(valid, key=lambda s: (-float(event['inputs'][0, j, s]),
                                              tuple(indices[s].tolist())))[:top_groundings]
        inputs = []
        clause = (model.clauses if kind == 'learned' else background_clauses)[ci]
        rule_id = rule(kind, ci)
        for s in ordered:
            row = indices[s].tolist()
            # True padding has an evolving valuation too: keep it in the product.
            body_ids = [fact(t, ai) for ai in row]
            gid = f'grounding:{kind}:{ci}:{t}:{j}:{s}'
            add(gid, 'grounding', {'rule_id': rule_id,
                                   'bindings': grounding_bindings(clause, j, row),
                                   'body_fact_ids': body_ids,
                                   'body_product': float(event['inputs'][0, j, s])},
                step=t, head=str(atoms[j]), depends=[rule_id] + body_ids)
            inputs.append(gid)
        return aggregation(rid, 'softor', inputs, event['output'][0, j], t, j,
                           sor_parameters(event, input_scope='Selected groundings only; output uses every padded tensor slot.',
                                          valid_groundings=len(valid), shown_groundings=len(ordered),
                                          padded_slots=len(indices), rule_id=rule_id))

    def derive(t, j):
        """Record the actual update of a requested fact, including carry and baselines."""
        s = steps[t]
        eligible = [ci for ci, indices in enumerate(trace['I'])
                    if bool((indices[j] != 0).all(dim=-1).any())]
        selected = sorted(eligible, key=lambda ci: (
            -float((weights[:, ci] * s['learned'][ci]['output'][0, j]).max()), ci))[:top_rules]
        selected_q = [clause_output('learned', ci, t, j) for ci in selected]
        slot_ids = []
        for m in range(len(weights)):
            shown_terms = [float(weights[m, ci] * s['learned'][ci]['output'][0, j]) for ci in selected]
            slot_ids.append(aggregation(f'slot:{m}:{t}:{j}', 'weighted_sum', selected_q,
                                       s['slots']['inputs'][m, 0, j], t, j,
                                       {'normalized_weights': [float(weights[m, ci]) for ci in selected],
                                        'weighted_terms': shown_terms,
                                        'omitted_terms_sum': float(s['slots']['inputs'][m, 0, j]) - sum(shown_terms),
                                        'total_clauses': len(model.clauses),
                                        'input_scope': 'Selected clauses only; output includes all active weighted clauses.'}, m))
        learned = aggregation(f'learned:{t}:{j}', 'softor', slot_ids, s['slots']['output'][0, j], t, j,
                              sor_parameters(s['slots']))
        inputs = [fact(t, j), learned]
        if trace['I_bk'] is not None:
            bk_eligible = [ci for ci, indices in enumerate(trace['I_bk'])
                           if bool((indices[j] != 0).all(dim=-1).any())]
            bq = [clause_output('background', ci, t, j) for ci in bk_eligible]
            bk = s['background_or']
            inputs.append(aggregation(f'background:{t}:{j}', 'softor', bq, bk['output'][0, j], t, j,
                                      sor_parameters(bk, input_scope='Matching background clauses shown; output also includes unmatched-clause numerical baselines.',
                                                     total_clauses=len(background_clauses))))
        return aggregation(f'update:{t}:{j}', 'softor', inputs, s['update']['output'][0, j], t, j,
                           sor_parameters(s['update'], sources='Previous valuation, learned clauses, and background clauses when present.'))

    def fact(t, j):
        rid = f'fact:{t}:{j}'
        if rid in records:
            return rid
        atom = atoms[j]
        if j < 2:
            source = 'placeholder'
        elif type(atom.pred) == NeuralPredicate:
            source = 'perception' if atom.pred.name in ('color', 'shape', 'in') else 'predicate_evaluation'
        elif atom in model.bk:
            source = 'background'
        else:
            source = 'rule_derived' if t else 'initial_default'
        # Insert before traversing dependencies; temporal edges always decrease t.
        add(rid, 'fact', {'atom': str(atom), 'predicate_id': predicate(atom),
                          'source': source, 'value': float(valuations[t][0, j]),
                          'object_ids': ['object:' + str(v) for v in atom.terms if str(v) in objects]},
            step=t, head=str(atom))
        if t:
            records[rid]['depends_on'] = [derive(t - 1, j)]
        return rid

    # Object descriptions come only from model scores; include every attribute,
    # with no threshold-based claim of absence. Coordinates are normalized xyxy.
    for name, slot in objects.items():
        z = trace['Z'][0, slot]
        attr_indices = [j for j, a in enumerate(atoms)
                        if a.pred.name in ('color', 'shape', 'in') and str(a.terms[0]) == name]
        attrs = [fact(0, j) for j in attr_indices]
        colors = [(float(valuations[0][0, j]), str(atoms[j].terms[1])) for j in attr_indices
                  if atoms[j].pred.name == 'color']
        shapes = [(float(valuations[0][0, j]), str(atoms[j].terms[1])) for j in attr_indices
                  if atoms[j].pred.name == 'shape']
        padding = bool((z == 0).all())
        description = f'{name}: padded object slot.' if padding else (
            f'{name}: highest recorded color score {max(colors)[1]} ({max(colors)[0]:.6g}); '
            f'highest recorded shape score {max(shapes)[1]} ({max(shapes)[0]:.6g}); '
            f'objectness {float(z[-1]):.6g}. Bounding box uses normalized x1,y1,x2,y2.')
        add('object:' + name, 'object', {'description': description, 'attribute_fact_ids': attrs,
                                       'bbox': z[:4].tolist(), 'is_padding': padding}, depends=attrs)

    # Record all active clauses, including those not selected for detailed matches.
    for ci in range(len(model.clauses)):
        rule('learned', ci)
    for ci in range(len(background_clauses)):
        rule('background', ci)
    final_fact = fact(t_final, target)
    aggregation('readout', 'readout', [final_fact], score, t_final, target, {})
    shown = sum(r['kind'] == 'grounding' for r in records.values())
    total = t_final * sum(int((indices != 0).all(dim=-1).sum())
                          for tensor in (trace['I'], trace['I_bk']) if tensor is not None
                          for indices in tensor)
    add('coverage', 'coverage', {
        'complete': False, 'domain': 'Valid encoded groundings over all heads, clauses and inference steps in this detected-object domain.',
        'selection_method': f'Backward trace from final target; up to {top_rules} learned clauses per head/step ranked by largest slot-weighted clause output; up to {top_groundings} assignments per clause/head/step ranked by body product. Ties use stable indices or body atoms. All active rule definitions and all object attributes included.',
        'shown_groundings': shown, 'total_groundings': total,
        'omitted_scope': 'Unselected groundings, nonselected clause outputs, unrelated atom valuations, and padded/unknown-atom tensor rows are omitted from this packet. All numerical tensors are retained in full-trace.pt. Selected arithmetic terms are not causal attributions. Coverage does not establish complete visual detection.',
    }, static=True)
    run_id = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode() +
                            repr((score, threshold)).encode()).hexdigest()[:24]
    return {'schema_version': '1.0', 'run': {'id': run_id, 'model_ref': metadata['checkpoint_sha256'],
            'image_ref': metadata['image_sha256'], 'origin': 'recorded_run', 'predictor_mode': 'weighted',
            'inference_steps': t_final, 'numerical_trace_verified': trace['numerical_trace_verified']},
            'presentation': {'language': 'English', 'audience': 'Nontechnical reader',
                             'detail_level': 'simple', 'score_decimals': 5},
            'decision': {'id': 'decision', 'target_atom': str(atoms[target]),
                         'positive_meaning': 'positive class of the trained ' + metadata['dataset'] + ' classifier',
                         'score': score, 'threshold': threshold, 'comparator': 'gt',
                         'label': 'positive' if score > threshold else 'negative'},
            'coverage_id': 'coverage', 'records': list(records.values())}
