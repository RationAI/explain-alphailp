"""Extract and replay primitive fact computations."""

import ast
import inspect
from textwrap import dedent

import torch
from torch.fx import symbolic_trace


def implementation_tree(function):
    """Extract executable statements from the installed implementation."""
    tree = ast.parse(dedent(inspect.getsource(function)))
    if ast.get_docstring(tree.body[0]) is not None:
        del tree.body[0].body[0]
    return tree


def function_code(function):
    return ast.unparse(implementation_tree(function))


def primitive_fact_definitions(predicates, background_tables, valuation_module, atoms, trace):
    from fol.logic import NeuralPredicate

    definitions = []
    for predicate in predicates:
        name = predicate.name
        argument_types = [dtype.name for dtype in predicate.dtypes]
        arguments = [f'{kind[0].upper()}{i}' for i, kind in enumerate(argument_types, 1)]
        definition = {'predicate': name, 'arity': predicate.arity, 'argument_types': argument_types,
                      'argument_domains': [list(map(str, valuation_module.lang.get_by_dtype(dtype)))
                                           for dtype in predicate.dtypes],
                      'notation': f"{name}({', '.join(arguments)})"}
        indexed_atoms = [(index, atom) for index, atom in enumerate(atoms) if atom.pred == predicate]
        if isinstance(predicate, NeuralPredicate) and name in valuation_module.vfs:
            evaluator = valuation_module.vfs[name]
            definition.update(source='neural', evaluator=type(evaluator).__name__,
                              code=function_code(evaluator.forward),
                              parameters={key: value.detach().cpu().tolist()
                                          for key, value in evaluator.state_dict().items()})
            try:
                graph = symbolic_trace(evaluator)
            except (RuntimeError, TypeError, NotImplementedError):
                definition['capture'] = 'source'
            else:
                with torch.no_grad():
                    for index, atom in indexed_atoms:
                        inputs = [valuation_module.ground_to_tensor(term, trace['Z'])
                                  for term in atom.terms]
                        expected = trace['V0'][:, index]
                        fitted = graph(*inputs).reshape_as(expected)
                        if not torch.allclose(fitted, expected, atol=1e-7, rtol=1e-6):
                            raise ValueError(f'Primitive fact replay differs for {atom}')
                definition.update(capture='fx', graph=graph.code, replayed_facts=len(indexed_atoms))
        elif predicate in background_tables:
            definition.update(
                source='background', true_tuples=sorted(background_tables[predicate]),
                initial_values=[{'arguments': list(map(str, atom.terms)),
                                 'value': float(trace['V0'][0, index])}
                                for index, atom in indexed_atoms],
            )
        else:
            definition['source'] = 'unresolved'
        definitions.append(definition)
    return definitions


def primitive_input_bindings(valuation_module, detector_preprocessor, objects):
    preprocessing = implementation_tree(detector_preprocessor.forward)
    owner = preprocessing.body[0].args.args[0].arg
    reads = {node.attr for node in ast.walk(preprocessing)
             if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
             and node.value.id == owner and isinstance(node.ctx, ast.Load)}
    state = {}
    for name in sorted(reads):
        value = getattr(detector_preprocessor, name)
        if torch.is_tensor(value):
            state[name] = value.detach().cpu().tolist()
        elif isinstance(value, (str, int, float, bool, type(None))):
            state[name] = value
    return {
        'code': function_code(valuation_module.ground_to_tensor),
        'attribute_encodings': {str(term): encoding.tolist()
                                for term, encoding in valuation_module.attrs.items()},
        'object_slots': {name: object_['slot'] for name, object_ in objects.items()},
        'detector_vector': {
            'code': ast.unparse(preprocessing), 'state': state,
        },
    }
