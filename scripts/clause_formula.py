"""Finite symbolic support and grounded witnesses for an AlphaILP execution."""

from collections import defaultdict
from functools import lru_cache
from itertools import groupby

from alphailp_execution import grounding_bindings


def admissible_rows(rows, body_length):
    """Require ordinary atoms in the clause body and true padding after it."""
    return (rows[:, :body_length] > 1).all(dim=-1) & (rows[:, body_length:] == 1).all(dim=-1)


class ClauseProvenance:
    def __init__(self, atoms, candidate_rules, background_rules, fixed_facts, trace):
        from fol.logic import NeuralPredicate

        self.atoms = atoms
        self.trace = trace
        self.rules = tuple(candidate_rules) + tuple(background_rules)
        self.candidate_count = len(candidate_rules)
        self.tables = defaultdict(set)
        for fact in fixed_facts:
            self.tables[fact.pred].add(tuple(map(str, fact.terms)))
        fixed = set(fixed_facts)
        self.initial_sources = {
            index: ('neural' if isinstance(atom.pred, NeuralPredicate) else 'background')
            for index, atom in enumerate(atoms)
            if index > 1 and (isinstance(atom.pred, NeuralPredicate) or atom in fixed)
        }
        self.indices = tuple(trace['I'])
        if trace['I_bk'] is not None:
            self.indices += tuple(trace['I_bk'])
        self.nodes = {}
        self.reached_initial_atoms = set()

    @lru_cache(maxsize=None)
    def rows(self, clause_index, head):
        if head <= 1:
            return ()
        body_length = len(self.rules[clause_index].body)
        indices = self.indices[clause_index][head]
        return tuple(admissible_rows(indices, body_length).nonzero().flatten().tolist())

    def body(self, clause_index, head, row):
        length = len(self.rules[clause_index].body)
        return tuple(self.indices[clause_index][head, row, :length].tolist())

    @lru_cache(maxsize=None)
    def applications(self, head):
        return tuple((j, r, self.body(j, head, r))
                     for j in range(len(self.rules)) for r in self.rows(j, head))

    def record(self, clause_index, head, row, time):
        return {
            'program': 'candidate' if clause_index < self.candidate_count else 'background',
            'clause_index': clause_index,
            'clause': str(self.rules[clause_index]),
            'head': str(self.atoms[head]), 'row': row, 'step': time,
        }

    def formula(self, clause_index, head, time):
        from fol.logic_ops import subs_list, unify

        clause = self.rules[clause_index]
        rows = self.rows(clause_index, head)
        if not rows:
            return '⊥', []
        matches, bindings = unify([clause.head, self.atoms[head]])
        if not matches:
            raise ValueError(f'Eligible rows for clause {clause_index} have a mismatched head')
        roots = [{'row': r, 'body': [self.node(a, time) for a in self.body(clause_index, head, r)]}
                 for r in rows]
        body = subs_list(clause, bindings).body
        variables = {str(term): dtype.name for atom in body
                     for term, dtype in zip(atom.terms, atom.pred.dtypes) if term.is_var()}
        conditions = [f'P[{time}]({atom})' for atom in body]
        if len(variables) > 1:
            conditions.insert(0, f"distinct({', '.join(variables)})")
        if variables:
            declarations = [
                f"({', '.join(name for name, _ in members)} : {dtype})"
                for dtype, members in groupby(variables.items(), key=lambda item: item[1])
            ]
            return (f"∃ {', '.join(declarations)} over eligible groundings\n  "
                    + '\n∧ '.join(conditions)), roots
        return '\n∧ '.join(conditions), roots

    def node(self, atom, time):
        key = f'{atom}:{time}'
        if key in self.nodes:
            return key
        node = {'atom': str(self.atoms[atom]), 'time': time}
        if time == 0:
            if atom in self.initial_sources:
                node['source'] = self.initial_sources[atom]
                self.reached_initial_atoms.add(atom)
            else:
                node['source'] = 'true' if atom == 1 else 'false'
        else:
            node['persistence'] = self.node(atom, time - 1)
            node['applications'] = [
                {**self.record(j, atom, r, time - 1),
                 'body': [self.node(child, time - 1) for child in body]}
                for j, r, body in self.applications(atom)
            ]
        self.nodes[key] = node
        return key

    @lru_cache(maxsize=None)
    def witness(self, atom, time):
        if time == 0:
            score = float(self.trace['V0'][0, atom])
            if atom in self.initial_sources and score > 0:
                return {'kind': 'leaf', 'atom': str(self.atoms[atom]), 'atom_index': atom, 'time': 0,
                        'facts': [{'fact': str(self.atoms[atom]), 'value': score,
                                   'source': self.initial_sources[atom]}]}
            return None

        step = self.trace['steps'][time - 1]
        prior = self.witness(atom, time - 1)
        prior_score = float(step['V'][0, atom])
        events = step['learned'] + step['background']
        options = sorted(self.applications(atom), key=lambda entry: (
            -float(events[entry[0]]['inputs'][0, atom, entry[1]]),
            entry[2], entry[0], entry[1],
        ))
        for j, r, body in options:
            value = float(events[j]['inputs'][0, atom, r])
            if prior is not None and value <= prior_score:
                break
            children = [self.witness(child, time - 1) for child in body]
            if all(child is not None for child in children):
                return {'kind': 'rule', 'time': time, 'atom': str(self.atoms[atom]), 'atom_index': atom,
                        **self.record(j, atom, r, time - 1), 'body_product': value,
                        'bindings': grounding_bindings(self.rules[j], self.atoms[atom], body, self.atoms),
                        'children': children,
                        'facts': [fact for child in children for fact in child['facts']]}
        if prior is not None:
            return {'kind': 'persistence', 'atom': str(self.atoms[atom]), 'atom_index': atom, 'time': time,
                    'children': [prior], 'facts': prior['facts']}
        return None


def support_atoms(witness):
    """Return the leaves of a selected witness in its original body order."""
    if witness['kind'] == 'leaf':
        return [witness['atom']]
    return [atom for child in witness['children'] for atom in support_atoms(child)]
