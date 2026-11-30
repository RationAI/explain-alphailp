"""Controlled TwoPairs fixtures executed by the upstream AlphaILP reasoner."""

from itertools import combinations, product
import os
from pathlib import Path
import sys

import torch
from torch import nn

from alphailp_execution import ROOT, kandinsky_objects
from capture_inference import capture_forward
from create_twopairs_oracle import EXACT_RULE
from explain_clauses import build_explanation


FIXTURES = ROOT / 'examples/twopairs-diagnostics'
INPUT_SOURCE = 'Exact scene annotations passed through the AlphaILP fact converter'
MODELS = {
    'M0': ('Disjoint pairs', EXACT_RULE),
    'M1': ('Missing color condition', EXACT_RULE.replace('diff_color_pair(O2,O4),', '')),
    'M2': ('Independent pair conditions', 'kp(X):-pair_a(X),pair_b(X).'),
    'M3': ('Blue-only restriction', EXACT_RULE.replace(':-', ':-color(O1,blue),')),
    'M4': ('Red-object shortcut', 'kp(X):-color(O,red),in(O,X).'),
}
COMPONENTS = (
    'pair_a(X):-in(A,X),in(B,X),same_shape_pair(A,B),same_color_pair(A,B).',
    'pair_b(X):-in(A,X),in(B,X),same_shape_pair(A,B),diff_color_pair(A,B).',
)
# Frozen before running the reasoner, independently supplied with the scenes.
EXPECTED = dict(zip(
    ('I1', 'I2', 'I3', 'I4', 'I5', 'I6', 'I7'),
    ('11111', '01001', '00001', '00101', '11101', '11110', '11101'),
))
INTERVENTIONS = (
    ('I2', 'I1', 'Recolor the second red circle yellow', ('M0', 'M2', 'M3')),
    ('I4', 'I7', 'Change the fourth object from a square to a circle', ('M0', 'M1')),
    ('I1', 'I5', 'Exchange every blue and red object', ('M3',)),
    ('I1', 'I6', 'Recolor the first red circle blue', ('M4',)),
    ('I1', 'I3', 'Recolor the fourth blue square yellow', ('M0', 'M1', 'M2', 'M3')),
)
THRESHOLD = 0.5
STEPS = 3


def reference(scene):
    """Enumerate the task witnesses with exact scene facts."""
    objects = dict(zip((f'obj{i}' for i in range(len(scene['objects']))), scene['objects']))
    same_shape = [p for p in combinations(objects, 2) if objects[p[0]]['shape'] == objects[p[1]]['shape']]
    mono = [p for p in same_shape if objects[p[0]]['color'] == objects[p[1]]['color']]
    mixed = [p for p in same_shape if p not in mono]
    joint = [(a, b) for a, b in product(mono, mixed) if set(a).isdisjoint(b)]
    relaxed = [(a, b) for a, b in product(mono, same_shape) if set(a).isdisjoint(b)]
    decisions = dict(zip(MODELS, (bool(joint), bool(relaxed), bool(mono and mixed),
                                any(objects[a[0]]['color'] == 'blue' for a, _ in joint),
                                any(obj['color'] == 'red' for obj in objects.values()))))
    return {'objects': objects, 'mono': mono, 'mixed': mixed, 'joint': joint, 'decisions': decisions}


class ScenePerception(nn.Module):
    """Supply exact annotated boxes and classes through AlphaILP's own preprocessor."""

    def __init__(self, preprocess, slots):
        super().__init__()
        self.preprocess = preprocess
        self.e = slots
        self.d = 11

    def forward(self, rows):
        return self.preprocess(rows)

    def scene_rows(self, scene):
        rows = torch.zeros((1, self.e, 6))
        if len(scene['objects']) > self.e:
            raise ValueError('Scene has more objects than the reasoner has slots')
        scale = torch.tensor([scene['width'], scene['height']] * 2)
        for i, obj in enumerate(scene['objects']):
            rows[0, i, :4] = torch.tensor(obj['bbox_xyxy']) / scale * self.preprocess.img_size
            rows[0, i, 4] = 1
            rows[0, i, 5] = self.preprocess.classes.index(f"{obj['color']} {obj['shape']}")
        return rows


def create_reasoner(model_id):
    upstream = ROOT / 'alphailp'
    if str(upstream / 'src') not in sys.path:
        sys.path.insert(0, str(upstream / 'src'))
    previous = Path.cwd()
    try:
        os.chdir(upstream)
        from facts_converter import FactsConverter
        from fol.data_utils import DataUtils
        from fol.logic import Predicate
        from fol.language import DataType
        from infer import InferModule
        from logic_utils import generate_atoms, get_lang
        from nsfr import NSFReasoner
        from percept import YOLOPreprocess
        from tensor_encoder import TensorEncoder
        from valuation import YOLOValuationModule

        grammar, base = 'src/lark/exp.lark', 'data/lang/'
        lang, _, background, fixed, atoms = get_lang(grammar, base, 'kandinsky', 'twopairs')
        parser = DataUtils(grammar, base, 'kandinsky', 'twopairs')
        if model_id == 'M2':
            for name in ('pair_a', 'pair_b'):
                lang.preds.append(Predicate(name, 1, [DataType('image')]))
            atoms = generate_atoms(lang)
            background += [parser.parse_clause(rule, lang) for rule in COMPONENTS]
        rules = (MODELS[model_id][1],) if model_id != 'weights' else (EXACT_RULE, MODELS['M4'][1])
        clauses = [parser.parse_clause(rule, lang) for rule in rules]
        device = torch.device('cpu')
        perception = ScenePerception(YOLOPreprocess(device), len(lang.get_by_dtype_name('object')))
        valuation = YOLOValuationModule(lang, device, 'twopairs')
        facts = FactsConverter(lang, perception, valuation, device)
        candidate = TensorEncoder(lang, atoms, clauses, device)
        # The encoder writes ground bodies to row zero even when no variable remains.
        candidate.S = max(1, candidate.S)
        fixed_rules = TensorEncoder(lang, atoms, background, device)
        inference = InferModule(candidate.encode(), infer_step=STEPS, device=device,
                                m=1, train=False, I_bk=fixed_rules.encode())
        inference.W = (torch.tensor([[0.7, 0.3]]).log() if model_id == 'weights'
                       else torch.zeros((1, 1)))
        return NSFReasoner(perception, facts, inference, None, atoms, fixed, clauses).eval(), background
    finally:
        os.chdir(previous)


def run_case(model, scene):
    _, trace = capture_forward(model, model.pm.scene_rows(scene), capture_detector_rows=True)
    return trace


def export_case(model, background, trace, *, occurrence='final', top_k=None):
    return build_explanation(model, background, trace, THRESHOLD,
                             objects=kandinsky_objects(model, trace),
                             occurrence=occurrence, top_k=top_k)


def component_pair(report, predicate):
    assignment = report['concepts'][0]['assignment']
    requirement = next(c for c in assignment['conditions'] if c['fact'] == f'{predicate}(img)')
    witness = requirement['witness']
    while witness and witness['kind'] == 'persistence':
        witness = witness['children'][0]
    if witness and witness['kind'] == 'rule':
        return witness['bindings']['A'], witness['bindings']['B']
    return ()
