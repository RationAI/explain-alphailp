"""Run the pinned Kandinsky predictor and capture its actual inference."""

import os
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

from capture_inference import capture_forward


ROOT = Path(__file__).resolve().parents[1]


def load_execution(checkpoint_path, image_path, threshold=None, *, capture_detector_rows=False):
    """Load a trusted local checkpoint and run one CPU inference."""
    upstream = ROOT / 'alphailp'
    sys.path.insert(0, str(upstream / 'src'))
    previous = Path.cwd()
    try:
        os.chdir(upstream)
        from data_kandinsky import load_image_yolo
        from logic_utils import get_lang
        from nsfr_utils import get_nsfr_model

        checkpoint = torch.load(str(checkpoint_path), map_location='cpu')
        config = dict(checkpoint['args'])
        config.update(no_cuda=True, device='cpu', batch_size=1, num_workers=0)
        args = SimpleNamespace(**config)
        if args.dataset_type != 'kandinsky':
            raise ValueError('This tool supports the Kandinsky perception interface only')
        lang, _, background_clauses, bk, atoms = get_lang(
            'src/lark/exp.lark', 'data/lang/', args.dataset_type, args.dataset)
        model = get_nsfr_model(args, lang, checkpoint['clauses'], atoms, bk,
                               background_clauses, torch.device('cpu'), train=True)
        model.load_state_dict(checkpoint['state_dict'])
        model.eval()
        tensor = torch.from_numpy(load_image_yolo(str(image_path), img_size=128)).float().div(255).unsqueeze(0)
        _, trace = capture_forward(model, tensor, capture_detector_rows=capture_detector_rows)
    finally:
        os.chdir(previous)
    threshold = float(checkpoint.get('decision_threshold', .33) if threshold is None else threshold)
    return model, background_clauses, trace, checkpoint, threshold, tensor


def kandinsky_objects(model, trace):
    """Adapt post-NMS detector rows (xyxy, score, class ID) to object records."""
    language = model.fc.lang
    rows = trace['detector_rows'][0]
    size = model.pm.preprocess.img_size
    records = {}
    for term in language.get_by_dtype_name('object'):
        slot = language.term_index(term)
        row = rows[slot]
        x1, y1, x2, y2, score, class_id = row.tolist()
        x1, y1, x2, y2 = [coordinate / size for coordinate in (x1, y1, x2, y2)]
        padding = bool((row == 0).all())
        records[str(term)] = {
            'id': str(term), 'slot': slot, 'bbox_xyxy': [x1, y1, x2, y2],
            'center_xy': [(x1 + x2) / 2, (y1 + y2) / 2],
            'is_padding': padding, 'detection_score': score,
            'detector_class_id': None if padding else int(class_id),
        }
    return records


def grounding_bindings(clause, head, row, atoms):
    """Read the substitution from an encoded body row for a given head."""
    from fol.logic_ops import subs_list, unify

    ok, theta = unify([clause.head, head])
    if not ok:
        raise ValueError('Grounding head does not match')
    grounded_clause = subs_list(clause, theta)
    bindings = {str(var): str(const) for var, const in theta}
    existential = set()
    for body_atom, atom_index in zip(grounded_clause.body, row):
        actual = atoms[atom_index]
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
    if len({bindings[key] for key in existential}) != len(existential):
        raise ValueError('Grounding violates permutation constraint')
    return bindings
