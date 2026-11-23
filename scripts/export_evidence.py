#!/usr/bin/env python3
"""Export the actual weighted AlphaILP execution and its validated evidence packet."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import subprocess
from types import SimpleNamespace

import torch

from capture_inference import capture_forward
from evidence_packet import build_packet

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from explanation_kit.orchestrator import preflight


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('image', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--predicate-file', type=Path, default=ROOT / 'explanation_kit/predicates.json')
    parser.add_argument('--threshold', type=float)
    parser.add_argument('--top-rules', type=int, default=5)
    parser.add_argument('--top-groundings', type=int, default=2)
    args = parser.parse_args()
    checkpoint_path, image_path, output = args.checkpoint.resolve(), args.image.resolve(), args.output.resolve()
    if args.top_rules < 1 or args.top_groundings < 1:
        parser.error('Selection limits must be positive')
    dictionary = json.loads(args.predicate_file.read_text())
    output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(ROOT / 'alphailp/src'))
    os.chdir(ROOT / 'alphailp')
    from data_kandinsky import load_image_yolo
    from logic_utils import get_lang
    from nsfr_utils import get_nsfr_model

    checkpoint = torch.load(str(checkpoint_path), map_location='cpu')
    config = dict(checkpoint['args'])
    config.update(no_cuda=True, device='cpu', batch_size=1, num_workers=0)
    model_args = SimpleNamespace(**config)
    if model_args.dataset_type != 'kandinsky':
        raise ValueError('This exporter supports the Kandinsky perception interface only')
    lang, _, background_clauses, bk, atoms = get_lang(
        'src/lark/exp.lark', 'data/lang/', model_args.dataset_type, model_args.dataset)
    model = get_nsfr_model(model_args, lang, checkpoint['clauses'], atoms, bk,
                           background_clauses, torch.device('cpu'), train=True)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    tensor = torch.from_numpy(load_image_yolo(str(image_path), img_size=128)).float().div(255).unsqueeze(0)
    _, trace = capture_forward(model, tensor)
    metadata = {'checkpoint_sha256': hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
                'image_sha256': hashlib.sha256(image_path.read_bytes()).hexdigest(),
                'dataset': model_args.dataset,
                'checkpoint_alphailp_revision': checkpoint.get('alphailp_revision'),
                'alphailp_revision': subprocess.check_output(
                    ['git', '-C', str(ROOT / 'alphailp'), 'rev-parse', 'HEAD'], text=True).strip(),
                'image': str(image_path), 'checkpoint': str(checkpoint_path)}
    metadata['source_sha256'] = {name: hashlib.sha256((ROOT / 'alphailp/src' / name).read_bytes()).hexdigest()
                               for name in ('nsfr.py', 'infer.py', 'torch_utils.py', 'tensor_encoder.py',
                                            'facts_converter.py', 'percept.py', 'valuation.py', 'valuation_func.py')}
    trace['background_clauses'] = [str(c) for c in background_clauses]
    trace['metadata'] = metadata
    torch.save(trace, output / 'full-trace.pt')
    threshold = args.threshold if args.threshold is not None else checkpoint.get('decision_threshold', .33)
    packet = build_packet(model, background_clauses, trace, dictionary, metadata,
                          float(threshold), args.top_rules, args.top_groundings)
    save_json(output / 'evidence.json', packet)
    save_json(output / 'predicates.json', dictionary)
    save_json(output / 'source.json', dict(metadata, full_trace_sha256=hashlib.sha256(
        (output / 'full-trace.pt').read_bytes()).hexdigest()))
    preflight(packet)
    print(f'Validated {len(packet["records"])} evidence records; score {packet["decision"]["score"]:.9f}')


if __name__ == '__main__':
    main()
