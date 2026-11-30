#!/usr/bin/env python3
"""Export the actual weighted AlphaILP execution and its validated evidence packet."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import subprocess

import torch

from alphailp_execution import load_execution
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
    parser.add_argument('--predictor-name', default='custom')
    parser.add_argument('--top-rules', type=int, default=5)
    parser.add_argument('--top-groundings', type=int, default=2)
    args = parser.parse_args()
    checkpoint_path, image_path, output = args.checkpoint.resolve(), args.image.resolve(), args.output.resolve()
    if args.top_rules < 1 or args.top_groundings < 1:
        parser.error('Selection limits must be positive')
    dictionary = json.loads(args.predicate_file.read_text())
    output.mkdir(parents=True, exist_ok=False)
    model, background_clauses, trace, checkpoint, threshold, _ = load_execution(
        checkpoint_path, image_path, args.threshold)
    metadata = {'checkpoint_sha256': hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
                'image_sha256': hashlib.sha256(image_path.read_bytes()).hexdigest(),
                'dataset': checkpoint['args']['dataset'],
                'predictor_name': args.predictor_name,
                'checkpoint_alphailp_revision': checkpoint.get('alphailp_revision'),
                'alphailp_revision': subprocess.check_output(
                    ['git', '-C', str(ROOT / 'alphailp'), 'rev-parse', 'HEAD'], text=True).strip(),
                'image': str(image_path), 'checkpoint': str(checkpoint_path)}
    metadata['checkpoint_kind'] = checkpoint.get('checkpoint_kind')
    metadata['model_origin'] = checkpoint.get('model_origin', 'learned')
    metadata['oracle'] = checkpoint.get('oracle')
    metadata['source_sha256'] = {name: hashlib.sha256((ROOT / 'alphailp/src' / name).read_bytes()).hexdigest()
                               for name in ('nsfr.py', 'infer.py', 'torch_utils.py', 'tensor_encoder.py',
                                            'facts_converter.py', 'percept.py', 'valuation.py', 'valuation_func.py')}
    trace['background_clauses'] = [str(c) for c in background_clauses]
    trace['metadata'] = metadata
    torch.save(trace, output / 'full-trace.pt')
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
