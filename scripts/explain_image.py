#!/usr/bin/env python3
"""Explain one image using validated evidence and the plan/write/audit workflow."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from audited_explainer import (ROOT, add_api_args, configure_api,
                               print_terminal_result, run_pipeline)
from predictor_registry import custom_predictor, format_registry, resolve_predictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path, nargs='?')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--predictor', help='Named AlphaILP predictor from predictors.json')
    selection.add_argument('--checkpoint', type=Path, help='Use a checkpoint path directly')
    parser.add_argument('--list-predictors', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--predicate-file', type=Path, default=ROOT / 'explanation_kit/predicates.json')
    parser.add_argument('--top-rules', type=int, default=5)
    parser.add_argument('--top-groundings', type=int, default=2)
    parser.add_argument('--threshold', type=float)
    parser.add_argument('--dry-run', action='store_true',
                        help='Run inference and export prompts without calling the API')
    add_api_args(parser)
    args = parser.parse_args()
    if args.list_predictors:
        print(format_registry())
        return
    if args.image is None:
        parser.error('IMAGE is required unless --list-predictors is used')
    if args.output is None:
        parser.error('--output is required')
    if args.predictor is None and args.checkpoint is None:
        parser.error('choose --predictor NAME or --checkpoint PATH')
    try:
        predictor = (
            resolve_predictor(args.predictor)
            if args.predictor is not None else custom_predictor(args.checkpoint)
        )
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    args.checkpoint = predictor['checkpoint']
    args.predictor_name = predictor['name']
    configure_api(args)
    args.run = not args.dry_run
    if args.output.exists():
        parser.error('Output already exists; choose a new directory')
    for path in (args.checkpoint, args.image, args.predicate_file):
        if not path.is_file():
            parser.error(f'Missing input: {path}')
    with tempfile.TemporaryDirectory(prefix='alphailp-explanation-') as temporary:
        evidence_dir = Path(temporary) / 'export'
        infer = [sys.executable, str(ROOT / 'scripts/export_evidence.py'),
                 str(args.checkpoint.resolve()), str(args.image.resolve()),
                 '--predictor-name', args.predictor_name,
                 '--top-rules', str(args.top_rules), '--top-groundings', str(args.top_groundings),
                 '--predicate-file', str(args.predicate_file.resolve()), '--output', str(evidence_dir)]
        if args.threshold is not None:
            infer += ['--threshold', str(args.threshold)]
        completed = subprocess.run(infer)
        if completed.returncode:
            args.output.mkdir(parents=True, exist_ok=False)
            if evidence_dir.exists():
                shutil.copytree(evidence_dir, args.output, dirs_exist_ok=True)
            (args.output / 'report.md').write_text(
                '# Validation failure\n\nEvidence extraction or validation failed; no explanation was generated.\n')
            raise SystemExit(completed.returncode)
        packet = json.loads((evidence_dir / 'evidence.json').read_text())
        try:
            result = run_pipeline(packet, args, args.output, args.image)
        finally:
            if args.output.is_dir():
                for name in ('full-trace.pt', 'source.json', 'predicates.json'):
                    shutil.copy2(evidence_dir / name, args.output / name)
    print_terminal_result(result, args.output.resolve() / 'report.md', args.predictor_name)
    if result['status'] == 'blocked':
        raise SystemExit(2)


if __name__ == '__main__':
    main()
