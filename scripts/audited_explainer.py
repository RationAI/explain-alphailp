#!/usr/bin/env python3
"""Plan, write, audit, and render exact accepted sentences from an evidence packet."""

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

from llm_api import complete, load_key_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from explanation_kit.orchestrator import explain, preflight, schema

PROMPTS = ROOT / 'explanation_kit/prompts'
PROMPT_NAMES = ('00_shared_system.txt', '01_plan_system.txt', '02_write_system.txt', '03_audit_system.txt')


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def render_report(folder, packet, result, image_path=None):
    lines = ['# Model decision report', '']
    if image_path:
        name = 'image' + image_path.suffix.lower()
        shutil.copy2(image_path, folder / name)
        lines += [f'![Input image]({name})', '']
    if result['status'] == 'blocked':
        lines += ['## Validation failure', '', result['text'], '']
    else:
        d = packet['decision']
        decimals = packet['presentation'].get('score_decimals', 5)
        comparison = '>' if d['comparator'] == 'gt' else '>='
        lines += ['## Decision', '', f'**{d["label"].upper()}**', '',
                  f'Model score: `{d["score"]:.{decimals}f}`. '
                  f'Positive when score `{comparison} {d["threshold"]:g}`.', '',
                  '## Summary', '', result['text'], '']
        fidelity = result.get('fidelity')
        if fidelity:
            labels = {'accepted_by_llm_audit': 'ACCEPTED BY LLM AUDIT',
                      'needs_revision': 'NEEDS REVISION',
                      'audit_unavailable': 'AUDIT UNAVAILABLE'}
            lines += ['## Fidelity', '', f'**{labels.get(fidelity["status"], fidelity["status"].upper())}**', '',
                      fidelity['note'], '']
            if fidelity['findings']:
                lines += ['Audit findings:', '']
                lines += ['- ' + finding.replace('\n', ' ') for finding in fidelity['findings']]
                lines.append('')
    lines += ['---', '', f'Explanation status: **{result["status"]}**. '
              'Evidence and stage outputs are saved beside this report.', '']
    if result.get('fallback_reason'):
        lines += ['Fallback reason: ' + result['fallback_reason'], '']
        # Keep diagnostics separate from the explanation; these are stage
        # findings, not accepted claims about the model's decision.
        if result.get('issues'):
            lines += ['Stage-reported issues (not an accepted explanation):', '']
            lines += ['- ' + issue.replace('\n', ' ') for issue in result['issues']]
            lines.append('')
    (folder / 'report.md').write_text('\n'.join(lines), encoding='utf-8')


def print_terminal_result(result, report_path):
    print(f'{result["status"]}: {report_path}')
    print()
    print('Summary:')
    print(result['text'])
    fidelity = result.get('fidelity')
    if fidelity:
        labels = {'accepted_by_llm_audit': 'accepted by LLM audit',
                  'needs_revision': 'needs revision according to LLM audit',
                  'audit_unavailable': 'LLM audit unavailable'}
        print()
        print('Fidelity: ' + labels.get(fidelity['status'], fidelity['status']))
        print('(Self-reported LLM audit; not a guarantee of faithfulness.)')
        for finding in fidelity['findings']:
            print('- ' + finding.replace('\n', ' '))


def run_pipeline(packet, cli, folder, image_path=None):
    audit_policy = getattr(cli, 'audit_policy', 'flagged')
    packet = deepcopy(packet)
    packet['presentation']['detail_level'] = cli.summary_level
    packet['presentation']['score_decimals'] = 5
    folder.mkdir(parents=True, exist_ok=False)
    validation_error = None
    try:
        preflight(packet)
    except Exception as error:
        validation_error = error
    try:
        save(folder / 'evidence.json', packet)
    except ValueError:
        # Nonfinite values are invalid JSON and must not prevent a failure report.
        save(folder / 'invalid-evidence.json', {'error': 'Evidence contains nonfinite values.'})
    prompt_dir = folder / 'prompts'
    prompt_dir.mkdir()
    for name in PROMPT_NAMES:
        text = (cli.prompt_dir / name).read_text(encoding='utf-8')
        if not text.strip():
            raise ValueError('Empty prompt: ' + name)
        (prompt_dir / name).write_text(text, encoding='utf-8')
    hashes = {name: hashlib.sha256((prompt_dir / name).read_bytes()).hexdigest() for name in PROMPT_NAMES}
    manifest = {'model': cli.model, 'provider': cli.provider, 'base_url': cli.base_url,
                'max_output_tokens': cli.max_output_tokens, 'max_repairs': 1,
                'summary_level': cli.summary_level, 'score_decimals': 5,
                'audit_policy': audit_policy,
                'packet_sha256': hashlib.sha256(json.dumps(packet, sort_keys=True).encode()).hexdigest(),
                'prompt_sha256': hashes, 'mode': 'api' if cli.run else 'dry-run',
                'schema_sha256': {name: hashlib.sha256(json.dumps(schema(name), sort_keys=True).encode()).hexdigest()
                                  for name in ('evidence', 'plan', 'draft', 'audit')}}
    save(folder / 'manifest.json', manifest)
    if validation_error is not None:
        result = {'status': 'blocked', 'text': 'The decision record failed validation; no explanation was generated.',
                  'validation_detail': str(validation_error), 'artifacts': []}
    else:
        if not cli.run:
            result = {'status': 'exported', 'text': 'Evidence validated. LLM explanation has not been requested.', 'artifacts': []}
        else:
            call_number = 0

            def llm(system, payload, response_schema):
                nonlocal call_number
                call_number += 1
                stage = response_schema['$id'].rsplit('/', 1)[-1].split('.')[0]
                prefix = f'{call_number:02d}-{stage}'
                effective_schema = deepcopy(response_schema)
                if stage == 'draft' and cli.summary_level == 'simple':
                    effective_schema['properties']['sentences']['maxItems'] = 3
                elif stage == 'draft' and cli.summary_level == 'standard':
                    effective_schema['properties']['sentences']['maxItems'] = 5
                schema_prompt = ('' if cli.provider == 'openai' else
                                 '\n\nRequired JSON Schema:\n' + json.dumps(effective_schema))
                messages = [{'role': 'system', 'content': system + schema_prompt},
                            {'role': 'user', 'content': json.dumps(payload, allow_nan=False)}]
                save(folder / (prefix + '-request.json'), messages)
                save(folder / (prefix + '-schema.json'), effective_schema)
                value, raw = complete(cli, messages, effective_schema)
                save(folder / (prefix + '-response.json'), raw)
                save(folder / (prefix + '.json'), value)
                return value

            try:
                if cli.api_key_file and not os.environ.get(cli.api_key_env):
                    load_key_file(cli.api_key_file, cli.api_key_env)
            except (OSError, SystemExit):
                def llm(system, payload, response_schema):
                    raise RuntimeError('API key could not be loaded')
            result = explain(packet, llm, max_repairs=1, prompt_dir=prompt_dir,
                             allow_flagged=audit_policy == 'flagged')
    save(folder / 'result.json', result)
    # No additional model call, rewriting, or stripping of accepted sentences.
    (folder / 'summary.txt').write_text(result['text'], encoding='utf-8')
    render_report(folder, packet, result, image_path)
    return result


def add_api_args(parser):
    parser.add_argument('--prompt-dir', type=Path, default=PROMPTS)
    keys = parser.add_mutually_exclusive_group()
    keys.add_argument('--api-key-file', type=Path, default=argparse.SUPPRESS)
    keys.add_argument('--no-api-key-file', dest='api_key_file', action='store_const', const=None,
                      default=argparse.SUPPRESS, help='Use only the key environment variable, or a keyless local endpoint')
    parser.add_argument('--provider', choices=['openai', 'compatible'], default='openai')
    parser.add_argument('--model', default='gpt-6-luna')
    parser.add_argument('--base-url')
    parser.add_argument('--api-key-env')
    parser.add_argument('--max-output-tokens', type=int, default=8000)
    parser.add_argument('--summary-level', choices=['simple', 'standard', 'technical'],
                        default='simple', help='Reader-facing summary detail (default: simple)')
    parser.add_argument('--audit-policy', choices=['flagged', 'strict'], default='flagged',
                        help='Show audit-rejected drafts with findings, or replace them with fallback text')


def configure_api(args):
    if not hasattr(args, 'api_key_file'):
        args.api_key_file = ROOT / 'api' if args.provider == 'openai' else None
    args.base_url = args.base_url or ('https://api.openai.com/v1' if args.provider == 'openai' else 'http://localhost:11434/v1')
    args.api_key_env = args.api_key_env or ('OPENAI_API_KEY' if args.provider == 'openai' else 'LLM_API_KEY')
    if args.max_output_tokens < 1:
        raise ValueError('max-output-tokens must be positive')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('packet', type=Path)
    parser.add_argument('--image', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run', action='store_true')
    add_api_args(parser)
    args = parser.parse_args()
    configure_api(args)
    result = run_pipeline(json.loads(args.packet.read_text()), args, args.output, args.image)
    print_terminal_result(result, args.output / 'report.md')
    if result['status'] == 'blocked':
        raise SystemExit(2)


if __name__ == '__main__':
    main()
