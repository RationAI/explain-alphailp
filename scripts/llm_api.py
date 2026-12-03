"""Small JSON LLM API adapter used by the audited explanation pipeline."""

import argparse
import json
import os
from pathlib import Path
import shlex

import requests


def add_connection_args(parser):
    keys = parser.add_mutually_exclusive_group()
    keys.add_argument('--api-key-file', type=Path, default=argparse.SUPPRESS)
    keys.add_argument('--no-api-key-file', dest='api_key_file', action='store_const', const=None,
                      default=argparse.SUPPRESS, help='Use only the key environment variable, or a keyless local endpoint')
    parser.add_argument('--provider', choices=['openai', 'compatible'], default='openai')
    parser.add_argument('--model', default='gpt-6-luna')
    parser.add_argument('--seed', type=int, help='Decoding seed for compatible Chat Completions endpoints')
    parser.add_argument('--base-url')
    parser.add_argument('--api-key-env')
    parser.add_argument('--max-output-tokens', type=int, default=8000)


def configure_api(args):
    if not hasattr(args, 'api_key_file'):
        args.api_key_file = Path(__file__).resolve().parents[1] / 'api' if args.provider == 'openai' else None
    args.base_url = args.base_url or ('https://api.openai.com/v1' if args.provider == 'openai' else 'http://localhost:11434/v1')
    args.api_key_env = args.api_key_env or ('OPENAI_API_KEY' if args.provider == 'openai' else 'LLM_API_KEY')
    if getattr(args, 'seed', None) is not None and args.provider == 'openai':
        raise ValueError('--seed requires --provider compatible and a chat endpoint supporting seeded decoding')
    if args.max_output_tokens < 1:
        raise ValueError('max-output-tokens must be positive')


def complete(cli, messages, response_schema=None):
    key = os.environ.get(cli.api_key_env)
    headers = {'Content-Type': 'application/json'}
    if key:
        headers['Authorization'] = 'Bearer ' + key
    payload = {'model': cli.model, 'messages': messages, 'temperature': 0,
               'max_tokens': getattr(cli, 'max_output_tokens', 3000),
               'response_format': {'type': 'json_object'}}
    if getattr(cli, 'seed', None) is not None and cli.provider == 'compatible':
        payload['seed'] = cli.seed
    endpoint = '/chat/completions'
    if cli.provider == 'openai':
        output_format = {'type': 'json_object'}
        if response_schema is not None:
            constrained = {key: value for key, value in response_schema.items()
                           if key not in ('$schema', '$id')}
            output_format = {'type': 'json_schema', 'name': 'alphailp_stage',
                             'strict': True, 'schema': constrained}
        endpoint = '/responses'
        payload = {'model': cli.model, 'input': messages, 'store': False,
                   'reasoning': {'effort': 'low'},
                   'max_output_tokens': cli.max_output_tokens,
                   'text': {'format': output_format}}
    response = requests.post(cli.base_url.rstrip('/') + endpoint,
                             headers=headers, json=payload, timeout=120)
    if not response.ok:
        raise RuntimeError(f'LLM HTTP {response.status_code}; check model, API key, and quota')
    raw = response.json()
    if cli.provider == 'openai':
        if raw.get('status') != 'completed':
            raise ValueError('OpenAI response incomplete or failed; no explanation accepted')
        parts = [part for item in raw.get('output', []) if item.get('type') == 'message'
                 for part in item.get('content', [])]
        if any(part.get('type') == 'refusal' for part in parts):
            raise ValueError('OpenAI declined this request; no explanation accepted')
        content = ''.join(part['text'] for part in parts if part.get('type') == 'output_text')
        return json.loads(content), raw
    choice = raw['choices'][0]
    if choice.get('finish_reason') == 'length':
        raise ValueError('LLM response truncated; no explanation accepted')
    return json.loads(choice['message']['content']), raw


def load_key_file(path, env_name):
    secret = path.read_text(encoding='utf-8').strip()
    if secret.startswith('export '):
        secret = secret[7:].strip()
    if secret.startswith(env_name + '='):
        secret = secret.split('=', 1)[1].strip()
    try:
        parts = shlex.split(secret)
    except ValueError:
        raise SystemExit('Invalid API key file format') from None
    if len(parts) != 1 or not parts[0] or any(c.isspace() for c in parts[0]):
        raise SystemExit('API key file must contain one key or a matching environment assignment')
    os.environ[env_name] = parts[0]
