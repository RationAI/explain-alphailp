"""Protocol tests for the JSON LLM API adapter."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from llm_api import complete


class LlmApiTests(unittest.TestCase):
    def test_openai_schema_payload_and_response_parsing(self):
        cli = SimpleNamespace(provider='openai', api_key_env='OPENAI_API_KEY',
                              model='test-model', base_url='https://api.openai.com/v1',
                              max_output_tokens=8000)
        response = Mock(ok=True)
        response.json.return_value = {'status': 'completed', 'output': [
            {'type': 'message', 'content': [{'type': 'output_text',
                                            'text': '{"value":"ok"}'}]}]}
        response_schema = {'$schema': 'test', '$id': 'test-id', 'type': 'object',
                           'properties': {'value': {'type': 'string'}},
                           'required': ['value'], 'additionalProperties': False}
        with patch('llm_api.requests.post', return_value=response) as post:
            result, _ = complete(cli, [{'role': 'user', 'content': 'Return JSON'}],
                                 response_schema)
        self.assertEqual(result, {'value': 'ok'})
        self.assertEqual(post.call_args.args[0], 'https://api.openai.com/v1/responses')
        payload = post.call_args.kwargs['json']
        self.assertFalse(payload['store'])
        self.assertEqual(payload['max_output_tokens'], 8000)
        output_format = payload['text']['format']
        self.assertEqual(output_format['type'], 'json_schema')
        self.assertTrue(output_format['strict'])
        self.assertNotIn('$schema', output_format['schema'])
        self.assertNotIn('$id', output_format['schema'])

    def test_incomplete_openai_response_is_rejected(self):
        cli = SimpleNamespace(provider='openai', api_key_env='OPENAI_API_KEY',
                              model='test-model', base_url='https://api.openai.com/v1',
                              max_output_tokens=8000)
        response = Mock(ok=True)
        response.json.return_value = {'status': 'incomplete', 'output': []}
        with patch('llm_api.requests.post', return_value=response):
            with self.assertRaises(ValueError):
                complete(cli, [])


if __name__ == '__main__':
    unittest.main()
