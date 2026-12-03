import json

import pytest
from fastapi.testclient import TestClient

from app.gateway import make_app

TOKEN = 'test-secret-' * 4


@pytest.fixture
def client():
    class Rag:
        def answer(self, question):
            return {'answer': f'Answer: {question}', 'contexts': [{'document': 'Evidence ``` <script>not active</script>'}]}
    with TestClient(make_app(get_rag=lambda: Rag(), token=TOKEN)) as client:
        yield client


def complete(client, messages, **kwargs):
    return client.post('/v1/chat/completions', headers={'Authorization': f'Bearer {TOKEN}'},
                       json={'model': 'dmom-rag', 'messages': messages, **kwargs})


def test_provider_authentication(client):
    assert client.get('/health').status_code == 200
    assert client.get('/v1/models').status_code == 401
    assert client.get('/v1/models', headers={'Authorization': 'Bearer wrong'}).status_code == 401
    result = client.get('/v1/models', headers={'Authorization': f'Bearer {TOKEN}'})
    assert result.json()['data'][0]['id'] == 'dmom-rag'


def test_completion_and_sse(client):
    messages = [{'role': 'user', 'content': 'Chế độ dinh dưỡng thai kỳ là gì?'}]
    result = complete(client, messages).json()
    content = result['choices'][0]['message']['content']
    assert 'Answer:' in content and 'Nguồn tham khảo' in content
    assert '\n````text\nEvidence ``` <script>' in content
    stream = complete(client, messages, stream=True)
    assert stream.headers['content-type'].startswith('text/event-stream')
    events = [line[6:] for line in stream.text.splitlines() if line.startswith('data: ')]
    assert events[-1] == '[DONE]'
    chunks = [json.loads(event) for event in events[:-1]]
    assert ''.join(c.get('choices', [{}])[0].get('delta', {}).get('content', '') for c in chunks) == content.split('\n\n---')[0]
    sources = [c['event']['data'] for c in chunks if 'event' in c]
    assert sources[0]['source']['name'] == 'DMOM [1]'
    assert sources[0]['document'] == ['Evidence ``` <script>not active</script>']
    assert chunks[-1]['choices'][0]['finish_reason'] == 'stop'


def test_clarification_uses_only_that_conversation(client):
    messages = [{'role': 'user', 'content': 'Tôi bị đau bụng'}]
    clarification = complete(client, messages).json()['choices'][0]['message']['content']
    assert 'Bạn đau ở vùng nào?' in clarification
    messages += [{'role': 'assistant', 'content': clarification}, {'role': 'user', 'content': '2'}]
    answer = complete(client, messages).json()['choices'][0]['message']['content']
    assert 'Đau vùng bụng dưới' in answer
    assert complete(client, [{'role': 'user', 'content': '2'}]).json()['choices'][0]['message']['content'].startswith('Answer: 2')
    messages[-1]['content'] = '9'
    assert complete(client, messages).status_code == 400


def test_invalid_requests_and_provider_errors(client):
    assert complete(client, [{'role': 'user', 'content': ''}]).status_code == 400
    assert complete(client, [{'role': 'assistant', 'content': 'hello'}]).status_code == 400
    assert complete(client, [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {}}]}]).status_code == 400
    assert complete(client, [{'role': 'user', 'content': 'hi'}], model='other').status_code == 404
    with pytest.raises(RuntimeError):
        make_app(token='too-short')
