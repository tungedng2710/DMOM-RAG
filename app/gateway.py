"""Private OpenAI-compatible adapter between Open WebUI and DMOM retrieval."""
from __future__ import annotations

import hmac
import json
import os
import re
import threading
import time
import uuid
from typing import Literal

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from app.clarification import symptom_menu

load_dotenv()
MODEL = 'dmom-rag'


class Message(BaseModel):
    role: Literal['system', 'developer', 'user', 'assistant', 'tool']
    content: str | list[dict] | None = None


class CompletionRequest(BaseModel):
    model: str
    messages: list[Message] = Field(min_length=1, max_length=1000)
    stream: bool = False


def text_content(message: Message) -> str:
    if isinstance(message.content, str):
        return message.content
    parts = message.content or []
    if any(part.get('type') != 'text' for part in parts):
        raise HTTPException(400, 'DMOM accepts text questions only')
    return '\n'.join(str(part.get('text', '')) for part in parts)


def format_sources(contexts):
    if not contexts:
        return ''
    parts = ['\n\n---\n### Nguồn tham khảo']
    for i, hit in enumerate(contexts, 1):
        document = str(hit.get('document') or '')[:4000]
        fence = '`' * max(3, max((len(p) for p in re.findall(r'`+', document)), default=0) + 1)
        parts.append(f'\n**[{i}]**\n\n{fence}text\n{document}\n{fence}')
    return '\n'.join(parts)


def answer_messages(messages, get_rag, native_sources=False):
    if messages[-1].role != 'user':
        raise HTTPException(400, 'The last message must be a user question')
    question = text_content(messages[-1]).strip()
    if not question or len(question) > 4000:
        raise HTTPException(400, 'Question must contain 1–4000 characters')
    clarified = False
    # Native chat history carries the clarification; no shared per-user mutable state.
    if len(messages) >= 3 and messages[-2].role == 'assistant' and messages[-3].role == 'user':
        original = text_content(messages[-3]).strip()
        menu = symptom_menu(original)
        if menu and text_content(messages[-2]).startswith(f"**{menu['title']}**"):
            if question.isdigit():
                index = int(question) - 1
                if not 0 <= index < len(menu['options']):
                    raise HTTPException(400, 'Invalid clarification selection')
                question = original + '\nChi tiết người dùng chọn: ' + menu['options'][index]['label']
            else:
                question = original + '\nThông tin bổ sung: ' + question
            if len(question) > 8000:
                raise HTTPException(400, 'Clarified question is too long')
            clarified = True
    menu = None if clarified else symptom_menu(question)
    if menu:
        text = (f"**{menu['title']}**\n\n{menu['description']}\n\n" +
                '\n'.join(f"{i}. {option['label']}" for i, option in enumerate(menu['options'], 1)) +
                '\n\nNhập số lựa chọn hoặc mô tả thêm để tiếp tục.')
        return {'content': text, 'contexts': []} if native_sources else text
    result = get_rag().answer(question)
    text = result.get('answer') or 'Chưa tìm thấy câu trả lời phù hợp.'
    contexts = result.get('contexts') or []
    return {'content': text, 'contexts': contexts} if native_sources else text + format_sources(contexts)


def make_app(get_rag=None, token=None):
    token = token or os.getenv('DMOM_GATEWAY_API_KEY', '')
    if len(token) < 32:
        raise RuntimeError('Set DMOM_GATEWAY_API_KEY to a random secret of at least 32 characters')
    app = FastAPI(title='DMOM RAG provider', docs_url=None, redoc_url=None, openapi_url=None)
    security = HTTPBearer(auto_error=False)
    rag = None
    lock = threading.Lock()

    def default_rag():
        nonlocal rag
        if rag is None:
            with lock:
                if rag is None:
                    from tonrag.rag import RAGPipeline
                    rag = RAGPipeline()
        return rag

    provider = get_rag or default_rag

    def authorize(credentials: HTTPAuthorizationCredentials | None = Depends(security)):
        if credentials is None or not hmac.compare_digest(credentials.credentials, token):
            raise HTTPException(401, 'Invalid provider API key')

    @app.get('/health')
    def health():
        return {'status': 'ok', 'provider': MODEL}

    @app.get('/v1/models', dependencies=[Depends(authorize)])
    def models():
        return {'object': 'list', 'data': [{'id': MODEL, 'object': 'model', 'created': 0, 'owned_by': 'DMOM', 'name': 'DMOM Health AI'}]}

    @app.post('/v1/chat/completions', dependencies=[Depends(authorize)])
    async def complete(req: CompletionRequest):
        if req.model != MODEL:
            raise HTTPException(404, 'Unknown model')
        try:
            result = await run_in_threadpool(answer_messages, req.messages, provider, True)
            answer = result['content']
        except HTTPException:
            raise
        except Exception:
            import logging
            logging.getLogger(__name__).exception('DMOM retrieval failed')
            raise HTTPException(502, 'DMOM retrieval is temporarily unavailable')
        completion_id = 'chatcmpl-' + uuid.uuid4().hex
        created = int(time.time())
        base = {'id': completion_id, 'created': created, 'model': MODEL}
        if not req.stream:
            return {**base, 'object': 'chat.completion', 'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': answer + format_sources(result['contexts'])}, 'finish_reason': 'stop'}]}

        def events():
            # RAG returns a complete answer; transport it using the standard SSE protocol.
            def event(delta, finish=None):
                return 'data: ' + json.dumps({**base, 'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish}]}, ensure_ascii=False) + '\n\n'
            # Open WebUI's upstream source event renders native citation cards/panels.
            for i, context in enumerate(result['contexts'], 1):
                name = f'DMOM [{i}]'
                source_id = str(context.get('id') or f'dmom-{i}')
                source = {'source': {'id': source_id, 'name': name},
                          'document': [str(context.get('document') or '')[:4000]],
                          'metadata': [{'source': source_id, 'name': name}]}
                yield 'data: ' + json.dumps({'event': {'type': 'source', 'data': source}}, ensure_ascii=False) + '\n\n'
            yield event({'role': 'assistant'})
            yield event({'content': answer})
            yield event({}, 'stop')
            yield 'data: [DONE]\n\n'

        return StreamingResponse(events(), media_type='text/event-stream', headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})

    return app
