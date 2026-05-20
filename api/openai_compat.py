import json
import time
from typing import Optional

from fastapi import APIRouter, Request, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from chatglm import ChatGLMClient, DEFAULT_MODEL, resolve_model

router = APIRouter()


class ChatMessage(BaseModel):
    role: str
    content: str
    name: Optional[str] = None


class ChatCompletionRequest(BaseModel):
    model: str = Field(default=DEFAULT_MODEL)
    messages: list[ChatMessage]
    stream: bool = False
    temperature: float = 1.0
    max_tokens: int = 4096
    top_p: float = 0.95
    tools: Optional[list] = None
    tool_choice: str = "auto"
    user: Optional[str] = None


def verify_auth(request: Request, config: dict) -> bool:
    auth_header = request.headers.get("Authorization", "")
    api_key = request.headers.get("x-api-key", "")

    token = ""
    if auth_header.startswith("Bearer "):
        token = auth_header[7:]
    elif api_key:
        token = api_key

    if not token:
        return False

    keys = config.get("auth", {}).get("keys", [])
    api_keys = config.get("auth", {}).get("api_keys", [])

    if token in keys:
        return True
    for ak in api_keys:
        if ak.get("key") == token:
            return True
    if config.get("runtime", {}).get("passthrough_mode", False):
        return True
    return False


@router.get("/models")
async def list_models(request: Request):
    client: ChatGLMClient = request.app.state.chatglm_client
    models = await client.list_models()
    return {"object": "list", "data": models}


@router.get("/models/{model_id}")
async def get_model(request: Request, model_id: str):
    client: ChatGLMClient = request.app.state.chatglm_client
    resolved = resolve_model(model_id, client.config.get("models", {}).get("model_aliases", {}))
    return {
        "id": resolved, "object": "model",
        "created": int(time.time()), "owned_by": "chatglm",
    }


@router.post("/chat/completions")
async def chat_completions(request: Request, body: ChatCompletionRequest):
    client: ChatGLMClient = request.app.state.chatglm_client
    if not verify_auth(request, client.config):
        raise HTTPException(status_code=401, detail="Invalid API key")

    messages = [m.model_dump(exclude_none=True) for m in body.messages]

    if body.stream:
        return StreamingResponse(
            _stream_gen(client, messages, body),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
    else:
        return await client.chat_completion(
            messages=messages, model=body.model, stream=False,
            temperature=body.temperature, max_tokens=body.max_tokens,
            top_p=body.top_p, tools=body.tools, tool_choice=body.tool_choice,
        )


async def _stream_gen(client: ChatGLMClient, messages: list, body: ChatCompletionRequest):
    try:
        gen = await client.chat_completion(
            messages=messages, model=body.model, stream=True,
            temperature=body.temperature, max_tokens=body.max_tokens,
            top_p=body.top_p, tools=body.tools, tool_choice=body.tool_choice,
        )
        async for chunk in gen:
            yield chunk
    except HTTPException:
        yield f"data: {json.dumps({'error': 'ChatGLM upstream error'})}\n\n"
    except Exception as e:
        yield f"data: {json.dumps({'error': str(e)})}\n\n"
