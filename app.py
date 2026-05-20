import json
import os
import time

from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from chatglm import ChatGLMClient, DEFAULT_MODEL, resolve_model
from api.openai_compat import router as openai_v1_router, verify_auth, ChatCompletionRequest


def load_config(config_path: str = None) -> dict:
    if config_path:
        paths = [config_path]
    else:
        paths = [
            os.path.join(os.path.dirname(__file__), "config.json"),
            os.path.join(os.getcwd(), "config.json"),
        ]
    env_config = os.environ.get("CHATGLM2API_CONFIG_JSON", "")
    if env_config:
        try:
            return json.loads(env_config)
        except json.JSONDecodeError:
            pass
    for p in paths:
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
    raise FileNotFoundError(
        "config.json 未找到。请复制 config.example.json 为 config.json 并填写配置。\n"
        "或设置环境变量 CHATGLM2API_CONFIG_JSON"
    )


def create_app(config: dict = None) -> FastAPI:
    app = FastAPI(
        title="ChatGLM2API",
        description="智谱清言 Web → OpenAI 兼容 API 中间层 | 多账号池 · 并发队列 · 流式SSE",
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if config is None:
        config = load_config(os.environ.get("CHATGLM2API_CONFIG_PATH"))
    app.state.chatglm_client = ChatGLMClient(config)

    app.include_router(openai_v1_router, prefix="/v1")

    # 根路径别名 —— 兼容只配置了 base URL 的客户端
    @app.get("/models")
    async def models_alias(request: Request):
        client: ChatGLMClient = request.app.state.chatglm_client
        return {"object": "list", "data": await client.list_models()}

    @app.get("/models/{model_id}")
    async def model_alias(request: Request, model_id: str):
        client: ChatGLMClient = request.app.state.chatglm_client
        resolved = resolve_model(model_id, client.config.get("models", {}).get("model_aliases", {}))
        return {"id": resolved, "object": "model", "created": int(time.time()), "owned_by": "chatglm"}

    @app.post("/chat/completions")
    async def chat_alias(request: Request):
        client: ChatGLMClient = request.app.state.chatglm_client
        if not verify_auth(request, client.config):
            raise HTTPException(status_code=401, detail="Invalid API key")
        body = ChatCompletionRequest(**await request.json())
        messages = [m.model_dump(exclude_none=True) for m in body.messages]
        if body.stream:
            return StreamingResponse(
                _stream_alias(client, messages, body),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
            )
        return await client.chat_completion(
            messages=messages, model=body.model, stream=False,
            temperature=body.temperature, max_tokens=body.max_tokens,
            top_p=body.top_p, tools=body.tools, tool_choice=body.tool_choice,
        )

    async def _stream_alias(client, messages, body):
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

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz(request: Request):
        client: ChatGLMClient = request.app.state.chatglm_client
        valid = sum(1 for a in client.accounts if a.enabled and a.is_valid)
        if valid > 0:
            return {"status": "ready", "accounts": valid}
        return JSONResponse(status_code=503, content={"status": "not_ready", "reason": "no valid accounts"})

    @app.get("/admin/queue/status")
    async def queue_status(request: Request):
        return request.app.state.chatglm_client.get_queue_status()

    @app.post("/admin/reload")
    async def reload_handler(request: Request):
        try:
            request.app.state.chatglm_client.reload_config(load_config())
            return {"status": "ok"}
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    return app


app = create_app()


def main():
    import uvicorn
    config = load_config()
    host = config.get("server", {}).get("host", "0.0.0.0")
    port = config.get("server", {}).get("port", 5001)
    print(f"""
  ____ _           _    _____ _     __  __    ____         ___ ____ 
 / ___| |__   __ _| |_ / ____| |   |  \/  |  |___ \       |_ _|  _ \\
| |   | '_ \ / _` | __| |  __| |   | |\/| |    __) |_____  | || |_) |
| |___| | | | (_| | |_| | |_ | |___| |  | |   / __/|_____| | ||  __/
 \____|_| |_|\__,_|\__|\____|_____|_|  |_|  |_____|    |___|_|

  ChatGLM2API v1.0.0 - 智谱清言 → OpenAI 兼容 API 中间层
  对标 ds2api 架构: 多账号池 | 并发队列 | SSE流式
  -------------------------------------------------------
  Base URL: http://{host}:{port}
  OpenAI:   http://{host}:{port}/v1
  Docs:     http://{host}:{port}/docs
  Health:   http://{host}:{port}/healthz
    """.strip())
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
