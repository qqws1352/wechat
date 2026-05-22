"""
HTTP API 服务 - 提供 RESTful 接口供外部调用。

基于 FastAPI，提供以下端点：

POST   /api/generate        生成单次回复
POST   /api/chat/start      开始新会话
POST   /api/chat/send       在已有会话中发送消息
GET    /api/chat/{id}/history 获取会话历史
DELETE /api/chat/{id}       删除会话
GET    /api/sessions        列出所有会话
GET    /api/health          健康检查

启动:
    python -m src.api.http_api
    python -m src.api.http_api --port 8765
"""

import sys
import uuid
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

try:
    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    import uvicorn
except ImportError:
    print("[错误] 缺少依赖，请安装: pip install fastapi uvicorn")
    sys.exit(1)

from pydantic import BaseModel, Field

from ..utils.config import load_config
from ..utils.privacy import create_filter_from_config
from ..style_model.preprocessor import TextPreprocessor
from ..style_model.simple_model import SimpleStyleModel
from ..inference.dialogue_manager import DialogueManager
from ..inference.generator import ReplyGenerator


# ──── 数据模型 ────────────────────────────────────────────

class GenerateRequest(BaseModel):
    message: str = Field(..., description="对方发来的消息")
    session_id: str = Field(default="default", description="会话标识")


class GenerateResponse(BaseModel):
    reply: str = Field(..., description="生成的回复")
    session_id: str = Field(...)


class SessionInfo(BaseModel):
    session_id: str
    message_count: int


# ──── 全局状态 ────────────────────────────────────────────

app = FastAPI(
    title="微信风格模仿 API",
    description="基于个人聊天记录的对话风格模仿服务",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_generator: Optional[ReplyGenerator] = None
_config: dict = None


def get_generator() -> ReplyGenerator:
    """获取全局生成器实例（懒加载）。"""
    global _generator, _config

    if _generator is not None:
        return _generator

    _config = load_config()

    # 构建模型
    preprocessor = TextPreprocessor()
    processed_dir = Path(_config["data"]["processed_dir"])

    if (processed_dir / "documents.json").exists():
        preprocessor.load(str(processed_dir))

    sc = _config.get("model", {}).get("simple", {})
    ic = _config.get("inference", {})

    model = SimpleStyleModel(
        preprocessor=preprocessor,
        markov_order=sc.get("markov_order", 3),
        retrieval_top_k=sc.get("retrieval_top_k", 10),
        max_response_len=sc.get("max_response_len", 200),
        temperature=ic.get("temperature", 0.8),
    )

    privacy_filter = create_filter_from_config(_config)
    dm = DialogueManager(context_window=ic.get("context_window", 10))

    _generator = ReplyGenerator(
        model=model,
        dialogue_manager=dm,
        privacy_filter=privacy_filter,
        model_mode=_config.get("model", {}).get("mode", "simple"),
        temperature=ic.get("temperature", 0.8),
    )

    return _generator


# ──── 路由 ────────────────────────────────────────────────


@app.get("/api/health")
def health_check():
    """健康检查。"""
    return {"status": "ok", "model_mode": _config.get("model", {}).get("mode", "simple") if _config else "unknown"}


@app.post("/api/generate", response_model=GenerateResponse)
def generate_reply(req: GenerateRequest):
    """生成单次回复（无会话上下文）。"""
    gen = get_generator()
    reply = gen.generate(req.message, session_id=req.session_id)
    return GenerateResponse(reply=reply, session_id=req.session_id)


@app.post("/api/chat/start")
def chat_start():
    """开始新会话，返回会话 ID。"""
    session_id = str(uuid.uuid4())[:8]
    return {"session_id": session_id, "message": "会话已创建"}


@app.post("/api/chat/send", response_model=GenerateResponse)
def chat_send(req: GenerateRequest):
    """在已有会话中发送消息并获取回复。"""
    gen = get_generator()
    reply = gen.generate(req.message, session_id=req.session_id)
    return GenerateResponse(reply=reply, session_id=req.session_id)


@app.get("/api/chat/{session_id}/history")
def chat_history(session_id: str):
    """获取会话历史。"""
    gen = get_generator()
    history = gen.dialogue_manager.get_context(session_id)
    return {
        "session_id": session_id,
        "history": [
            {"speaker": t.speaker, "content": t.content}
            for t in history
        ]
    }


@app.delete("/api/chat/{session_id}")
def chat_delete(session_id: str):
    """删除会话。"""
    gen = get_generator()
    gen.dialogue_manager.clear_session(session_id)
    return {"status": "deleted", "session_id": session_id}


@app.get("/api/sessions")
def list_sessions():
    """列出所有活跃会话。"""
    gen = get_generator()
    sessions = []
    for sid in gen.dialogue_manager.list_sessions():
        summary = gen.dialogue_manager.get_session_summary(sid)
        sessions.append(summary)
    return {"sessions": sessions}


# ──── 入口 ────────────────────────────────────────────────


def main():
    import argparse
    parser = argparse.ArgumentParser(description="微信风格模仿 HTTP API 服务")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址")
    parser.add_argument("--port", type=int, default=8765, help="监听端口")
    parser.add_argument("--config", default=None, help="配置文件路径")
    args = parser.parse_args()

    global _config
    _config = load_config(args.config)

    # 预加载生成器
    get_generator()

    print(f"  API 服务启动: http://{args.host}:{args.port}")
    print(f"  API 文档:     http://{args.host}:{args.port}/docs")
    print(f"  模型模式:     {_config.get('model', {}).get('mode', 'simple')}")

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
