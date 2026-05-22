"""
Gradio Web GUI - 图形化聊天界面。

提供类似微信的聊天界面，可直接在浏览器中使用。

启动:
    python -m src.api.gui
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

try:
    import gradio as gr
except ImportError:
    print("[错误] 缺少依赖，请安装: pip install gradio")
    sys.exit(1)

from ..utils.config import load_config
from ..utils.privacy import create_filter_from_config
from ..style_model.preprocessor import TextPreprocessor
from ..style_model.simple_model import SimpleStyleModel
from ..inference.dialogue_manager import DialogueManager
from ..inference.generator import ReplyGenerator


def create_gui(config: dict):
    """创建 Gradio 聊天界面。"""

    # 初始化生成器
    preprocessor = TextPreprocessor()
    processed_dir = Path(config["data"]["processed_dir"])

    if (processed_dir / "documents.json").exists():
        preprocessor.load(str(processed_dir))

    sc = config.get("model", {}).get("simple", {})
    ic = config.get("inference", {})

    model = SimpleStyleModel(
        preprocessor=preprocessor,
        markov_order=sc.get("markov_order", 3),
        retrieval_top_k=sc.get("retrieval_top_k", 10),
        max_response_len=sc.get("max_response_len", 200),
        temperature=ic.get("temperature", 0.8),
    )

    privacy_filter = create_filter_from_config(config)
    dm = DialogueManager(context_window=ic.get("context_window", 10))
    generator = ReplyGenerator(
        model=model,
        dialogue_manager=dm,
        privacy_filter=privacy_filter,
        model_mode=config.get("model", {}).get("mode", "simple"),
        temperature=ic.get("temperature", 0.8),
    )

    # 会话状态
    current_session = {"id": "default"}

    def respond(message: str, history: list) -> str:
        """处理用户输入并返回生成的回复。"""
        if not message.strip():
            return ""
        reply = generator.generate(message, session_id=current_session["id"])
        return reply

    def clear_chat():
        """清空聊天。"""
        generator.dialogue_manager.clear_session(current_session["id"])
        return []

    def new_session(session_name: str):
        """创建新会话。"""
        name = session_name.strip() or "default"
        current_session["id"] = name
        return [], f"当前会话: {name}"

    # 构建界面
    with gr.Blocks(title="微信风格模仿对话", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # 微信风格模仿对话
        基于你的聊天记录训练的对话风格模型。
        输入消息，AI 将以你的口吻生成回复。
        """)

        with gr.Row():
            with gr.Column(scale=1):
                session_input = gr.Textbox(
                    label="会话名称",
                    placeholder="输入会话名称...",
                    value="default",
                )
                new_session_btn = gr.Button("切换会话", variant="secondary")
                session_status = gr.Textbox(
                    label="当前会话",
                    value="当前会话: default",
                    interactive=False,
                )
                clear_btn = gr.Button("清空对话", variant="secondary")

            with gr.Column(scale=3):
                chatbot = gr.Chatbot(
                    label="聊天窗口",
                    height=500,
                    bubble_full_width=False,
                )
                msg_input = gr.Textbox(
                    label="输入消息",
                    placeholder="输入对方的消息...",
                    lines=2,
                )
                send_btn = gr.Button("发送", variant="primary")

        # 事件绑定
        send_btn.click(
            respond,
            inputs=[msg_input, chatbot],
            outputs=[chatbot],
        ).then(lambda: "", None, [msg_input])

        msg_input.submit(
            respond,
            inputs=[msg_input, chatbot],
            outputs=[chatbot],
        ).then(lambda: "", None, [msg_input])

        clear_btn.click(clear_chat, None, [chatbot])
        new_session_btn.click(
            new_session,
            inputs=[session_input],
            outputs=[chatbot, session_status],
        )

    return demo


def main():
    import argparse
    parser = argparse.ArgumentParser(description="微信风格模仿 GUI")
    parser.add_argument("--config", default=None, help="配置文件路径")
    parser.add_argument("--port", type=int, default=7860, help="监听端口")
    parser.add_argument("--share", action="store_true", help="创建公开分享链接")
    args = parser.parse_args()

    config = load_config(args.config)
    demo = create_gui(config)

    print(f"  GUI 启动: http://127.0.0.1:{args.port}")
    demo.launch(
        server_port=args.port,
        share=args.share,
        show_error=True,
    )


if __name__ == "__main__":
    main()
