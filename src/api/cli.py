"""
命令行交互界面 (CLI)

提供命令行下的交互式对话体验。

用法:
    python -m src.api.cli                          # 默认交互模式
    python -m src.api.cli --session alice          # 指定会话对象
    python -m src.api.cli --oneshot "在吗"         # 单次回复模式
"""

import sys
import argparse
from pathlib import Path

# 添加项目根目录到 path（支持直接运行）
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown

from ..utils.config import load_config
from ..utils.privacy import create_filter_from_config
from ..data_import.parser import parse_chat_file
from ..data_import.cleaner import MessageCleaner, extract_my_messages
from ..style_model.preprocessor import TextPreprocessor
from ..style_model.simple_model import SimpleStyleModel
from ..inference.dialogue_manager import DialogueManager
from ..inference.generator import ReplyGenerator


console = Console()


def build_model(config: dict):
    """根据配置构建风格模型。"""
    mode = config.get("model", {}).get("mode", "simple")
    sc = config.get("model", {}).get("simple", {})
    ic = config.get("inference", {})

    preprocessor = TextPreprocessor()

    # 尝试加载已处理的数据
    processed_dir = Path(config["data"]["processed_dir"])
    if (processed_dir / "documents.json").exists():
        console.print("[dim]加载已处理的模型数据...[/dim]")
        preprocessor.load(str(processed_dir))
        model = SimpleStyleModel(
            preprocessor=preprocessor,
            markov_order=sc.get("markov_order", 3),
            retrieval_top_k=sc.get("retrieval_top_k", 10),
            max_response_len=sc.get("max_response_len", 200),
            temperature=ic.get("temperature", 0.8),
        )
        console.print("[green]模型加载成功！[/green]")
        return model

    # 如果没有预处理数据，从原始数据构建
    raw_dir = Path(config["data"]["raw_dir"])
    my_name = config["data"].get("my_name", "我")

    console.print(f"[yellow]未找到预处理数据，正在从原始数据构建模型...[/yellow]")

    all_messages = []
    if raw_dir.exists():
        for file in raw_dir.glob("*"):
            if file.suffix.lower() in (".txt", ".csv", ".db"):
                console.print(f"  解析: {file.name}")
                msgs = parse_chat_file(str(file), my_name=my_name)
                all_messages.extend(msgs)

    if not all_messages:
        console.print("[red]未找到任何聊天记录文件！请将微信导出的 txt/csv 文件放入 data/raw/ 目录。[/red]")
        return None

    # 清洗
    cleaner = MessageCleaner()
    cleaned = cleaner.clean(all_messages)
    my_msgs = extract_my_messages(cleaned, my_name=my_name)

    if len(my_msgs) < 10:
        console.print(f"[red]仅找到 {len(my_msgs)} 条你的消息，数据量太少，无法构建有效模型。[/red]")
        return None

    console.print(f"  清洗后共 {len(my_msgs)} 条你的消息")

    # 构建索引和模型
    preprocessor.build_tfidf_index(my_msgs)
    preprocessor.build_markov_chain(my_msgs, order=sc.get("markov_order", 3))
    preprocessor.save(str(processed_dir))

    model = SimpleStyleModel(
        preprocessor=preprocessor,
        markov_order=sc.get("markov_order", 3),
        retrieval_top_k=sc.get("retrieval_top_k", 10),
        max_response_len=sc.get("max_response_len", 200),
        temperature=ic.get("temperature", 0.8),
    )

    console.print(f"[green]模型构建完成！基于 {len(my_msgs)} 条消息。[/green]")
    return model


def interactive_mode(config, session_id="default"):
    """交互式对话模式。"""
    model = build_model(config)
    if model is None:
        return

    privacy_filter = create_filter_from_config(config)
    dm = DialogueManager(context_window=config.get("inference", {}).get("context_window", 10))
    generator = ReplyGenerator(
        model=model,
        dialogue_manager=dm,
        privacy_filter=privacy_filter,
        model_mode=config.get("model", {}).get("mode", "simple"),
        temperature=config.get("inference", {}).get("temperature", 0.8),
    )

    console.print()
    console.print(Panel.fit(
        "[bold cyan]微信风格模仿对话[/bold cyan]\n"
        "输入消息开始聊天，输入 [yellow]/exit[/yellow] 退出\n"
        f"当前会话: [green]{session_id}[/green]",
        border_style="cyan",
    ))

    while True:
        try:
            user_input = console.input("\n[bold green]对方:[/bold green] ")
        except (EOFError, KeyboardInterrupt):
            console.print("\n[yellow]对话结束[/yellow]")
            break

        if user_input.strip().lower() in ("/exit", "/quit", "退出"):
            console.print("[yellow]对话结束[/yellow]")
            break

        if not user_input.strip():
            continue

        reply = generator.generate(user_input, session_id=session_id)
        console.print(f"[bold blue]我:[/bold blue] {reply}")


def oneshot_mode(config, message, session_id="default"):
    """单次回复模式。"""
    model = build_model(config)
    if model is None:
        return

    privacy_filter = create_filter_from_config(config)
    dm = DialogueManager(context_window=config.get("inference", {}).get("context_window", 10))
    generator = ReplyGenerator(
        model=model,
        dialogue_manager=dm,
        privacy_filter=privacy_filter,
        model_mode=config.get("model", {}).get("mode", "simple"),
    )

    reply = generator.generate(message, session_id=session_id)
    print(reply)


def import_data(config, file_path, my_name=None):
    """数据导入命令。"""
    if my_name is None:
        my_name = config.get("data", {}).get("my_name", "我")

    console.print(f"解析文件: {file_path}")
    messages = parse_chat_file(file_path, my_name=my_name)
    console.print(f"  解析到 {len(messages)} 条消息")

    # 清洗
    cleaner = MessageCleaner()
    cleaned = cleaner.clean(messages)
    console.print(f"  清洗后 {len(cleaned)} 条有效消息")

    # 提取自己的消息
    my_msgs = extract_my_messages(cleaned, my_name=my_name)
    console.print(f"  其中 {len(my_msgs)} 条是你的消息")

    # 保存
    from ..data_import.parser import save_messages
    output_path = Path(config["data"]["processed_dir"]) / "parsed_messages.json"
    save_messages(cleaned, str(output_path))
    console.print(f"[green]已保存至 {output_path}[/green]")


# ──── 入口 ────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="微信风格模仿与自动对话工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python -m src.api.cli                         交互式对话
  python -m src.api.cli --oneshot "在吗？"       单次回复
  python -m src.api.cli --session alice         指定会话对象
  python -m src.api.cli --import data/raw/chat.txt  导入聊天记录
        """,
    )
    parser.add_argument("--config", default=None, help="配置文件路径")
    parser.add_argument("--session", default="default", help="会话标识")
    parser.add_argument("--oneshot", default=None, help="单次回复模式，传入对方消息")
    parser.add_argument("--import", dest="import_file", default=None, help="导入聊天记录文件")
    parser.add_argument("--my-name", default=None, help="你的微信昵称")
    args = parser.parse_args()

    # 加载配置
    config = load_config(args.config)

    if args.import_file:
        import_data(config, args.import_file, args.my_name)
    elif args.oneshot:
        oneshot_mode(config, args.oneshot, args.session)
    else:
        interactive_mode(config, args.session)


if __name__ == "__main__":
    main()
