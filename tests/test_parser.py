"""
解析器单元测试。
运行: python -m pytest tests/ -v
"""

import tempfile
import os
import json
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_import.parser import (
    TxtParser, ChatMessage, parse_chat_file, save_messages
)
from src.data_import.cleaner import (
    MessageCleaner, extract_my_messages, extract_dialogues
)


def _write_temp_file(content: str, suffix: str = ".txt") -> str:
    """辅助函数：创建临时文件并写入内容。"""
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=suffix, delete=False, encoding="utf-8"
    )
    tmp.write(content)
    tmp.close()
    return tmp.name


# ──── TXT 解析器测试 ──────────────────────────────────────

def test_parse_standard_multiline():
    """测试标准多行 TXT 格式（消息头+下一行内容）。"""
    content = """2024-01-15 14:30:22 张三
今天天气真好啊

2024-01-15 14:30:25 我
是啊，要不要出去走走

2024-01-15 14:31:00 张三
好的，什么时候出发？
"""
    path = _write_temp_file(content)
    try:
        messages = parse_chat_file(path, my_name="我")
        assert len(messages) == 3
        assert messages[0].sender == "张三"
        assert messages[0].content == "今天天气真好啊"
        assert messages[1].is_self  # 自己的消息
        assert messages[1].content == "是啊，要不要出去走走"
        assert messages[2].sender == "张三"
    finally:
        os.unlink(path)


def test_parse_single_line_format():
    """测试单行格式（每条消息一行，含冒号分隔符）。"""
    content = """2024-01-15 14:30:22 张三: 今天天气真好啊
2024-01-15 14:30:25 我: 是啊，要不要出去走走
2024-01-15 14:31:00 张三: 好的，什么时候出发？
"""
    path = _write_temp_file(content)
    try:
        messages = parse_chat_file(path, my_name="我")
        assert len(messages) == 3
        assert messages[0].sender == "张三"
        assert messages[1].is_self
    finally:
        os.unlink(path)


def test_messages_sorted_by_time():
    """测试消息是否按时间排序。"""
    content = """2024-01-15 14:31:00 张三: 第三条
2024-01-15 14:30:22 张三: 第一条
2024-01-15 14:30:25 我: 第二条
"""
    path = _write_temp_file(content)
    try:
        messages = parse_chat_file(path, my_name="我")
        assert messages[0].content == "第一条"
        assert messages[1].content == "第二条"
        assert messages[2].content == "第三条"
    finally:
        os.unlink(path)


# ──── 清洗器测试 ──────────────────────────────────────────


def test_filter_system_messages():
    """测试系统消息过滤。"""
    cleaner = MessageCleaner()
    msgs = [
        ChatMessage(None, "张三", "你已添加了张三为好友", False),
        ChatMessage(None, "系统", "对方已开启好友验证", False),
        ChatMessage(None, "我", "你好", True),
    ]
    cleaned = cleaner.clean(msgs)
    assert len(cleaned) == 1
    assert cleaned[0].content == "你好"


def test_filter_short_messages():
    """测试过短消息过滤。"""
    cleaner = MessageCleaner(min_msg_len=3)
    msgs = [
        ChatMessage(None, "我", "好", True),
        ChatMessage(None, "我", "好的好的", True),
    ]
    cleaned = cleaner.clean(msgs)
    assert len(cleaned) == 1


def test_extract_my_messages():
    """测试提取自己的消息。"""
    msgs = [
        ChatMessage(None, "张三", "你好", False),
        ChatMessage(None, "我", "你好啊", True),
        ChatMessage(None, "李四", "在吗", False),
        ChatMessage(None, "我", "在的", True),
        ChatMessage(None, "我", "什么事", True),
    ]
    my_msgs = extract_my_messages(msgs, my_name="我")
    assert len(my_msgs) == 3
    assert "你好啊" in my_msgs


def test_extract_dialogues():
    """测试对话对提取。"""
    msgs = [
        ChatMessage(None, "张三", "你好", False),
        ChatMessage(None, "我", "你好啊", True),
        ChatMessage(None, "张三", "在吗", False),
        ChatMessage(None, "我", "在的", True),
    ]
    dialogues = extract_dialogues(msgs, my_name="我")
    assert len(dialogues) == 2
    assert dialogues[0]["context"] == ["你好"]
    assert dialogues[0]["response"] == "你好啊"


def test_save_and_reload_messages():
    """测试消息序列化。"""
    from datetime import datetime
    msgs = [
        ChatMessage(datetime.now(), "张三", "测试消息", False),
    ]
    tmp_path = tempfile.mktemp(suffix=".json")
    try:
        save_messages(msgs, tmp_path)
        with open(tmp_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert len(data) == 1
        assert data[0]["content"] == "测试消息"
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
