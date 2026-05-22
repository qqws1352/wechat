"""
微信聊天记录解析器

支持的导出格式：
1. 微信 PC 版导出 txt（标准格式）
2. 微信 PC 版导出 txt（带时间戳格式）
3. CSV 格式导出
4. 微信备份数据库（SQLite 解密后）
"""

import re
import csv
import json
import sqlite3
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional, Iterator


# ──── 数据结构 ────────────────────────────────────────────


class ChatMessage:
    """单条聊天消息的数据结构。"""

    __slots__ = ("timestamp", "sender", "content", "is_self")

    def __init__(self, timestamp: datetime, sender: str, content: str, is_self: bool = False):
        self.timestamp = timestamp
        self.sender = sender
        self.content = content
        self.is_self = is_self

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp.isoformat(),
            "sender": self.sender,
            "content": self.content,
            "is_self": self.is_self,
        }

    def __repr__(self) -> str:
        return f"<ChatMessage [{self.timestamp}] {self.sender}: {self.content[:30]}...>"


# ──── TXT 格式解析 ────────────────────────────────────────


class TxtParser:
    """解析微信 PC 版导出的 TXT 聊天记录。

    标准格式示例：
        2024-01-15 14:30:22 张三
        今天天气真好啊

        2024-01-15 14:30:25 我
        是啊，要不要出去走走

    也支持带标签的格式：
        [2024-01-15 14:30:22] 张三: 今天天气真好啊
    """

    # 消息头正则：匹配时间+发送者行
    # 格式1: "2024-01-15 14:30:22 张三"
    # 格式2: "2024-01-15 14:30:22 张三: 消息内容"（带冒号分隔符）
    HEADER_PATTERN_1 = re.compile(
        r"^(\d{4}-\d{1,2}-\d{1,2}\s+\d{1,2}:\d{2}:\d{2})\s+(.+?)\s*$"
    )
    # 格式3: "[2024-01-15 14:30:22] 张三: 消息内容"
    HEADER_PATTERN_2 = re.compile(
        r"^\[(\d{4}-\d{1,2}-\d{1,2}\s+\d{1,2}:\d{2}:\d{2})\]\s*(.+?)(?::\s*(.*))?$"
    )
    # 格式4: "2024/01/15 14:30:22 张三: 消息内容"
    HEADER_PATTERN_3 = re.compile(
        r"^(\d{4}/\d{1,2}/\d{1,2}\s+\d{1,2}:\d{2}:\d{2})\s+(.+?)(?::\s*(.*))?$"
    )
    # 格式5: "2024-01-15 14:30:22 张三: 消息内容"（单行格式，常见于部分导出工具）
    HEADER_PATTERN_4 = re.compile(
        r"^(\d{4}-\d{1,2}-\d{1,2}\s+\d{1,2}:\d{2}:\d{2})\s+(.+?):\s+(.+)$"
    )

    def __init__(self, my_name: str = "我"):
        self.my_name = my_name

    def parse(self, file_path: str) -> List[ChatMessage]:
        """解析 TXT 文件并返回消息列表（按时间排序）。"""
        with open(file_path, "r", encoding="utf-8") as f:
            raw_text = f.read()

        lines = raw_text.strip().split("\n")
        messages = []

        # 先尝试单行格式（格式4/5）
        single_line_msgs = self._try_parse_single_line(lines)
        if single_line_msgs:
            messages = single_line_msgs
        else:
            # 否则使用多行格式（格式1/2/3）
            messages = self._try_parse_multi_line(lines)

        messages.sort(key=lambda m: m.timestamp)
        return messages

    def _try_parse_single_line(self, lines: List[str]) -> Optional[List[ChatMessage]]:
        """尝试解析单行格式（每条消息占一行）。"""
        messages = []
        match_count = 0

        for line in lines:
            line = line.strip()
            if not line:
                continue

            # 尝试各种单行模式
            for pattern_cls in [self.HEADER_PATTERN_4, self.HEADER_PATTERN_2, self.HEADER_PATTERN_3]:
                m = pattern_cls.match(line)
                if m:
                    groups = m.groups()
                    ts_str = groups[0]
                    if len(groups) >= 3 and groups[2] is not None:
                        # 模式包含内容
                        sender = groups[1].strip()
                        content = groups[2].strip()
                    else:
                        # 模式只有发送者没有内容（跳过空消息）
                        continue

                    timestamp = self._parse_timestamp(ts_str)
                    is_self = sender == self.my_name
                    messages.append(ChatMessage(timestamp, sender, content, is_self))
                    match_count += 1
                    break

        return messages if match_count > len(lines) * 0.3 else None

    def _try_parse_multi_line(self, lines: List[str]) -> List[ChatMessage]:
        """解析多行格式（消息头一行，内容在下一行）。"""
        messages = []
        i = 0

        while i < len(lines):
            line = lines[i].strip()
            if not line:
                i += 1
                continue

            # 检查是否为消息头行
            header_match = None
            for pattern in [self.HEADER_PATTERN_1, self.HEADER_PATTERN_3]:
                header_match = pattern.match(line)
                if header_match:
                    break

            if header_match:
                ts_str = header_match.group(1)
                sender = header_match.group(2).strip()

                # 消息头匹配模式1/3多行版本 — sender 应该是纯名字
                # 如果不是纯名字（含冒号），说明是单行格式，跳过
                if ":" in sender and len(sender.split(":")[1].strip()) > 0:
                    # 可能是单行格式，"张三: 你好"
                    parts = line.split(":", 1)
                    sender = parts[0].strip()
                    content = parts[1].strip() if len(parts) > 1 else ""
                    timestamp = self._parse_timestamp(header_match.group(1))
                    messages.append(ChatMessage(
                        timestamp, sender, content,
                        sender == self.my_name
                    ))
                    i += 1
                    continue

                timestamp = self._parse_timestamp(ts_str)

                # 收集下一行作为消息内容
                # 可能有多行内容（换行消息）
                content_lines = []
                i += 1
                while i < len(lines):
                    next_line = lines[i].strip()
                    if not next_line:
                        i += 1
                        continue
                    # 检查是否为新的消息头
                    is_new_header = False
                    for pattern in [self.HEADER_PATTERN_1, self.HEADER_PATTERN_2,
                                    self.HEADER_PATTERN_3, self.HEADER_PATTERN_4]:
                        if pattern.match(next_line):
                            is_new_header = True
                            break
                    if is_new_header:
                        break
                    content_lines.append(lines[i].rstrip())
                    i += 1

                content = "\n".join(content_lines).strip()
                if content:  # 只保留有内容的消息
                    is_self = sender == self.my_name
                    messages.append(ChatMessage(timestamp, sender, content, is_self))
            else:
                i += 1

        return messages

    def _parse_timestamp(self, ts_str: str) -> datetime:
        """解析时间戳字符串。"""
        # 统一处理常见的日期时间格式
        ts_str = ts_str.strip()
        formats = [
            "%Y-%m-%d %H:%M:%S",
            "%Y/%m/%d %H:%M:%S",
            "%Y-%m-%d %H:%M",
            "%Y/%m/%d %H:%M",
        ]
        for fmt in formats:
            try:
                return datetime.strptime(ts_str, fmt)
            except ValueError:
                continue
        # 最后的回退：仅取日期部分
        try:
            return datetime.strptime(ts_str[:10], "%Y-%m-%d")
        except ValueError:
            return datetime.strptime(ts_str[:10], "%Y/%m/%d")


# ──── CSV 格式解析 ────────────────────────────────────────


class CsvParser:
    """解析 CSV 格式的微信聊天记录导出。

    期望的 CSV 列（不区分大小写，自动检测）：
    - timestamp / time / date: 消息时间
    - sender / name / user: 发送者
    - content / message / text: 消息内容
    """

    COLUMN_ALIASES = {
        "timestamp": ["timestamp", "time", "date", "datetime", "时间"],
        "sender":    ["sender", "name", "user", "from", "发送者", "发送人"],
        "content":   ["content", "message", "text", "msg", "body", "内容", "消息"],
    }

    def __init__(self, my_name: str = "我"):
        self.my_name = my_name

    def parse(self, file_path: str) -> List[ChatMessage]:
        """解析 CSV 文件。"""
        messages = []

        with open(file_path, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)

            if reader.fieldnames is None:
                return messages

            # 自动映射列名
            col_map = self._map_columns(reader.fieldnames)

            for row in reader:
                ts_str = row.get(col_map.get("timestamp", ""), "")
                sender = row.get(col_map.get("sender", ""), "")
                content = row.get(col_map.get("content", ""), "")

                if not content.strip():
                    continue

                timestamp = self._parse_time(ts_str)
                is_self = sender.strip() == self.my_name
                messages.append(ChatMessage(timestamp, sender.strip(), content.strip(), is_self))

        messages.sort(key=lambda m: m.timestamp)
        return messages

    def _map_columns(self, fieldnames: List[str]) -> Dict[str, str]:
        """自动映射 CSV 列名到标准字段名。"""
        mapping = {}
        fieldnames_lower = [f.lower() for f in fieldnames]

        for standard, aliases in self.COLUMN_ALIASES.items():
            for alias in aliases:
                if alias in fieldnames_lower:
                    idx = fieldnames_lower.index(alias)
                    mapping[standard] = fieldnames[idx]
                    break

        return mapping

    def _parse_time(self, ts_str: str) -> datetime:
        """解析时间字符串（兼容多种格式）。"""
        ts_str = ts_str.strip()
        formats = [
            "%Y-%m-%d %H:%M:%S",
            "%Y/%m/%d %H:%M:%S",
            "%Y-%m-%d %H:%M",
            "%Y/%m/%d %H:%M",
            "%m/%d/%Y %H:%M:%S",
            "%d/%m/%Y %H:%M:%S",
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%dT%H:%M:%S.%f",
        ]
        for fmt in formats:
            try:
                return datetime.strptime(ts_str, fmt)
            except ValueError:
                continue
        # 如果无法解析，尝试用 ISO 格式
        try:
            return datetime.fromisoformat(ts_str)
        except (ValueError, TypeError):
            return datetime.now()


# ──── SQLite 格式解析（微信备份数据库解密后） ─────────────


class SQLiteParser:
    """解析微信备份数据库（需先解密为明文 SQLite）。

    微信本地数据库加密存储在:
        /data/data/com.tencent.mm/MicroMsg/<hash>/EnMicroMsg.db
    需使用 wechat-dump 等工具先解密后使用本解析器。
    """

    def __init__(self, my_name: str = "我"):
        self.my_name = my_name

    def parse(self, file_path: str) -> List[ChatMessage]:
        """从解密后的 SQLite 数据库中提取聊天记录。"""
        conn = sqlite3.connect(file_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        messages = []

        # 微信数据库的 message 表结构
        try:
            cursor.execute("""
                SELECT
                    createTime / 1000 as timestamp,
                    talker,
                    content,
                    isSend
                FROM message
                WHERE type IN (1, 3)    -- 1=文本消息, 3=图片(可能带文字)
                  AND content IS NOT NULL
                  AND content != ''
                ORDER BY createTime ASC
            """)

            for row in cursor.fetchall():
                try:
                    ts = datetime.fromtimestamp(row["timestamp"])
                except (ValueError, OSError):
                    ts = datetime.now()

                sender = row["talker"]
                content = row["content"]
                is_self = bool(row["isSend"])

                messages.append(ChatMessage(ts, sender, content, is_self))

        finally:
            conn.close()

        return messages


# ──── 解析器工厂 ──────────────────────────────────────────


def create_parser(file_path: str, my_name: str = "我"):
    """根据文件扩展名自动选择合适的解析器。

    Args:
        file_path: 聊天记录文件路径
        my_name: 你在微信中的昵称

    Returns:
        对应的解析器实例
    """
    ext = Path(file_path).suffix.lower()

    if ext in (".txt", ".text", ""):
        return TxtParser(my_name=my_name)
    elif ext == ".csv":
        return CsvParser(my_name=my_name)
    elif ext in (".db", ".sqlite", ".sqlite3"):
        return SQLiteParser(my_name=my_name)
    else:
        # 默认尝试 TXT 解析
        return TxtParser(my_name=my_name)


def parse_chat_file(file_path: str, my_name: str = "我") -> List[ChatMessage]:
    """一键解析聊天记录文件。

    Args:
        file_path: 聊天记录文件路径
        my_name: 你在微信中的昵称

    Returns:
        按时间排序的消息列表
    """
    parser = create_parser(file_path, my_name)
    return parser.parse(file_path)


def save_messages(messages: List[ChatMessage], output_path: str) -> None:
    """将解析后的消息保存为 JSON 文件，便于后续处理。

    Args:
        messages: ChatMessage 列表
        output_path: 输出 JSON 文件路径
    """
    data = [msg.to_dict() for msg in messages]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
