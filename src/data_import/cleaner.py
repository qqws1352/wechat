"""
文本清洗与预处理模块。

对解析后的聊天消息执行：
1. 去除系统消息、红包提示、语音/图片占位等
2. 统一文本格式（全角/半角、空白符）
3. 过滤过短或过长消息
4. 提取纯"我的消息"作为风格语料
"""

import re
from typing import List

from .parser import ChatMessage


class MessageCleaner:
    """聊天消息清洗器。

    负责从解析后的消息中清洗噪声、提取有效文本。
    """

    # 需要过滤的系统消息模式
    SYSTEM_PATTERNS = [
        re.compile(r"你(已|已经)添加了.*为好友"),
        re.compile(r"你(已|已经)通过了.*的好友验证"),
        re.compile(r"对方已开启好友验证"),
        re.compile(r"以上是打招呼的内容"),
        re.compile(r"\[.*?\]"),                          # [图片][语音][动画表情]等占位
        re.compile(r"发送了一条(语音|视频|聊天|文件)"),
        re.compile(r"该消息类型暂不支持查看"),
        re.compile(r"你撤回了一条消息"),
        re.compile(r"「.*?」撤回了一条消息"),
        re.compile(r".*?(撤回了一条消息)"),
        re.compile(r"你(刚才|)收到一个(红包|转账)"),
        re.compile(r"视频聊天$"),
        re.compile(r"语音通话$"),
        re.compile(r"已结束$"),
        re.compile(r"<msg>.*?</msg>"),                   # 富文本 XML
        re.compile(r"http[s]?://\S+"),                   # URL 链接（可选过滤）
    ]

    def __init__(
        self,
        min_msg_len: int = 2,
        max_msg_len: int = 2000,
        filter_system: bool = True,
        filter_urls: bool = False,
    ):
        """
        Args:
            min_msg_len: 最短有效消息长度（字符）
            max_msg_len: 最长有效消息长度（字符）
            filter_system: 是否过滤系统消息
            filter_urls: 是否过滤含 URL 的消息
        """
        self.min_msg_len = min_msg_len
        self.max_msg_len = max_msg_len
        self.filter_system = filter_system
        self.filter_urls = filter_urls

    def clean(self, messages: List[ChatMessage]) -> List[ChatMessage]:
        """清洗消息列表。

        Args:
            messages: 原始消息列表

        Returns:
            清洗后的消息列表
        """
        cleaned = []
        for msg in messages:
            content = msg.content.strip()

            # 去除空消息
            if not content:
                continue

            # 长度过滤
            if len(content) < self.min_msg_len:
                continue
            if len(content) > self.max_msg_len:
                # 对过长消息截断保留
                content = content[: self.max_msg_len]

            # 系统消息过滤
            if self.filter_system and self._is_system_message(content):
                continue

            # URL 过滤
            if self.filter_urls and self._contains_url(content):
                continue

            # 创建清洗后的消息（保留原时间戳和发送者）
            cleaned.append(ChatMessage(
                timestamp=msg.timestamp,
                sender=msg.sender,
                content=self._normalize_text(content),
                is_self=msg.is_self,
            ))

        return cleaned

    def _is_system_message(self, text: str) -> bool:
        """判断是否为系统消息。"""
        for pattern in self.SYSTEM_PATTERNS:
            if pattern.search(text):
                return True
        return False

    def _contains_url(self, text: str) -> bool:
        """判断是否包含 URL。"""
        return bool(re.search(r"https?://\S+", text))

    def _normalize_text(self, text: str) -> str:
        """文本规范化。

        - 统一换行为单个换行符
        - 合并多余空白
        - 去除首尾空白
        """
        # 统一换行
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        # 合并连续空行
        text = re.sub(r"\n{3,}", "\n\n", text)
        # 合并连续空格（但不影响换行）
        text = re.sub(r"[ \t]{2,}", " ", text)
        return text.strip()


def extract_my_messages(
    messages: List[ChatMessage],
    my_name: str = "我",
) -> List[str]:
    """从消息列表中提取仅属于自己的文本消息。

    这是构建个人风格语料的核心步骤。

    Args:
        messages: 清洗后的消息列表
        my_name: 你的微信昵称

    Returns:
        仅包含自己发送的消息文本列表，按时间排序
    """
    return [msg.content for msg in messages if msg.is_self or msg.sender == my_name]


def extract_dialogues(
    messages: List[ChatMessage],
    my_name: str = "我",
    context_size: int = 1,
) -> List[dict]:
    """从消息列表中提取对话对。

    用于 LLM 微调时构造训练数据。

    Args:
        messages: 清洗后的消息列表
        my_name: 你的微信昵称
        context_size: 上下文消息数（对方最近的 N 条消息）

    Returns:
        对话对列表，每个元素为 {"context": [...], "response": "..."}
    """
    dialogues = []
    context = []

    for msg in messages:
        if msg.is_self or msg.sender == my_name:
            if context:  # 有对方的消息在前，构成对话对
                dialogues.append({
                    "context": list(context[-context_size:]),
                    "response": msg.content,
                })
            context = []  # 自己的回复后清空上下文
        else:
            context.append(msg.content)

    return dialogues


def create_training_conversations(
    messages: List[ChatMessage],
    my_name: str = "我",
    max_context: int = 5,
) -> List[dict]:
    """构造 LLM 微调格式的对话数据。

    输出格式适配 ChatML / ShareGPT 格式：
        {"messages": [
            {"role": "user", "content": "对方的话"},
            {"role": "assistant", "content": "我的回复"}
        ]}

    Args:
        messages: 清洗后的消息列表
        my_name: 你的微信昵称
        max_context: 最大上下文轮次

    Returns:
        对话数据列表
    """
    conversation = []
    context_messages = []

    for msg in messages:
        if msg.is_self or msg.sender == my_name:
            # "我"的回复
            if context_messages:
                # 合并最近 N 条对方消息作为输入
                user_input = " | ".join(context_messages[-max_context:])
                conversation.append({
                    "messages": [
                        {"role": "user", "content": user_input},
                        {"role": "assistant", "content": msg.content},
                    ]
                })
                context_messages = []  # 清空等待下一次对话
        else:
            # 对方的消息
            context_messages.append(msg.content)

    return conversation
