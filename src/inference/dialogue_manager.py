"""
对话管理器 - 多轮对话上下文管理。

职责：
1. 维护与每个会话对象的对话历史
2. 管理上下文窗口（保留最近 N 轮对话）
3. 为生成器提供格式化后的上下文
"""

from collections import defaultdict, deque
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field


@dataclass
class DialogueTurn:
    """单轮对话记录。"""
    speaker: str       # "me" 或 "other"
    content: str
    timestamp: str = ""


class DialogueManager:
    """多轮对话上下文管理器。

    支持同时管理多个会话（不同聊天对象）。

    使用示例:
        dm = DialogueManager(context_window=10)
        dm.add_message("alice", "你周末有空吗？", "other")
        dm.add_message("alice", "有啊，怎么了", "me")
        context = dm.get_context("alice")  # 获取格式化上下文
    """

    def __init__(self, context_window: int = 10):
        """
        Args:
            context_window: 保留的最近消息数（双向合计）
        """
        self.context_window = context_window
        # session_id -> deque of DialogueTurn
        self._sessions: Dict[str, deque] = defaultdict(
            lambda: deque(maxlen=context_window)
        )

    def add_message(self, session_id: str, content: str, speaker: str = "other") -> None:
        """添加一条消息到会话历史。

        Args:
            session_id: 会话标识（如对方昵称）
            content: 消息内容
            speaker: "me" (自己) 或 "other" (对方)
        """
        turn = DialogueTurn(speaker=speaker, content=content)
        self._sessions[session_id].append(turn)

    def get_context(self, session_id: str) -> List[DialogueTurn]:
        """获取指定会话的历史上下文。

        Args:
            session_id: 会话标识

        Returns:
            按时间排序的对话轮次列表
        """
        return list(self._sessions[session_id])

    def get_formatted_context(self, session_id: str) -> str:
        """获取格式化后的上下文字符串，可直接填入 prompt。

        Args:
            session_id: 会话标识

        Returns:
            格式化的对话历史文本
        """
        history = self.get_context(session_id)
        if not history:
            return ""

        lines = []
        for turn in history:
            if turn.speaker == "other":
                lines.append(f"对方: {turn.content}")
            else:
                lines.append(f"我: {turn.content}")
        return "\n".join(lines)

    def get_last_n(self, session_id: str, n: int = 5) -> List[DialogueTurn]:
        """获取最近 N 轮对话。

        Args:
            session_id: 会话标识
            n: 获取轮数

        Returns:
            最近 N 条对话记录
        """
        history = list(self._sessions[session_id])
        return history[-n:] if len(history) > n else history

    def clear_session(self, session_id: str) -> None:
        """清空指定会话历史。"""
        if session_id in self._sessions:
            del self._sessions[session_id]

    def list_sessions(self) -> List[str]:
        """列出所有活跃的会话 ID。"""
        return list(self._sessions.keys())

    def get_session_summary(self, session_id: str) -> Dict:
        """获取会话摘要信息。

        Returns:
            包含消息数、最后活跃时间等信息的字典
        """
        history = self._sessions.get(session_id, deque())
        return {
            "session_id": session_id,
            "message_count": len(history),
            "my_messages": sum(1 for t in history if t.speaker == "me"),
            "other_messages": sum(1 for t in history if t.speaker == "other"),
        }
