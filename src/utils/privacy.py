"""
隐私与安全模块 - 敏感信息过滤。
所有数据本地处理，不上传云端。
"""

import re
from typing import List


# 内置敏感信息正则模式
_BUILTIN_PATTERNS: List[str] = [
    r"1[3-9]\d{9}",                      # 中国大陆手机号
    r"\d{3}-\d{4}-\d{4}",                # 电话号码（带连字符）
    r"\d{17}[\dXx]",                     # 18位身份证号
    r"\d{16,19}",                        # 银行卡号（16-19位数字）
    r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}",  # 邮箱
    r"(?:\d{1,3}\.){3}\d{1,3}",          # IPv4 地址
]


class PrivacyFilter:
    """敏感信息过滤器。

    用于在数据导入和生成回复时过滤敏感信息。
    所有过滤操作均在本地完成，不涉及网络传输。
    """

    def __init__(self, replacement: str = "***", extra_patterns: List[str] = None):
        """
        Args:
            replacement: 替换敏感信息时使用的占位字符串
            extra_patterns: 用户自定义的额外正则模式
        """
        self.replacement = replacement
        patterns = list(_BUILTIN_PATTERNS)
        if extra_patterns:
            patterns.extend(extra_patterns)
        # 编译正则，提升批量处理性能
        self._compiled = [re.compile(p) for p in patterns]

    def filter_text(self, text: str) -> str:
        """对单条文本执行敏感信息过滤。

        Args:
            text: 原始文本

        Returns:
            过滤后的文本
        """
        for pattern in self._compiled:
            text = pattern.sub(self.replacement, text)
        return text

    def filter_batch(self, texts: List[str]) -> List[str]:
        """批量过滤。

        Args:
            texts: 原始文本列表

        Returns:
            过滤后的文本列表
        """
        return [self.filter_text(t) for t in texts]

    def has_sensitive(self, text: str) -> bool:
        """检查文本是否包含敏感信息。

        Returns:
            True 如果包含敏感信息
        """
        for pattern in self._compiled:
            if pattern.search(text):
                return True
        return False


def create_filter_from_config(config: dict) -> PrivacyFilter:
    """根据配置创建隐私过滤器。"""
    pc = config.get("privacy", {})
    return PrivacyFilter(
        replacement=pc.get("replacement", "***"),
        extra_patterns=pc.get("extra_patterns", []),
    )
