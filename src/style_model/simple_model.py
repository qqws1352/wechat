"""
简化风格模型 - 基于 TF-IDF 检索 + 马尔可夫链生成。

适用场景：
- 不需要 GPU
- 个人语料量较小（几千～几万条消息）
- 作为 LLM 微调方案的降级备选

核心思路：
1. 用 TF-IDF 找到对方消息与历史语料中最相似的场景
2. 以相似场景的历史回复作为模板/种子
3. 用马尔可夫链生成个性化变体
"""

import random
from typing import List, Tuple, Optional

import numpy as np

from .preprocessor import TextPreprocessor


class SimpleStyleModel:
    """简化风格模仿模型。

    组合 TF-IDF 检索和马尔可夫链生成，
    实现无需 GPU 的对话风格模仿。
    """

    def __init__(
        self,
        preprocessor: TextPreprocessor = None,
        markov_order: int = 3,
        retrieval_top_k: int = 10,
        max_response_len: int = 200,
        temperature: float = 0.8,
    ):
        """
        Args:
            preprocessor: 已构建索引的 TextPreprocessor 实例
            markov_order: 马尔可夫链阶数
            retrieval_top_k: 检索候选数
            max_response_len: 最大回复长度
            temperature: 生成随机性（越高越随机）
        """
        self.preprocessor = preprocessor or TextPreprocessor()
        self.markov_order = markov_order
        self.retrieval_top_k = retrieval_top_k
        self.max_response_len = max_response_len
        self.temperature = temperature

    def generate_reply(self, incoming_message: str) -> str:
        """根据对方的消息生成模仿你风格的回复。

        生成策略（按优先级）：
        1. 检索最相似 → 直接复用（40%概率）
        2. 检索最相似 → 作为马尔可夫种子生成变体（40%概率）
        3. 随机抽取历史回复（20%概率，保证多样性）

        Args:
            incoming_message: 对方发来的消息

        Returns:
            模仿你风格的回复
        """
        # 检索相似历史场景
        similar = self.preprocessor.search_similar(
            incoming_message, top_k=self.retrieval_top_k
        )

        if not similar:
            # 没有任何历史数据，返回占位
            return self._random_fallback()

        # 根据温度决定生成策略
        rand = random.random() * self.temperature

        if rand < 0.4 and len(similar) > 0:
            # 策略1: 直接复用最相似的回复
            return similar[0][0]
        elif rand < 0.8 and len(similar) > 0:
            # 策略2: 用相似回复做马尔可夫种子生成变体
            seed_text = random.choice(similar[:3])[0]
            return self._markov_variant(seed_text)
        else:
            # 策略3: 随机历史回复
            return self._random_fallback()

    def _markov_variant(self, seed_text: str) -> str:
        """基于种子文本，通过马尔可夫链生成变体。

        Args:
            seed_text: 种子文本（历史中类似的回复）

        Returns:
            生成的变体文本
        """
        tokens = self.preprocessor._tokenize_for_markov(seed_text)
        if len(tokens) < 3:
            return seed_text

        # 用种子的前几个词引导生成
        seed_tokens = tokens[: self.markov_order]
        generated = self.preprocessor.generate_markov_sequence(
            seed_tokens, max_len=min(self.max_response_len // 3, 40)
        )

        if len(generated) < 3:
            return seed_text
        return generated

    def _random_fallback(self) -> str:
        """从历史语料中随机选取一条作为回复。"""
        if self.preprocessor.documents:
            return random.choice(self.preprocessor.documents)
        return "哈哈"  # 最终兜底

    def save(self, output_dir: str) -> None:
        """保存模型数据。"""
        self.preprocessor.save(output_dir)

    def load(self, input_dir: str) -> None:
        """加载模型数据。"""
        self.preprocessor.load(input_dir)
