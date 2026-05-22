"""
文本预处理器 - 为风格建模准备训练数据。

包括：
1. 分词（jieba）
2. N-gram 切分
3. 构建 TF-IDF 文档矩阵（用于检索方案）
4. 构建马尔可夫链转移矩阵（用于马尔可夫方案）
"""

import re
import pickle
import json
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from collections import defaultdict, Counter

import jieba
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class TextPreprocessor:
    """对话文本预处理器。

    为简化模型和 LLM 微调提供统一的文本预处理流水线。
    """

    def __init__(self):
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix: Optional[np.ndarray] = None
        self.documents: List[str] = []
        self.markov_chains: Dict[Tuple[str, ...], Counter] = defaultdict(Counter)

    # ──── TF-IDF 检索相关 ────────────────────────────────

    def build_tfidf_index(self, documents: List[str]) -> None:
        """构建 TF-IDF 索引，用于检索式回复。

        Args:
            documents: 你的所有历史消息文本列表
        """
        self.documents = documents
        self.vectorizer = TfidfVectorizer(
            tokenizer=self._jieba_tokenize,
            max_features=10000,
            norm="l2",
            use_idf=True,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(documents)

    def search_similar(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """检索与 query 最相似的历史消息。

        Args:
            query: 查询文本（对方发来的消息）
            top_k: 返回前 K 个最相似的结果

        Returns:
            [(消息文本, 相似度分数), ...] 列表
        """
        if self.vectorizer is None or self.tfidf_matrix is None:
            return []

        query_vec = self.vectorizer.transform([query])
        # 余弦相似度：矩阵乘法
        similarities = (self.tfidf_matrix @ query_vec.T).toarray().flatten()

        # 取 top_k
        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = []
        for idx in top_indices:
            score = similarities[idx]
            if score > 0:
                results.append((self.documents[idx], float(score)))

        return results

    @staticmethod
    def _jieba_tokenize(text: str) -> List[str]:
        """用于 TF-IDF 的 jieba 分词器。"""
        return [w for w in jieba.cut(text) if len(w.strip()) > 1]

    # ──── 马尔可夫链相关 ─────────────────────────────────

    def build_markov_chain(self, documents: List[str], order: int = 3) -> None:
        """构建 N 阶马尔可夫链转移矩阵。

        原理：统计每个 (N 个词) 前缀后面跟每个词的概率。

        Args:
            documents: 你的所有历史消息文本列表
            order: 马尔可夫链阶数（前缀词数）
        """
        self.markov_order = order
        self.markov_chains = defaultdict(Counter)

        for doc in documents:
            tokens = self._tokenize_for_markov(doc)
            if len(tokens) <= order:
                continue

            for i in range(len(tokens) - order):
                prefix = tuple(tokens[i : i + order])
                next_word = tokens[i + order]
                self.markov_chains[prefix][next_word] += 1

    def generate_markov_sequence(
        self, seed_tokens: List[str], max_len: int = 40
    ) -> str:
        """基于马尔可夫链生成文本序列。

        Args:
            seed_tokens: 起始词序列（用于引导生成方向）
            max_len: 最大生成词数

        Returns:
            生成的文本
        """
        if not self.markov_chains:
            return ""

        # 找到匹配度最高的起始前缀
        order = self.markov_order
        seed_tuple = tuple(seed_tokens[-order:] if len(seed_tokens) >= order
                           else seed_tokens)

        generated = list(seed_tokens)
        current_prefix = seed_tuple

        for _ in range(max_len):
            # 如果前缀不在链中，降阶搜索
            prefix = current_prefix
            while len(prefix) > 0 and prefix not in self.markov_chains:
                prefix = prefix[1:]

            if not prefix:
                # 随机选择一个前缀
                all_prefixes = list(self.markov_chains.keys())
                if not all_prefixes:
                    break
                prefix = all_prefixes[np.random.randint(len(all_prefixes))]

            # 基于概率采样下一个词
            choices = self.markov_chains[prefix]
            total = sum(choices.values())
            if total == 0:
                break

            # 加权随机采样
            words, counts = zip(*choices.items())
            probs = np.array(counts, dtype=float) / total
            next_word = np.random.choice(words, p=probs)

            generated.append(next_word)

            # 更新前缀
            current_prefix = tuple(list(prefix[-(order - 1):]) + [next_word]) if order > 1 else (next_word,)
            if len(current_prefix) < order and order > 1:
                current_prefix = tuple(list(prefix[-(order-len(current_prefix)):]) + list(current_prefix))

        return "".join(generated)

    def _tokenize_for_markov(self, text: str) -> List[str]:
        """为马尔可夫链做分词，保留字符级细节（标点、表情等）。"""
        # 按字符切分，但保留常见多字符组合
        tokens = []
        buf = ""

        for ch in text:
            if ch in "，。！？；：""''（）【】《》…—\n\r\t ":
                if buf:
                    tokens.append(buf)
                    buf = ""
                tokens.append(ch)
            elif '一' <= ch <= '鿿' or '㐀' <= ch <= '䶿':
                # 中文字符
                if buf:
                    tokens.append(buf)
                    buf = ""
                tokens.append(ch)
            else:
                buf += ch

        if buf:
            tokens.append(buf)

        return [t for t in tokens if t.strip()]

    # ──── 序列化 ─────────────────────────────────────────

    def save(self, output_dir: str) -> None:
        """保存所有预处理数据。

        Args:
            output_dir: 输出目录
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # 保存文档列表
        with open(output_dir / "documents.json", "w", encoding="utf-8") as f:
            json.dump(self.documents, f, ensure_ascii=False, indent=2)

        # 保存 TF-IDF 向量器
        if self.vectorizer is not None:
            with open(output_dir / "vectorizer.pkl", "wb") as f:
                pickle.dump(self.vectorizer, f)

        # 保存 TF-IDF 矩阵
        if self.tfidf_matrix is not None:
            with open(output_dir / "tfidf_matrix.npy", "wb") as f:
                np.save(f, self.tfidf_matrix.toarray())

        # 保存马尔可夫链（转为可序列化格式）
        if self.markov_chains:
            serializable = {
                "order": self.markov_order,
                "chains": {
                    "|".join(k): dict(v) for k, v in self.markov_chains.items()
                }
            }
            with open(output_dir / "markov_chain.json", "w", encoding="utf-8") as f:
                json.dump(serializable, f, ensure_ascii=False, indent=2)

    def load(self, input_dir: str) -> None:
        """加载预处理数据。

        Args:
            input_dir: 输入目录
        """
        input_dir = Path(input_dir)

        # 加载文档
        doc_path = input_dir / "documents.json"
        if doc_path.exists():
            with open(doc_path, "r", encoding="utf-8") as f:
                self.documents = json.load(f)

        # 加载 TF-IDF 向量器
        vec_path = input_dir / "vectorizer.pkl"
        if vec_path.exists():
            with open(vec_path, "rb") as f:
                self.vectorizer = pickle.load(f)

        # 加载 TF-IDF 矩阵
        mat_path = input_dir / "tfidf_matrix.npy"
        if mat_path.exists():
            self.tfidf_matrix = np.load(mat_path)

        # 加载马尔可夫链
        mc_path = input_dir / "markov_chain.json"
        if mc_path.exists():
            with open(mc_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.markov_order = data["order"]
            self.markov_chains = defaultdict(Counter)
            for k, v in data["chains"].items():
                self.markov_chains[tuple(k.split("|"))] = Counter(v)
