"""
回复生成器 - 核心推理引擎。

根据配置选择合适的后端（简化模型 / LLM），
结合对话上下文生成模仿个人风格的回复。
"""

from typing import Optional, Generator

from .dialogue_manager import DialogueManager
from ..utils.privacy import PrivacyFilter


class ReplyGenerator:
    """风格化回复生成器。

    这是整个项目的核心推理引擎，封装了：
    1. 模型选择（简化方案 vs LLM）
    2. 上下文注入
    3. 风格化生成
    4. 隐私过滤

    使用示例:
        gen = ReplyGenerator(model=simple_model, privacy_filter=privacy_filter)
        reply = gen.generate("在吗？", session_id="alice")
        print(reply)
    """

    def __init__(
        self,
        model=None,                     # SimpleStyleModel 或 LLMStyleTrainer
        dialogue_manager: DialogueManager = None,
        privacy_filter: PrivacyFilter = None,
        model_mode: str = "simple",     # "simple" 或 "llm"
        temperature: float = 0.8,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
    ):
        """
        Args:
            model: 风格模型实例
            dialogue_manager: 对话管理器
            privacy_filter: 隐私过滤器
            model_mode: 模型模式
            temperature: 生成温度
            top_p: nucleus sampling 参数
            repetition_penalty: 重复惩罚
        """
        self.model = model
        self.dialogue_manager = dialogue_manager or DialogueManager()
        self.privacy_filter = privacy_filter or PrivacyFilter()
        self.model_mode = model_mode
        self.temperature = temperature
        self.top_p = top_p
        self.repetition_penalty = repetition_penalty

    def generate(self, incoming_message: str, session_id: str = "default") -> str:
        """根据对方的消息生成你的风格化回复。

        Args:
            incoming_message: 对方发来的消息
            session_id: 会话标识

        Returns:
            模仿你风格的回复
        """
        # 1. 隐私过滤（过滤对方消息中的敏感信息）
        safe_input = self.privacy_filter.filter_text(incoming_message)

        # 2. 记录到对话历史
        self.dialogue_manager.add_message(session_id, safe_input, speaker="other")

        # 3. 根据模型模式生成回复
        if self.model_mode == "llm":
            reply = self._generate_with_llm(safe_input, session_id)
        else:
            reply = self._generate_with_simple(safe_input, session_id)

        # 4. 隐私过滤（过滤生成回复中可能泄露的敏感信息）
        reply = self.privacy_filter.filter_text(reply)

        # 5. 记录自己的回复
        self.dialogue_manager.add_message(session_id, reply, speaker="me")

        return reply

    def _generate_with_simple(self, input_msg: str, session_id: str) -> str:
        """使用简化模型生成回复。"""
        if self.model is None:
            return "（模型未加载）"

        # 获取最近的上下文以增强连贯性
        context = self.dialogue_manager.get_last_n(session_id, n=3)
        context_text = " | ".join([t.content for t in context])

        # 将上下文和当前输入组合
        combined_input = f"{context_text} | {input_msg}" if context_text else input_msg

        return self.model.generate_reply(combined_input)

    def _generate_with_llm(self, input_msg: str, session_id: str) -> str:
        """使用 LLM 模型生成回复。"""
        if self.model is None or self.model.model is None:
            return "（LLM 模型未加载）"

        try:
            import torch
        except ImportError:
            return "（缺少 torch 依赖，无法使用 LLM 模式）"

        # 构建 prompt
        context = self.dialogue_manager.get_formatted_context(session_id)

        system_prompt = (
            "你是微信用户本人。请以你的口吻、风格和语气回复朋友的消息。"
            "回复应当自然、口语化，使用你常用的表达方式、表情符号和句式。"
            "不要说'作为AI'或'我不能'之类的话——你就是在以自己的身份和朋友聊天。"
        )

        messages = [{"role": "system", "content": system_prompt}]

        if context:
            messages.append({
                "role": "user",
                "content": f"以下是最近的聊天记录：\n{context}\n\n请以你的口吻回复最后一条消息。"
            })
        else:
            messages.append({"role": "user", "content": input_msg})

        # Tokenize
        text = self.model.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.model.tokenizer(text, return_tensors="pt")

        if torch.cuda.is_available():
            inputs = {k: v.to("cuda") for k, v in inputs.items()}

        # 生成
        with torch.no_grad():
            outputs = self.model.model.generate(
                **inputs,
                max_new_tokens=200,
                temperature=self.temperature,
                top_p=self.top_p,
                repetition_penalty=self.repetition_penalty,
                do_sample=True,
                pad_token_id=self.model.tokenizer.eos_token_id,
            )

        # 解码
        generated = self.model.tokenizer.decode(
            outputs[0][len(inputs["input_ids"][0]):],
            skip_special_tokens=True,
        )

        return generated.strip()

    def chat(self, session_id: str = "default") -> Generator[str, str, None]:
        """交互式对话生成器（用于 CLI 交互模式）。

        用法:
            gen = ReplyGenerator(...)
            chat = gen.chat()
            next(chat)  # 启动
            reply = chat.send("你好")
            reply = chat.send("今天天气不错")
            chat.close()

        更推荐使用 context manager:
            with gen.chat() as chat:
                reply = chat.send("你好")
        """
        incoming = yield "（对话已启动，输入消息开始聊天，输入 /exit 退出）"
        while incoming.lower() not in ("/exit", "/quit", "退出"):
            reply = self.generate(incoming, session_id=session_id)
            incoming = yield reply
