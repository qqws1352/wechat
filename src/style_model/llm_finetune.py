"""
LLM 微调模块 - 基于开源大模型的个性化聊天风格微调。

适用场景：
- 有 NVIDIA GPU（建议 >= 6GB 显存）
- 个人语料量较大（数千条以上消息）
- 追求更自然的对话效果

方案说明：
1. 基座模型: Qwen2.5-0.5B / Qwen2.5-1.5B / ChatGLM3-6B 等
2. 微调方法: LoRA / QLoRA（低秩适配，省显存）
3. 训练数据: 从历史聊天记录构建的对话对

硬件要求：
┌──────────────────────────┬───────────────┬─────────────────┐
│ 模型                      │ 最低显存       │ 推荐显存         │
├──────────────────────────┼───────────────┼─────────────────┤
│ Qwen2.5-0.5B (QLoRA 4bit)│ 2 GB          │ 4 GB            │
│ Qwen2.5-1.5B (QLoRA 4bit)│ 4 GB          │ 6 GB            │
│ Qwen2.5-7B (QLoRA 4bit)  │ 8 GB          │ 12 GB           │
│ ChatGLM3-6B (QLoRA 4bit) │ 8 GB          │ 12 GB           │
└──────────────────────────┴───────────────┴─────────────────┘

注意：本模块提供的是可运行的代码框架。实际运行需先安装依赖：
    pip install torch transformers peft bitsandbytes accelerate datasets modelscope
"""

import os
import json
import gc
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass, field

# 这些 import 仅在 mode=llm 时需要，使用延迟导入避免 mode=simple 时报错


@dataclass
class FinetuneConfig:
    """微调配置。"""
    base_model: str = "qwen2.5-0.5b"
    finetune_method: str = "lora"          # "lora" | "qlora" | "full"
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    num_epochs: int = 3
    learning_rate: float = 2e-4
    batch_size: int = 4
    gradient_accumulation_steps: int = 2
    max_seq_length: int = 512
    quantization: Optional[str] = "4bit"   # None | "4bit" | "8bit"
    warmup_ratio: float = 0.03
    logging_steps: int = 10
    save_steps: int = 200
    output_dir: str = "models/finetuned"
    # 国内用户可使用 modelscope 加速模型下载
    use_modelscope: bool = False


class LLMStyleTrainer:
    """基于 LoRA/QLoRA 的对话风格微调器。

    使用示例:
        trainer = LLMStyleTrainer(FinetuneConfig(base_model="qwen2.5-0.5b"))
        trainer.prepare_training_data(conversations)
        trainer.train()
        trainer.save()
    """

    def __init__(self, config: FinetuneConfig):
        self.config = config
        self.model = None
        self.tokenizer = None
        self.train_dataset = None

    def prepare_training_data(self, conversations: List[dict]) -> None:
        """将对话数据转换为模型训练格式。

        Args:
            conversations: create_training_conversations() 的输出格式
                [{"messages": [{"role": "user", ...}, {"role": "assistant", ...}]}, ...]
        """
        if len(conversations) < 50:
            print(f"[警告] 仅有 {len(conversations)} 条对话数据，建议至少 500 条以获得较好效果")

        self._raw_data = conversations
        print(f"已加载 {len(conversations)} 条对话对用于训练")

    def train(self) -> None:
        """执行 LoRA/QLoRA 微调训练。

        这是训练的核心流程。实际运行需要满足硬件条件。
        """
        # ──── 延迟导入（仅在需要时加载重量级依赖） ────
        try:
            import torch
            from transformers import (
                AutoTokenizer,
                AutoModelForCausalLM,
                TrainingArguments,
                Trainer,
                BitsAndBytesConfig,
                DataCollatorForLanguageModeling,
            )
            from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
            from datasets import Dataset
        except ImportError as e:
            print(f"[错误] 缺少依赖：{e}")
            print("请运行: pip install torch transformers peft bitsandbytes accelerate datasets")
            return

        # ──── 加载模型和分词器 ────
        model_name = self._resolve_model_name()
        print(f"[1/4] 加载基座模型: {model_name}")

        # 量化配置（QLoRA）
        bnb_config = None
        if self.config.quantization == "4bit":
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        elif self.config.quantization == "8bit":
            bnb_config = BitsAndBytesConfig(load_in_8bit=True)

        load_kwargs = {
            "trust_remote_code": True,
            "torch_dtype": torch.float16,
        }
        if bnb_config:
            load_kwargs["quantization_config"] = bnb_config

        # 使用 modelscope 下载（国内加速）
        if self.config.use_modelscope:
            from modelscope import snapshot_download
            model_dir = snapshot_download(model_name)
            self.tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_dir, **load_kwargs
            )
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            self.model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)

        # 设置 pad_token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # ──── 准备 LoRA ────
        print("[2/4] 配置 LoRA 适配器")

        if self.config.quantization:
            # QLoRA: 为量化模型准备训练
            self.model = prepare_model_for_kbit_training(self.model)

        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            target_modules=self._find_lora_targets(),
            bias="none",
        )
        self.model = get_peft_model(self.model, lora_config)
        self.model.print_trainable_parameters()

        # ──── 构建训练数据集 ────
        print("[3/4] 构建训练数据")

        # 使用 ChatML 格式
        formatted_data = []
        for conv in self._raw_data:
            text = self.tokenizer.apply_chat_template(
                conv["messages"],
                tokenize=False,
                add_generation_prompt=False,
            )
            formatted_data.append(text)

        # tokenize
        def tokenize_fn(examples):
            return self.tokenizer(
                examples["text"],
                truncation=True,
                max_length=self.config.max_seq_length,
                padding=False,
            )

        dataset = Dataset.from_dict({"text": formatted_data})
        self.train_dataset = dataset.map(tokenize_fn, batched=True, remove_columns=["text"])

        # ──── 开始训练 ────
        print("[4/4] 开始微调训练...")

        training_args = TrainingArguments(
            output_dir=self.config.output_dir,
            num_train_epochs=self.config.num_epochs,
            per_device_train_batch_size=self.config.batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            learning_rate=self.config.learning_rate,
            warmup_ratio=self.config.warmup_ratio,
            logging_steps=self.config.logging_steps,
            save_steps=self.config.save_steps,
            save_total_limit=2,
            fp16=not bool(self.config.quantization),
            remove_unused_columns=False,
            report_to="none",
        )

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=self.train_dataset,
            data_collator=DataCollatorForLanguageModeling(self.tokenizer, mlm=False),
        )

        trainer.train()

        # 释放内存
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print("训练完成！模型已保存至:", self.config.output_dir)

    def _resolve_model_name(self) -> str:
        """将简短模型名解析为 HuggingFace / ModelScope 上的完整路径。"""
        mapping = {
            "qwen2.5-0.5b": "Qwen/Qwen2.5-0.5B-Instruct",
            "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
            "qwen2.5-7b":   "Qwen/Qwen2.5-7B-Instruct",
            "chatglm3-6b":  "THUDM/chatglm3-6b",
            "baichuan2-7b": "baichuan-inc/Baichuan2-7B-Chat",
        }
        return mapping.get(self.config.base_model, self.config.base_model)

    def _find_lora_targets(self) -> List[str]:
        """自动查找适合 LoRA 的目标模块。

        针对 Qwen 系列和 ChatGLM 系列做了适配。
        """
        try:
            import torch
        except ImportError:
            return ["q_proj", "v_proj"]

        # 常见的目标模块名
        candidates = ["q_proj", "k_proj", "v_proj", "o_proj",
                       "gate_proj", "up_proj", "down_proj"]

        # 查找模型中实际存在的模块
        actual_modules = set()
        for name, _ in self.model.named_modules():
            for cand in candidates:
                if name.endswith(cand):
                    actual_modules.add(cand)

        if actual_modules:
            # 至少要有 q_proj 和 v_proj
            if "q_proj" not in actual_modules:
                return list(actual_modules)
            return list(actual_modules)

        return candidates

    def save(self, output_dir: str = None) -> None:
        """保存微调后的 LoRA 权重。"""
        if output_dir is None:
            output_dir = self.config.output_dir

        if self.model is not None:
            self.model.save_pretrained(output_dir)
            if self.tokenizer is not None:
                self.tokenizer.save_pretrained(output_dir)
            print(f"模型已保存至: {output_dir}")

    def load(self, input_dir: str) -> None:
        """加载已微调的 LoRA 模型。"""
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM
            from peft import PeftModel
        except ImportError:
            print("[错误] 缺少依赖，请安装: transformers peft")
            return

        base_model_name = self._resolve_model_name()
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype="auto",
            trust_remote_code=True,
        )
        self.model = PeftModel.from_pretrained(base_model, input_dir)
        print(f"模型已从 {input_dir} 加载")


# ──── 便捷函数 ────────────────────────────────────────────


def create_finetune_config_from_yaml(config: dict) -> FinetuneConfig:
    """从项目 config.yaml 中的 llm 配置创建 FinetuneConfig。"""
    llm = config.get("model", {}).get("llm", {})
    return FinetuneConfig(
        base_model=llm.get("base_model", "qwen2.5-0.5b"),
        finetune_method=llm.get("finetune_method", "lora"),
        lora_r=llm.get("lora_r", 8),
        lora_alpha=llm.get("lora_alpha", 16),
        num_epochs=llm.get("num_epochs", 3),
        learning_rate=llm.get("learning_rate", 2e-4),
        batch_size=llm.get("batch_size", 4),
        max_seq_length=llm.get("max_seq_length", 512),
        quantization=llm.get("quantization", "4bit"),
        output_dir=str(Path(config.get("model", {}).get("save_dir", "models")) / "finetuned"),
    )
