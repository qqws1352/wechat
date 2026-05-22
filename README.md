# 微信风格模仿与自动对话工具

基于个人微信聊天记录的对话风格模仿系统。导入你的聊天记录，构建风格模型，然后用你的口吻自动回复消息。

---

## 整体技术架构

```
┌──────────────────────────────────────────────────────────────────┐
│                         用户接口层                               │
│  ┌──────────┐    ┌──────────────┐    ┌───────────────────┐      │
│  │   CLI    │    │  HTTP API    │    │  GUI (Gradio)     │      │
│  │ 命令行   │    │  RESTful     │    │  Web 聊天界面     │      │
│  └────┬─────┘    └──────┬───────┘    └────────┬──────────┘      │
│       │                 │                     │                  │
├───────┴─────────────────┴─────────────────────┴──────────────────┤
│                       推理引擎层                                  │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              ReplyGenerator (回复生成器)                   │   │
│  │  ┌──────────────┐  ┌───────────────┐  ┌──────────────┐  │   │
│  │  │ 上下文管理    │  │  模型调度      │  │  隐私过滤    │  │   │
│  │  │ DialogueMgr  │  │  simple/llm   │  │  Privacy     │  │   │
│  │  └──────────────┘  └───────────────┘  └──────────────┘  │   │
│  └──────────────────────────────────────────────────────────┘   │
├──────────────────────────────────────────────────────────────────┤
│                       风格模型层                                  │
│  ┌─────────────────────┐    ┌──────────────────────────────┐    │
│  │  简化方案 (CPU)      │    │  LLM 方案 (GPU)              │    │
│  │  TF-IDF + 马尔可夫链 │    │  Qwen2.5 / ChatGLM3         │    │
│  │  SimpleStyleModel    │    │  LoRA / QLoRA 微调          │    │
│  └─────────┬───────────┘    └──────────────┬───────────────┘    │
│            └───────────────┬───────────────┘                     │
│                   TextPreprocessor (预处理器)                    │
├──────────────────────────────────────────────────────────────────┤
│                       数据处理层                                  │
│  ┌──────────────────┐  ┌──────────────┐  ┌──────────────┐      │
│  │  Parser (解析器) │  │ Cleaner      │  │ 对话提取     │      │
│  │  TXT/CSV/SQLite  │  │ 清洗/标准化  │  │ 上下文配对   │      │
│  └──────────────────┘  └──────────────┘  └──────────────┘      │
├──────────────────────────────────────────────────────────────────┤
│                       数据存储层                                  │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────┐    │
│  │ raw/     │  │processed/│  │ models/  │  │ config.yaml  │    │
│  │ 原始记录 │  │ JSON/NPY │  │ pkl/json │  │ YAML 配置    │    │
│  └──────────┘  └──────────┘  └──────────┘  └──────────────┘    │
└──────────────────────────────────────────────────────────────────┘
```

### 数据流

```
微信导出文件 (txt/csv/db)
        │
        ▼
  [Parser] 解析 → ChatMessage 列表 (timestamp, sender, content, is_self)
        │
        ▼
  [Cleaner] 清洗 → 去除系统消息/占位符 → 文本规范化
        │
        ▼
  [提取] extract_my_messages() → 仅我的消息文本列表
  [提取] extract_dialogues()    → 对话对 (context → response)
        │
        ├──────────────────────────────────────┐
        ▼                                      ▼
  [简化方案]                              [LLM 方案]
  TextPreprocessor                       LLMStyleTrainer
  ├─ build_tfidf_index()                 ├─ prepare_training_data()
  ├─ build_markov_chain()                ├─ train() (LoRA/QLoRA)
  └─ save()                              └─ save()
        │                                      │
        ├──────────────────────────────────────┘
        ▼
  [ReplyGenerator]
  ├─ 接收对方消息 → PrivacyFilter
  ├─ 查 DialogueManager 获取上下文
  ├─ 调用模型生成回复
  └─ 返回过滤后的回复
```

---

## 项目目录结构

```
wechat_style_mimic/
├── README.md                       # 项目文档（本文件）
├── requirements.txt                # Python 依赖列表
├── config.yaml                     # 配置文件
│
├── data/
│   ├── raw/                        # 原始聊天记录文件（放入微信导出的 txt/csv）
│   └── processed/                  # 处理后的数据（自动生成）
│       ├── documents.json          #   清洗后的消息文本
│       ├── vectorizer.pkl          #   TF-IDF 向量器
│       ├── tfidf_matrix.npy        #   TF-IDF 矩阵
│       └── markov_chain.json       #   马尔可夫链数据
│
├── models/                         # 模型文件
│   └── finetuned/                  #   微调后的 LoRA 权重（LLM 方案）
│
├── src/
│   ├── __init__.py
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── config.py               # 配置加载与管理
│   │   └── privacy.py              # 敏感信息过滤
│   │
│   ├── data_import/
│   │   ├── __init__.py
│   │   ├── parser.py               # 聊天记录解析器（TXT/CSV/SQLite）
│   │   └── cleaner.py              # 文本清洗与对话提取
│   │
│   ├── style_model/
│   │   ├── __init__.py
│   │   ├── preprocessor.py         # TF-IDF 索引 / 马尔可夫链构建
│   │   ├── simple_model.py         # 简化风格模型（检索+马尔可夫）
│   │   └── llm_finetune.py         # LLM 微调模块（LoRA/QLoRA）
│   │
│   ├── inference/
│   │   ├── __init__.py
│   │   ├── dialogue_manager.py     # 多轮对话上下文管理
│   │   └── generator.py            # 回复生成器（核心推理引擎）
│   │
│   └── api/
│       ├── __init__.py
│       ├── cli.py                  # 命令行交互界面
│       ├── http_api.py             # HTTP API 服务（FastAPI）
│       └── gui.py                  # Web GUI（Gradio）
│
└── tests/                          # 单元测试
```

---

## 分步骤实现过程

### 第一步：安装依赖

```bash
# 基础依赖（必装）
pip install pandas jieba scikit-learn numpy pyyaml rich python-dateutil

# LLM 微调依赖（仅使用 mode=llm 时需要）
pip install torch transformers peft bitsandbytes accelerate datasets

# HTTP API 依赖（仅使用 API 时需要）
pip install fastapi uvicorn

# GUI 依赖（仅使用 GUI 时需要）
pip install gradio

# 国内用户加速模型下载（可选）
pip install modelscope
```

### 第二步：准备数据

1. 在 PC 微信中，打开你和某个联系人的聊天窗口
2. 点击右上角 "..." → "聊天记录备份与迁移" → "备份到电脑" 或使用微信聊天记录导出工具
3. 将导出的 txt 或 csv 文件放入 `data/raw/` 目录

微信 TXT 导出的标准格式示例：
```
2024-01-15 14:30:22 张三
今天天气真好

2024-01-15 14:30:25 我
是啊，要不出去走走
```

### 第三步：导入数据并构建模型

```bash
# 方式一：通过 CLI 命令导入
python -m src.api.cli --import data/raw/chat.txt --my-name "我"

# 方式二：直接运行 CLI 交互模式（自动检测并构建模型）
python -m src.api.cli
```

### 第四步：开始使用

```bash
# 命令行交互式对话
python -m src.api.cli --session 张三

# 单次回复
python -m src.api.cli --oneshot "明天有空吗？"

# 启动 HTTP API 服务
python -m src.api.http_api --port 8765

# 启动 Web GUI
python -m src.api.gui
```

---

## 核心代码示例

### 数据导入与清洗

```python
from src.data_import.parser import parse_chat_file
from src.data_import.cleaner import MessageCleaner, extract_my_messages

# 解析微信导出的 txt 文件
messages = parse_chat_file("data/raw/chat.txt", my_name="我")

# 清洗：去除系统消息、占位符、过短消息
cleaner = MessageCleaner(min_msg_len=2, max_msg_len=2000)
cleaned = cleaner.clean(messages)

# 提取仅属于自己的消息
my_messages = extract_my_messages(cleaned, my_name="我")
print(f"共提取 {len(my_messages)} 条你的消息")
```

### 构建风格模型（简化方案）

```python
from src.style_model.preprocessor import TextPreprocessor
from src.style_model.simple_model import SimpleStyleModel

preprocessor = TextPreprocessor()
preprocessor.build_tfidf_index(my_messages)
preprocessor.build_markov_chain(my_messages, order=3)

model = SimpleStyleModel(preprocessor=preprocessor)

# 生成回复
reply = model.generate_reply("今天有空吗？")
print(reply)
```

### 多轮对话生成

```python
from src.inference.dialogue_manager import DialogueManager
from src.inference.generator import ReplyGenerator
from src.utils.privacy import PrivacyFilter

dm = DialogueManager(context_window=10)
privacy = PrivacyFilter()
generator = ReplyGenerator(model=model, dialogue_manager=dm, privacy_filter=privacy)

# 多轮对话
print(generator.generate("在吗？", session_id="alice"))
print(generator.generate("周末去哪玩？", session_id="alice"))
print(generator.generate("好的，到时候见", session_id="alice"))
```

### LLM 微调（高级方案）

```python
from src.style_model.llm_finetune import LLMStyleTrainer, FinetuneConfig
from src.data_import.cleaner import create_training_conversations

# 构造对话对
conversations = create_training_conversations(cleaned_messages, my_name="我")

# 配置微调
config = FinetuneConfig(
    base_model="qwen2.5-0.5b",
    finetune_method="lora",
    lora_r=8,
    num_epochs=3,
)

trainer = LLMStyleTrainer(config)
trainer.prepare_training_data(conversations)
trainer.train()
trainer.save("models/finetuned/")
```

---

## 硬件要求与降级方案

| 使用场景 | 最低配置 | 推荐配置 | 模型方案 |
|---------|---------|---------|---------|
| 基础体验 | CPU 2核, 4GB RAM | CPU 4核, 8GB RAM | 简化方案 (TF-IDF + 马尔可夫链) |
| LLM 入门 | GPU 4GB VRAM | GPU 6GB VRAM | Qwen2.5-0.5B + QLoRA 4bit |
| LLM 良好 | GPU 8GB VRAM | GPU 12GB VRAM | Qwen2.5-1.5B + QLoRA 4bit |
| LLM 最佳 | GPU 16GB VRAM | GPU 24GB VRAM | Qwen2.5-7B 全参数微调 |

### 降级路径

```
有 NVIDIA GPU (≥6GB VRAM)?
    ├── 是 → Qwen2.5-0.5B/1.5B + QLoRA 微调
    │         ├── 显存不足? → 减小 batch_size, 降低 max_seq_length
    │         └── 还是不行? → 降到简化方案
    │
    └── 否 → 简化方案 (TF-IDF + 马尔可夫链)
              ├── 效果不够好? → 尝试 Google Colab 免费 GPU 微调
              └── 语料太少? → 收集更多聊天记录
```

### 语料量建议

| 消息数量 | 效果预估 |
|---------|---------|
| < 100 条 | 效果较差，仅能复用原句 |
| 100-1000 条 | 简化方案可用，LLM 微调不推荐 |
| 1000-5000 条 | 简化方案较好，LLM 微调可尝试 |
| 5000-50000 条 | LLM 微调效果好 |
| > 50000 条 | 效果最好，可训练独特的个人风格 |

---

## 法律与平台规则风险提醒

### 法律合规
1. **个人信息保护法**：本项目处理的聊天记录属于个人信息，应仅在个人设备本地处理，不得将数据用于商业目的
2. **网络安全法**：生成的对话内容不得用于诈骗、骚扰、虚假宣传等违法用途
3. **民法典 - 人格权**：模仿他人对话风格可能涉及人格权问题。如果是模仿你自己的风格用于自动回复，需告知对方你使用了 AI 辅助
4. **数据安全**：如果你导出的是他人的聊天记录，需取得对方同意

### 微信平台规则
1. 微信《软件许可及服务协议》禁止使用外挂、脚本、自动化工具操作微信账号
2. 如将本工具生成的内容用于微信自动回复（如微信机器人），可能违反平台规则导致封号
3. 微信明确禁止使用任何非官方客户端或自动化工具

### 合规建议
1. **学习研究限定**：本项目仅限个人学习和技术研究，不建议用于实际微信对话中
2. **告知义务**：如果使用 AI 辅助回复，建议告知对方
3. **本地处理**：确保所有数据在本地处理，不上传云端
4. **拒绝违法用途**：严禁用于骚扰、诈骗、冒充他人身份等违法用途
5. **安全防护**：如构建 API 服务，务必绑定 127.0.0.1，不要暴露到公网
6. **定期清理**：建议定期清理处理后的数据，减少隐私泄露风险

---

## 配置文件说明

编辑 `config.yaml` 调整各项参数：

```yaml
# 数据配置 - 设置你的微信昵称
data:
  my_name: "我"          # 改为你的微信昵称

# 模型选择
model:
  mode: "simple"         # "simple" (无需GPU) 或 "llm" (需要GPU)

# 简化模型参数
  simple:
    markov_order: 3      # 马尔可夫链阶数（越大越连贯但越接近原文）
    retrieval_top_k: 10  # 检索候选数
    max_response_len: 200

# LLM 微调参数
  llm:
    base_model: "qwen2.5-0.5b"  # 基座模型
    finetune_method: "lora"
    lora_r: 8
    num_epochs: 3

# 推理参数
inference:
  context_window: 10     # 上下文窗口（保留最近N条消息）
  temperature: 0.8       # 生成随机性（越高越随机）

# 隐私
privacy:
  enable_filter: true    # 启用敏感信息过滤
```

---

## API 接口说明

启动 HTTP API 后，访问 `http://127.0.0.1:8765/docs` 查看 Swagger 文档。

### 主要接口

```bash
# 生成回复
curl -X POST http://127.0.0.1:8765/api/generate \
  -H "Content-Type: application/json" \
  -d '{"message": "明天有空吗？", "session_id": "alice"}'

# 返回
{"reply": "有啊，怎么了？", "session_id": "alice"}

# 获取会话历史
curl http://127.0.0.1:8765/api/chat/alice/history

# 列出所有会话
curl http://127.0.0.1:8765/api/sessions
```

---

## 常见问题

**Q: 为什么我的回复效果不好？**
A: 可能原因：(1) 语料量不足（建议 ≥ 500 条）(2) 马尔可夫阶数设置不当（尝试 2~4）(3) 对方的消息风格与历史聊天差异过大。

**Q: 支持导入微信数据库吗？**
A: 支持的格式包括微信 PC 版导出的 txt、csv，以及解密后的 SQLite 数据库。需要使用额外工具先解密微信加密的数据库。

**Q: 能不能部署到服务器上？**
A: 可以部署，但强烈建议只绑定 localhost。如果必须远程访问，请加入身份验证和使用 HTTPS。

**Q: 和真实的微信聊天有多像？**
A: 简化方案能捕捉常用词汇和短语模式，约 40-60% 的相似度。LLM 微调方案效果更自然，可达 60-80%。完全以假乱真在当前技术水平下仍不现实。
