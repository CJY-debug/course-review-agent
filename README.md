# 📚 课程资料复习 Agent

一个基于 RAG 的课程复习助手：上传 PDF / Word 讲义课件，自动切片、向量化建库，然后可以「问问助教」让大模型带引用地回答资料里的内容，或进入「刷题模式」让它基于资料出单选题自测。专治复习资料太散、通用大模型瞎编、光读不测这三大痛点。

## 核心技术栈

| 组件 | 选型 | 说明 |
| --- | --- | --- |
| 前端 | Streamlit | 极简上传 / 问答 / 刷题界面 |
| 大模型 | DeepSeek `deepseek-chat` | 中文强、便宜、OpenAI 兼容 |
| 向量化 | 阿里云百炼 DashScope `text-embedding-v3` | 在线批量向量化 |
| 向量库 | Chroma | 本地持久化，零部署 |
| PDF 解析 | pypdf | 逐页抽取文本 |
| Word 解析 | python-docx | 段落 + 表格抽取 |
| HTTP 客户端 | httpx | 异步调用 + 超时重试 |

> 注：`requirements.txt` 中的 FastAPI / uvicorn 为预留接口层，MVP 阶段未启用，直接跑 Streamlit 即可。

## 项目结构

```
course-review-agent/
├─ app.py              # Streamlit 界面：上传建库 / 问问助教 / 刷题模式
├─ core/
│  ├─ parse.py         # PDF(pypdf) / Word(python-docx) 解析为纯文本
│  ├─ chunk.py         # 200 字切片，相邻重叠 50 字
│  ├─ embed.py         # 百炼在线批量向量化（10 条/批 × 多批并发）
│  ├─ store.py         # Chroma 写入 / 检索
│  ├─ llm.py           # DeepSeek 流式调用（30s 超时 + 重试 + 兜底）
│  ├─ rag.py           # 检索 top4 → 拼 Prompt → 流式问答
│  └─ quize.py         # 出题：JSON 提取校验 + 失败重试
├─ data/
│  ├─ uploads/         # 上传的原始文件（不入库）
│  └─ chroma/          # 向量库持久化（不入库）
├─ .env                # API Key（不入库）
├─ requirements.txt
└─ README.md
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

> 提示：若本机有多个 Python 环境，请确保 `pip` 与 `streamlit` 用同一个解释器，
> 推荐用 `python -m pip install -r requirements.txt`，避免装错环境。

### 2. 配置 .env

在项目根目录创建 `.env`，填入两个 Key（已加入 `.gitignore`，不会提交）：

```bash
DEEPSEEK_API_KEY=你的 DeepSeek Key
DASHSCOPE_API_KEY=你的阿里云百炼 Key
```

### 3. 运行

```bash
streamlit run app.py
```

然后：上传 PDF / Word → 点「开始建库」→ 切到「💬 问问助教」提问，或「📝 刷题模式」输入主题出题。

## 工程化亮点

- **统一解析流水线**：PDF / Word 都归一成纯文本，共用同一套「切片 → 向量化 → 入库」，来源用文件名前缀区分。
- **批量向量化提速**：百炼单次最多 10 条，内部按批并发（信号量 5），并支持进度回调驱动前端进度条。
- **流式 + 兜底**：DeepSeek 流式输出，30 秒超时，5xx / 429 自动重试一次，失败返回固定文案，绝不把堆栈抛给前端。
- **引用可追溯**：检索 top4 编号 `[1][2]`，强制模型句末标注引用；资料无依据时明确回答「资料中没有」。
- **出题防崩**：JSON 三级提取（直接解析 → 代码块 → 首尾花括号）+ 字段校验 + 解析失败重试，仍失败返回「重新生成」。
- **幂等入库**：`chunk_id` 用文件名前缀保证跨文件唯一，写入用 upsert，重复建库不报错、不产生重复数据。
- **全局兜底原则**：任何异常都落到统一友好文案，不把用户打到崩溃页。
