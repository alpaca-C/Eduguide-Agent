# EduGuide · 教材学习 Agent

[![GitHub Actions CI](https://github.com/alpaca-C/Eduguide-Agent/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/alpaca-C/Eduguide-Agent/actions/workflows/ci.yml)
[![Codecov 代码覆盖率](https://codecov.io/gh/alpaca-C/Eduguide-Agent/branch/main/graph/badge.svg)](https://codecov.io/gh/alpaca-C/Eduguide-Agent)

选中教材和实验讲义，问一句「转账时突然断电，提交前后分别该怎么恢复？」EduGuide 可以从指定资料中找出依据，解释两个场景的区别，再按章节生成练习，帮你检查是否真正理解了原子性与持久性。

**[观看 53 秒演示](docs/media/eduguide.mp4)**　·　[问答流程](#问答流程)　·　[离线评测](#离线评测)　·　[本地运行](#本地运行)

[![在两份资料中比较事务提交前后的故障恢复策略](docs/media/qa.png)](docs/media/eduguide.mp4)

<details>
<summary>查看题集、参考章节与批改结果</summary>

![按教材查看练习题，题目附有章节和页码](docs/media/quiz.png)

![提交练习后，逐题查看答案、知识点和错误解析](docs/media/practice.png)

</details>

截图和无声短片使用本项目的 Vue 前端与模拟接口数据。短片中的等待时间、回答和评分仅用于演示交互。下方评测来自独立的离线实验。

## 问答流程

```mermaid
flowchart TD
    Q["问题、附件与教材范围"] --> C["构建共享上下文"]
    C --> R["并行执行问题路由和查询改写"]
    R -->|简单对话| D["直接回答"]
    R -->|资料问答| S["并发检索与证据综合"]
    R -->|多步求解| P["规划子任务并校验结构"]
    P --> E["按依赖分层，同层并发执行"]
    E --> T["结合前序结论选择工具和检索词"]
    T --> A{"单个结论且无附件？"}
    A -->|是| F["直接返回结论"]
    A -->|否| M["合并结论与附件证据"]
    D --> O["SSE 输出"]
    S --> O
    F --> O
    M --> O
```

- **上下文复用**　[上下文管线](src/context_builder/pipeline.py) 收集对话、历史经验和工具定义，按相关性、时效性与预算筛选，再组织、压缩。路由、规划与求解共享本轮构建结果。
- **依赖调度**　[Planner](src/agents/qa/planner.py) 生成结构化计划，[Executor](src/agents/qa/executor.py) 按 `depends_on` 分轮执行。例如先判断候选解是否可行，再把判断结果交给下一步选择检索词。[编排器](src/agents/qa/orchestrator.py) 处理空计划、预算不足与按需合并。
- **检索与工具**　[检索模块](src/tools/rag_search.py) 默认走向量检索，按需启用 BM25、知识图谱查询扩展和交叉编码器重排。用户可以限定教材范围，联网搜索需要授权。
- **学习与练习**　支持 PDF、DOCX、PPTX 等资料，提供章节笔记、[题集生成与质量检查](docs/quiz-generation.md)、作答和错题复习。可选接入 [MCP 视频解析](docs/video-parsing.md)。

## 离线评测

| 实验 | 对照 | 改动后 | 如何解读 |
| --- | --- | --- | --- |
| 教材检索 · 71 题，109 个标注 | 纯向量 MRR@10 为 0.6474 | 完整混合检索为 **0.7028** | 首条相关证据排名改善。Recall@10 从 87.84% 变为 87.56% |
| 闭卷数学 · 40 道配对题 | 固定反思，每题平均 4,056 Token | 按需合并，平均 **1,973 Token** | 两版均答对 39 题，平均用量下降 **51.4%** |
| 开卷问答 · 4 道探索题 | 并发检索综合答对 3 题 | 多步规划答对 3 题 | 平均调用次数从 3.00 增至 8.25，简单题可能产生额外开销 |

数学实验取 MATH-500 和 SciBench 各 20 道，按数据集、题号和题干配对，只测试求解分支。同期还调整了答案格式要求。结果不代表线上全流程表现。检索实验在单本教材快照上比较不同策略，未测自动路由的效果。

[评测数据与复核方式](docs/metrics/README.md) · [检索消融](docs/langextract-kg-eval.md) · [开卷案例与失败分析](docs/open-book-qa-pilot.md) · [数学评测脚本说明](docs/math-eval.md)

## 检索性能与过载保护

本机单进程使用 Qwen3-Embedding-0.6B 在 CPU 上检索 261 个教材片段。每套配置执行 3,000 次查询，覆盖五档并发和五档热点占比，不计模型加载、答案生成和 SSE 输出。

| 改动 | 观察结果 | 测试条件 |
| --- | --- | --- |
| 查询向量 LRU 缓存 | 成功吞吐从 4.75 增至 9.52 次/秒，检索 P95 下降 31.7% | 10 并发、50% 热点，两版各成功 120/120 |
| 专用检索线程池 | 健康检查 P95 从 10.46 秒降至 90.3 毫秒，检索 P95 仍约 9.32 秒 | 50 并发，合并五档热点占比 |
| 有界队列与超时 | 1、5、10、20 并发共成功 2,400/2,400。50 并发成功 335/600，拒绝 246 次、排队超时 19 次 | 每进程 1 个检索线程、32 个等待位，排队上限 5 秒 |

[优化过程与局限](docs/retrieval-performance.md) · [分组数据 CSV](docs/metrics/retrieval-performance.csv) · [压测框架与复现步骤](benchmarks/README.md)

## 本地运行

建议使用 Python 3.12 和 Node.js 22.12+。准备支持 OpenAI 兼容接口和工具调用的模型服务。首次安装 PyTorch 以及下载嵌入模型需要网络和磁盘空间。

```bash
git clone https://github.com/alpaca-C/Eduguide-Agent.git
cd Eduguide-Agent
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS 或 Linux 用下面这条命令激活
# source .venv/bin/activate

python -m pip install -r requirements.txt
npm --prefix frontend ci
npm --prefix frontend run build
# 仅在首次配置且没有 .env 时执行
cp .env.example .env
```

编辑 `.env`，设置 `LLM_API_KEY`、`LLM_BASE_URL` 和 `LLM_MODEL_ID`。请勿提交密钥。若使用外部模型服务，请仅导入允许发送给该服务的内容。

```bash
python -m src.main --host 127.0.0.1 --port 7860
```

打开 [本地页面](http://127.0.0.1:7860)，首次注册的用户为管理员。进入「资料管理」上传资料，选择章节并完成导入，再到「知识问答」选择检索范围。也可以先在对话里附加小文件试用。

| 可选配置 | 用途 |
| --- | --- |
| `EMBEDDING_MODEL_PATH` | 默认首次使用时加载 `Qwen/Qwen3-Embedding-0.6B`，离线时可指定本地目录 |
| `CE_MODEL` | 为完整检索配置重排模型。模型不可用时会降级，详见[加载逻辑](src/tools/rag_search.py) |
| `TAVILY_API_KEY`、`MINERU_API_TOKEN` | 分别启用外部搜索和云端文档解析，基本问答不要求这两项 |

## 工程与验证

后端采用 FastAPI、asyncio、SQLite 和 ChromaDB，前端采用 Vue 3、Pinia 和 Vite。单进程默认使用嵌入式 Chroma。多进程部署与共享索引见[运行说明](docs/runtime.md)。

```bash
python -m pip install pytest pytest-asyncio
python -m pytest tests/unit tests/integration tests/contract -q
```

测试覆盖路由与工具选择、上下文复用、用户数据隔离、SSE 事件和练习批改等。自动化测试使用模拟模型配置，真实模型效果需另行评测。

[API 入口](src/api/__init__.py) · [预算与工具权限](src/harness/__init__.py) · [前端页面](frontend/src/components) · [测试工作流](.github/workflows/ci.yml) · [许可证](LICENSE)
