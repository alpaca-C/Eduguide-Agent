# EduGuide 后端压测

在项目根目录执行。框架只向自己启动的本机服务发请求，无需提前启动项目或准备账号。默认使用合成数据，整个过程无需填写模型密钥。

## 第一次运行

使用已安装项目依赖的 Python 3.11+ 虚拟环境。Windows PowerShell 未激活虚拟环境时，将以下命令中的 `python` 换为 `.\.venv\Scripts\python.exe`。

```powershell
python -m pip install -r benchmarks/requirements.txt
python -m benchmarks --list
python -m benchmarks
```

默认每种场景先预热一次，再用 2 个并发客户端轮询 13 种场景，共发送 26 个正式请求。这组默认值用来核对环境和功能，不宜作为性能结论。结果保存在 `data/benchmarks/<时间戳>/`，先看 `report.md`。指定 `--output` 时目标目录必须尚不存在，框架不会覆盖旧数据。

每档独立启动新进程，首次导入 Python 模块和初始化 Chroma 可能需要几十秒。初始化、建库、测试账户登录和预热不计入计时区间。预热产生的会话和索引保留至该档结束，使用 `--warmup 0` 可以测首次请求。

## 教材检索对照实验（V0 / V1 / V2-async / V3-bounded）

独立命令使用本机真实模型，读取 `models/qwen3-embedding/`、`data/eval/chunks_db.txt`、`data/eval/eval_rapidocr.json` 和 `data/eval/lx_kg/vectors/*.npy`。这些资产由本机提供，未随仓库分发。需要安装项目的本地嵌入依赖和上面的压测依赖。在新目录采集，完成后生成离线报告。

```powershell
python -m benchmarks.retrieval --output data/benchmarks/V0-new
python -m benchmarks.retrieval_report data/benchmarks/V0-new
```

一个临时服务进程加载 261 个固定文档向量，使用应用的快速检索分支。V0 禁用查询缓存，V1 在本机缓存最多 1,024 个查询向量。两者都逐次读取 Chroma 的前五条结果。压测专用路由仅在隔离环境提供。启动、预热、重排、大模型回答和流式输出不计入本项实验。

- 默认种子 2401，从 71 道题抽样。每轮 5 档并发（1、5、10、20、50）和 5 档热点占比（0%、20%、50%、80%、100%）交叉，打乱顺序执行两轮。每组预热一道题后发出 60 次查询，其中指定比例再次查询预热题，其他题组内不重复。不同轮次更换题序。
- 独立探测 `/api/health`，每秒 3 次，前后各测 15 秒空闲对照。在服务端用 20 ms 定时器采集事件循环延迟。阻塞期间定时器采样变少，应结合最大延迟、健康检查 P95 和失败数阅读。每组为有限批次，特别是 50 并发时不能据此估算稳态容量。
- 打开输出中的 `report.html` 切换指标或查看各轮，`report.md` 为文字版。`levels.csv` 按并发汇总，`matrix.csv` 按组合汇总，`runs.csv` 逐轮展示。每组保留请求、资源、定时器样本与摘要。吞吐按成功数除以累计测量时间计算，分位数从成功样本合并计算，失败另计。

默认 `--version V0`。每组预热前清空查询缓存，防止跨组命中。V1 只复用同一用户完全相同问题的向量，继续使用每次请求的文档筛选和权限条件。0% 热点组用来评估未命中时的开销，100% 为全部预热命中的极端负载。比例由实验设定，不能据此推断真实流量命中率。各组都校验实际编码次数和 Chroma 调用次数。

使用相同硬件、线程、依赖与数据采集 V1 后，以下命令会核验每次请求的 Top 5 顺序，并在新目录中输出 `comparison.csv` 及对照报告。旧版 V0 数据仍可作为基线使用。

```powershell
python -m benchmarks.retrieval --version V1 --output data/benchmarks/V1-new
python -m benchmarks.retrieval_report data/benchmarks/V1-new --baseline data/benchmarks/V0-new
```

### 本机实测结果

本次对照使用 Qwen3-Embedding-0.6B、CPU FP32、PyTorch 14 线程、单服务进程，种子 2401。每个版本 3,000 次请求，五种热点占比等量。按成功请求数除以总测量时间，吞吐从 4.88 提高到 9.22 次/秒（+88.9%）。合并成功请求后，检索 P95 从 10.03 秒降至 6.33 秒（−36.9%）。全量结果由实验设定的流量分布决定。

以下固定在 **10 并发**，每行每个版本各 120 次检索，全部成功。50% 热点时，V1 编码 60 次，仍执行 120 次 Chroma 查询。无重复时，两版均需编码 120 次，未观察到吞吐改善。

| 热点占比 | V0 次/秒 | V1 次/秒 | V0 P95 ms | V1 P95 ms |
|---:|---:|---:|---:|---:|
| 0% | 5.24 | 5.00 | 2288 | 2275 |
| 20% | 5.04 | 6.73 | 2496 | 1756 |
| 50% | 4.75 | 9.52 | 2300 | 1572 |
| 80% | 4.90 | 18.88 | 2207 | 968 |
| 100% | 5.39 | 66.66 | 2190 | 193 |

V0 检索失败 0 次，V1 失败 6 次，集中在首轮 50 并发、20% 热点组，客户端记录为 `ReadError`。2,994 对成功请求的 Top 5 片段及顺序完全一致。6 次失败请求单独串行回放也与 V0 一致，回放结果不计入本表和总体性能。带载健康探测失败数分别为 1/1,873 和 3/1,001。V1 在 50 并发下健康检查 P95 仍为 10.46 秒，高并发响应问题仍待排查。

应用配置 `QUERY_EMBEDDING_CACHE_SIZE` 默认 1024，设为 0 可关闭。每个向量库实例独立维护 LRU，键为用户标识与原文摘要。缓存不持久化，多进程之间不共享，并发首次未命中时可能多次编码。

### V2-async · 异步检索隔离

V2-async 保留 V1 的 1,024 条查询缓存，将反馈状态读取、教材范围解析和同步检索交给专用线程池。每个进程默认使用一个检索工作线程，应用可用 `RAG_EXECUTOR_WORKERS` 调整。任务携带请求上下文，调用方仍按原方式等待结果。取消排队中的任务可以跳过执行，已经开始的同步推理会运行到结束。线程数限制同时执行的任务数，待处理队列没有独立的容量限制。

压测在隔离进程中固定一个检索线程。V0 和 V1 在临时服务内复现原来的同步路径。启动时校验执行线程与缓存配置，逐次校验实际编码及向量库调用次数。用前一步的 V1 结果作为对照，执行以下命令。

```powershell
python -m benchmarks.retrieval --version V2-async --output data/benchmarks/V2-new
python -m benchmarks.retrieval_report data/benchmarks/V2-new --baseline data/benchmarks/V1-new
```

下表为同一台机器的两轮实测。每档合并五种热点占比、600 次检索，时间单位为毫秒。分位数基于成功请求，失败另计。

| 并发 | 健康检查 P95（V1 → V2） | 事件循环延迟 P95（V1 → V2） | 检索 P95（V1 → V2） | 成功 RPS（V1 → V2） |
|---:|---:|---:|---:|---:|
| 1 | 214.9 → 18.8 | 225.5 → 15.1 | 249.4 → 243.4 | 8.75 → 9.01 |
| 5 | 1945.3 → 20.2 | 1010.2 → 14.9 | 1034.3 → 1119.1 | 9.21 → 9.57 |
| 10 | 6878.7 → 38.8 | 1926.8 → 14.7 | 2078.2 → 2055.0 | 9.59 → 9.84 |
| 20 | 9424.2 → 39.5 | 2772.7 → 14.8 | 5348.6 → 4344.4 | 9.23 → 9.25 |
| 50 | 10461.2 → 90.3 | 1115.0 → 15.3 | 9318.3 → 9316.0 | 9.35 → 9.04 |

25 种组合的健康检查和事件循环延迟 P95 均下降。50 并发下健康检查 P95 降低约 99.1%，但检索本身仍需排队，吞吐略降。5 并发下检索 P95 上升约 8%。这些数据仅覆盖本地短批次向量检索，不能代表模型生成或持续服务容量。

V2-async 检索成功 3,000/3,000，带载健康探测成功 989/990，5 并发下出现一次 `RemoteProtocolError`。对照 V1 的 2,994 对成功请求，以及 V0 的全部 3,000 对请求，检索前五个片段的 ID 和顺序均一致。

### V3-bounded · 排队、超时和过载恢复

异步检索按进程共享先进先出的等待队列。默认一个检索工作线程，最多另有 32 个请求等待。线程全忙且没有等待位时立即返回繁忙。排队超过 5 秒的请求退出队列。获得执行名额后有 60 秒处理反馈状态、教材范围、向量检索和重排，嵌套调用共用这段时间。调用方停止等待后，仍在运行的同步推理继续占用名额，直到工作线程真正结束。

| 参数 | 默认值 | 作用 |
|---|---:|---|
| `RAG_EXECUTOR_WORKERS` | 1 | 每进程同时执行的检索任务数 |
| `RAG_QUEUE_SIZE` | 32 | 每进程等待位，设为 0 可关闭排队 |
| `RAG_QUEUE_TIMEOUT_S` | 5 | 排队上限，秒 |
| `RAG_EXECUTION_TIMEOUT_S` | 60 | 取得名额后的执行预算，秒 |

工具层使用 `ToolResult` 区分 `queue_full`、`queue_timeout` 和 `execution_timeout`，原因保存在 `metadata.retrieval_limit`。问答流程会优先利用已成功的结果，全部受限且无附件时提示稍后重试。仅压测路由将队满映射到 HTTP 429、超时映射到 HTTP 504，线上对话仍使用原有响应格式。同步评估接口不经过异步队列。

在同一台机器依次运行，保留各自目录。第二条命令复现第一次调参，第三条使用应用默认值。

```powershell
python -m benchmarks.retrieval --version V2-async --output data/benchmarks/V2-control
python -m benchmarks.retrieval --version V3-bounded --queue-size 20 --queue-timeout 3 --output data/benchmarks/V3-short
python -m benchmarks.retrieval --version V3-bounded --output data/benchmarks/V3-default
python -m benchmarks.retrieval_report data/benchmarks/V3-default --baseline data/benchmarks/V2-control
```

查看 `levels.csv` 中的成功数、队满拒绝、排队超时、执行超时及其他错误。每个出现检索失败的批次结束后，客户端会重查该批首题一次，详见 `recovery.csv`。恢复请求不纳入检索时延及吞吐。排队时间由服务端记录，拒绝响应时间包含客户端和 HTTP 开销。成功请求 P95 仅基于实际成功样本，需结合成功比例比较。

#### 本机调参结果

两套配置各跑 3,000 次检索。V2 和两轮 V3 的成功请求耗时都按原始样本计算。模型编码速度随本机负载波动，表中结果来自分开采集的短批次实验。

| 等待位 / 排队上限 | 1、5、10、20 并发合计成功 | 50 并发成功 | 队满拒绝 | 排队超时 | 批次后复查成功 |
|---|---:|---:|---:|---:|---:|
| 20 / 3 秒 | 2,337 / 2,400 | 218 / 600 | 361 | 84 | 16 / 16 |
| 32 / 5 秒（默认） | 2,400 / 2,400 | 335 / 600 | 246 | 19 | 10 / 10 |

选用第二组，因为它在前四档并发中没有拒绝或超时。默认配置共执行 2,735 次成功检索，Top 5 片段顺序均与 V2 一致，907 次健康探测全部成功。265 次未完成的检索均发生在 50 并发，未进入模型编码或向量库查询。队满拒绝的客户端响应 P95 为 439 ms。真实负载未触发 60 秒执行超时，另用阻塞任务验证执行超时后线程名额的释放行为。

50 并发下 V2 完成 600 次，检索 P95 为 9.32 秒。V3 默认配置完成 335 次，成功请求 P95 为 4.58 秒，同档健康检查 P95 从 90.3 ms 变为 155.5 ms。队列上限用来控制资源占用与排队时间，不能据此宣称等量请求处理速度翻倍。每个进程独立计数，多进程部署需要结合实际资源重新测量。

## 推荐实验

先测单一场景，再测混合负载。下面的命令相互独立，均为示例，框架不会自动执行这些实验。

| 想回答的问题 | 命令 |
| --- | --- |
| 单纯接口和数据库读取能承受多少请求？ | `python -m benchmarks --scenario read --concurrency 1,4,16,32 --requests 800` |
| 多步任务与普通问答的模型调用和尾延迟差多少？ | `python -m benchmarks --scenario qa,plan --concurrency 1,4,8 --requests 200 --delay-ms 150` |
| 模型变慢、答案变长时，SSE 连接会占用多久？ | `python -m benchmarks --scenario qa --concurrency 4 --requests 100 --delay-ms 500 --reply-chars 800` |
| 检索延迟随索引规模如何变化？ | `python -m benchmarks --scenario rag --chunks 1000 --concurrency 1,4 --requests 200` |
| PDF 解析和向量写入分别花多长时间？ | `python -m benchmarks --scenario parse,index --pdf-pages 8 --concurrency 1,3 --requests 20` |
| 作答写入对错题查询有多大影响？ | `python -m benchmarks --scenario practice --concurrency 1,8 --requests 200` |
| 索引写入期间问答是否变慢？ | `python -m benchmarks --scenario qa,qa,index,health --concurrency 4 --requests 80` |
| 固定流量下出现多少排队和丢弃？ | `python -m benchmarks --scenario mixed --rates 2,5,10 --duration 30 --max-inflight 16` |
| 模型调用失败时，重试如何影响尾延迟？ | `python -m benchmarks --scenario qa --fail-every 5 --requests 10 --timeout 30` |

### 负载模型

- **固定并发**　`--concurrency 1,4,8` 表示依次启动三档。每个客户端收到响应后再发送下一次请求，`--requests` 是每档的总请求数。服务变慢时实际到达率也会降低。
- **固定到达率**　`--rates 5,10` 按单调时钟安排每秒 5、10 次到达，`--duration` 以秒计。达到 `--max-inflight` 或已错过整个投放窗口的请求记为 `dropped`。指标包含最后一批请求完成所需的时间。调度延迟过高时先排查客户端 CPU。
- 两种模型互斥。场景按给定顺序循环，重复名称表示增加权重。每档总请求至少覆盖一轮。要公平对比两个改动，请固定场景顺序、请求数、预热量、环境和机器负载，独立重复运行。
- `--timeout` 是一次业务请求的总超时，含完整 SSE 流。客户端超时后服务端可能仍在处理。启动超时单独由 `--startup-timeout` 控制。

## 场景与边界

| 场景组 | 单项 | 实际执行路径 |
| --- | --- | --- |
| `read` | `health`、`sessions`、`catalog`、`mistakes` | 正式 HTTP API，校验健康状态、会话列表、知识库目录与错题结构 |
| `chat` | `greeting`、`qa`、`plan` | 正式 `POST /api/chat`，每次新建会话。模拟模型分别选择直接回答、检索综合、两路并行后依赖合并 |
| `rag` | `dense`、`hybrid` | 通过临时端点直接调用生产检索策略，核对 tier 和非空命中。完整检索可观察 BM25、图谱扩展与可选重排 |
| `documents` | `upload`、`parse`、`index` | 正式 multipart TXT 上传，独立解析和切块，或解析后向量化写入并确认文档可见。后两项使用临时端点 |
| `practice` | `grade`、`mistakes` | 实际提交选择题、持久化和错题查询。提交时交替使用正确与错误答案，校验评分 |
| `mixed`、`all` | 组合场景 | 前者侧重问答和读写混合，后者覆盖全部单项。准确比例见 `--list` |

每档使用一个新账户、多条独立请求和一个 Uvicorn 服务进程。并发数是客户端并发请求上限，并不代表独立登录人数。若要研究原有多进程只读服务，可另用 [固定请求脚本](../scripts/concurrency_smoke.py) 和 [固定到达率脚本](../scripts/load_test_readonly.py)，两者的配置与数据边界不同。

上传测试使用合成 TXT。解析与索引默认使用同样的 TXT，`--paragraphs` 调整段数。`--pdf-pages N` 将解析和索引输入切换为 N 页带文本层的合成 PDF，预先生成，单进程内串行进入 PDF 解析器，`pdf_queue` 单独统计锁等待。索引写入使用唯一内容，避免被去重。各项独立，不包含扫描件 OCR、完整的文档导入向导或模型知识抽取。

## 读懂报告

| 产物 | 内容 |
| --- | --- |
| `report.md` | 各档、各场景的成功数、吞吐、错误、延迟分位、阶段用时和资源峰值 |
| `summary.csv` | 每档每场景一行，适合绘制并发与 P95 曲线 |
| `summary.json` | 完整配置、代码版本、统计分布、路由、错误类型、阈值和资源采样汇总 |
| `<档位>/requests.jsonl` | 单请求 ID、调度偏移、状态、业务错误、耗时、各阶段的调用耗时数组与用量 |
| `<档位>/resources.csv` | 服务和发压进程各自的 CPU、RSS、线程数，约每 250 ms 采集一次，末尾补采 |

- **成功吞吐**为成功数除以整档墙钟秒数。各场景的吞吐是它对本档总吞吐的贡献。错误率为失败及丢弃总数除以计划数。HTTP 200 但流中断、无答案、错误文本或模拟路由异常均可判失败。模型报错后重试成功也按严格口径标记，可在逐请求记录中检查。
- **延迟**用毫秒，成功请求按线性插值计算 P50、P90、P95、P99。`latency_ms` 从实际开始到响应结束，`scheduled_ms` 从计划到达到响应结束，`lag_ms` 为发压端调度延迟。失败样本单独保留。每场景样本较少时，高分位仅供排查。
- **流式问答**中 `headers_ms` 是响应头时间，`first_event_ms` 包括状态提示，`first_answer_ms` 只认首个非空 `reply_chunk`。当前后端先生成完整答案再分块发送，首答耗时不能当作模型首 Token 延迟。
- **阶段用时**按实际调用汇总，包含嵌套、并发以及有记录的失败阶段，不能直接相加。重点检查 `recall/context/router/rewrite/planner/executor/llm/retrieve/dense/bm25/embedding/index/message_write`。超时或中断时部分服务端记录可能缺失。CPU 的 100% 代表一个逻辑核，RSS 与 CPU 均是进程采样值，短峰值可能漏采。
- **调用量**包含 `llm_calls`、`llm_errors`、输入输出 Token、命中片段数等。模型调用按应用层异步调用次数统计，SDK 内部的重试不单独计数。计时探针和落盘本身有成本，建议只用同一套框架对比。

## 对照实验与阈值

```powershell
python -m benchmarks --scenario qa --concurrency 1,4 --requests 100 --output data/benchmarks/before
# 修改待验证的实现后，使用相同配置重新运行
python -m benchmarks --scenario qa --concurrency 1,4 --requests 100 --baseline data/benchmarks/before --output data/benchmarks/after
# 随时只读对比，不重新启动服务
python -m benchmarks --compare data/benchmarks/before data/benchmarks/after
```

对比输出 P95、成功吞吐的相对变化和错误率的百分点变化。基线为零或没有成功样本时，相对变化留空。负载和模型参数不匹配时拒绝自动比较。外部服务、权重实际内容、机器环境仍需人工保证一致。

`--max-error-rate 0.01 --p95-ms 1500` 可设置逐场景阈值。默认不允许失败，不设延迟上限。退出码 0 表示通过，1 表示有场景超限或没有成功样本，2 表示参数、启动或运行错误。故障注入实验通常会返回 1。

## 模型与隔离

默认仅复制应用源码和框架到临时目录，使用随机本地端口、临时登录凭据、独立 SQLite 与 Chroma。不会读取项目根目录的 `.env`、上传文件或原有教材索引。每档结束后释放服务并清理临时目录。报告不保留凭据、题干或答案正文。

- 默认以确定性的 128 维字符特征代替真实嵌入，关闭 Cross-Encoder 和情景记忆的向量检索。默认问答模型每次等待 `--delay-ms` 毫秒，最终答案长度由 `--reply-chars` 调整。模拟调用固定标记 128 输入和 32 输出 Token，仅用于验证计数管线，不能推算费用。模拟检索也不能衡量检索准确率。
- `--embedding 本地目录` 和 `--reranker 本地目录` 启用实际本地权重，禁止 Hugging Face 联网下载。建议首次运行将 `--startup-timeout` 和 `--timeout` 调大。只有完整检索路径会调用重排器。
- `--fail-every N` 使每档第 N、2N、3N… 个计划请求中的所有模拟模型调用抛出超时异常。若该序号不是问答则无影响，预热不注入。建议单独运行 `--scenario qa`。
- 只有显式指定 `--live` 才会把合成问题及相关上下文发送给真实模型服务，可能产生费用。单独在进程环境设置 `BENCH_LLM_API_KEY`、`BENCH_LLM_BASE_URL`、`BENCH_LLM_MODEL_ID`，不要把密钥写入命令行、代码或报告。最多 50 个 HTTP 请求，含预热，每个请求可能触发多次模型调用。实际路由由模型决定。若服务商未返回用量，`missing_usage` 会计数。真实模型开关不会自动启用真实嵌入或重排。

```powershell
# 仅在已配置服务并接受费用的情况下执行
python -m benchmarks --live --scenario qa --concurrency 1 --requests 2 --warmup 0 --timeout 120
```

## 验证与扩展

```powershell
python -m pip install pytest pytest-asyncio
python -m pytest benchmarks/tests -q
```

[场景定义](scenarios.py) 维护组合和合成输入，[驱动](client.py) 定义请求与业务断言，[临时服务](target.py) 提供组件入口，[探针](instrument.py) 采集调用记录，[统计模块](report.py) 输出报告。所有临时端点和探针都仅存在于压测子进程。
