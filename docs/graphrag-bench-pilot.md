# GraphRAG-Bench 外部验证 pilot

> 目的：在自有 74 题数据集之外，用公开基准做一次**端到端**的检索策略对照，
> 作为面试时的外部证据。它不是排行榜成绩，不能和官方 GPT-4o 全量结果直接比较。

## 1. 数据集与子集

GraphRAG-Bench（Xiao et al.）包含 20 本计算机教材、约 700 万词，题型为
FB / MC / MS / OE / TF，官方指标为 Answer、Reasoning（rationale）、AR
（Answer-Rationale consistency）。

本次取两本教材，分别建两个互相独立的 pilot：

| pilot | 教材 | chunks | 词数 | 题量（MC/OE/TF） |
|---|---|---:|---:|---|
| `pilot_db` | textbook14《Database System Concepts》 | 5,340 | 725,194 | 15（5/10/0） |
| `pilot_net` | textbook7《Computer Networking》 | 2,705 | 361,633 | 15（1/6/8） |

两组合计 30 题、约 109 万词。题目按 GraphRAG-Bench 的 `Level-1 Topic`
筛选，并剔除重复题干；不是人工挑的“好答”题。

## 2. 对照组

两条 arm 共用同一份语料、同一个 Cross-Encoder、同一套 prompt：

- `vanilla`：dense（Chroma）+ sparse（jieba BM25）→ CE rerank → top-8。
- `graph`：在 vanilla 的基础上加 KG 查询扩展、图候选（KG 关系跳转得到的
  chunk）和 concept hint，再走同一个 CE。

因此差值只来自 KG 这一路，而不是换模型或换 prompt。

## 3. 指标与评分

按官方规则复刻：

- MC：选项字母精确匹配。
- TF：True/False 归一化后精确匹配。
- OE：LLM judge 给 1 / 0.5 / 0。
- Rationale：LLM judge 给 1 / 0.5 / 0。
- AR：按官方 Answer×Rationale 矩阵合成。

评分实现对照了官方仓库 `jeremycp3/GraphRAG-Bench` 的 `evaluator.py`：
EM / MS / OE 的判定和 AR 矩阵逐条一致；区别只在 judge 模型和
“按 index 对齐预测”而不是按列表顺序 zip。

**替代项（必须在面试中主动说明）**：

1. 嵌入模型用 `all-MiniLM-L6-v2`（384 维），不是生产环境的
   Qwen3-Embedding-0.6B（1024 维）。原因是 CPU 上 Qwen3 对 8k chunks
   不可行（实测约 6.6 秒/chunk）。
2. judge 用 DeepSeek `deepseek-v4-flash`，不是官方 GPT-4o。
3. 没有官方 gold passage，因此只能报端到端 Answer/Rationale/AR，
   不能报 retrieval Recall@k。

这三条决定了：**只能横向比较本机的 vanilla vs graph，不能声称达到了
GraphRAG-Bench 排行榜的某个分数。**

## 4. 结果

每组 15 题，两条 arm 的题完全相同。官方 prompt 下重复评测两次，
用来估计 judge 波动；另外还跑过一次措辞稍简的 prompt（`paraphrase`）。

**DB（textbook14）**

| arm | Answer（run1/run2） | Rationale（run1/run2） | AR（run1/run2） |
|---|---|---|---:|
| vanilla | 0.300 / 0.300 | 0.267 / 0.300 | 0.150 / 0.150 |
| graph | 0.300 / 0.300 | 0.300 / 0.267 | 0.183 / 0.167 |

DB 上两条 arm 的 Answer 完全相同，Rationale/AR 的差异在一题以内。
**没有证据表明 KG 在这个子集上有端到端收益。**

**NET（textbook7）**

| arm | Answer（run1/run2） | Rationale（run1/run2） | AR（run1/run2） |
|---|---|---|---:|
| vanilla | 0.733 / 0.800 | 0.633 / 0.633 | 0.600 / 0.667 |
| graph | 0.933 / 0.833 | 0.733 / 0.733 | 0.733 / 0.567 |

NET 的 Answer 两次都在 graph 一侧（+3.3pp 到 +20pp），
Rationale 稳定 +10pp；但 AR 一次 +13pp、一次 -10pp，方向翻转。

**30 题合并**

- Answer：vanilla 0.517 / 0.550，graph 0.617 / 0.567，
  即 graph 领先 **+1.7pp 到 +10pp**。
- Rationale：vanilla 0.450 / 0.467，graph 0.517 / 0.500，
  即 graph 领先 **+3.3pp 到 +6.7pp**。
- AR：vanilla 0.375 / 0.409，graph 0.458 / 0.367，
  即 **+8.3pp 到 -4.2pp**，方向不稳定。

早先那次措辞稍简的 prompt（`paraphrase`）得到：
DB Answer 0.333 vs 0.300，NET 0.800 vs 0.867，
合并 Answer 0.567 vs 0.583（graph +1.7pp）。
也就是说，**结论对 judge prompt 的措辞敏感，单个 OE 的 0/0.5/1
可以因措辞变化而移动 0.5 分**；15 题一组时，一题就是 6.7pp。

## 5. 诊断

检索层的变化是明确的，生成层的收益并不明确：

- DB：graph arm 15/15 题都命中 KG 种子，平均每条 query 扩展出约 9 个
  graph 候选；最终 **27/120 个 top-8 槽位来自 graph**（22.5%），
  12/15 题至少有一个 graph chunk 进入上下文。
- NET：graph arm 同样 15/15 题命中种子，但最终只有
  **5/120 个 top-8 槽位来自 graph**（4.2%），只有 5/15 题看到 graph chunk。
- 用“gold answer 的实词有多少出现在 top-8 上下文里”做粗粒度代理：
  DB 从 vanilla 的 0.478 降到 graph 的 0.407；NET 基本持平
  （0.414 → 0.409）。这与 DB Answer 持平、NET Answer 略升的方向
  大体一致，但代理指标本身很粗，不能当 Recall 用。

DB 的失败集中在校习题/SQL 题：模型多次输出
“context is insufficient”，例如要求写 SQL 或设计 data cube 的题，
top-8 里只有题目原文或相邻章节，没有解答。这是检索覆盖问题，
不是 graph 路线的特有问题；vanilla 也同样失败。

NET 的差异主要来自 6 道 OE，而且单题方向在不同 judge run 之间不一致：
同一份预测，官方 prompt 的两次运行里会出现 0.5 ↔ 1 的移动。
NET 的合计 Answer 两次都高于 vanilla，但幅度从 +3.3pp 到 +20pp 不等，
15 题一组无法区分这是 KG 的效果还是 judge 波动。
因此不能据此说 KG 对网络教材有稳定收益。

`results.json` 是最近一次运行；`results_official1.json` 保留了
官方 prompt 的第一次运行，便于复核波动。

### 5.1 为什么这次 pilot 可能低估了 KG

1. **嵌入模型被替换**：MiniLM 是英文模型，而 KG 概念的 description
   是中文（抽取 prompt 是中文）。concept index 用
   `name: description` 做嵌入，中英混排在 MiniLM 下会稀释概念匹配。
   生产环境的 Qwen3-Embedding 是多语言模型，这一项不会这么吃亏。
2. **英文教材 + 中文抽取 prompt**：概念名多半保留英文术语，但描述是中文；
   关系名和 evidence quote 仍来自英文原文。语言不统一会同时影响
   概念召回和 concept hint 的质量。
3. **top-8 太小**：graph 候选挤进上下文后会挤掉 dense 的相关 chunk；
   DB 的代理覆盖率下降就是这个现象。生产环境如果给更多上下文预算，
   结论可能不同。
4. **题目类型**：DB 的 10 道 OE 里有 SQL/数据立方体设计题，
   教材正文不一定含解答；这类题对任何检索路线都不友好。
5. **judge 替换**：DeepSeek judge 与官方 GPT-4o 的严格程度不同，
   尤其 OE 的 0/0.5/1 边界。绝对分数不能和排行榜比。

所以这次实验能支持的结论只有一句：**在单教材、MiniLM、top-8、
30 题的条件下，KG 显著改变了检索上下文，但没有带来稳定的端到端
Answer 提升；KG 的收益依赖语料关系密度、概念匹配质量和上下文预算。**
它不能支持“KG 一定更好”，也不足以否定生产环境下的 KG 路线。

## 6. 复现

```bash
# 1) 切语料与题目
python scripts/run_graphrag_bench_pilot.py prepare \
  --textbooks 14 --net-questions 0 --pilot data/graphrag_bench/pilot_db
python scripts/run_graphrag_bench_pilot.py prepare \
  --textbooks 7 --net-questions 15 --pilot data/graphrag_bench/pilot_net

# 2) 建索引 + KG（pilot 内独立 Chroma/BM25/KG，不污染主库）
python scripts/run_graphrag_bench_pilot.py index \
  --pilot data/graphrag_bench/pilot_db --build-kg \
  --kg-batch-size 40 --kg-concurrency 12

# 3) 两条 arm 生成
python scripts/run_graphrag_bench_pilot.py generate \
  --pilot data/graphrag_bench/pilot_db --arms vanilla,graph

# 4) 评测
python scripts/run_graphrag_bench_pilot.py evaluate \
  --pilot data/graphrag_bench/pilot_db
```

数据落在 `data/graphrag_bench/`（已被 `.gitignore` 的 `data/` 覆盖），
不要随仓库分发；该数据集只允许学术研究使用。

## 7. 结论归档与后续（2026-11-03）

本次 pilot 的结论按第 5 节归档，**不据此默认开启 KG**。
生产默认仍由 `GRAPH_CANDIDATES` 控制（默认关闭），是否开启应取决于
后续更大样本的检索层证据，而不是这次 30 题的端到端结果。

后续若要继续验证，优先补：

1. 用 Qwen3-Embedding 重跑，消除 embedding 替换带来的偏差；
2. 若拿到官方 gold passage，补 retrieval Recall@k / nDCG；
3. 每个子集扩到 ≥50 题，固定 judge 模型与 prompt，报告多次运行的置信区间；
4. 加一组“graph 候选不挤占 top-8”的预算实验，区分“KG 没用”和
   “top-8 太小导致 KG 发挥不出来”。

在拿到这些证据之前，对外表述统一为：**KG 显著改变检索上下文，
但尚无稳定的端到端收益证据。**
