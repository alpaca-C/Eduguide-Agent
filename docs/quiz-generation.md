# 出题与练习（S1 出题 / S2 判分与错题本）

日期：2026-10-29
状态：S1 已实现并实测通过（生成、重新出题、单题更换/编辑/删除、手工加题、导出）；
S2 已实现（在线作答、确定性判分、人工兜底、错题本、重做）。
S1.5 已实现：按知识图谱的知识点清单出题，并统计知识点覆盖率。

## 范围

S1 只做“把已导入文档变成一套可编辑的题”：

- 章节范围、题目数量、题型（单选/多选/判断/填空/简答）、难度、自由要求；
- 流式生成，每道题通过校验就立刻显示；
- 每道题标注原文出处（章节 + 页码，PDF 才有页码）；
- 单题换一题、单题编辑、单题删除、整套重新出题、整套重命名、手工加题；
- 导出 Markdown / JSON；
- 生成过程中可以停止，已写盘的旧题集不受影响。

S2 只做“作答 + 判分 + 错题本”，不调用模型：

- 单选/多选/判断全自动判分；
- 填空做归一化文本匹配，未命中返回 `pending`，由用户一键判对/判错；
- 简答不自动判分，提交后标 `ungraded`，由用户自评；
- 答错自动进入错题本，连续答对 2 次或手动标记后转为已掌握；
- 错题重做使用错题本内的题目快照，不依赖原题集是否还在。

不做：按错题自适应出题 / 视频出题 / 从笔记出题（S3）。

## 数据结构

`storage/quizzes/<quiz_id>.json`，id 是 12 位十六进制：

```json
{"id": "917aada9ff4e", "source": "NLP知识体系(1).docx",
 "title": "NLP知识体系(1) 练习题", "requirements": "面向期末复习",
 "chapters": ["8.3 LM 语言模型(Language Model)"],
 "types": ["single", "judge", "fill"], "difficulty": "mixed",
 "count": 4, "digest": "...", "model": "deepseek-v4-flash",
 "prompt_version": "quiz-v3",
 "usage": {"calls": 5, "verify_calls": 2, "input_tokens": 12345,
           "output_tokens": 2345, "total_tokens": 14690, "elapsed_ms": 41200,
           "budget_tokens": 28000},
 "coverage": {"knowledge_points_total": 20, "knowledge_points_covered": 12,
              "chapter_knowledge_points_total": 46,
              "by_chapter": {"8.4 句法分析": {"total": 20, "chapter_total": 46,
                                             "covered": 12,
                                             "missing": ["依存句法", "..."]}}},
 "created_at": "...", "updated_at": "...",
 "questions": [
   {"id": "q01", "type": "single", "difficulty": "easy",
    "stem": "...", "options": ["...", "..."],
    "answer": [2], "explanation": "...", "knowledge_point": "...",
    "knowledge_point_id": "concept-uuid",
    "knowledge_point_ids": ["concept-uuid", "second-concept-uuid"],
    "source": {"chapter": "8.4 句法分析", "pages": [17, 17],
               "chunk_ids": ["..._Ch8004_1"]},
    "check": "ok",
    "check_detail": {"answer": [2], "confident": true, "basis": "原文中的依据短句"}}
 ]}
```

- 和笔记一样是**独立记录**，只通过 `source` 关联文档，一份文档可以有多套题。
- `answer`：单选/多选/判断存选项下标（从 0 开始）；填空/简答存可接受答案文本数组。
- `check`：`ok`（校对答案一致）/ `suspect`（模型复核给出不同答案，前端标「待确认」）/ `skipped`（填空、简答、校对失败或手工加题）。
- `check_detail`：复核的可解释信息——模型自己的答案 `answer`（选项下标）、是否确信
  `confident`、以及它引用的原文短句 `basis`。前端在「看答案」里显示“模型复核选了什么、
  依据是哪句”，不再只有一枚徽标。手工编辑或加题后该字段会被清空，`check` 回到 `skipped`。
- `knowledge_point_id`：主知识点 id，同一主 id 的多道题共享“最多 2 题”的上限；
  没有图谱映射时为空字符串，退回按自由文本 `knowledge_point` 计数。
- `knowledge_point_ids`：这道题实际涉及的知识点 id 列表，第一个是主知识点；模型可以
  只填一个，也可以填最多 4 个。配额按主知识点计，覆盖率按全部 id 计。
- `coverage`：生成结束后的覆盖率审计。
  `knowledge_points_total` / `knowledge_points_covered` 是**本次目标知识点**的口径；
  `chapter_knowledge_points_total` 是本章完整概念池。两者分开，避免用 10 道题去和
  142 个知识点算覆盖率。没有知识点清单时为空对象。
- `usage`：最近一次整套生成的模型调用次数、输入/输出 token 和耗时（从请求开始计时，
  包含章节摘要与校验）；`last_usage` 记录最近一次单题换题的同类数据。

## 生成管线

```
文档章节 + chunks
  └─ 完整候选池：从 concept_chapters 读取本章全部 primary/mention 概念，不截断
       └─ 题量分配：按章节字符数比例，每章至少 1 题（总题数 < 章数时给最长的几章）
            └─ 目标知识点：每个章节按题量选一个子集
                 ├─ 数量 = clamp(3 × 本章题量, 8, 40)；章节点数不超过上限就全送
                 ├─ 排序：primary 优先 → 图谱连接度降序 → 章节内位置 → 名称
                 └─ 每章一次调用（并发 3）
                      ├─ 输入：head/middle/tail 抽样节选（默认 9000 字，不是只取开头）
                      ├─ 提示：目标知识点（id + 名称 + 简述）+ 缓存概括 + 已出题干
                      └─ 输出：JSON 数组（非法 JSON 带错误输出重试一次）
                           ├─ 本地结构校验（题型、选项、答案下标、去重选项）
                           ├─ 知识点归属：主 id 必须在本章目标清单中；缺失时按名称回退，
                           │  名称也不匹配则丢弃；次要 id 不在清单里会被过滤掉
                           ├─ 接地校验：题干/解析/正确答案必须与原文共享 ≥5 字连续片段
                           ├─ 页码锚定：找与题目共享最多 4-gram 的 chunk，取它的页码
                           ├─ 全卷去重：3-gram Jaccard > 0.75 视为同题；
                           │  同一主知识点最多 2 题
                           ├─ 核对：客观题让模型只依据原文重答一遍，答案不一致标 suspect
                           └─ 立即发 question 事件
            └─ 覆盖审计：本章题量未满且仍有未覆盖目标点时，补一次（最多 2 题），
               只把缺失目标点放进提示
       └─ 最后：按章节顺序排序、超量裁剪、统计“目标覆盖 + 全章池大小”、写盘
```

- **知识点清单从哪来**：导入文档时 `concept_chapters` 表把每个概念映射到章节——
  概念的定义 chunk 所在章是 `primary`，其他包含该概念的 chunk 所在章是 `mention`。
  chunk → 章节的对应关系取自向量库的 `chapter_title` 元数据，而不是解析
  `_ChN` 这种 chunk id；非数字章节标题会被哈希成不可读的 slug，解析 id 会漏章。
- **为什么不是固定 12 个**：真实教材单章概念数差异极大（实测 23~142）。固定值
  既可能截掉重要章节，也可能把短章节塞满。现在按本章题量动态选目标；短章节全送，
  长章节只把“本次值得考”的子集放进 prompt。
- **候选池与目标分离**：完整概念池仍保存在 `concept_chapters`，`coverage` 同时报告
  目标覆盖率和全章池大小。目标不是“整章必须 100% 覆盖”，而是“本套题该覆盖的点”。
- **选择依据**：primary（定义章）优先；同等角色下图谱连接度高的概念更能串联知识；
  再按章节内首次出现位置排序。按名称截断会让清单退化成字母表，不再使用。
- **一题多知识点**：模型可以输出最多 4 个 `knowledge_point_ids`。配额仍按主知识点算，
  避免一道题把多个点都“蹭”成已覆盖；覆盖率则按全部 id 算，因为题确实考到了它们。
- **没有图谱怎么办**：`kg` 未传、旧数据没有映射、或本章没有概念时，清单为空，
  prompt 不出现清单，校验退回自由文本 `knowledge_point`，行为与 quiz-v1 一致。
- **为什么还要覆盖审计**：模型会倾向于围绕开头最显眼的概念反复出题。清单 + prompt
  只能降低概率，最终以 `coverage` 为准；缺口补题只在该章题量预算未用完时触发，
  不会为了覆盖率突破用户要求的题数。

- **为什么按章而不是按题调用**：一次调用出 2-5 题，调用次数是“章数 × 2（生成 + 核对）”，
  比“每题一次”便宜得多；按章并发也让前端能持续收到题目。
- **token 预算按题量推导，不按固定值**：生成调用的输出上限是
  `clamp(800 + 500 × 本次题量, 2000, 32000)`，复核是
  `clamp(400 + 250 × 客观题数, 800, 12000)`。一次 20 题的主调用和一次 1 题的
  补题不应该共用 4000 的上限；补题、复核也分别按各自题量取上限。
- **超预算降级而不是报错**：整次生成的预算为
  `clamp(4000 + 1200 × 目标题量, 4000, 120000)`。每次主生成后检查已用
  token；达到预算就跳过 top-up、gap-fill 和复核，返回已通过校验的题，
  并在 SSE 里给出 `stage=budget` 说明。`usage` 记录实际预算和降级原因。
  生成调用通过 `invoke_llm` 走 harness，`begin_request`/`finish_request`
  把这里的花费与问答请求记在同一套用量统计里。
- **为什么用 5-gram 接地**：4-gram 太弱，“系统负责”这种通用短语会让操作系统题通过
  数据库章节的校验（实测复现）。5 个连续字符才像证据。
- **为什么锚定 chunk 而不是信模型给的页码**：模型经常编页码；共享 4-gram 最多的 chunk
  同时给出真实页码和 `chunk_id`，PDF 实测得到 `[17,17]`、`[32,32]`。
- **校验失败不致命**：某章 0 题会补跑一次（2 题）；仍为 0 就跳过并在进度里点名。
  最终不足目标题数时保留已通过校验的题，不硬凑。
- **缓存**：章节 digest + 提示词版本（`quiz-v3`）+ 模型 + 题型 + 难度 + 要求 + 题量
  + 是否核对 + 知识点清单指纹（含连接度、章节内位置）。图谱重建后清单或目标排序
  变化会让旧题集缓存失效；
  相同条件再点新建会直接打开已有题集；「重新出题」显式 `force`
  覆盖原题集，不会新建重复记录。

## API

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/quizzes[?source=]` | 题集列表（不含题目） |
| GET | `/api/quizzes/documents` | 已导入文档 + 章节大纲 |
| POST | `/api/quizzes` | `{source, chapters?, count?, types?, difficulty?, requirements?, title?}` → SSE |
| GET / DELETE | `/api/quizzes/{id}` | 单套题 / 删除 |
| PATCH | `/api/quizzes/{id}` | `{title?, requirements?}` 重命名或改要求，题目不动 |
| POST | `/api/quizzes/{id}/regenerate` | 可选覆盖项 + `{force?}`，原地重新出题（SSE） |
| POST | `/api/quizzes/{id}/questions` | 手工加题，返回 `{quiz, question}` |
| PATCH | `/api/quizzes/{id}/questions/{qid}` | 编辑一题，返回更新后的题集 |
| POST | `/api/quizzes/{id}/questions/{qid}/regenerate` | 换一题（SSE） |
| DELETE | `/api/quizzes/{id}/questions/{qid}` | 删除一题，返回更新后的题集 |

编辑与手工加题共用 `quality.apply_question_fields()`：题型不可改，选项/答案/难度
按同一套规则校验（错误信息直接作为 400 的 `detail` 返回），编辑后 `check` 重置为
`skipped`；手动加题的 `source.chapter` 固定为「手动添加」，不参与接地校验。

SSE 事件：

- `progress`：`{stage, text, done?, total?}`
- `question`：`{question}`，生成过程中题目通过校验就发（临时 id `t<章>_<序>`）
- `complete`：`{quiz}`，最终题集（正式 id `q01…`，已排序裁剪；`quiz.usage` 为本次 token 与耗时）
- `error`：`{msg}`

生成接口不调用 `begin_request()`，不受 30 次/请求的 harness 预算限制。

## 前端

- 路由 `/quiz`，导航「🧠 出题」
- 左栏：已导入文档 + 每份文档的题集数量
- 右栏：新建题集表单（章节起止、题量 1–50、难度、题型复选、标题、自由要求）、
  题集标签页、章节大纲、进度、题目卡片
- 题集信息栏显示「知识点覆盖：已覆盖/目标数」，目标数少于全章池时附带「全章 N」；
  悬停可看未覆盖的目标知识点名称
- 题目卡片：题型/难度徽标、`待确认` 提示（看答案时展开“模型复核选了什么 + 依据”）、
  选项、看答案、出处、编辑、换一题、删除
- 工具栏：重命名 / 手工加题 / 重新出题 / 导出 Markdown / 导出 JSON / 删除整套
- 生成时进度条旁有「停止」：前端取消 fetch，后端 async generator 收到断连后
  取消各章任务；已提交的完整题集保留，半成品不会写盘
- 工具栏「开始作答」跳到 `/practice?quiz=<id>`

## S2：判分与错题本

### 判分规则

判分是纯函数（`src/quiz/grading.py`），不调用模型，单独可测：

| 题型 | 规则 | 状态 |
|---|---|---|
| `single` | 与标准答案选项集合相等 | `correct` / `wrong` |
| `judge` | 同单选（选项固定为“正确/错误”） | `correct` / `wrong` |
| `multi` | 集合完全相等，少选/多选都算错 | `correct` / `wrong` |
| `fill` | 归一化后命中任一可接受答案 | `correct`；未命中 `pending` |
| `short` | 不自动判断 | 有作答 `ungraded`；空 `unanswered` |
| 任意 | 未作答（空数组/纯空白） | `unanswered` |

- 归一化：NFKC → 去首尾空白 → 去掉“答:”“答案:”“answer:”前缀 → 去所有空白 →
  casefold → 去首尾标点。所以“第三范式”“ 第 三 范 式 ”“3NF”“答：3nf。”都能命中。
- 客观题答案既接受下标（`[1]`），也接受字母（`["B"]`）；对 4 选项题 `[4]`
  会被识别为 1 基下标并转为 `3`（有歧义时不猜，按 0 基处理）。
- 所有判定都带 `detail.suspicious`（题目 `check == "suspect"` 时为 true），
  前端同时显示“答案存疑”和模型复核依据。
- 多选判错时 `detail` 给出 `missing` / `extra` 下标，前端显示“少选/多选”。
- `pending` 与 `ungraded` 的 `score` 为 `null`，表示“还没定”，不是 0 分。

### 错题本

存储：`storage/practice.db`（SQLite），与题集 JSON 分离。

```sql
attempts(id, quiz_id, quiz_title, source, question_key, question_id,
         question_snapshot, user_answer, status, score, detail,
         duration_ms, created_at)
mistakes(question_key PK, source, quiz_id, quiz_title, question_snapshot,
         wrong_count, correct_streak, status, first_seen_at, last_seen_at,
         updated_at)
```

- `question_key = sha256(source + type + normalize_cjk(stem))[:16]`。按“来源 +
  题型 + 归一化题干”归并，因此重新出题、编辑解析、删除题集都不会产生重复错题。
- 每次作答（含重做）先写 `attempts`，再更新 `mistakes`；`attempts` 是只增日志，
  移出错题本不会删除历史。
- 答错：`wrong_count + 1`、`correct_streak = 0`、状态回到 `learning`。
- 答对：`correct_streak + 1`；达到 `MASTER_STREAK = 2` 时转为 `mastered`。
  首次就答对且从未错过，不创建错题记录。
- `pending` / `ungraded` / `unanswered` 不写错题本。
- 人工复核（`review`）只在状态真正改变时生效，重复点同一个按钮不会重复计数。
- 错题重做用 `question_snapshot`，即使原题集已删除也能继续练。

### API（`/api/practice`）

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/practice/attempts` | `{quiz_id, answers:[{question_id, answer, duration_ms?}]}`，批量判分并记录；返回逐题 `results` 与 `summary` |
| POST | `/api/practice/attempts/{attempt_id}/review` | `{result: "correct"\|"wrong"}`，人工确认待定题 |
| GET | `/api/practice/mistakes?status=learning\|mastered\|all&source=` | 错题列表 + `{learning, mastered, total}` 计数 |
| POST | `/api/practice/mistakes/{question_key}/review` | 手动标记已掌握（`correct`）或记一次错（`wrong`） |
| POST | `/api/practice/mistakes/{question_key}/redo` | `{answer, duration_ms?}`，用快照重做 |
| DELETE | `/api/practice/mistakes/{question_key}` | 移出错题本，保留 attempt 历史 |

`POST /attempts` 中题目不存在的条目返回 `{question_id, error: "题目不存在"}`，
不影响其他题；`quiz_id` 不存在返回 404。`question_key` 必须匹配 `^[0-9a-f]{16}$`。

### 前端

- 路由 `/practice`，导航「✍️ 练习」，出题页工具栏「开始作答」带 `?quiz=` 进入。
- 左栏：错题本入口（待复习/已掌握计数）+ 题集列表。
- 作答视图：单选/判断点选、多选切换、填空输入、简答文本域；提交后逐题显示
  判定、正确答案、解析、知识点、少选/多选；`pending`/`ungraded` 提供「判对/判错」；
  「重做本套」清空本次作答。
- 错题本视图：`待复习 / 已掌握 / 全部` 过滤；卡片显示错题次数、连续答对进度、
  最近时间、答案与解析（默认折叠）；内联重做并可直接自评；「标记掌握」「移出」。

### 已知限制（S2）

- 填空只做字符串归一化，不处理同义改写（“3NF”与“第三范式”需要都写进答案）；
  因此未命中一律 `pending`，不判错。
- 简答完全依赖用户自评，`ungraded` 不会自动进入错题本，除非用户判错。
- 题干改动会生成新的 `question_key`，旧错题不会自动关联到新题。
- 错题本是单用户本地库，没有多用户隔离或同步。

## 环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `QUIZ_MAP_CONCURRENCY` | 3 | 逐章出题并发数 |
| `QUIZ_CHAPTER_MAX_CHARS` | 9000 | 每章送给模型的节选上限 |
| `QUIZ_GENERATION_TOKENS_PER_QUESTION` | 500 | 生成调用每道题分配的输出 token |
| `QUIZ_GENERATION_TOKEN_BASE` | 800 | 生成调用的固定开销 |
| `QUIZ_GENERATION_TOKEN_MIN` | 2000 | 生成调用输出下限（补 1 题也有空间） |
| `QUIZ_GENERATION_TOKEN_MAX` | 32000 | 生成调用输出上限 |
| `QUIZ_VERIFY` | 1 | 是否做客观题复核（0 关闭，节省一半调用） |
| `QUIZ_VERIFY_TOKENS_PER_QUESTION` | 250 | 复核调用每道题分配的输出 token |
| `QUIZ_VERIFY_TOKEN_BASE` | 400 | 复核调用的固定开销 |
| `QUIZ_VERIFY_TOKEN_MIN` | 800 | 复核调用输出下限 |
| `QUIZ_VERIFY_TOKEN_MAX` | 12000 | 复核调用输出上限 |
| `QUIZ_RUN_TOKENS_PER_QUESTION` | 1200 | 整次生成每道题的总预算 |
| `QUIZ_RUN_TOKEN_BASE` | 4000 | 整次生成的固定预算 |
| `QUIZ_RUN_TOKEN_MAX` | 120000 | 整次生成的预算上限 |
| `QUIZ_KP_TARGET_FACTOR` | 3 | 目标知识点数 = 本章题量 × 该系数 |
| `QUIZ_KP_TARGET_MIN` | 8 | 每章目标知识点数下限 |
| `QUIZ_KP_TARGET_MAX` | 40 | 每章目标知识点数上限 |
| `QUIZ_GAP_FILL_MAX` | 2 | 覆盖审计后单章最多补几题 |

## 已知限制

- 题量是“目标值”，校验会丢弃不合格题；实际可能少于要求（进度里会说明）。
- 接地校验对纯英文短答案偏严（5 字符门槛）；中文教材影响很小。
- 判断题目前固定两个选项 `["正确","错误"]`；模型输出其他写法会被本地校验拒绝。
- 简答题不参与自动复核（无法可靠比较同义表述），`check` 恒为 `skipped`。
- 单题替换在原文变化（章节消失）时会失败，需要重新生成整套。
- 知识点清单依赖导入时的图谱抽取质量：概念漏抽、同名概念合并都会直接影响清单。
- 长章节只会把动态选出的目标子集放进 prompt，未入选的概念仍保存在候选池、
  也计入 `chapter_knowledge_points_total`，但不会出现在本套题的 `missing` 里。
- 知识点是“目标覆盖”而不是“逐点必出”：题量少于目标点数时目标覆盖率必然低于 100%，
  这是预算约束，不是生成失败。
- token 预算按题量推导，但实际 completion 可能包含推理 token 或网关未透传
  `max_tokens`；因此预算判断以 `usage` 的实际值为准，调用上限只是第一道防线。
  达到预算后只降级可选步骤（补题、复核），已通过校验的题仍会返回。
