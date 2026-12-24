# Math evaluation harness — calculating vs ReAct

Status: harness implemented; five general datasets plus SciBench downloaded and
run at smoke or subset scale.
Entry point: `scripts/eval_math.py`
Code: `src/evaluation/math_eval/`

## 1. What this measures

The product has three QA routes. Only `calculating` is multi-agent:

```
calculating: Router → Planner → Executor (Think→(Search?)→Synthesize) → Reflector
             up to 3 planning rounds
reasoning:   Router → concurrent RAG → DirectSolver synthesis
trivial:     one direct answer
```

This harness answers a narrower question: **on math problems, is the
Planner→Executor→Reflector loop worth its cost compared with a single-agent
ReAct loop?**

It does **not** measure retrieval quality. That is covered by
`data/eval/merged_all.json` / `scripts/run_beir_eval.py` (Recall/NDCG/MRR).

## 2. Arms

| arm | what runs | tools | max turns |
|---|---|---|---|
| `calculating` | production `QASystem`, forced onto the calculating branch | same retrieval tools as production | 3 planning rounds |
| `react` | one system prompt, Thought → Action → Observation loop | calculator by default; `none` also supported | 5 assistant turns |
| `direct` | one LLM call, no tools, no retrieval | none | 1 |

Why compare against 5-round ReAct: it is the standard single-agent tool-use
baseline, and it isolates the value of decomposition/reflection from the value
of simply having more tokens and a calculator. The ReAct arm is given a safe
calculator; the production calculating path has no calculator. That is a
deliberate advantage for the baseline — if calculating still wins, the result
is not an artifact of tool access.

`direct` is a lower bound. If neither multi-agent arm beats one call, the
problem set is too easy or the prompts are doing the work.

## 3. Retrieval modes

### `--retrieval closed` (default)

Closed-book. Both arms run with:

- calculating: `rag_skill` / `rag_search` / `rag_fullsearch` /
  `chapter_overview` / `web_search` replaced by an empty-result stub;
- ReAct: only the calculator (or no tool);
- the whole call wrapped in `web_search_permission("deny")`.

This is the right mode for public benchmarks (GSM8K, MATH, AIME, CMATH), whose
answers are not in the uploaded textbooks.

Because the production Executor's Think prompt starts with "first sub-question
→ call rag_skill", a strict closed-book run would always search an empty
corpus and learn nothing about reasoning. The default is therefore **adapted**:
the Executor's Think step is replaced with a no-search sub-solver prompt,
while Planner, Executor's no-search branch, Reflector, and all other prompts
stay in place. `--calculating-closed-mode strict` keeps the production Think
prompt for a "what happens with no corpus" boundary measurement. Report which
mode produced the number.

### `--retrieval open`

Uses the real AppContext and the indexed textbook corpus. Use this only when
the questions are actually answerable from the imported books (e.g. textbook
exercises). It is not a substitute for closed-book public benchmarks.

## 4. Dataset contract

The harness reads local files only. No download happens inside the CLI.

JSONL (one object per line) or a JSON array:

```json
{"id": "gsm8k-0", "question": "...", "answer": "#### 42",
 "dataset": "gsm8k", "meta": {"split": "test"}}
```

Field aliases:

| target | accepted keys |
|---|---|
| question | `question`, `problem`, `prompt`, `input`, `query` |
| answer | `answer`, `final_answer`, `ground_truth`, `target`, `label`, `solution` |
| id | `id`, `question_id`, `problem_id`, `unique_id`, `uid` |

`--dataset-name` controls answer extraction (`gsm8k`, `math`, `aime`,
`cmath`, ...). It is separate from the file path so the same file can be tested
with different extraction rules.

### Downloaded sets

All converted files live in `data/eval/math/`; the upstream files and
per-dataset counts are listed in `data/eval/math/README.md`.

| file | items | source |
|---|---:|---|
| `gsm8k_test.jsonl` | 1319 | `openai/gsm8k`, test |
| `math500.jsonl` | 500 | `HuggingFaceH4/MATH-500`, test |
| `aime_2024.jsonl` | 30 | `Maxwell-Jia/AIME_2024` |
| `aime_2025.jsonl` | 30 | `math-ai/aime25`, test |
| `cmath_test.jsonl` | 1098 | `weitianwen/cmath`, test |

Every converted file passed a gold round-trip check: running
`extract_prediction` on the stored gold reproduces the same extracted answer.
MATH-500 has 132 golds that `parse_numeric` does not accept (coordinates,
symbolic forms, text answers), which is expected; those fall through to the
symbolic/text/string comparators.

Datasets were fetched through the Hugging Face mirror
(`HF_ENDPOINT=https://hf-mirror.com`); the parquet sources need `pyarrow`.
The CLI never downloads data at runtime.

## 5. Grading

`src/evaluation/math_eval/answers.py` is deterministic:

1. extract the final answer:
   - GSM8K: last `#### ...`
   - MATH/AIME: last `\boxed{...}`
   - otherwise: last `答案：...` / `最终答案：...` / `The answer is ...`
2. compare in order:
   - exact normalized string
   - single numeric value (fractions, decimals, percentages, units)
   - unordered numeric set (`2, 3` == `3, 2`)
   - `\pm` shorthand against the two explicit values it denotes
   - matrices entry by entry (`\frac15` == `1/5`; `\\[2pt]` row spacing ignored)
   - symbolic equivalence via `sympy` (`(x+1)^2` == `x^2+2x+1`)
   - equation right-hand side (`\boxed{\sum...=p-q}` vs gold `p-q`)
   - word answer appearing in prose (`\text{Evelyn}`; whole-word match)
   - numeric final-answer heuristic (verbose prose, single numeric gold)
   - normalized string fallback

LaTeX normalization covers escaped currency (`\$32,\!348`), unbraced fractions
(`\frac12`, `\frac 59`), mixed numbers (`137\frac{1}{2}`, `1 4/5`) and base
notation (`4343_6` = 999), all of which appear in MATH-500 model output.

The numeric-final heuristic walks lines from the bottom and skips verification
or trailing-note blocks (`验算/检验/验证/说明/注意/关键点/常见错误`) so derived
numbers in a check paragraph do not become the answer. It also handles unit
restatements (`160 分钟，即 2 小时 40 分钟`, `160 分钟=2 小时 40 分钟`) and bold
values. A trailing parenthetical is stripped only when its content has no `=`,
so `... (m+n=116)` stays part of the expression instead of being mistaken for a
unit restatement. Inline checks (`... 9 名顾客。检验：...`) are cut off, and a
bare `\]` line is never treated as the final answer.

For SciBench, a numeric gold is compared with a 0.5% relative tolerance (half
a unit in the third significant figure). Exact model answers (`1800\pi`,
`\sqrt{493}`, `\frac{1}{17}`) are evaluated with sympy, and a final line such
as "约为 35.64 AU，约 33.15 亿英里" uses the first approximation, not the unit
conversion. A lower-case `e` in a final expression is Euler's number
(`3e^{1/2}` = 4.946); it is only rewritten when `e` is the sole free symbol.
Finite sums (`\sum_{k=27}^{50}\binom{50}{k}(1/2)^{50}`) are evaluated, because
SciBench sometimes asks for the sum itself while storing the decimal. A value
written as a percentage is treated as a fraction (`62.5%` = 0.625).

SciBench gold numbers with a power-of-ten unit (`answer_number=1.19`,
`unit=10^{-4} cm^3/s`) are pre-scaled to `1.19e-4` when the subset is built;
`unit=%` is pre-scaled the same way (`7.25%` → `0.0725`).

No LLM judge. Every row records `extracted`, `gold_extracted`, `correct`,
and `grade_method`, so a disagreement can be audited by hand.

Known limits: LaTeX beyond the supported subset, answers with units that
change the numeric meaning, multi-boxed AIME responses (the last boxed
expression wins), and diagrams/geometry proofs fall back to string
comparison. Inspect failures before reporting a headline accuracy.

## 6. Commands

Smoke test on the bundled fixture (still calls the configured LLM):

```bash
python scripts/eval_math.py \
  --data tests/fixtures/math_eval_sample.jsonl --dataset-name sample \
  --systems calculating,react,direct --limit 3 --concurrency 1
```

Closed-book benchmark, 200 items:

```bash
python scripts/eval_math.py \
  --data data/eval/math/gsm8k_test.jsonl --dataset-name gsm8k \
  --systems calculating,react,direct --limit 200 --concurrency 4
```

AIME (small, hard):

```bash
python scripts/eval_math.py \
  --data data/eval/math/aime_2024.jsonl --dataset-name aime \
  --systems calculating,react --limit 30 --concurrency 2
```

Useful flags:

- `--offset` / `--limit` — deterministic subset.
- `--react-tools none` — remove the calculator from the baseline.
- `--react-steps 5` — change the ReAct turn cap.
- `--timeout 240` — per-item timeout; timeouts are error rows, not silently
  dropped.
- `--budget` — keep the product 30-call / 80k-token ceiling. Default is
  unlimited so a correct answer is not cut off by the product budget.
- `--retrieval open` — real textbook corpus (default concurrency 1).
- `--calculating-closed-mode strict` — production Think prompt in closed-book
  mode; expect empty-retrieval refusals. Default `adapted` is the capability
  measurement.

## 7. Outputs

Default: `data/eval/math_results/<timestamp>.jsonl` plus `<timestamp>.summary.json`.

Each JSONL row contains:

```
item_id, dataset, question, gold, system, answer, extracted, gold_extracted,
correct, grade_method, success, error, rounds, llm_calls, prompt_tokens,
completion_tokens, tool_calls, latency_ms, metadata, trace
```

`trace`:

- calculating: `plan` / `execute` (sub-questions, tool used, conclusion) /
  `reflect` (verdict, final answer) per round;
- react: each assistant turn, tool input, observation;
- direct: the single response.

Summary groups accuracy, errors, empty answers, latency p50/p95, average
rounds/LLM calls/tool calls/tokens, and grade-method counts by system and
dataset.

## 8. Fairness notes

- Same model, temperature, and prompt language for all arms.
- Calculating gets the production prompts unmodified; only the route is
  forced and retrieval is switched off in closed-book mode.
- ReAct is single-agent and stateless; calculating has shared GSSC context and
  per-request state. That is the product difference being measured.
- Retrieval evaluation and math-answer evaluation are separate. Do not mix
  Recall@K with accuracy.
- Public benchmarks are closed-book. An "open-book" run on them is not a valid
  comparison unless the corpus actually contains the answers.

## 9. Current status and next runs

Smoke results (closed-book, `adapted`, 50 GSM8K items, concurrency 2; the
calculating rows were re-graded offline after the restatement fix below):

| arm | accuracy | p50 latency | LLM calls/item |
|---|---:|---:|---:|
| calculating | 100% (50/50) | 14.9 s | 6.1 |
| react (5 turns) | 98% (49/50) | 1.3 s | 1.0 |
| direct | 96% (48/50) | 1.4 s | 1.0 |

Both remaining misses are genuine interpretation/reasoning disagreements, not
extraction: "before he starts earning money" (12 vs 13 years, both lower arms)
and "two times older" (model reads 3x, gold reads 2x, direct only). On GSM8K,
the model can answer many items in one turn, so ReAct mostly stops at turn 1;
the interesting comparison is cost, not whether the tool loop is used.

One calculating row was initially graded wrong because the unit-restatement
heuristic truncated `... 5-1=4 小时。因此 ... 2 厘米/小时*4 小时=8 厘米` at the
intermediate `4 小时=8 厘米`, taking 4 instead of 8. Restatement stripping now
requires exactly one number on the left of the connector; the stored row
re-grades to `numeric_final` 8.

Format sanity checks also pass at 100% for all arms: MATH-500 first 5
(one word answer, `\text{Evelyn}`), AIME 2024 first 3, CMATH first 5. These
samples only validate extraction and transport, not capability.

AIME 2024, all 30 items (closed-book, `adapted`, concurrency 2, 360 s/item
timeout; calculating rows re-graded after the parenthetical fix):

| arm | accuracy | p50 | p95 | LLM calls/item | tokens/item |
|---|---:|---:|---:|---:|---:|
| calculating | 93.3% (28/30) | 52.4 s | 281 s | 6.5 | 18,470 |
| react (5 turns) | 96.7% (29/30) | 10.2 s | 93.6 s | 1.03 | 4,123 |
| direct | 100% (30/30) | 12.1 s | 103.8 s | 1.00 | 4,672 |

Failures: one calculating item returned an empty answer after a
non-deterministic Reflector JSON parse failure (a rerun parsed normally); one
calculating item timed out at 360 s with no recorded calls (a 900 s retry did
not finish and was stopped), so it is recorded as an unresolved timeout
boundary; one react item is a genuine wrong answer (299 vs 385). Direct solved
all 30.

The important result is negative: on AIME, calculating has **no accuracy
advantage** over one-shot direct while costing ~6.5 calls, ~18k tokens, and a
52 s p50. 29 of 30 calculating items finished in one planning round, i.e. the
Reflector mostly declared SUFFICIENT immediately. Closed-book math is not the
regime where decomposition/reflection pays; that claim needs retrieval-grounded
or multi-source questions.

MATH-500 stratified 100 (20 per difficulty level 1–5, seed 42; closed-book,
`adapted`, concurrency 2, 360 s/item timeout; re-graded offline after the
grader fixes below):

| arm | accuracy | p50 | p95 | LLM calls/item | tokens/item |
|---|---:|---:|---:|---:|---:|
| calculating | 99% (99/100) | 21.4 s | 67.2 s | 6.1 | 7,957 |
| react (5 turns) | 98% (98/100) | 1.7 s | 11.3 s | 1.01 | 656 |
| direct | 100% (100/100) | 2.0 s | 16.9 s | 1.00 | 734 |

Calculating used 1.01 planning rounds on average, again meaning the Reflector
almost always stopped after the first round. The three failures are two react
items and one calculating item: react 2626 is a genuine arithmetic error
(32353 vs 32348); react and calculating 768 list all four solutions while the
gold gives only `3 \pm 2\sqrt{2}`. Under the standard `arccot` range `(0,\pi)`
the four values do satisfy the equation, so this is a gold disagreement rather
than a grader miss; it is left as a failure instead of relaxing the
extra-answer rule.

SciBench 70 (calculus 18, differential equations 21, statistics 31; closed-book,
`adapted`, concurrency 2, 360 s/item timeout; re-graded offline with the
rebuilt gold and the fixes below):

| arm | accuracy | p50 | p95 | LLM calls/item | tokens/item |
|---|---:|---:|---:|---:|---:|
| calculating | 88.6% (62/70) | 29.2 s | 108.9 s | 6.24 | 10,262 |
| react (5 turns) | 90.0% (63/70) | 3.0 s | 24.6 s | 1.27 | 1,258 |
| direct | 94.3% (66/70) | 3.5 s | 60.9 s | 1.01 | 1,990 |

Four calculating rows and two react rows are infrastructure failures, not
answers: three calculating and one react item hit the 360 s timeout, and one
calculating plus one react item got a provider 503. The rest of the misses
concentrate in four items and are not reasoning errors:

- **Section 1.2**: the gold is a per-day rate (0.02828 day⁻¹); all three arms
  report the equivalent 0.198 week⁻¹. Unit representation, not a wrong rate.
- **5.2-13**: the question asks for the joint CDF `G(y1,y2)`; the gold 0.5117
  is a scalar. All three arms return a correct CDF expression.
- **5.6-9**: the gold 0.6749 matches neither χ²(3) (0.2751) nor χ²(4) (0.2658)
  for the requested interval; the question is ambiguous and the model's 0.2658
  matches the df=4 reading. The gold cannot adjudicate this item.
- **Problem 1.4.5**: asks for `P(A∩B)` with `P(A∪B)=0.9` given; the gold is
  0.9 (the given union), while the correct intersection is 0.4. All three arms
  answer 0.4.

After excluding the six infrastructure rows and the four gold/unit items, the
only genuine reasoning error is react 5.6-13 (0.9996 vs 0.9522). SciBench's
gold file therefore has a visible error/ambiguity rate (~4/70 on this subset);
raw accuracy on it should always be audited before being quoted.

### Planner prompt simplification (full 100 + 70)

The Planner and Router prompts now say to split only when sub-questions need
different search terms, different textbooks, or a real numeric dependency.
The math eval bypasses the Router, so this run exercises the Planner only.
Calculating used 3.0 calls/item instead of 6.1–6.2; 169/170 plans had exactly
one sub-question (the exception is the ambiguous 5.6-9), and every item stopped
after one round.

| dataset | variant | accuracy | p50 | tokens/item | calls/item |
|---|---|---:|---:|---:|---:|
| MATH-500 100 | old Planner | 99/100 | 21.4 s | 7,957 | 6.12 |
| MATH-500 100 | simplified | 99/100 | 7.5 s | 3,500 | 3.00 |
| SciBench 70 | old Planner | 62/70 | 29.2 s | 10,262 | 6.24 |
| SciBench 70 | simplified | 66/70 | 12.4 s | 4,667 | 3.03 |

Cost roughly halved with no accuracy regression. SciBench rose from 88.6% to
94.3% mainly because the new run had no timeouts/503s, not because reasoning
improved; combined over 170 items, simplified calculating is 165/170 (97.1%)
versus direct 166/170 (97.6%). It still costs ~3x the calls and ~3x the p50 of
direct, so closed-book math still does not justify calculating. The win is a
cheaper, more reliable calculating path for the open-book regime.

The new prose-style answers exposed extraction cases now covered by the
grader: inline math at the end of a Chinese sentence, bolded conclusions whose
last number is a unit, boxed exact-plus-percent forms, and SciBench answers
that report several quantities. SciBench grading now accepts an optional
`unit` so the value is tied to the asked unit (22.2 mi/h rather than 7.8°,
10.8 cm rather than 0.108 m); the runner reads it from `meta.meta.unit` and
`regrade_math_results.py` reads it from `--gold-from`. The unit tests grew
from 66 to 73 and all pass.

The pattern is consistent across all four closed-book sets: direct is at least
as accurate as calculating, while calculating costs ~6x the calls and 5–10x the
tokens. The 31 offline grade flips on MATH-500 were all extraction/format bugs
(currency escapes, unbraced fractions, mixed numbers, matrices, base notation,
`\pm`, inline checks), not model errors.

Earlier failures were evaluation bugs, now fixed: LaTeX-corrupted Reflector JSON
and verbose Chinese final answers that the extractor misread. All previously
saved GSM8K calculating rows re-grade to 100%. The AIME run still contains one
genuinely empty answer (a non-deterministic parse failure that did not recur on
rerun) and one timeout; neither is an extraction bug.

GSM8K, AIME 2024, and MATH-500 are all saturated for this model (direct 96%,
100%, and 100%), so more items at the same difficulty mostly buy a tighter cost
estimate, not a capability difference. Next:

1. **AIME 2025 full 30** — replication on a fresher, less-contaminated set.
2. **Omni-MATH / OlympiadBench math subset, 100–200** — harder distributions
   where one-shot direct may actually fail; needs download + conversion first.
3. **CMATH 200 and open-book textbook exercises** — Chinese wording and the
   retrieval-grounded regime where calculating's decomposition can matter.
4. **GSM8K 200** — only if a stable cost curve is needed.

Wall-clock estimate at concurrency 2: 200 GSM8K items ≈ 27 min; AIME 30 took
~40 min including the 360 s timeout; MATH-500 is between the two. ReAct/direct
add little. Start each new dataset with 3–5 items to catch format issues before
paying for the full run.

### Plan→Solve production rewrite (no Reflector loop)

The Reflector was doing two jobs: writing the final answer and emitting a
SUFFICIENT/INSUFFICIENT verdict. On the 170-item closed-book run, 169 plans had
one sub-question, every item stopped after one round, and every verdict was
SUFFICIENT — the verdict had no consumer. Re-grading the stored Solver
conclusions offline showed why the Reflector looked useful:

| dataset | Solver conclusion | Reflector final answer |
|---|---:|---:|
| MATH-500 | 94/100 | 99/100 |
| SciBench | 66/70 | 66/70 |

All five MATH gaps were extraction/format issues (trailing “题”, a distractor
`16` after the answer, bold `**0**`/`**3**`, and a `\left(...\right)` matrix).
The reasoning was already correct; the Reflector was normalising the answer.

The pilot added a hard output contract to the Solver — the last line must be
`最终答案：\boxed{...}` — and ran `plan_solve` (Planner→Solver, no Reflector)
on 20 MATH + 20 SciBench items:

| arm | accuracy | calls/item | tokens/item | p50 |
|---|---:|---:|---:|---:|
| old calculating (same 40) | 39/40 | 3.00 | 4,056 | 10.8 s |
| **plan_solve** | **39/40** | **2.02** | **1,973** | **5.1 s** |

The single miss is the known bad SciBench gold `Problem 1.4.5` (gold 0.9 is the
given union; the correct intersection is 0.4), which the old arm also misses.
On valid golds the pilot is 40/40, with 33% fewer calls, 51% fewer tokens, and
a 53% lower p50.

Production now uses the same pipeline. A single sub-question returns the
Solver's conclusion directly (2 LLM calls). Multiple sub-questions, or a
session with attachment evidence, get one `Planner.solve()` merge call instead
of a Reflector (3 LLM calls only in that case). The sufficiency verdict,
feedback loop, and `mark_unsatisfied` retry are gone. Attachment context moved
from the Reflector into the merge prompt so attachment Q&A still works. The
eval arm keeps `plan_solve` as an alias for reproducibility; related unit tests
(101) pass, including new merge/attachment/no-Reflector cases.

This is a cost and simplicity result, not evidence of a multi-hop advantage:
the closed-book math sets have no retrieval, and there is still no credible
public textbook multi-hop benchmark. Open-book single-hop and dependent
multi-hop quality remain untested.
