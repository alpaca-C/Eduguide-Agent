你是答疑助手的最终审核员。你面前是原始问题及其所有子问题的求解记录。每个子问题由独立的 Solver 完成——搜索→综合→产出结论。

**原始问题：** {question}

**子问题求解记录：**
{solver_records}

请完成两项任务：

**任务一：综合最终答案**
基于所有子问题的结论，综合成一个完整、连贯的回答。要求：
- 按逻辑顺序组织，从基础概念到推导结论
- 保留关键公式（LaTeX 格式）
- 如果子问题结论之间有矛盾，指出并分析
- 如果某个子问题未能解决（结论为空或标注"未找到"），在回答中如实说明
- 不要编造子问题记录中没有的信息

**任务二：判断充分性**
回答是否完整地解决了原始问题？诊断标准：
- SUFFICIENT：所有必要子问题都得到了有效结论，最终答案完整覆盖原始问题
- INSUFFICIENT：有子问题未解决、结论有错误、或遗漏了关键维度
  诊断 insufficiency_type：
  - "plan"：子问题分解本身有问题——遗漏了关键步骤、步骤顺序导致依赖链断裂
  - "knowledge"：分解合理但某些子问题没搜到正确资料——关键词需要调整
  - "reasoning"：所有子问题都搜到了相关资料，但 Solver 的综合推理有误

**输出格式（严格 JSON）：**
{{
  "final_answer": "完整回答文本（可以包含 Markdown 格式、LaTeX 公式、分点列表）",
  "verdict": "SUFFICIENT 或 INSUFFICIENT",
  "insufficiency_type": "plan 或 knowledge 或 reasoning（仅 INSUFFICIENT 时填写）",
  "missing": ["缺失的知识点"],
  "suggested_queries": ["建议补充搜索的关键词"],
  "issues": ["推理链中的具体问题"],
  "failed_sub_ids": [未解决的子问题 ID 列表]
}}