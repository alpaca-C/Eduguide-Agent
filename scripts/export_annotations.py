"""Export 74 questions + all chunk IDs for manual annotation."""
import json
from src.context import init_context
from src.config import Configuration

ctx = init_context(Configuration())
vs = ctx.vector_store

with open('data/eval/merged_all.json', encoding='utf-8') as f:
    qs = json.load(f)

all_ids = vs._collection.get(include=[])['ids']

with open('data/eval/annotate_74.md', 'w', encoding='utf-8') as f:
    f.write('# 74题标注任务\n\n')
    f.write('原始测试集: `merged_all.json` (保留不动)\n')
    f.write('新测试集名: `eval_rapidocr.json` (标完后生成)\n')
    f.write(f'当前向量库: {len(all_ids)} chunks\n\n')
    f.write('每题的 `relevant_chunks` 填 chunk ID（可多选）。\n')
    f.write('格式: `["数据库系统概论（第5版） .pdf_Ch1_7"]`\n\n')
    f.write('---\n\n')

    for qi, q in enumerate(qs):
        qid = q.get('question_id', f'Q{qi+1:03d}')
        f.write(f'## {qid}\n\n')
        f.write(f'**问题**: {q["question"]}\n\n')
        f.write(f'**难度**: {q.get("difficulty", "?")}  |  **概念**: {", ".join(q.get("relevant_concepts", []))}\n\n')
        f.write(f'**EasyOCR 原标注** (仅供参考):\n')
        for cid in q.get('relevant_chunks', []):
            f.write(f'  - `{cid}`\n')
        f.write(f'\n**你的 RapidOCR 标注**:\n')
        f.write(f'```json\n"relevant_chunks": []\n```\n\n---\n\n')

    # Appendix: all chunk IDs
    f.write(f'\n\n# 附录: 全部 {len(all_ids)} 个 Chunk\n\n')
    for i, (cid, text) in enumerate(zip(all_ids, vs._all_texts)):
        preview = text[:100].replace('\n', ' ')
        f.write(f'{i:3d}. `{cid}`  |  {preview}...\n\n')

print(f'Done: data/eval/annotate_74.md ({len(qs)} questions, {len(all_ids)} chunks)')
