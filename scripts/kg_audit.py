"""KG 关系审计 — 量化建图缺陷，产出人工核对表。

用法:
    python scripts/kg_audit.py                 # 每类抽 5 条，写 kg_audit.md
    python scripts/kg_audit.py --per-type 10
    python scripts/kg_audit.py --no-sample     # 只跑统计

只读，不修改任何数据。
"""
from __future__ import annotations

import argparse
import random
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import chromadb
from chromadb.config import Settings

ROOT = Path(__file__).resolve().parent.parent
KG_DB = ROOT / "data" / "knowledge.db"
CHROMA_DIR = ROOT / "data" / "chroma"
COLLECTION = "document_chunks"

TYPE_ORDER = ["prerequisite_of", "part_of", "instance_of", "used_in", "defined_by"]


def load_chunks(chroma_dir: Path = CHROMA_DIR) -> dict[str, str]:
    client = chromadb.PersistentClient(
        path=str(chroma_dir), settings=Settings(anonymized_telemetry=False)
    )
    col = client.get_collection(COLLECTION, embedding_function=None)
    got = col.get(include=["documents"])
    return {i: (d or "") for i, d in zip(got["ids"], got["documents"])}


def load_kg(kg_db: Path = KG_DB):
    conn = sqlite3.connect(kg_db)
    rel_cols = {r[1] for r in conn.execute("PRAGMA table_info(relations)")}
    has_evidence = "evidence_quote" in rel_cols and "evidence_chunk_id" in rel_cols

    concepts = {
        r[0]: {
            "name": r[1],
            "desc": r[2] or "",
            "category": r[3] or "",
            "src": r[4] or "",
            "related": r[5] or "",
            "doc": r[6] or "",
        }
        for r in conn.execute(
            "SELECT id, name, description, category, source_chunk_id, "
            "related_chunk_ids, doc_filename FROM concepts"
        )
    }
    ev = ", evidence_chunk_id, evidence_quote" if has_evidence else ""
    relations = [
        {
            "id": r[0], "src": r[1], "tgt": r[2], "type": r[3], "desc": r[4] or "",
            "evidence_id": (r[5] or "") if has_evidence else "",
            "evidence": (r[6] or "") if has_evidence else "",
        }
        for r in conn.execute(
            "SELECT id, source_id, target_id, relation_type, description" + ev
            + " FROM relations"
        )
    ]
    conn.close()
    return concepts, relations


def build_name_index(concepts, chunks) -> dict[str, set[str]]:
    """concept_id -> 包含该概念名的 chunk_id 集合（朴素子串匹配）。"""
    idx = {}
    for cid, c in concepts.items():
        name = c["name"]
        if not name:
            idx[cid] = set()
            continue
        idx[cid] = {ch for ch, text in chunks.items() if name in text}
    return idx


def chapter_of(chunk_id: str) -> str:
    m = re.search(r"_Ch(\d+)_", chunk_id or "")
    return m.group(1) if m else "-"


def print_stats(concepts, relations, chunks, name_idx):
    print("=" * 72)
    print("KG 审计统计")
    print("=" * 72)
    if not concepts:
        print(f"\n知识图谱为空（{len(chunks)} 个 chunk，0 个概念）。")
        return

    by_type = Counter(r["type"] for r in relations)
    print(f"\n[1] 关系总数 {len(relations)} / 概念 {len(concepts)} / chunk {len(chunks)}")
    for t in TYPE_ORDER + [t for t in by_type if t not in TYPE_ORDER]:
        if by_type.get(t):
            print(f"    {t:<18} {by_type[t]:>4}  ({by_type[t]/len(relations):5.1%})")

    # 反向重复
    pairs = {(r["src"], r["tgt"]) for r in relations}
    rev = sum(1 for a, b in pairs if (b, a) in pairs)
    print(f"\n[2] 双向都存在的边对: {rev // 2} 对 "
          f"({rev/max(len(pairs),1):.1%} 的关系有反向孪生) → 方向语义不可用")

    # 同块 / 跨块
    same = sum(1 for r in relations
               if concepts[r["src"]]["src"] == concepts[r["tgt"]]["src"])
    cross_ch = sum(1 for r in relations
                   if chapter_of(concepts[r["src"]]["src"]) != chapter_of(concepts[r["tgt"]]["src"]))
    print(f"\n[3] 两端来自同一个 chunk: {same} "
          f"({same/max(len(relations),1):.1%})")
    print(f"    跨章关系:              {cross_ch} "
          f"({cross_ch/max(len(relations),1):.1%})")

    # 全文共现支持 —— 最硬的一条
    no_cooccur = []
    for r in relations:
        a, b = r["src"], r["tgt"]
        if not (name_idx.get(a, set()) & name_idx.get(b, set())):
            no_cooccur.append(r)
    print(f"\n[4] 全库 {len(chunks)} 个 chunk 中**找不到任何一块同时提到两端概念名**: "
          f"{len(no_cooccur)} ({len(no_cooccur)/max(len(relations),1):.1%})")
    print("    → 这些边没有任何原文依据，只能是 LLM 跨块联想或跨批碰撞")
    print("    按类型分布:")
    for t, n in Counter(r["type"] for r in no_cooccur).most_common():
        total = by_type.get(t, 1)
        print(f"      {t:<18} {n:>4}/{total:<4} ({n/total:5.1%})")

    # 证据与自环
    self_loops = sum(1 for r in relations if r["src"] == r["tgt"])
    same_name_links = sum(1 for r in relations if "同名概念跨章节关联" in r["desc"])
    print(f"\n[8] 自环边(source_id==target_id): {self_loops}")
    print(f"    同名重复节点互连边: {same_name_links}（旧 link_cross_chapter 产物）")
    if relations and "evidence" in relations[0]:
        with_ev = [r for r in relations if r.get("evidence")]
        def _n(s: str) -> str:
            return re.sub(r"\s+", "", s or "")
        verified = sum(
            1 for r in with_ev
            if _n(r["evidence"]) and _n(r["evidence"]) in _n(chunks.get(r["evidence_id"], ""))
        )
        print(f"    有 evidence_quote 的边: {len(with_ev)}/{len(relations)} "
              f"({len(with_ev)/max(len(relations),1):.1%})")
        print(f"    其中 evidence 能在指定 chunk 里逐字找到: {verified}/{max(len(with_ev),1)}")
    else:
        print("    evidence 列不存在（旧库）——所有边均无原文依据")

    # 前置页概念
    fm_re = re.compile(r"ISBN|出版|版权|经销|印刷|定价|开本|责任编辑|二维码|"
                       r"Abook|数字课程|前\s*言|序\s*言", re.IGNORECASE)
    fm = [c for c in concepts.values() if fm_re.search(c["name"])]
    print(f"\n[9] 名称像前置页信息的概念: {len(fm)} "
          f"({len(fm)/max(len(concepts),1):.1%})")
    for name in [c["name"] for c in fm[:8]]:
        print(f"      {name}")

    # 概念重复
    norm = defaultdict(list)
    for cid, c in concepts.items():
        key = re.sub(r"[\s·\-—_()（）]", "", c["name"]).lower()
        norm[key].append(c["name"])
    dups = {k: v for k, v in norm.items() if len(v) > 1}
    print(f"\n[5] 归一化后同名概念组: {len(dups)} 组（仅完全同名/空格差异）")
    for k, v in list(dups.items())[:5]:
        print(f"      {v}")

    # 概念密度
    per_chunk = Counter(c["src"] for c in concepts.values() if c["src"])
    print(f"\n[6] 每个 chunk 承载的概念数: 平均 {len(concepts)/max(len(per_chunk),1):.1f}, "
          f"最多 {max(per_chunk.values())} ({per_chunk.most_common(1)[0][0]})")

    # 描述长度
    dl = [len(c["desc"]) for c in concepts.values()]
    print(f"\n[7] 概念描述长度: 平均 {sum(dl)/len(dl):.1f} 字, "
          f"最短 {min(dl)}, 最长 {max(dl)}（prompt 上限 25 字 → 全是转述，无法回指原文）")


def render_sample(concepts, relations, chunks, name_idx, per_type, out_path):
    rng = random.Random(20261026)
    by_type = defaultdict(list)
    for r in relations:
        by_type[r["type"]].append(r)

    lines = [
        "# KG 关系人工核对表",
        "",
        "每条只判一件事：**这条边在原文里成立吗？**",
        "",
        "判定填在每条的 `判定:` 后面，取值：",
        "- `OK` —— 成立，类型也对",
        "- `类型错` —— 关系真实存在，但 relation_type 用错了",
        "- `方向错` —— 关系真实存在，但 source/target 反了",
        "- `虚构` —— 原文找不到这个说法",
        "- `说不出` —— 原文支持性模糊，无法判定",
        "",
        "---",
        "",
    ]

    all_types = TYPE_ORDER + [t for t in by_type if t not in TYPE_ORDER]
    for t in all_types:
        pool = by_type.get(t, [])
        if not pool:
            continue
        picked = rng.sample(pool, min(per_type, len(pool)))
        lines.append(f"## {t}（{len(pool)} 条，抽样 {len(picked)}）\n")
        for i, r in enumerate(picked, 1):
            a, b = concepts[r["src"]], concepts[r["tgt"]]
            co = name_idx.get(r["src"], set()) & name_idx.get(r["tgt"], set())
            ca, cb = chapter_of(a["src"]), chapter_of(b["src"])
            ta = chunks.get(a["src"], "")[:300].replace("\n", " ")
            tb = chunks.get(b["src"], "")[:300].replace("\n", " ")

            lines += [
                f"### {t} #{i}",
                f"**{a['name']}** --{t}--> **{b['name']}**",
            ]
            if r.get("desc"):
                lines.append(f"- 模型给的说明：{r['desc']}")
            if r.get("evidence"):
                # This is the sentence the model claims supports the edge —
                # the reviewer's primary evidence, so put it above the excerpts.
                lines.append(f"- **原文依据**：`{r['evidence']}`")
                lines.append(f"- 依据所在块：`{r['evidence_id']}`")
            lines += [
                f"- 两端 chunk：`{a['src']}` (Ch{ca})  /  `{b['src']}` (Ch{cb})",
                f"- 全库共现块数：**{len(co)}**"
                + ("  ⚠️ 无任何 chunk 同时提到两端" if not co else ""),
                f"- A 的位置：{a['desc']}",
                f"- B 的位置：{b['desc']}",
                "",
            ]
            if a["src"] == b["src"]:
                lines += ["A 与 B 同块原文：", f"> {ta}", ""]
            else:
                lines += [
                    "A 所在块原文：", f"> {ta}", "",
                    "B 所在块原文：", f"> {tb}", "",
                ]
            lines += ["判定: ", "", "---", ""]

    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n人工核对表已写入: {out_path}")


def tally(path: Path):
    """Score a filled-in review table: 准确率 = OK / 已判定."""
    text = path.read_text(encoding="utf-8")
    counts: Counter = Counter()
    by_type: dict[str, Counter] = defaultdict(Counter)
    bad: list[tuple[str, str, str]] = []
    cur_type, cur_edge = "", ""
    for line in text.splitlines():
        m = re.match(r"^### (\S+) #\d+$", line)
        if m:
            cur_type = m.group(1)
            continue
        m = re.match(r"^\*\*(.+?)\*\* --(\S+)--> \*\*(.+?)\*\*", line)
        if m:
            cur_edge = f"{m.group(1)} -{m.group(2)}-> {m.group(3)}"
            continue
        m = re.match(r"^判定[:：]\s*(.*)$", line)
        if m:
            v = m.group(1).strip()
            if v:
                counts[v] += 1
                by_type[cur_type][v] += 1
                if v != "OK":
                    bad.append((cur_type, cur_edge, v))

    judged = sum(counts.values())
    if not judged:
        print(f"{path}: 还没有任何判定（在每个 '判定:' 后面填 OK / 类型错 / 方向错 / 虚构 / 说不出）")
        return
    print(f"已判定 {judged} 条")
    for k, n in counts.most_common():
        print(f"    {k:<8} {n:>3}  ({n/judged:5.1%})")
    print(f"\n准确率 (OK / 已判定) = {counts['OK']}/{judged} = {counts['OK']/judged:.1%}")
    print("\n按类型:")
    for t, c in by_type.items():
        n = sum(c.values())
        print(f"    {t:<18} OK {c['OK']:>2}/{n:<2} ({c['OK']/n:5.1%})")
    if bad:
        print("\n判为非 OK 的条目:")
        for t, edge, v in bad:
            print(f"    [{t}] {edge} → {v}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-type", type=int, default=5)
    ap.add_argument("--out", default=str(ROOT / "kg_audit.md"))
    ap.add_argument("--no-sample", action="store_true")
    ap.add_argument("--kg-db", default=str(KG_DB))
    ap.add_argument("--chroma-dir", default=str(CHROMA_DIR))
    ap.add_argument("--tally", nargs="?", const="", default=None,
                    help="给核对表打分（默认读 --out 的文件）而不是重新审计")
    args = ap.parse_args()

    if args.tally is not None:
        tally(Path(args.tally or args.out))
        return

    print("加载 chunk ...")
    chunks = load_chunks(Path(args.chroma_dir))
    concepts, relations = load_kg(Path(args.kg_db))
    print("建立概念名倒排索引 ...")
    name_idx = build_name_index(concepts, chunks)

    print_stats(concepts, relations, chunks, name_idx)
    if not args.no_sample:
        render_sample(concepts, relations, chunks, name_idx,
                      args.per_type, Path(args.out))


if __name__ == "__main__":
    main()
