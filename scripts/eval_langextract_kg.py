"""Paired KG retrieval experiment on the frozen RapidOCR course snapshot.

Run from repo root. Only 'extract' uses the configured provider. Results and
model caches stay under data/eval/lx_kg. No access to the serving index.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      LANGCHAIN_TRACING_V2="false", LANGSMITH_TRACING="false")
DATA = ROOT / "data" / "eval"
OUT = DATA / "lx_kg"
from src.documents.chunker import TextChunk


def load_data():
    parts = re.split(r"(?m)^([^\n]+\.pdf_Ch\d+_\d+)\n",
                     (DATA / "chunks_db.txt").read_text("utf8"))
    chunks = []
    for cid, body in zip(parts[1::2], parts[2::2]):
        book, chapter, idx = cid.rsplit("_", 2)
        chunks.append(TextChunk(cid, body.strip(), book, int(idx), "第" + chapter[2:] + "章"))
    questions = json.loads((DATA / "eval_rapidocr.json").read_text("utf8"))
    ids = {c.chunk_id for c in chunks}
    assert len(ids) == len(chunks) == 261 and len(questions) == 71
    assert all(q["relevant_chunks"] and set(q["relevant_chunks"]) <= ids for q in questions)
    return chunks, questions


def write(path, value):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), "utf8")
    tmp.replace(path)


def vectors():
    import torch
    import numpy as np
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(min(8, torch.get_num_threads()))
    model = SentenceTransformer(str(ROOT / "models/qwen3-embedding"), device="cpu",
                                local_files_only=True)
    folder = OUT / "vectors"
    folder.mkdir(parents=True, exist_ok=True)

    def embed(texts):
        paths = {t: folder / (hashlib.sha256(t.encode()).hexdigest() + ".npy") for t in texts}
        missing = sorted((t for t, p in paths.items() if not p.exists()), key=len)
        start = time.monotonic()
        for i in range(0, len(missing), 8):
            batch = missing[i:i+8]
            mat = model.encode(batch, normalize_embeddings=True, show_progress_bar=False)
            for t, v in zip(batch, mat):
                np.save(paths[t], v)
            if i % 40 == 0:
                print("encoded", i + len(batch), "/", len(missing),
                      round(time.monotonic() - start, 1), "s", flush=True)
        return np.array([np.load(paths[t]) for t in texts])
    return embed


def prepare():
    chunks, qs = load_data()
    ef = vectors()
    ef([q["question"] for q in qs] + [c.text for c in chunks])


def batches():
    from src.agents import extractor as ex
    chunks, _ = load_data()
    skip = ex.classify_front_matter(chunks)
    return ex._build_window_batches([c for c in chunks if c.chunk_id not in skip], 20)


def langextract_window(text, request):
    import langextract as lx
    from langextract.core import base_model, types
    from langextract.core.tokenizer import UnicodeTokenizer
    from src.agents.extractor import BATCH_SYSTEM_PROMPT

    class Provider(base_model.BaseLanguageModel):
        def infer(self, batch_prompts, **kwargs):
            for prompt in batch_prompts:
                yield [types.ScoredOutput(score=1., output=request([{"role": "user", "content": prompt}]))]

    a = "编译器是将源程序转换为目标程序的工具。"
    b = "词法分析是编译器的组成部分。"
    example = lx.data.ExampleData(text=a+b, extractions=[
        lx.data.Extraction(extraction_class="concept", extraction_text=a,
                           attributes={"n": "编译器", "d": "转换源程序为目标程序的工具", "c": "definition"}),
        lx.data.Extraction(extraction_class="concept", extraction_text=b,
                           attributes={"n": "词法分析", "d": "编译器的组成部分", "c": "concept"}),
        lx.data.Extraction(extraction_class="relation", extraction_text=b,
                           attributes={"s": "词法分析", "t": "编译器", "y": "part_of"}),
    ])
    prompt = BATCH_SYSTEM_PROMPT.split("## 输出")[0] + (
        "\n最多30个概念。按原文顺序输出。将 q 逐字原文放在 concept 或 relation 的值中，"
        "其他字段如示例放入相应 attributes，省略 f。仅输出 JSON 对象，根键为 extractions。")
    result = lx.extract(text, prompt_description=prompt, examples=[example], model=Provider(),
                        tokenizer=UnicodeTokenizer(), max_char_buffer=len(text)+1,
                        show_progress=False, fence_output=False, use_schema_constraints=False)
    out = {"cs": [], "rs": [], "alignment": []}
    for item in result.extractions or []:
        if item.extraction_class not in ("concept", "relation"):
            continue
        row = dict(item.attributes or {})
        row["q"] = item.extraction_text
        span = item.char_interval
        out["alignment"].append(str(item.alignment_status))
        if span:
            row["f"] = text[:span.start_pos].count("[片段 ") - 1
        out["cs" if item.extraction_class == "concept" else "rs"].append(row)
    return out


def extract(limit=None, *, offline=False):
    from concurrent.futures import ThreadPoolExecutor
    from dotenv import dotenv_values
    from openai import OpenAI
    from src.agents import extractor as ex
    from urllib.parse import urlsplit
    config = dotenv_values(ROOT / ".env")
    if not offline:
        url = urlsplit(config["LLM_BASE_URL"])
        if (url.scheme, url.hostname) != ("https", "api.deepseek.com"):
            raise ValueError("This experiment is configured for https://api.deepseek.com")
    model = "deepseek-v4-flash" if offline else config["LLM_MODEL_ID"]
    client = None if offline else OpenAI(api_key=config["LLM_API_KEY"], base_url=config["LLM_BASE_URL"],
                    max_retries=0, timeout=220)
    windows = batches()
    print("windows", len(windows), flush=True)

    def run(job):
        arm, i = job
        group = windows[i]
        text, _, _ = ex._build_batch_input(group, 1200)
        path = OUT / f"{arm}-{i:02d}.json"
        if path.exists():
            return
        trace = []
        started = time.monotonic()

        def request(messages):
            digest = hashlib.sha256(json.dumps([model, messages], ensure_ascii=False).encode()).hexdigest()
            cache = OUT / f"response-{digest}.json"
            if not cache.exists():
                if client is None:
                    raise FileNotFoundError(cache)
                response = client.chat.completions.create(
                    model=model, messages=messages, temperature=0, max_tokens=6000,
                    extra_body={"thinking": {"type": "disabled"}})
                choice = response.choices[0]
                write(cache, dict(content=choice.message.content, finish=choice.finish_reason,
                                  usage=response.usage.model_dump(), model=response.model))
            r = json.loads(cache.read_text("utf8"))
            trace.append(dict(key=digest, usage=r["usage"], finish=r["finish"]))
            if r["finish"] != "stop":
                raise ValueError("truncated response")
            if offline:
                # Preserve literal backslashes where the model produced a
                # non-JSON escape. Do not change an already valid document.
                try:
                    json.loads(r["content"])
                except json.JSONDecodeError:
                    return re.sub(r'(?<!\\)\\(?=forall\b|neg\b|[^"\\/bfnrtu])', r'\\\\', r["content"])
            return r["content"]

        try:
            if arm == "current":
                system = ex.BATCH_SYSTEM_PROMPT + "\n\n本批次最多提取 30 个概念。\n"
                user = f"以下是 {len(group)} 个文本片段，请提取概念和关系（最多30个概念）：\n\n{text}"
                raw = request([dict(role="system", content=system), dict(role="user", content=user)])
                out = json.loads(raw) if offline else ex._parse_json_response(raw)
            else:
                out = langextract_window(text, request)
            assert out and out.get("cs"), "no concepts"
            out.update(trace=trace, ids=[c.chunk_id for c in group],
                       repaired=offline, seconds=None if offline else round(time.monotonic()-started, 2))
            write(path, out)
            print(arm, i, len(out["cs"]), len(out.get("rs", [])), out["seconds"], flush=True)
        except Exception as error:
            print("FAILED", job, type(error).__name__, getattr(error, "status_code", ""),
                  str(error)[:160] if not hasattr(error, "request") else "", flush=True)
            return False

    jobs = [(a, i) for i in range(len(windows[:limit])) for a in ("current", "lx")]
    with ThreadPoolExecutor(max_workers=4) as pool:
        if False in list(pool.map(run, jobs)):
            raise RuntimeError("Incomplete extraction. Inspect logs and run repair on cached responses.")


def expand_short_quote(row, window, minimum):
    """Only ground literal concept names in their own aligned fragment."""
    from src.knowledge.textnorm import normalize_cjk
    q = str(row.get("q") or "").strip()
    frag = row.get("f", -1)
    if not isinstance(frag, int) or not 0 <= frag < len(window):
        return False
    if not 2 <= len(normalize_cjk(q)) < minimum or q != row.get("n"):
        return False
    text = window[frag].text
    pos = text.find(q)
    if pos < 0:
        return False
    start, end = pos, pos + len(q)
    while start > 0 and pos-start < 24 and text[start-1] not in "。！？\n":
        start -= 1
    while end < len(text) and end-pos < 36 and text[end-1] not in "。！？\n":
        end += 1
    if len(normalize_cjk(text[start:end])) < minimum:
        return False
    row["q"] = text[start:end]
    return True


def graph(arm, chunks):
    """Replay cached observations through the project's actual merge and validators."""
    from collections import Counter
    from unittest.mock import patch
    from src.agents import extractor as ex
    from src.config import Configuration
    from src.knowledge.graph import KnowledgeGraph
    import tempfile
    import statistics
    graphs = OUT / "graphs"
    graphs.mkdir(exist_ok=True)
    db = Path(tempfile.mkdtemp(dir=graphs)) / "kg.db"
    kg = KnowledgeGraph(str(db))
    cached = []
    source = arm.removesuffix("_fixed").removesuffix("_context")
    extended = 0
    for i, window in enumerate(batches()):
        obj = json.loads((OUT / f"{source}-{i:02d}.json").read_text("utf8"))
        assert obj["ids"] == [c.chunk_id for c in window]
        if obj.get("repaired") and source == arm:
            obj.update(cs=[], rs=[], alignment=[])
        if arm == "lx_context":
            extended += sum(expand_short_quote(r, window, ex.MIN_QUOTE_LEN) for r in obj["cs"])
        cached.append(obj)

    processed = []
    async def replay(llm, prompt, batch, max_chars, max_concepts, batch_num, total, semaphore):
        obj = cached[batch_num - 1]
        assert obj["ids"] == [c.chunk_id for c in batch]
        processed.append(batch_num)
        return dict(obj, _source_file=batch[0].doc_filename, _batch_chunks=batch)

    with patch.object(ex, "ChatOpenAI", return_value=None), patch.object(ex, "_process_one_batch", replay):
        stats = ex.extract_full_document(chunks, Configuration(), kg, batch_size=20)
    calls = [trace for obj in cached for trace in obj["trace"]]
    assert len(calls) == len(cached) == stats["batches"]
    stats["tokens"] = {k: sum(t["usage"][k] for t in calls)
                       for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
    assert sorted(processed) == list(range(1, len(cached)+1))
    stats["extended"] = extended
    stats["parse_failures"] = [i for i,o in enumerate(cached) if o.get("repaired")]
    stats["median_window_seconds"] = statistics.median(obj["seconds"] for obj in cached if obj["seconds"])
    stats["alignment"] = dict(Counter(a for obj in cached for a in obj.get("alignment", [])))
    stats["db"] = db.relative_to(OUT).as_posix()
    ids = {c.chunk_id for c in chunks}
    concepts = kg.get_all_concepts()
    edges = kg.get_all_relations()
    assert concepts and edges and all(c.source_chunk_id in ids for c in concepts)
    assert all(r.evidence_chunk_id in ids for r in edges)
    for kind in ("cs", "rs"):
        rows = [row for obj in cached for row in obj[kind]]
        norms = {c.chunk_id: ex.normalize_cjk(c.text) for c in chunks}
        stats[kind + "_proposed"] = len(rows)
        stats[kind + "_grounded"] = sum(
            ex._match_quote(row["q"], [], norms) is not None for row in rows)
    print(arm, stats, flush=True)
    write(OUT / f"stats_{arm}.json", stats)
    return kg


def snapshot_store(chunks, ef):
    """Exact normalized cosine for the small frozen corpus. Use project BM25 as is."""
    from types import SimpleNamespace
    from src.agents.qa.vector_store import DocumentVectorStore
    from dataclasses import asdict
    import numpy as np
    db = {c.chunk_id: asdict(c) for c in chunks}
    ids = list(db)
    matrix = ef([c.text for c in chunks])

    class Store(DocumentVectorStore):
        def __init__(self):
            self._ef = ef
            self._collection = SimpleNamespace(get=lambda **kw: {"ids": ids})
            self._all_texts = [c.text for c in chunks]
            self._all_metas = [dict(doc_filename=c.doc_filename, chapter_title=c.chapter_title)
                               for c in chunks]
            self._build_bm25()

        def _bm25_cache_path(self):
            return ":memory:"

        def _search_dense(self, query, top_k, **kwargs):
            order = np.argsort(-(matrix @ ef([query])[0]), kind="stable")
            return [dict(db[ids[i]], source="dense") for i in order[:top_k]]

        def get_chunks_by_ids(self, wanted, **kwargs):
            return {i: db[i] for i in wanted}
    return Store()


def assemble(arms):
    from src.tools.rag_search import assemble_full_candidates
    from src.knowledge import concept_index as ci
    from src.knowledge.retrieval import retrieve_graph_chunks
    import numpy as np
    ci._INDEX_PATH = OUT / "concepts.npy"
    ci._HASH_PATH = OUT / "concepts.hash"
    chunks, qs = load_data()
    model = None

    def ef(texts):
        nonlocal model
        paths = [OUT / "vectors" / (hashlib.sha256(t.encode()).hexdigest() + ".npy") for t in texts]
        if not all(p.exists() for p in paths):
            if model is None:
                model = vectors()
            return model(texts)
        return np.array([np.load(p) for p in paths])

    vs = snapshot_store(chunks, ef)
    for arm in arms:
        kg = None if arm == "none" else graph(arm, chunks)
        if kg:
            assert ci.ConceptIndex.get(kg, ef, persist=False).size == len(kg.get_all_concepts())
        output = {}
        for q in qs:
            cs, ctx, stats = assemble_full_candidates(q["question"], 10, None, vs=vs,
                                                      kg=kg, embed_fn=ef, use_graph=bool(kg))
            assert stats["dense"] == 10 and not stats["graph_missing"]
            seeds = [item["concept"] for item in ctx]
            hits = retrieve_graph_chunks(seeds, kg)
            output[q["question_id"]] = dict(
                stats=stats, graph=[h.chunk_id for h in hits],
                candidates=[[c["chunk_id"], c["text"][:500], c["source"]] for c in cs])
        if kg:
            assert any(v["stats"]["graph"] for v in output.values())
        write(OUT / f"candidates_{arm}.json", output)
        print(arm, "assembled", sum(len(it["candidates"]) for it in output.values()), flush=True)


def rerank(arms):
    import torch
    from src.tools.rag_search import _get_reranker
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    chunks, questions = load_data()
    by_qid = {q["question_id"]: q["question"] for q in questions}
    scores_path = OUT / "ce.json"
    scores = json.loads(scores_path.read_text("utf8")) if scores_path.exists() else {}
    pairs = {}
    for arm in arms:
        records = json.loads((OUT / f"candidates_{arm}.json").read_text("utf8"))
        for qid, row in records.items():
            for _, text, source in row["candidates"]:
                pair = (by_qid[qid], text)
                key = pair_key(*pair)
                if key not in scores:
                    pairs[key] = pair
    if not pairs:
        return
    model, tok = _get_reranker()
    assert model is not None
    model.eval()
    keys = sorted(pairs, key=lambda k: len(pairs[k][1]))
    start = time.monotonic()
    with torch.inference_mode():
        for i in range(0, len(keys), 8):
            group = keys[i:i+8]
            inp = tok([pairs[k] for k in group], padding=True, truncation=True, max_length=512,
                      return_tensors="pt")
            logits = model(**inp, return_dict=True).logits.view(-1).tolist()
            scores.update(zip(group, logits))
            if i % 40 == 0:
                write(scores_path, scores)
                print("reranked", i+len(group), "/", len(keys), round(time.monotonic()-start, 2), flush=True)
    write(scores_path, scores)


def pair_key(question, text):
    return hashlib.sha256((question + "\0" + text).encode()).hexdigest()


def metrics(gold, order):
    gold = set(gold)
    assert gold and len(set(order)) == len(order)
    row = {}
    for k in (1, 5, 10):
        bits = [int(x in gold) for x in order[:k]]
        row[f"Recall@{k}"] = sum(bits) / len(gold)
        row[f"Hit@{k}"] = float(any(bits))
        row[f"MRR@{k}"] = 1/(1+bits.index(1)) if any(bits) else 0.
        dcg = sum(b/math.log2(i+2) for i,b in enumerate(bits))
        idcg = sum(1/math.log2(i+2) for i in range(min(k, len(gold))))
        row[f"nDCG@{k}"] = dcg / idcg
    return row


def score(arms):
    import numpy as np
    from collections import defaultdict
    _, questions = load_data()
    scores = json.loads((OUT / "ce.json").read_text("utf8"))
    per_query = defaultdict(dict)
    diagnostics = {}
    for arm in arms:
        output = json.loads((OUT / f"candidates_{arm}.json").read_text("utf8"))
        for q in questions:
            qid = q["question_id"]
            obj = output[qid]
            candidates = obj["candidates"]
            query, gold = q["question"], q["relevant_chunks"]
            ranked = sorted(candidates, key=lambda c: -scores[pair_key(query, c[1])])
            orders = {arm: [cid for cid, _, _ in ranked]}
            if arm == "none":
                orders["dense"] = [cid for cid, _, src in candidates if src == "dense"]
            else:
                # The graph channel only appends unseen items. Hints are
                # computed once per query and do not depend on pool size.
                orders[arm+"_default"] = [cid for cid, _, src in ranked if src != "graph"]
                orders[arm+"_graph_only"] = obj["graph"]
            for label, order in orders.items():
                per_query[qid][label] = dict(order=order[:10], metrics=metrics(gold, order),
                                             pool_recall=len(set(gold)&set(order))/len(set(gold)))
        diagnostics[arm] = {k: sum(o["stats"][k] for o in output.values())
                            for k in ("dense", "sparse", "graph", "graph_missing")}
    labels = list(next(iter(per_query.values())))
    summary = {}
    for label in labels:
        rows = [o[label] for o in per_query.values()]
        summary[label] = {k: float(np.mean([r["metrics"][k] for r in rows]))
                          for k in rows[0]["metrics"]}
        summary[label]["pool_recall"] = float(np.mean([r["pool_recall"] for r in rows]))
    rng = np.random.default_rng(20261217)
    samples = rng.integers(len(questions), size=(10000, len(questions)))
    comparisons = {}
    for new, old in (("lx", "current"), ("lx_default", "current_default"),
                     ("lx_context", "current_fixed"), ("lx_context_default", "current_fixed_default"),
                     ("lx_context", "lx_fixed"), ("lx_context_default", "lx_fixed_default"),
                     ("lx_fixed", "current_fixed"), ("lx_fixed_default", "current_fixed_default"),
                     ("current_fixed_default", "current_default"), ("lx_fixed_default", "lx_default"),
                     ("current", "none"), ("lx", "none"), ("current_default", "none"),
                     ("lx_default", "none"), ("lx_graph_only", "current_graph_only")):
        if new not in labels or old not in labels:
            continue
        diffs = comparisons[f"{new} - {old}"] = {}
        for k in ("Recall@5", "Recall@10", "MRR@5", "MRR@10", "nDCG@10"):
            delta = np.array([o[new]["metrics"][k] - o[old]["metrics"][k] for o in per_query.values()])
            diffs[k] = dict(delta=float(delta.mean()),
                            ci95=np.quantile(delta[samples].mean(axis=1), [.025, .975]).tolist(),
                            wins=int((delta>0).sum()), losses=int((delta<0).sum()),
                            ties=int((delta==0).sum()))
    result = dict(n=len(questions), labels=sum(len(q["relevant_chunks"]) for q in questions),
                  counts=diagnostics, metrics=summary, comparisons=comparisons)
    write(OUT / "scores.json", result)
    write(OUT / "per_query.json", per_query)
    for label, row in summary.items():
        print(label, {k: round(row[k],4) for k in ("Recall@5", "Recall@10", "MRR@10", "nDCG@10")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("prepare", help="Cache local Qwen3 vectors for corpus and questions")
    online = actions.add_parser("extract", help="Paid DeepSeek extraction of textbook windows")
    online.add_argument("limit", type=int, nargs="?", help="Number of windows per arm")
    actions.add_parser("repair", help="Try to recover failed JSON from local responses only")
    for cmd in ("assemble", "rerank", "score"):
        op = actions.add_parser(cmd)
        op.add_argument("arms", nargs="+", choices=[
            "none", "current", "lx", "current_fixed", "lx_fixed", "lx_context",
        ])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.action == "prepare":
        prepare()
    elif args.action == "extract":
        extract(args.limit)
    elif args.action == "repair":
        extract(offline=True)
    else:
        {"assemble": assemble, "rerank": rerank, "score": score}[args.action](args.arms)


if __name__ == "__main__":
    main()
