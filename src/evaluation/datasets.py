"""
Dataset loaders for retrieval evaluation.

Supports:
  1. BEIR datasets (auto-download from public UKP server)
  2. Custom JSONL/JSON datasets

BEIR dataset list (relevant subsets for this project):
  - nfcorpus   : biomedical abstracts (closest to academic docs)
  - scifact    : scientific claim verification
  - fiqa       : financial QA
  - scidocs    : scientific document recommendation

Note: BEIR datasets are English. For Chinese教材 evaluation,
use the custom dataset format.
"""

from __future__ import annotations

import json
import logging
import os
import re
import zipfile
from pathlib import Path
from typing import Optional
from urllib.request import urlretrieve

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════
# BEIR datasets (official benchmarks)
# ═══════════════════════════════════════════════════════════════════

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets"

BEIR_AVAILABLE = [
    "nfcorpus",
    "scifact",
    "fiqa",
    "scidocs",
    "trec-covid",
    "webis-touche2020",
    "dbpedia-entity",
    "arguana",
    "climate-fever",
    "nq",
    "hotpotqa",
    "fever",
    "msmarco",
]


def _download_beir_dataset(name: str, data_dir: str) -> bool:
    """
    Download a BEIR dataset from UKP server.

    Returns True if download succeeded, False otherwise.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    # Check if already downloaded
    if (data_dir / "corpus.jsonl").exists():
        return True

    url = f"{BEIR_URL}/{name}.zip"
    zip_path = data_dir / f"{name}.zip"

    logger.info("Downloading %s from %s ...", name, url)
    print(f"\nDownloading {name} dataset (~50-500 MB)...")
    print(f"URL: {url}")
    print(f"If download fails, manually download from:")
    print(f"  {url}")
    print(f"and extract to: {data_dir}\n")

    try:
        urlretrieve(url, str(zip_path))
        logger.info("Extracting %s ...", zip_path.name)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(data_dir)
        zip_path.unlink()  # remove zip after extraction
        logger.info("Download complete: %s", name)
        return True
    except Exception as e:
        logger.error("Download failed: %s", e)
        print(f"\n[ERROR] Auto-download failed: {e}")
        print(f"\nManual download instructions:")
        print(f"  1. Download: {url}")
        print(f"  2. Extract to: {data_dir}")
        print(f"  3. Re-run: python scripts/run_beir_eval.py --dataset {name}")
        return False


def load_beir_dataset(
    name: str = "nfcorpus",
    data_dir: str = "",
    split: str = "test",
) -> tuple[dict[str, dict], dict[str, str], dict[str, dict[str, int]]]:
    """
    Load a BEIR benchmark dataset. Auto-downloads on first use.

    Args:
        name: Dataset name (one of BEIR_AVAILABLE).
        data_dir: Custom data directory (default: project_root/data/beir/<name>/).
        split: "train" | "dev" | "test".

    Returns:
        (corpus, queries, qrels)
        - corpus: {doc_id: {"title": str, "text": str}}
        - queries: {query_id: query_text}
        - qrels: {query_id: {doc_id: relevance_score}}
    """
    from beir.datasets.data_loader import GenericDataLoader

    if not data_dir:
        data_dir = str(Path(__file__).resolve().parent.parent.parent / "data" / "beir" / name)

    # Auto-download if not present
    if not (Path(data_dir) / "corpus.jsonl").exists():
        ok = _download_beir_dataset(name, data_dir)
        if not ok:
            raise FileNotFoundError(
                f"BEIR dataset '{name}' not found at {data_dir}. "
                f"Download manually from: {BEIR_URL}/{name}.zip"
            )

    logger.info("Loading BEIR dataset '%s' from %s (split=%s)", name, data_dir, split)
    loader = GenericDataLoader(data_folder=data_dir)

    corpus, queries, qrels = loader.load(split=split)

    logger.info(
        "Loaded: %d docs, %d queries, %d qrels pairs",
        len(corpus), len(queries),
        sum(len(v) for v in qrels.values()),
    )

    return corpus, queries, qrels


# ═══════════════════════════════════════════════════════════════════
# Custom datasets (self-annotated, domain-specific)
# ═══════════════════════════════════════════════════════════════════

def load_custom_dataset(
    path: str,
) -> tuple[dict[str, dict], dict[str, str], dict[str, dict[str, int]]]:
    """
    Load a custom evaluation dataset from JSON.

    Expected format (JSON array):
    [
        {
            "question_id": "q001",
            "question": "高斯定理的物理意义是什么？",
            "relevant_chunks": ["physics.pdf_42", "physics.pdf_78"],
            "relevant_concepts": ["高斯定理", "电场强度"],
            "expected_keywords": ["封闭曲面", "通量", "电荷代数和"],
            "difficulty": "reasoning"
        },
        ...
    ]

    Returns: (corpus, queries, qrels) in BEIR-compatible format.
    """
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))

    queries: dict[str, str] = {}
    qrels: dict[str, dict[str, int]] = {}

    # When loading custom data, the corpus is already indexed in the project.
    # We build queries+qrels for evaluation against the existing index.
    for item in data:
        qid = item.get("question_id", item.get("id", f"q{len(queries)}"))
        queries[qid] = item["question"]
        qrels[qid] = {chunk_id: 1 for chunk_id in item.get("relevant_chunks", [])}

    # Build corpus from relevant_chunks (for DummyRetriever pipeline testing).
    # Real evaluation uses the project's pre-indexed ChromaDB + FTS5 + KG corpus.
    corpus: dict[str, dict] = {}
    for item in data:
        for chunk_id in item.get("relevant_chunks", []):
            if chunk_id not in corpus:
                corpus[chunk_id] = {
                    "title": chunk_id,
                    "text": item.get("question", ""),
                }

    logger.info(
        "Loaded custom dataset: %d queries, %d relevant chunks from %s",
        len(queries), len(corpus), path,
    )
    return corpus, queries, qrels


def normalize_chunk_id(chunk_id: str) -> str:
    """Drop the `_vN` suffix the vector store adds when an id collides.

    Re-importing a chapter appends `_v1`, `_v2`... to the base id, so an
    annotation written against an earlier import can still point at the same
    logical chunk.
    """
    return re.sub(r"_v\d+$", "", chunk_id or "")


def filter_qrels_to_corpus(
    corpus_ids: set[str],
    queries: dict[str, str],
    qrels: dict[str, dict[str, int]],
    *,
    drop_zero_label: bool = True,
) -> tuple[dict[str, str], dict[str, dict[str, int]], dict]:
    """Drop labels that no longer exist in the index and report the loss.

    The annotations in data/eval were written against an older index; after a
    re-OCR and re-import some chunk ids (and whole chapters) are gone.  Both
    retrieval arms must be scored on the same surviving label set, otherwise
    the comparison is uninterpretable.
    """
    live: dict[str, str] = {}
    for cid in corpus_ids:
        live.setdefault(cid, cid)
        live.setdefault(normalize_chunk_id(cid), cid)

    kept_queries: dict[str, str] = {}
    kept_qrels: dict[str, dict[str, int]] = {}
    labels_total = labels_kept = ids_rewritten = 0
    dropped_questions = 0

    for qid, query in queries.items():
        labels = qrels.get(qid, {})
        labels_total += len(labels)
        mapped: dict[str, int] = {}
        for cid, grade in labels.items():
            if cid in corpus_ids:
                resolved = cid
            else:
                resolved = live.get(normalize_chunk_id(cid), "")
                if resolved:
                    ids_rewritten += 1
            if resolved:
                mapped[resolved] = max(mapped.get(resolved, 0), int(grade))
        labels_kept += len(mapped)

        if not mapped and drop_zero_label:
            dropped_questions += 1
            continue
        kept_queries[qid] = query
        kept_qrels[qid] = mapped

    report = {
        "corpus_size": len(corpus_ids),
        "labels_total": labels_total,
        "labels_kept": labels_kept,
        "labels_dropped": labels_total - labels_kept,
        "ids_rewritten": ids_rewritten,
        "questions_total": len(queries),
        "questions_dropped_zero_label": dropped_questions,
        "questions_remaining": len(kept_queries),
    }
    logger.info(
        "Label hygiene: labels %d → %d (dropped %d, %d rewritten) | "
        "questions %d → %d (dropped %d with no live label)",
        labels_total, labels_kept, report["labels_dropped"], ids_rewritten,
        len(queries), len(kept_queries), dropped_questions,
    )
    return kept_queries, kept_qrels, report


def create_sample_dataset(output_path: str = ""):
    """
    Generate a sample custom evaluation file to show the expected format.

    Run once to get the template, then fill in real data.
    """
    sample = [
        {
            "question_id": "q001",
            "question": "什么是库仑定律？",
            "relevant_chunks": [],
            "relevant_concepts": ["库仑定律", "点电荷", "静电力"],
            "expected_keywords": ["库仑", "电荷", "距离平方反比", "1785年"],
            "difficulty": "reasoning",
        },
        {
            "question_id": "q002",
            "question": "高斯定理和库仑定律之间有什么关系？",
            "relevant_chunks": [],
            "relevant_concepts": ["高斯定理", "库仑定律", "电场强度", "电通量"],
            "expected_keywords": ["推导", "等价", "麦克斯韦方程组"],
            "difficulty": "calculating",
        },
        {
            "question_id": "q003",
            "question": "怎么用高斯定理计算无限大带电平面的电场？",
            "relevant_chunks": [],
            "relevant_concepts": ["高斯定理", "无限大带电平面", "高斯面"],
            "expected_keywords": ["对称性", "圆柱形高斯面", "通量", "2ε₀", "右侧"],
            "difficulty": "reasoning",
        },
        {
            "question_id": "q004",
            "question": "电势和电场强度有什么区别？",
            "relevant_chunks": [],
            "relevant_concepts": ["电势", "电场强度", "电位差"],
            "expected_keywords": ["标量", "矢量", "梯度", "积分"],
            "difficulty": "reasoning",
        },
        {
            "question_id": "q005",
            "question": "静电场中的导体有什么特性？",
            "relevant_chunks": [],
            "relevant_concepts": ["静电场", "导体", "静电平衡"],
            "expected_keywords": ["等势体", "内部电场为零", "表面电荷", "屏蔽"],
            "difficulty": "reasoning",
        },
    ]

    if not output_path:
        output_path = str(
            Path(__file__).resolve().parent.parent.parent
            / "data" / "eval" / "sample_questions.json"
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(sample, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    logger.info("Created sample dataset: %s (%d questions)", output_path, len(sample))
    print(f"[OK] Sample dataset created: {output_path}")
    print(f"     {len(sample)} template questions — fill in relevant_chunks and adjust as needed.")
    return str(output_path)
