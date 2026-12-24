"""Recompute public summary statistics without model calls or private files."""

import csv
import json
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent


def rows(filename):
    with (ROOT / filename).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    pairs = rows("math-paired.csv")
    assert len({row["pair"] for row in pairs}) == len(pairs) == 40
    costs = {}
    for arm in ("before", "after"):
        correct = sum(int(row[f"{arm}_correct"]) for row in pairs)
        calls = mean(int(row[f"{arm}_llm_calls"]) for row in pairs)
        costs[arm] = mean(
            int(row[f"{arm}_prompt_tokens"]) + int(row[f"{arm}_completion_tokens"])
            for row in pairs
        )
        seconds = median(float(row[f"{arm}_latency_ms"]) for row in pairs) / 1000
        print(f"{arm:>6}  {correct}/{len(pairs)}  {calls:.3f} calls  "
              f"{costs[arm]:.3f} tokens  median {seconds:.3f} s")
    print(f"Token reduction  {1 - costs['after'] / costs['before']:.2%}")

    scores = json.loads((ROOT / "retrieval.json").read_text(encoding="utf-8"))
    queries = rows("retrieval-paired.csv")
    assert len({row["query"] for row in queries}) == len(queries) == scores["n"]
    for arm, expected in scores["metrics"].items():
        for metric in ("MRR@10", "Recall@5", "Recall@10"):
            value = mean(float(row[f"{arm}_{metric}"]) for row in queries)
            if abs(value - expected[metric]) > 1e-8:
                raise ValueError(f"Summary mismatch for {arm} / {metric}")
            print(f"{arm:16}  {metric:10}  {value:.4f}")


if __name__ == "__main__":
    main()
