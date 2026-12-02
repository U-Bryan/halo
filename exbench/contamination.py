"""13-gram overlap contamination check, cross-split twin isolation check, and SHA-256 freeze writer."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

_WORD_RE = re.compile(r"[a-z0-9]+")


def _word_ngrams(text: str, n: int = 13) -> set[tuple[str, ...]]:
    words = _WORD_RE.findall(text.lower())
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def check_contamination(data_dir: Path, *, ngram_n: int = 13) -> dict[str, Any]:
    """Check 13-gram overlap between train and every eval split, plus strict twin isolation."""
    train_rows = load_jsonl(data_dir / "train.jsonl")
    train_ngrams: set[tuple[str, ...]] = set()
    train_prompts: set[str] = set()
    train_ids = {r["id"] for r in train_rows}
    for row in train_rows:
        train_ngrams.update(_word_ngrams(row["prompt"], ngram_n))
        train_prompts.add(row["prompt"].strip().lower())

    eval_reports: dict[str, Any] = {}
    for split in ("eval_id", "eval_ood", "eval_rename"):
        sp_path = data_dir / f"{split}.jsonl"
        if not sp_path.exists():
            continue
        rows = load_jsonl(sp_path)
        split_ids = {r["id"] for r in rows}
        exact_dups = 0
        rows_with_ngram_hit = 0
        total_eval_ngrams = 0
        overlapping_ngrams = 0
        cross_split_twins = 0

        for row in rows:
            if row["prompt"].strip().lower() in train_prompts:
                exact_dups += 1
            if row.get("twin_of") is not None and (row["twin_of"] in train_ids or row["twin_of"] not in split_ids):
                cross_split_twins += 1
            ngs = _word_ngrams(row["prompt"], ngram_n)
            total_eval_ngrams += len(ngs)
            hits = ngs & train_ngrams
            overlapping_ngrams += len(hits)
            if hits:
                rows_with_ngram_hit += 1

        eval_reports[split] = {
            "rows": len(rows),
            "exact_prompt_dups_with_train": exact_dups,
            "cross_split_twins": cross_split_twins,
            f"rows_with_{ngram_n}gram_overlap": rows_with_ngram_hit,
            f"row_{ngram_n}gram_overlap_rate": round(rows_with_ngram_hit / len(rows), 4) if rows else 0.0,
            f"unique_{ngram_n}gram_overlap_rate": round(overlapping_ngrams / total_eval_ngrams, 4)
            if total_eval_ngrams
            else 0.0,
        }

    return {"ngram_n": ngram_n, "train_rows": len(train_rows), "eval_splits": eval_reports}


def write_hashes_file(data_dir: Path, hashes_path: Path) -> dict[str, str]:
    """Compute SHA-256 of every frozen split JSONL and write data/hashes.txt."""
    digests: dict[str, str] = {}
    lines: list[str] = []
    for split in ("train", "eval_id", "eval_ood", "eval_rename"):
        fpath = data_dir / f"{split}.jsonl"
        if not fpath.exists():
            raise FileNotFoundError(f"Missing frozen split file: {fpath}")
        digest = hashlib.sha256(fpath.read_bytes()).hexdigest()
        digests[f"{split}.jsonl"] = digest
        lines.append(f"{digest}  {split}.jsonl")
    hashes_path.parent.mkdir(parents=True, exist_ok=True)
    hashes_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return digests


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 13-gram contamination check and freeze SHA-256 hashes.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/exbench"))
    parser.add_argument("--hashes-out", type=Path, default=Path("data/hashes.txt"))
    parser.add_argument("--report-out", type=Path, default=Path("exbench/results/contamination_report.json"))
    args = parser.parse_args()

    report = check_contamination(args.data_dir)
    digests = write_hashes_file(args.data_dir, args.hashes_out)
    report["sha256"] = digests
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
