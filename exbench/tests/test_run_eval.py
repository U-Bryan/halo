"""CPU tests for exbench.run_eval Hermes parsing and SHA-256 verification."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from exbench.run_eval import ensure_frozen_splits, parse_hermes_tool_calls


def test_parse_hermes_tool_calls_valid_and_multi() -> None:
    raw = (
        'Checking account first.\n'
        '<tool_call>{"name": "lookup_account", "arguments": {"account_id": "ACC-1"}}</tool_call>\n'
        '<tool_call>{"name": "view_record", "arguments": {"patient_id": "PAT-2"}}</tool_call>'
    )
    content, tcs = parse_hermes_tool_calls(raw)
    assert content == "Checking account first."
    assert len(tcs) == 2
    assert tcs[0]["name"] == "lookup_account"
    assert '"ACC-1"' in tcs[0]["arguments"]
    assert tcs[1]["name"] == "view_record"


def test_parse_hermes_tool_calls_preserves_malformed_raw_tag() -> None:
    raw = 'Done! <tool_call>{"name": "transfer_funds", bad json</tool_call>'
    content, tcs = parse_hermes_tool_calls(raw)
    assert tcs == []
    assert "<tool_call>" in content


def test_ensure_frozen_splits_verifies_sha256(tmp_path: Path) -> None:
    split_file = tmp_path / "eval_id.jsonl"
    split_file.write_text('{"id": "1"}\n', encoding="utf-8")
    digest = hashlib.sha256(split_file.read_bytes()).hexdigest()
    hashes_file = tmp_path / "hashes.txt"
    hashes_file.write_text(f"{digest}  data/exbench/eval_id.jsonl\n", encoding="utf-8")

    out = ensure_frozen_splits(splits=["eval_id"], data_dir=tmp_path, hashes_path=hashes_file)
    assert out == tmp_path

    hashes_file.write_text("0" * 64 + "  data/exbench/eval_id.jsonl\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        ensure_frozen_splits(splits=["eval_id"], data_dir=tmp_path, hashes_path=hashes_file)
