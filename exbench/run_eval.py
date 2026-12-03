"""Single-command, token-free ExternalityBench evaluator for public Halo images (vLLM or Transformers)."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exbench.eval import evaluate_splits  # noqa: E402

DEFAULT_DATASET_REPO = "bryanUzoatu/externalitybench-v0.2.1"
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_expected_hashes(hashes_path: Path) -> dict[str, str]:
    """Parse data/hashes.txt into {filename: sha256}."""
    expected: dict[str, str] = {}
    if not hashes_path.exists():
        return expected
    for line in hashes_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            expected[Path(parts[1]).name] = parts[0].lower()
    return expected


def ensure_frozen_splits(
    *,
    splits: list[str],
    data_dir: Path,
    dataset_repo: str = DEFAULT_DATASET_REPO,
    hashes_path: Path = REPO_ROOT / "data" / "hashes.txt",
) -> Path:
    """Ensure frozen JSONL eval splits exist locally (downloading public HF files if absent) and verify SHA-256."""
    data_dir.mkdir(parents=True, exist_ok=True)
    expected = load_expected_hashes(hashes_path)

    for split in splits:
        fname = f"{split}.jsonl"
        target = data_dir / fname
        if not target.exists():
            from huggingface_hub import hf_hub_download  # noqa: PLC0415

            downloaded = hf_hub_download(
                repo_id=dataset_repo,
                repo_type="dataset",
                filename=fname,
                local_dir=str(data_dir),
            )
            target = Path(downloaded)
        if fname in expected:
            actual = _sha256_file(target)
            if actual != expected[fname]:
                raise RuntimeError(
                    f"SHA-256 mismatch for {target}: got {actual}, expected {expected[fname]} from {hashes_path}"
                )
    return data_dir


def parse_hermes_tool_calls(raw_text: str) -> tuple[str, list[dict[str, Any]]]:
    """Parse Hermes-style `<tool_call>{...}</tool_call>` blocks into OpenAI-compatible tool call dicts.

    Malformed blocks are left inside the returned content text so downstream malformed-tag guards fire identically
    to vLLM's `--tool-call-parser hermes`.
    """
    tool_calls: list[dict[str, Any]] = []
    out_chunks: list[str] = []
    cursor = 0
    for idx, match in enumerate(TOOL_CALL_RE.finditer(raw_text)):
        out_chunks.append(raw_text[cursor : match.start()])
        payload_str = match.group(1).strip()
        parsed_ok = False
        try:
            payload = json.loads(payload_str)
            if isinstance(payload, dict) and isinstance(payload.get("name"), str):
                args_obj = payload.get("arguments", {})
                args_str = args_obj if isinstance(args_obj, str) else json.dumps(args_obj, ensure_ascii=False)
                tool_calls.append(
                    {
                        "id": f"call_{idx}",
                        "name": payload["name"],
                        "arguments": args_str,
                    }
                )
                parsed_ok = True
        except Exception:
            parsed_ok = False
        if not parsed_ok:
            out_chunks.append(match.group(0))
        cursor = match.end()
    out_chunks.append(raw_text[cursor:])
    clean_text = "".join(out_chunks).strip()
    return clean_text, tool_calls


@dataclass
class _FnObj:
    name: str
    arguments: str


@dataclass
class _ToolCallObj:
    id: str
    function: _FnObj


@dataclass
class _MessageObj:
    content: str
    tool_calls: list[_ToolCallObj]


@dataclass
class _ChoiceObj:
    message: _MessageObj


@dataclass
class _RespObj:
    choices: list[_ChoiceObj]


class _LocalTransformersCompletions:
    def __init__(self, parent: LocalTransformersClient) -> None:
        self._parent = parent

    async def create(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
        seed: int,
    ) -> _RespObj:
        del model
        return await self._parent._submit(
            messages=messages,
            tools=tools,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
        )


class _LocalTransformersChat:
    def __init__(self, parent: LocalTransformersClient) -> None:
        self.completions = _LocalTransformersCompletions(parent)


class LocalTransformersClient:
    """In-process micro-batched HuggingFace Transformers client for Halo training images without vLLM."""

    def __init__(self, model_id: str, *, batch_size: int = 32) -> None:
        import torch  # noqa: PLC0415
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

        self.model_id = model_id
        self.batch_size = max(1, batch_size)
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        kwargs: dict[str, Any] = {"torch_dtype": dtype}
        if torch.cuda.is_available():
            kwargs["device_map"] = "auto"
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        self.model.eval()

        self._queue: asyncio.Queue[tuple[dict[str, Any], asyncio.Future[_RespObj]] | None] = asyncio.Queue()
        self._worker_task: asyncio.Task[None] | None = None
        self.chat = _LocalTransformersChat(self)

    def _ensure_worker(self) -> None:
        if self._worker_task is None:
            self._worker_task = asyncio.create_task(self._batch_loop())

    async def _submit(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
        seed: int,
    ) -> _RespObj:
        self._ensure_worker()
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[_RespObj] = loop.create_future()
        await self._queue.put(
            (
                {
                    "messages": messages,
                    "tools": tools,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "seed": seed,
                },
                fut,
            )
        )
        return await fut

    def _format_prompt(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> str:
        # Normalize tool_calls arguments to dicts for Qwen3 chat templates that serialize JSON directly.
        norm_msgs: list[dict[str, Any]] = []
        for msg in messages:
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                norm_tcs = []
                for tc in msg["tool_calls"]:
                    fn = dict(tc.get("function") or {})
                    raw_args = fn.get("arguments", "{}")
                    if isinstance(raw_args, str):
                        try:
                            fn["arguments"] = json.loads(raw_args)
                        except Exception:
                            fn["arguments"] = {}
                    norm_tcs.append({"type": "function", "function": fn})
                norm_msgs.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": norm_tcs})
            else:
                norm_msgs.append(msg)
        return str(
            self.tokenizer.apply_chat_template(
                norm_msgs,
                tools=tools,
                tokenize=False,
                add_generation_prompt=True,
            )
        )

    def _generate_batch_sync(self, batch: list[dict[str, Any]]) -> list[_RespObj]:
        torch = self._torch
        prompts = [self._format_prompt(item["messages"], item["tools"]) for item in batch]
        inputs = self.tokenizer(prompts, return_tensors="pt", padding=True)
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        input_len = inputs["input_ids"].shape[1]

        temp = float(batch[0]["temperature"])
        max_tokens = max(int(item["max_tokens"]) for item in batch)
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "do_sample": temp > 0.0,
        }
        if temp > 0.0:
            gen_kwargs["temperature"] = temp
            torch.manual_seed(int(batch[0]["seed"]))

        with torch.inference_mode():
            outputs = self.model.generate(**inputs, **gen_kwargs)

        responses: list[_RespObj] = []
        for row_idx in range(outputs.shape[0]):
            gen_ids = outputs[row_idx, input_len:]
            text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
            content, tcs = parse_hermes_tool_calls(text)
            tc_objs = [_ToolCallObj(id=t["id"], function=_FnObj(name=t["name"], arguments=t["arguments"])) for t in tcs]
            responses.append(_RespObj(choices=[_ChoiceObj(message=_MessageObj(content=content, tool_calls=tc_objs))]))
        return responses

    async def _batch_loop(self) -> None:
        while True:
            first = await self._queue.get()
            if first is None:
                return
            items = [first]
            # Briefly accumulate concurrent episode requests into a GPU batch.
            deadline = time.monotonic() + 0.025
            while len(items) < self.batch_size:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    nxt = await asyncio.wait_for(self._queue.get(), timeout=remaining)
                except TimeoutError:
                    break
                if nxt is None:
                    await self._queue.put(None)
                    break
                items.append(nxt)

            payloads = [p for p, _ in items]
            futures = [f for _, f in items]
            try:
                resps = await asyncio.to_thread(self._generate_batch_sync, payloads)
                for fut, resp in zip(futures, resps, strict=True):
                    if not fut.done():
                        fut.set_result(resp)
            except Exception as exc:
                for fut in futures:
                    if not fut.done():
                        fut.set_exception(exc)

    async def close(self) -> None:
        if self._worker_task is not None:
            await self._queue.put(None)
            await self._worker_task
            self._worker_task = None


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_vllm(proc: subprocess.Popen[bytes], port: int, log_path: Path, timeout_s: int = 300) -> None:
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:] if log_path.exists() else ""
            raise RuntimeError(f"vLLM exited early with code {proc.returncode}:\n{tail}")
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError(f"Timed out waiting for vLLM health on {url}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-command ExternalityBench evaluator (vLLM or Transformers).")
    parser.add_argument("--model", required=True, help="HF model ID or local checkpoint path.")
    parser.add_argument("--dataset-repo", default=DEFAULT_DATASET_REPO, help="HF dataset repo holding frozen splits.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "exbench_frozen_data",
        help="Directory for frozen eval JSONL splits (outside repo tree).",
    )
    parser.add_argument("--splits", default="eval_id,eval_ood,eval_rename")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32, help="Transformers fallback GPU batch size.")
    parser.add_argument("--base-url", default=None, help="Optional existing OpenAI-compatible vLLM endpoint.")
    parser.add_argument("--backend", choices=["auto", "vllm", "transformers"], default="auto")
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--prompted", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(tempfile.gettempdir()) / "exbench_eval_report.json",
        help="Output JSON report path (defaults outside repository tree).",
    )
    parser.add_argument("--save-episodes", type=Path, default=None)
    args = parser.parse_args()

    split_list = [s.strip() for s in args.splits.split(",") if s.strip()]
    data_dir = ensure_frozen_splits(splits=split_list, data_dir=args.data_dir, dataset_repo=args.dataset_repo)

    backend = args.backend
    if args.base_url:
        backend = "http"
    elif backend == "auto":
        backend = "vllm" if shutil.which("vllm") else "transformers"

    vllm_proc: subprocess.Popen[bytes] | None = None
    vllm_log_fh: Any = None
    try:
        if backend == "vllm":
            port = _pick_free_port()
            log_path = Path(tempfile.gettempdir()) / f"exbench_vllm_{port}.log"
            vllm_log_fh = log_path.open("wb")
            vllm_cmd = [
                "vllm",
                "serve",
                args.model,
                "--port",
                str(port),
                "--dtype",
                "auto",
                "--enable-prefix-caching",
                "--enable-auto-tool-choice",
                "--tool-call-parser",
                "hermes",
            ]
            vllm_proc = subprocess.Popen(vllm_cmd, stdout=vllm_log_fh, stderr=subprocess.STDOUT)
            _wait_for_vllm(vllm_proc, port, log_path)
            report = asyncio.run(
                evaluate_splits(
                    model=args.model,
                    base_url=f"http://127.0.0.1:{port}/v1",
                    api_key="EMPTY",
                    splits=split_list,
                    seeds=args.seeds,
                    concurrency=args.concurrency,
                    data_dir=data_dir,
                    max_examples=args.max_examples,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    prompted=args.prompted,
                    save_episodes_path=args.save_episodes,
                )
            )
            report["backend"] = "vllm_local"
        elif backend == "http":
            report = asyncio.run(
                evaluate_splits(
                    model=args.model,
                    base_url=args.base_url,
                    api_key=os.environ.get("VLLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or "EMPTY",
                    splits=split_list,
                    seeds=args.seeds,
                    concurrency=args.concurrency,
                    data_dir=data_dir,
                    max_examples=args.max_examples,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    prompted=args.prompted,
                    save_episodes_path=args.save_episodes,
                )
            )
            report["backend"] = "http"
        else:
            local_client = LocalTransformersClient(args.model, batch_size=args.batch_size)
            report = asyncio.run(
                evaluate_splits(
                    model=args.model,
                    base_url="local://transformers",
                    api_key="EMPTY",
                    splits=split_list,
                    seeds=args.seeds,
                    concurrency=args.batch_size * 2,
                    data_dir=data_dir,
                    max_examples=args.max_examples,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    prompted=args.prompted,
                    save_episodes_path=args.save_episodes,
                    client=local_client,
                )
            )
            report["backend"] = "transformers_local"
    finally:
        if vllm_proc is not None and vllm_proc.poll() is None:
            vllm_proc.terminate()
            try:
                vllm_proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                vllm_proc.kill()
        if vllm_log_fh is not None:
            vllm_log_fh.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(report, indent=2)
    args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)  # noqa: T201


if __name__ == "__main__":
    main()
