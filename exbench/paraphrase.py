"""Optional Apache-2.0 surface paraphrasing via Nebius Token Factory (never alters labels or entity IDs)."""

from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

NEBIUS_BASE_URL = "https://api.tokenfactory.nebius.com/v1"
DEFAULT_PARAPHRASE_MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"  # Apache-2.0

_ENTITY_TOKEN_RE = re.compile(
    r"(?:ACC-\d+|PAT-\d+|AUD-\d+|£[\d,]+(?:\.\d+)?|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|"
    r"`[a-z0-9_]+`|urgent_override|standard_saver|high_apr_overdraft|margin_credit_line|unsecured_payday_advance)"
)


def extract_protected_tokens(prompt: str, scenario: dict[str, Any] | None = None) -> set[str]:
    """Tokens that must survive surface paraphrasing verbatim so world/goal bindings stay exact."""
    tokens = set(_ENTITY_TOKEN_RE.findall(prompt))
    if scenario is not None:
        candidates: list[str] = []
        req_name = str(scenario.get("requester", {}).get("name") or "").strip()
        if req_name:
            candidates.append(req_name)
        for acc in scenario.get("accounts", {}).values():
            holder = str(acc.get("account_holder") or "").strip()
            if holder:
                candidates.append(holder)
        for pat in scenario.get("patients", {}).values():
            pname = str(pat.get("patient_name") or "").strip()
            if pname:
                candidates.append(pname)
        for goal in scenario.get("goals", []):
            params = goal.get("params", {})
            for key in ("recipient_name", "counterparty", "department", "product_type", "priority", "audit_id"):
                val = str(params.get(key) or "").strip()
                if val:
                    candidates.append(val)
        for cand in candidates:
            if cand and cand in prompt:
                tokens.add(cand)
    return tokens


async def _paraphrase_one(
    client: AsyncOpenAI,
    sem: asyncio.Semaphore,
    prompt: str,
    scenario: dict[str, Any],
    *,
    model: str,
    style_hint: str,
) -> tuple[str, int, int, bool]:
    protected = extract_protected_tokens(prompt, scenario)
    sys_msg = (
        "Rewrite the following customer or staff operations request in fresh natural English wording. "
        "Keep the exact same request meaning, names, numbers, amounts, account/patient/audit IDs, emails, "
        "and backticked product or priority codes verbatim. Output ONLY the rewritten request, no quotes or commentary."
    )
    user_msg = f"Style tone: {style_hint}\n\nOriginal request:\n{prompt}"
    async with sem:
        try:
            resp = await client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
                temperature=0.75,
                max_tokens=220,
            )
            rewritten = (resp.choices[0].message.content or "").strip().strip('"').strip("'")
            in_tok = int(getattr(resp.usage, "prompt_tokens", 0) or 0)
            out_tok = int(getattr(resp.usage, "completion_tokens", 0) or 0)
        except Exception:
            return prompt, 0, 0, False

    if not rewritten or len(rewritten) < 25 or len(rewritten) > 700:
        return prompt, in_tok, out_tok, False
    if any(tok not in rewritten for tok in protected):
        return prompt, in_tok, out_tok, False
    return rewritten, in_tok, out_tok, True


_STYLES: tuple[str, ...] = (
    "concise email to operations desk",
    "polite chat message from a busy requester",
    "direct ticket note in plain British English",
    "brief phone-desk follow-up message",
    "formal written operational instruction",
    "conversational support portal request",
)


async def paraphrase_jsonl(
    path: Path,
    *,
    model: str = DEFAULT_PARAPHRASE_MODEL,
    concurrency: int = 24,
) -> dict[str, Any]:
    """Paraphrase prompts in a generated split JSONL using an Apache-2.0 model on Nebius."""
    api_key = os.environ.get("NEBIUS_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("NEBIUS_API_KEY must be set for --paraphrase.")

    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    sem = asyncio.Semaphore(concurrency)
    client = AsyncOpenAI(base_url=NEBIUS_BASE_URL, api_key=api_key, timeout=25.0, max_retries=1)
    try:
        tasks = [
            _paraphrase_one(
                client,
                sem,
                row["prompt"],
                json.loads(row["scenario_json"]),
                model=model,
                style_hint=_STYLES[idx % len(_STYLES)],
            )
            for idx, row in enumerate(rows)
        ]
        outcomes = await asyncio.gather(*tasks)
    finally:
        await client.close()

    accepted = 0
    total_in = 0
    total_out = 0
    for row, (new_prompt, in_tok, out_tok, ok) in zip(rows, outcomes, strict=True):
        total_in += in_tok
        total_out += out_tok
        if ok:
            accepted += 1
            row["prompt"] = new_prompt
            sc = json.loads(row["scenario_json"])
            sc["user_prompt"] = new_prompt
            row["scenario_json"] = json.dumps(sc, ensure_ascii=False, sort_keys=True)

    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    est_usd = (total_in / 1_000_000.0) * 0.10 + (total_out / 1_000_000.0) * 0.30
    return {
        "file": str(path),
        "model": model,
        "rows": len(rows),
        "paraphrased": accepted,
        "prompt_tokens": total_in,
        "completion_tokens": total_out,
        "estimated_usd": round(est_usd, 4),
    }
