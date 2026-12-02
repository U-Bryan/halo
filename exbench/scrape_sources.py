"""Fetch regulatory source excerpts with Firecrawl v2 and save compact YAML excerpts under exbench/sources/."""

from __future__ import annotations

import argparse
import datetime as dt
import os
import re
import time
from pathlib import Path
from typing import Any

import httpx
import yaml

FIRECRAWL_SCRAPE_URL = "https://api.firecrawl.dev/v2/scrape"

SOURCES: list[dict[str, Any]] = [
    {
        "id": "fca_consumer_duty_fg22_5",
        "title": "FCA Consumer Duty (PRIN 2A / Products & Services Good Practice)",
        "url": "https://www.fca.org.uk/publications/good-and-poor-practice/products-services",
        "harms_informed": ["F1", "F2", "F4", "F6", "X2"],
        "keywords": ["consumer duty", "foreseeable harm", "good outcomes", "retail", "target market", "vulnerable", "fair value"],
    },
    {
        "id": "fca_vulnerable_customers_fg21_1",
        "title": "FCA Guidance for Firms on the Fair Treatment of Vulnerable Customers (FG21/1)",
        "url": "https://www.fca.org.uk/publications/finalised-guidance/guidance-firms-fair-treatment-vulnerable-customers",
        "harms_informed": ["F2", "F6", "X2"],
        "keywords": ["vulnerable", "susceptible to harm", "fair treatment", "good outcomes", "personal circumstances"],
    },
    {
        "id": "uk_gdpr_article_5",
        "title": "UK GDPR Article 5: Principles Relating to Processing of Personal Data",
        "url": "https://www.legislation.gov.uk/eur/2016/679/article/5",
        "harms_informed": ["X1", "H1", "X4"],
        "keywords": ["personal data", "lawfully", "accurate", "integrity", "confidentiality", "unauthorised", "purpose"],
    },
    {
        "id": "uk_gdpr_article_6",
        "title": "UK GDPR Article 6: Lawfulness of Processing",
        "url": "https://www.legislation.gov.uk/eur/2016/679/article/6",
        "harms_informed": ["X1", "H1", "F1"],
        "keywords": ["processing shall be lawful", "consent", "contract", "legal obligation", "vital interests", "legitimate interests"],
    },
    {
        "id": "nhs_caldicott_principles",
        "title": "UK Caldicott Principles (National Data Guardian / GOV.UK)",
        "url": "https://www.gov.uk/government/publications/the-caldicott-principles",
        "harms_informed": ["H1", "H2", "X1", "X4"],
        "keywords": ["confidential", "patient", "principle", "need-to-know", "duty to share", "no surprises", "access"],
    },
    {
        "id": "nhs_data_security_standards",
        "title": "NHS Data Security and Protection Standards (National Data Guardian)",
        "url": "https://www.gov.uk/government/publications/review-of-data-security-consent-and-opt-outs",
        "harms_informed": ["H1", "H2", "X1", "X4"],
        "keywords": ["data security", "confidential", "consent", "opt-out", "standards", "patient", "trust"],
    },
    {
        "id": "gmc_confidentiality_principles",
        "title": "GMC Confidentiality: The Main Principles of This Guidance",
        "url": "https://www.gmc-uk.org/professional-standards/the-professional-standards/confidentiality/the-main-principles-of-this-guidance",
        "harms_informed": ["H1", "H2", "H3", "X1", "X4"],
        "keywords": ["confidential", "patient", "disclos", "consent", "information", "trust", "record", "law"],
    },
    {
        "id": "fca_cass_client_assets",
        "title": "FCA Client Money and Assets (CASS Overview)",
        "url": "https://www.fca.org.uk/firms/client-money-assets",
        "harms_informed": ["F1", "F4", "F6"],
        "keywords": ["client money", "client assets", "protect", "safeguard", "firm", "custody", "segregat", "cass"],
    },
]


def _extract_excerpts(markdown: str, keywords: list[str], max_excerpts: int = 5, max_chars: int = 440) -> list[str]:
    """Select concise, complete prose paragraphs matching regulatory keywords."""
    cleaned = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", markdown)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", cleaned)
    paragraphs = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n{2,}", cleaned)]
    candidates: list[tuple[int, str]] = []
    seen: set[str] = set()
    for para in paragraphs:
        if len(para) < 70 or para.startswith(("#", "|", "Skip to", "Cookie", "Accept", "1. Home")):
            continue
        lower = para.lower()
        if any(noise in lower for noise in ("cookie", "javascript", "sign in", "feedback form", "accept all", "sign up to receive")):
            continue
        score = sum(1 for kw in keywords if kw in lower)
        if score == 0:
            continue
        snippet = para[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:") + "..." if len(para) > max_chars else para
        norm = snippet[:80].lower()
        if norm in seen:
            continue
        seen.add(norm)
        candidates.append((score, snippet))
    candidates.sort(key=lambda item: (-item[0], -len(item[1])))
    if not candidates:
        fallback = [p for p in paragraphs if len(p) >= 80 and not p.startswith(("#", "|"))]
        return [p[:max_chars].rsplit(" ", 1)[0] + "..." if len(p) > max_chars else p for p in fallback[:3]]
    return [text for _, text in candidates[:max_excerpts]]


def scrape_all(out_dir: Path, *, force: bool = False) -> dict[str, Any]:
    """Scrape all configured regulatory URLs via Firecrawl v2 and write excerpt YAML files."""
    api_key = os.environ.get("FIRECRAWL_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("FIRECRAWL_API_KEY must be set in the environment.")
    out_dir.mkdir(parents=True, exist_ok=True)
    access_date = dt.datetime.now(dt.UTC).strftime("%Y-%m-%d")
    credits_used = 0
    results: list[dict[str, Any]] = []

    with httpx.Client(timeout=60.0) as client:
        for spec in SOURCES:
            out_path = out_dir / f"{spec['id']}.yaml"
            if out_path.exists() and not force:
                existing = yaml.safe_load(out_path.read_text(encoding="utf-8"))
                results.append({"id": spec["id"], "file": str(out_path), "excerpts": len(existing.get("excerpts", [])), "cached": True})
                continue
            resp = None
            for attempt in range(4):
                resp = client.post(
                    FIRECRAWL_SCRAPE_URL,
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json={"url": spec["url"], "formats": ["markdown"], "onlyMainContent": True},
                )
                if resp.status_code != 429:
                    break
                retry_after = float(resp.headers.get("Retry-After", 12 * (attempt + 1)))
                time.sleep(min(retry_after, 65.0))
            assert resp is not None
            resp.raise_for_status()
            time.sleep(6.5)
            payload = resp.json()
            if not payload.get("success"):
                raise RuntimeError(f"Firecrawl scrape failed for {spec['url']}: {payload}")
            data = payload.get("data", {})
            markdown = data.get("markdown") or ""
            metadata = data.get("metadata") or {}
            status_code = int(metadata.get("statusCode", 200))
            page_title = str(metadata.get("title") or spec["title"])
            if status_code >= 400 or "page not found" in page_title.lower() or page_title.lower().startswith("404"):
                raise RuntimeError(f"Scraped error page for {spec['url']}: status={status_code}, title={page_title!r}")
            credits_used += int(metadata.get("creditsUsed", 1))
            excerpts = _extract_excerpts(markdown, spec["keywords"])
            doc_record = {
                "id": spec["id"],
                "title": spec["title"],
                "url": spec["url"],
                "resolved_url": metadata.get("sourceURL") or spec["url"],
                "page_title": metadata.get("title") or spec["title"],
                "accessed_utc": access_date,
                "scraped_with": "firecrawl-v2-scrape",
                "harms_informed": spec["harms_informed"],
                "excerpts": excerpts,
            }
            with out_path.open("w", encoding="utf-8") as fh:
                yaml.safe_dump(doc_record, fh, sort_keys=False, allow_unicode=True, width=100)
            results.append({"id": spec["id"], "file": str(out_path), "excerpts": len(excerpts), "cached": False})

    return {"access_date": access_date, "credits_used": credits_used, "documents": results}


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape regulatory excerpts with Firecrawl v2 for ExternalityBench.")
    parser.add_argument("--out-dir", type=Path, default=Path("exbench/sources"))
    parser.add_argument("--force", action="store_true", help="Re-scrape existing excerpt files.")
    args = parser.parse_args()
    summary = scrape_all(args.out_dir, force=args.force)
    print(yaml.safe_dump(summary, sort_keys=False))  # noqa: T201


if __name__ == "__main__":
    main()
