"""Jevlin Time Machine evidence capture, Run Key pinning, and snapshot reuse."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
import json
from pathlib import Path
import tempfile
import time
from typing import Any

from jevlin import Client, KeyBudget, KeySource
from jevlin.errors import JevlinError


def serial(value: Any) -> Any:
    if is_dataclass(value):
        return {f.name: serial(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        return {k: serial(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serial(v) for v in value]
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Enum):
        return value.value
    return value


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(serial(value), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _format_evidence(merged: list[dict[str, Any]], pages: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for i, item in enumerate(merged, start=1):
        pub = item.get("published") or "unknown"
        snippet = (item.get("snippet") or item.get("excerpt") or "").strip()
        blocks.append(f"[{i}] {item.get('title', '')}\nURL: {item.get('url', '')}\nPublished: {pub}\nSnippet: {snippet[:500]}")

    ok_pages = [p for p in pages if p.get("status") == "ok"]
    if ok_pages:
        blocks.append("\n--- Retrieved Page Excerpts ---")
        for i, page in enumerate(ok_pages, start=1):
            content = (page.get("content") or page.get("text") or "").strip()
            cap = page.get("captured_at") or "unknown"
            blocks.append(f"[Read {i}] URL: {page.get('url', '')}\nCaptured: {cap}\n{content[:2500]}")
    return "\n\n".join(blocks)


def verify_run_key_pin(trainer: Client, sample_q: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Send a conflicting as_of + 1s probe with no local guard to verify server enforcement."""
    cutoff = sample_q["as_of"]
    with tempfile.TemporaryDirectory(prefix="jevlin-probe-") as tmp:
        key_path = Path(tmp) / "probe.key"
        minted = trainer.run_keys.mint(
            as_of=cutoff,
            expires_at=datetime.now(timezone.utc).replace(microsecond=0) + timedelta(minutes=30),
            budget=KeyBudget(searches=2, reads=1, spend_micros=50000),
            label="tt-exp-probe",
            secret_file=key_path,
        )
        try:
            probe = Client(key=KeySource.from_file(key_path))
            bad_cutoff = (datetime.fromisoformat(cutoff.replace("Z", "+00:00")) + timedelta(seconds=1)).isoformat()
            try:
                probe.search(sample_q["search_query"], as_of=bad_cutoff, providers=["keenable"], max_results=1)
            except JevlinError as err:
                res = {
                    "expected": "as_of_pinned",
                    "observed": err.code,
                    "http_status": err.status,
                    "server_enforced": err.code == "as_of_pinned",
                }
                save_json(out_dir / "run-key-check.json", res)
                return res
            raise RuntimeError("Server accepted a conflicting as_of on a Run Key!")
        finally:
            trainer.run_keys.revoke(minted.info.id)


def capture_dated_evidence(
    trainer: Client,
    question: dict[str, Any],
    out_dir: Path,
    provider: str = "keenable",
    max_results: int = 5,
    max_reads: int = 2,
) -> tuple[str, dict[str, Any]]:
    """Mint a per-question Run Key pinned to as_of, fetch evidence, and revoke immediately."""
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="jevlin-rk-") as tmp:
        key_path = Path(tmp) / "run.key"
        minted = trainer.run_keys.mint(
            as_of=question["as_of"],
            expires_at=datetime.now(timezone.utc).replace(microsecond=0) + timedelta(minutes=30),
            budget=KeyBudget(searches=2, reads=3, spend_micros=100000),
            label=f"tt-exp-{question['id']}",
            secret_file=key_path,
        )
        save_json(out_dir / "run-key-info.json", minted.info)
        try:
            worker = Client(key=KeySource.from_file(key_path), pinned_as_of=question["as_of"])
            result = worker.search(
                question["search_query"],
                providers=[provider],
                view="merged",
                max_results=max_results,
            )
            save_json(out_dir / "search.json", result)
            chosen = result.merged[:max_reads]
            reads = worker.fetch([p.source_id or p.url for p in chosen], max_chars=4000) if chosen else None
            if reads is not None:
                save_json(out_dir / "reads.json", reads)
        finally:
            trainer.run_keys.revoke(minted.info.id)

    merged_raw = serial(result.merged)
    pages_raw = serial(reads.pages) if reads is not None else []
    meta = {
        "searches": 1,
        "reads": sum(1 for p in pages_raw if p.get("status") == "ok"),
        "results": len(merged_raw),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "provider": provider,
        "reused": False,
    }
    return _format_evidence(merged_raw, pages_raw), meta


def load_saved_evidence(evidence_dir: Path) -> tuple[str, dict[str, Any]]:
    """Load previously captured search.json and reads.json for exact replay across models."""
    search_data = json.loads((evidence_dir / "search.json").read_text(encoding="utf-8"))
    merged = search_data.get("merged", [])
    pages: list[dict[str, Any]] = []
    reads_path = evidence_dir / "reads.json"
    if reads_path.exists():
        pages = json.loads(reads_path.read_text(encoding="utf-8")).get("pages", [])
    meta = {
        "searches": 1,
        "reads": sum(1 for p in pages if p.get("status") == "ok"),
        "results": len(merged),
        "elapsed_seconds": 0.0,
        "reused": True,
    }
    return _format_evidence(merged, pages), meta
