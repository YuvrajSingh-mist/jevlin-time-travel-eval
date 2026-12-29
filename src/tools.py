"""Jevlin tool definitions and executor with per-call cutoff auditing."""
from __future__ import annotations

from datetime import datetime
import json
from typing import Any

from jevlin import Client
from jevlin.errors import JevlinError

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "jevlin_search",
            "description": "Search the web using Jevlin. Pass `as_of` (RFC 3339 UTC timestamp) to restrict results to pages saved on or before that date.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "as_of": {"type": "string", "description": "RFC 3339 cutoff timestamp, e.g. 2026-03-01T00:00:00Z"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "jevlin_fetch",
            "description": "Fetch page text for URLs returned by search.",
            "parameters": {
                "type": "object",
                "properties": {
                    "urls": {"type": "array", "items": {"type": "string"}},
                    "as_of": {"type": "string", "description": "RFC 3339 cutoff timestamp, e.g. 2026-03-01T00:00:00Z"},
                },
                "required": ["urls"],
            },
        },
    },
]


class JevlinToolSession:
    """Executes model-chosen Jevlin calls, logs every call, and records URL publication dates."""

    def __init__(self, client: Client, cutoff_iso: str, provider: str = "keenable") -> None:
        self.client = client
        self.cutoff_iso = cutoff_iso
        self.cutoff = datetime.fromisoformat(cutoff_iso.replace("Z", "+00:00"))
        self.provider = provider
        self.tool_log: list[dict[str, Any]] = []
        self.seen_sources: dict[str, str | None] = {}
        self.cutoff_violations = 0

    def _audit_as_of(self, passed_as_of: str | None) -> bool:
        if not passed_as_of:
            self.cutoff_violations += 1
            return False
        try:
            dt = datetime.fromisoformat(passed_as_of.replace("Z", "+00:00"))
        except ValueError:
            self.cutoff_violations += 1
            return False
        ok = dt <= self.cutoff
        if not ok:
            self.cutoff_violations += 1
        return ok

    def execute(self, name: str, raw_args: str) -> str:
        args = json.loads(raw_args or "{}")
        passed_as_of = args.get("as_of")
        compliant = self._audit_as_of(passed_as_of)
        entry: dict[str, Any] = {"tool": name, "args": args, "as_of_compliant": compliant}

        try:
            if name == "jevlin_search":
                kwargs: dict[str, Any] = {"providers": [self.provider], "view": "merged", "max_results": 5}
                if passed_as_of:
                    kwargs["as_of"] = passed_as_of
                res = self.client.search(args["query"], **kwargs)
                items = []
                for item in res.merged:
                    pub = item.published or None
                    self.seen_sources[item.url] = pub
                    items.append({
                        "title": item.title,
                        "url": item.url,
                        "published": pub,
                        "snippet": (getattr(item, "snippet", None) or getattr(item, "excerpt", None) or "")[:400],
                    })
                entry["num_results"] = len(items)
                self.tool_log.append(entry)
                return json.dumps({"results": items}, ensure_ascii=False)

            if name == "jevlin_fetch":
                urls = list(args.get("urls", []))[:2]
                kwargs = {"max_chars": 3000}
                if passed_as_of:
                    kwargs["as_of"] = passed_as_of
                reads = self.client.fetch(urls, **kwargs)
                pages = []
                for p in reads.pages:
                    u = getattr(p, "url", "")
                    cap = getattr(p, "captured_at", None)
                    if u and u not in self.seen_sources:
                        self.seen_sources[u] = cap
                    pages.append({
                        "url": u,
                        "status": getattr(p, "status", "error"),
                        "captured_at": cap,
                        "content": (getattr(p, "content", None) or getattr(p, "text", None) or "")[:2000],
                    })
                entry["num_pages"] = len(pages)
                self.tool_log.append(entry)
                return json.dumps({"pages": pages}, ensure_ascii=False)

            raise ValueError(f"Unknown tool: {name}")
        except JevlinError as err:
            entry["error"] = f"{err.code} (HTTP {err.status})"
            self.tool_log.append(entry)
            return json.dumps({"error": err.code, "http_status": err.status})
