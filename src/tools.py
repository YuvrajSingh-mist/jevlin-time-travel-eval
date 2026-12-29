"""Jevlin tool definitions and executor with per-call cutoff auditing."""
from __future__ import annotations

from datetime import datetime
import json
from typing import Any

from jevlin import Client
from jevlin.errors import JevlinError
from langfuse import get_client, observe

from .config import DEFAULT_JEVLIN_PROVIDER, MAX_SEARCH_RESULTS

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
    """Executes model-chosen Jevlin calls, logs every call, and records URL publication dates and usage."""

    def __init__(self, client: Client, cutoff_iso: str, provider: str = DEFAULT_JEVLIN_PROVIDER) -> None:
        self.client = client
        self.cutoff_iso = cutoff_iso
        self.cutoff = datetime.fromisoformat(cutoff_iso.replace("Z", "+00:00"))
        self.provider = provider
        self.tool_log: list[dict[str, Any]] = []
        self.seen_sources: dict[str, str | None] = {}
        self.cutoff_violations = 0
        self.total_cost_micros = 0
        self.total_latency_ms = 0
        self.cache_hits = 0
        self.searches = 0
        self.fetches = 0

    @staticmethod
    def _format_published(val: Any) -> str | None:
        if val is None:
            return None
        if isinstance(val, datetime):
            return val.isoformat()
        return str(val) or None

    def _record_usage(self, usage: Any, request_id: str | None) -> dict[str, Any]:
        cost_micros = getattr(usage, "cost_micros", None) if usage else None
        cache_hit = getattr(usage, "cache_hit", None) if usage else None
        latency_ms = getattr(usage, "latency_ms", None) if usage else None
        if isinstance(cost_micros, (int, float)):
            self.total_cost_micros += int(cost_micros)
        if isinstance(latency_ms, (int, float)):
            self.total_latency_ms += int(latency_ms)
        if cache_hit is True:
            self.cache_hits += 1
        return {
            "request_id": request_id,
            "cost_micros": cost_micros,
            "cost_usd": round(cost_micros / 1_000_000, 6) if isinstance(cost_micros, (int, float)) else None,
            "cache_hit": cache_hit,
            "latency_ms": latency_ms,
        }

    def usage_summary(self) -> dict[str, Any]:
        return {
            "searches": self.searches,
            "fetches": self.fetches,
            "cost_micros": self.total_cost_micros,
            "cost_usd": round(self.total_cost_micros / 1_000_000, 6),
            "cache_hits": self.cache_hits,
            "latency_ms": self.total_latency_ms,
        }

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

    @observe(name="jevlin-tool", as_type="tool", capture_input=False, capture_output=False)
    def execute(self, name: str, raw_args: str) -> str:
        args = json.loads(raw_args or "{}")
        passed_as_of = args.get("as_of")
        compliant = self._audit_as_of(passed_as_of)
        entry: dict[str, Any] = {"tool": name, "args": args, "as_of_compliant": compliant}
        lf = get_client()
        lf.update_current_span(
            input={"tool": name, "args": args},
            metadata={"cutoff_iso": self.cutoff_iso, "as_of_compliant": compliant, "provider": self.provider},
        )

        try:
            if name == "jevlin_search":
                kwargs: dict[str, Any] = {"providers": [self.provider], "view": "merged", "max_results": MAX_SEARCH_RESULTS}
                if passed_as_of:
                    kwargs["as_of"] = passed_as_of
                res = self.client.search(args["query"], **kwargs)
                self.searches += 1
                entry["usage"] = self._record_usage(getattr(res, "usage", None), getattr(res, "request_id", None))
                items = []
                for item in res.merged:
                    pub = self._format_published(item.published)
                    self.seen_sources[item.url] = pub
                    items.append({
                        "title": item.title,
                        "url": item.url,
                        "published": pub,
                        "snippet": getattr(item, "snippet", None) or "",
                    })
                entry["num_results"] = len(items)
                self.tool_log.append(entry)
                payload = {"results": items}
                lf.update_current_span(
                    output={"num_results": len(items), "urls": [i["url"] for i in items]},
                    metadata={"usage": entry["usage"], "as_of_compliant": compliant},
                )
                return json.dumps(payload, ensure_ascii=False)

            if name == "jevlin_fetch":
                urls = list(args.get("urls", []))
                kwargs = {}
                if passed_as_of:
                    kwargs["as_of"] = passed_as_of
                reads = self.client.fetch(urls, **kwargs)
                self.fetches += 1
                entry["usage"] = self._record_usage(getattr(reads, "usage", None), getattr(reads, "request_id", None))
                pages = []
                for p in reads.pages:
                    u = getattr(p, "url", None) or ""
                    pub = self._format_published(getattr(p, "published", None))
                    if u and (u not in self.seen_sources or (self.seen_sources[u] is None and pub is not None)):
                        self.seen_sources[u] = pub
                    pages.append({
                        "url": u,
                        "status": getattr(p, "status", "error"),
                        "published": pub,
                        "text": getattr(p, "text", None) or "",
                    })
                entry["num_pages"] = len(pages)
                self.tool_log.append(entry)
                payload = {"pages": pages}
                lf.update_current_span(
                    output={"num_pages": len(pages), "pages": [{"url": p["url"], "status": p["status"], "published": p["published"], "chars": len(p["text"])} for p in pages]},
                    metadata={"usage": entry["usage"], "as_of_compliant": compliant},
                )
                return json.dumps(payload, ensure_ascii=False)

            raise ValueError(f"Unknown tool: {name}")
        except (JevlinError, ValueError) as err:
            entry["error"] = f"{err.code} (HTTP {err.status})" if isinstance(err, JevlinError) else str(err)
            self.tool_log.append(entry)
            lf.update_current_span(output={"error": entry["error"]})
            payload = {"error": err.code, "http_status": err.status} if isinstance(err, JevlinError) else {"error": str(err)}
            return json.dumps(payload)
