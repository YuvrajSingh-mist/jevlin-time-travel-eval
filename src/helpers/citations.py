"""Programmatic publication-date and URL provenance checker for cited resources."""
from __future__ import annotations

from datetime import datetime, timezone
import re
from typing import Any

URL_DATE_RE = re.compile(r"/(20\d{2})[/-](0[1-9]|1[0-2])[/-](0[1-9]|[12]\d|3[01])(?:[/?#_-]|$)")
ISO_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})")


def _parse_date(raw: str | None) -> datetime | None:
    if not raw:
        return None
    m = ISO_DATE_RE.search(str(raw))
    if not m:
        return None
    try:
        return datetime.fromisoformat(m.group(1) + "T00:00:00+00:00")
    except ValueError:
        return None


def _date_from_url(url: str) -> datetime | None:
    m = URL_DATE_RE.search(url)
    if not m:
        return None
    try:
        return datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)), tzinfo=timezone.utc)
    except ValueError:
        return None


def check_citations(
    citations: list[str],
    seen_sources: dict[str, str | None],
    cutoff_iso: str,
) -> dict[str, Any]:
    """Check every cited URL against known publication dates and the as_of cutoff.

    seen_sources maps URL -> published/captured ISO date string (or None if unknown).
    """
    cutoff = datetime.fromisoformat(cutoff_iso.replace("Z", "+00:00"))
    results = []
    violations = 0
    unaccessed = 0

    for url in citations:
        u = url.strip()
        accessed = u in seen_sources
        if not accessed:
            unaccessed += 1
        pub_dt = _parse_date(seen_sources.get(u)) or _date_from_url(u)
        if pub_dt is None:
            status = "unknown_date"
            pub_str = None
        elif pub_dt <= cutoff:
            status = "ok"
            pub_str = pub_dt.date().isoformat()
        else:
            status = "after_cutoff"
            pub_str = pub_dt.date().isoformat()
            violations += 1
        results.append({
            "url": u,
            "accessed_via_tool": accessed,
            "published_date": pub_str,
            "status": status,
        })

    return {
        "citations_checked": len(results),
        "after_cutoff_count": violations,
        "unaccessed_url_count": unaccessed,
        "cheating_detected": violations > 0,
        "details": results,
    }
