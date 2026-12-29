"""Zero-dependency SVG charts for bankroll curves, Brier bars, and model comparison."""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

COLORS = {"no_search": ("#64748b", "No Search"), "dated_search": ("#2563eb", "Dated Search")}


def _canvas(w: int, h: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        'style="font-family:-apple-system,BlinkMacSystemFont,\'Segoe UI\',sans-serif;background:#fff">',
        f'<rect width="100%" height="100%" fill="#fff"/>',
        f'<text x="72" y="30" font-size="17" font-weight="700" fill="#0f172a">{html.escape(title)}</text>',
        f'<text x="72" y="50" font-size="12" fill="#475569">{html.escape(subtitle)}</text>',
    ]


def _legend(items: list[tuple[str, str]], y: int) -> list[str]:
    out, x = [], 72
    for color, label in items:
        out.append(f'<rect x="{x}" y="{y - 9}" width="11" height="11" rx="2" fill="{color}"/>')
        out.append(f'<text x="{x + 17}" y="{y + 1}" font-size="11" fill="#334155">{html.escape(label)}</text>')
        x += 230
    return out


def render_pnl_curve(summary: dict[str, Any], out_path: Path) -> None:
    conds = summary.get("conditions", {})
    if not conds:
        return
    w, h, pl, pr, pt, pb = 860, 410, 72, 32, 68, 62
    pw, ph = w - pl - pr, h - pt - pb
    vals = [1000.0] + [v for c in conds.values() for v in c["metrics"].get("curve", [])]
    n = max(1, max(len(c["metrics"].get("curve", [])) - 1 for c in conds.values()))
    lo, hi = min(vals) - 80, max(vals) + 80
    xo, yo = lambda i: pl + (i / n) * pw, lambda v: pt + (1 - (v - lo) / (hi - lo)) * ph

    lines = _canvas(w, h, "LLM Bankroll Over 20 Events ($1,000 Start)", "Model picks YES/NO and stake ($0-$200), 1:1 even odds")
    for k in range(5):
        v = lo + (hi - lo) * (k / 4)
        lines += [f'<line x1="{pl}" y1="{yo(v):.1f}" x2="{w - pr}" y2="{yo(v):.1f}" stroke="#e2e8f0"/>',
                  f'<text x="{pl - 8}" y="{yo(v) + 4:.1f}" text-anchor="end" font-size="11" fill="#64748b">${v:,.0f}</text>']
    lines.append(f'<line x1="{pl}" y1="{yo(1000):.1f}" x2="{w - pr}" y2="{yo(1000):.1f}" stroke="#94a3b8" stroke-width="1.4" stroke-dasharray="5,5"/>')
    for i in range(0, n + 1, 2 if n > 12 else 1):
        lines.append(f'<text x="{xo(i):.1f}" y="{h - pb + 20}" text-anchor="middle" font-size="11" fill="#64748b">{"Start" if i == 0 else f"Q{i}"}</text>')

    leg = []
    for cond in ("no_search", "dated_search"):
        if cond not in conds:
            continue
        color, label = COLORS[cond]
        curve = conds[cond]["metrics"].get("curve", [])
        pts = " ".join(f"{xo(i):.1f},{yo(v):.1f}" for i, v in enumerate(curve))
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="3" points="{pts}"/>')
        lines += [f'<circle cx="{xo(i):.1f}" cy="{yo(v):.1f}" r="3" fill="{color}"/>' for i, v in enumerate(curve)]
        end = curve[-1]
        lines.append(f'<text x="{xo(len(curve) - 1) - 4:.1f}" y="{yo(end) - 9:.1f}" text-anchor="end" font-size="11" font-weight="700" fill="{color}">${end:,.0f}</text>')
        pnl = conds[cond]["metrics"]["total_pnl"]
        leg.append((color, f"{label} ({'+' if pnl >= 0 else ''}${pnl:,.0f})"))
    lines += _legend(leg, h - 18) + ["</svg>"]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_brier_bars(summary: dict[str, Any], out_path: Path) -> None:
    return


def render_comparison_svg(runs: list[dict[str, Any]], out_path: Path) -> None:
    if not runs:
        return
    w, h, pl, pr, pt, pb = 920, 390, 82, 32, 68, 92
    pw, ph = w - pl - pr, h - pt - pb
    vals = [
        float(r["summary"]["conditions"]["dated_search"]["metrics"]["ending_bankroll"])
        for r in runs
        if "dated_search" in r["summary"].get("conditions", {})
    ]
    if not vals:
        return
    hi = max(1200.0, max(vals) * 1.12)
    yo = lambda v: pt + (1 - v / hi) * ph
    lines = _canvas(w, h, "Multi-Model Ending Bankroll (3-Round Avg)", "Dashed line = $1,000 starting bankroll")
    for k in range(5):
        v = hi * (k / 4)
        lines += [f'<line x1="{pl}" y1="{yo(v):.1f}" x2="{w - pr}" y2="{yo(v):.1f}" stroke="#ded8cc"/>',
                  f'<text x="{pl - 8}" y="{yo(v) + 4:.1f}" text-anchor="end" font-size="11" fill="#7a7266">${v:,.0f}</text>']
    lines.append(f'<line x1="{pl}" y1="{yo(1000):.1f}" x2="{w - pr}" y2="{yo(1000):.1f}" stroke="#7d6146" stroke-width="1.4" stroke-dasharray="6,4"/>')
    slot = pw / len(runs)
    bw = min(56, slot * 0.6)
    for i, r in enumerate(runs):
        m = r["summary"]["conditions"].get("dated_search", {}).get("metrics")
        if not m:
            continue
        val = float(m["ending_bankroll"])
        cx = pl + slot * (i + 0.5)
        col = "#00768a" if val > 1000 else "#a81c1c"
        lines += [
            f'<rect x="{cx - bw / 2:.1f}" y="{yo(val):.1f}" width="{bw:.1f}" height="{max(2, (pt + ph) - yo(val)):.1f}" rx="3" fill="{col}"/>',
            f'<text x="{cx:.1f}" y="{yo(val) - 6:.1f}" text-anchor="middle" font-size="10" font-weight="600" fill="#2b2723">${val:,.0f}</text>',
            f'<text x="{cx:.1f}" y="{pt + ph + 16:.1f}" text-anchor="middle" font-size="8.5" fill="#57534e">{html.escape(r["model"].split("/")[-1][:14])}</text>',
        ]
    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_charts(run_dir: Path) -> None:
    sp = run_dir / "summary.json"
    if sp.exists():
        summary = json.loads(sp.read_text(encoding="utf-8"))
        render_pnl_curve(summary, run_dir / "pnl_curve.svg")
