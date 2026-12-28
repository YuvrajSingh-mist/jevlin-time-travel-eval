"""Zero-dependency SVG chart generators for bankroll curves, Brier bars, and model comparisons."""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

COLORS = {
    "no_search": ("#64748b", "No Search (memory)"),
    "dated_search": ("#2563eb", "Dated Search (Jevlin pinned)"),
}


def _header(w: int, h: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        'style="font-family: -apple-system, BlinkMacSystemFont, \'Segoe UI\', sans-serif; background: #ffffff;">',
        f"<title>{html.escape(title)}</title>",
        '<rect x="0" y="0" width="100%" height="100%" fill="#ffffff"/>',
    ]


def render_pnl_curve(summary: dict[str, Any], out_path: Path) -> None:
    conditions = summary.get("conditions", {})
    if not conditions:
        return
    w, h = 880, 420
    pl, pr, pt, pb = 76, 36, 68, 64
    pw, ph = w - pl - pr, h - pt - pb

    all_vals = [1000.0]
    max_n = 1
    for c in conditions.values():
        curve = c["metrics"].get("curve", [])
        all_vals.extend(curve)
        max_n = max(max_n, max(1, len(curve) - 1))

    y_min = min(all_vals) - 80
    y_max = max(all_vals) + 80
    x_of = lambda i: pl + (i / max_n) * pw
    y_of = lambda v: pt + (1.0 - (v - y_min) / (y_max - y_min)) * ph

    lines = _header(w, h, "Simulated $1,000 Bankroll Curve")
    lines.append(f'<text x="{pl}" y="30" font-size="18" font-weight="700" fill="#0f172a">LLM Bankroll Over 20 Unexpected 2026 Events ($1,000 Start)</text>')
    lines.append(f'<text x="{pl}" y="50" font-size="12" fill="#475569">Model chooses YES/NO and stake ($0–$200) · 1:1 even odds</text>')

    for k in range(5):
        val = y_min + (y_max - y_min) * (k / 4)
        y = y_of(val)
        lines.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{w - pr}" y2="{y:.1f}" stroke="#e2e8f0"/>')
        lines.append(f'<text x="{pl - 10}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#64748b">${val:,.0f}</text>')

    y0 = y_of(1000.0)
    lines.append(f'<line x1="{pl}" y1="{y0:.1f}" x2="{w - pr}" y2="{y0:.1f}" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="5,5"/>')

    step = 2 if max_n > 12 else 1
    for i in range(0, max_n + 1, step):
        lbl = "Start" if i == 0 else f"Q{i}"
        lines.append(f'<text x="{x_of(i):.1f}" y="{h - pb + 20}" text-anchor="middle" font-size="11" fill="#64748b">{lbl}</text>')

    for cond in ("no_search", "dated_search"):
        if cond not in conditions:
            continue
        color, _ = COLORS[cond]
        curve = conditions[cond]["metrics"].get("curve", [])
        if not curve:
            continue
        pts = " ".join(f"{x_of(i):.1f},{y_of(v):.1f}" for i, v in enumerate(curve))
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="3" stroke-linejoin="round" stroke-linecap="round" points="{pts}"/>')
        for i, v in enumerate(curve):
            lines.append(f'<circle cx="{x_of(i):.1f}" cy="{y_of(v):.1f}" r="3.2" fill="{color}"/>')
        end_v = curve[-1]
        lines.append(f'<text x="{x_of(len(curve) - 1) - 4:.1f}" y="{y_of(end_v) - 10:.1f}" text-anchor="end" font-size="11" font-weight="700" fill="{color}">${end_v:,.0f}</text>')

    lx, ly = pl, h - 20
    for cond in ("no_search", "dated_search"):
        if cond not in conditions:
            continue
        color, label = COLORS[cond]
        pnl = conditions[cond]["metrics"]["total_pnl"]
        sign = "+" if pnl >= 0 else ""
        lines.append(f'<rect x="{lx}" y="{ly - 9}" width="12" height="12" rx="2" fill="{color}"/>')
        lines.append(f'<text x="{lx + 18}" y="{ly + 1}" font-size="11" fill="#334155">{html.escape(f"{label} ({sign}${pnl:,.0f})")}</text>')
        lx += 290

    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_brier_bars(summary: dict[str, Any], out_path: Path) -> None:
    conditions = summary.get("conditions", {})
    order = [c for c in ("no_search", "dated_search") if c in conditions]
    if not order:
        return
    w, h = 680, 350
    pl, pr, pt, pb = 76, 36, 68, 66
    pw, ph = w - pl - pr, h - pt - pb
    max_b = max(0.32, max(conditions[c]["metrics"]["mean_brier"] for c in order) + 0.06)
    y_of = lambda v: pt + (1.0 - v / max_b) * ph

    lines = _header(w, h, "Mean Brier Score by Condition")
    lines.append(f'<text x="{pl}" y="30" font-size="18" font-weight="700" fill="#0f172a">Mean Brier Score (Lower Is Better)</text>')
    lines.append(f'<text x="{pl}" y="50" font-size="12" fill="#475569">Dashed line at 0.25 = uninformative 50/50 coin flip</text>')

    for k in range(5):
        val = max_b * (k / 4)
        y = y_of(val)
        lines.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{w - pr}" y2="{y:.1f}" stroke="#e2e8f0"/>')
        lines.append(f'<text x="{pl - 10}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#64748b">{val:.2f}</text>')

    yc = y_of(0.25)
    lines.append(f'<line x1="{pl}" y1="{yc:.1f}" x2="{w - pr}" y2="{yc:.1f}" stroke="#f59e0b" stroke-width="1.8" stroke-dasharray="6,4"/>')

    slot = pw / len(order)
    bar_w = min(130, slot * 0.5)
    for i, cond in enumerate(order):
        color, label = COLORS[cond]
        val = conditions[cond]["metrics"]["mean_brier"]
        cx = pl + slot * (i + 0.5)
        y = y_of(val)
        lines.append(f'<rect x="{cx - bar_w / 2:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{(pt + ph) - y:.1f}" rx="6" fill="{color}"/>')
        lines.append(f'<text x="{cx:.1f}" y="{y - 8:.1f}" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">{val:.4f}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{pt + ph + 24}" text-anchor="middle" font-size="12" fill="#334155">{html.escape(label)}</text>')

    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_comparison_svg(runs: list[dict[str, Any]], out_path: Path) -> None:
    if not runs:
        return
    w, h = 920, 400
    pl, pr, pt, pb = 76, 36, 72, 86
    pw, ph = w - pl - pr, h - pt - pb
    conds = ("no_search", "dated_search")
    max_b = 0.35
    for r in runs:
        for c in conds:
            if c in r["summary"]["conditions"]:
                max_b = max(max_b, r["summary"]["conditions"][c]["metrics"]["mean_brier"] + 0.06)
    y_of = lambda v: pt + (1.0 - v / max_b) * ph

    lines = _header(w, h, "Multi-Model Brier Comparison")
    lines.append(f'<text x="{pl}" y="30" font-size="18" font-weight="700" fill="#0f172a">Multi-Model Brier Comparison (no_search vs. dated_search)</text>')
    lines.append(f'<text x="{pl}" y="50" font-size="12" fill="#475569">Identical 20 questions &amp; saved Jevlin evidence · Dashed line = 0.25 coin flip</text>')

    for k in range(5):
        val = max_b * (k / 4)
        y = y_of(val)
        lines.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{w - pr}" y2="{y:.1f}" stroke="#e2e8f0"/>')
        lines.append(f'<text x="{pl - 10}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#64748b">{val:.2f}</text>')

    yc = y_of(0.25)
    lines.append(f'<line x1="{pl}" y1="{yc:.1f}" x2="{w - pr}" y2="{yc:.1f}" stroke="#f59e0b" stroke-width="1.8" stroke-dasharray="6,4"/>')

    gw = pw / len(runs)
    bw = min(56, (gw * 0.68) / 2)
    gap = 8
    for gi, r in enumerate(runs):
        gcx = pl + gw * (gi + 0.5)
        sx = gcx - (2 * bw + gap) / 2
        for ci, c in enumerate(conds):
            if c not in r["summary"]["conditions"]:
                continue
            val = r["summary"]["conditions"][c]["metrics"]["mean_brier"]
            color, _ = COLORS[c]
            x = sx + ci * (bw + gap)
            y = y_of(val)
            lines.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{(pt + ph) - y:.1f}" rx="4" fill="{color}"/>')
            lines.append(f'<text x="{x + bw / 2:.1f}" y="{y - 6:.1f}" text-anchor="middle" font-size="10" font-weight="700" fill="#0f172a">{val:.2f}</text>')
        lbl = r["model"].split("/")[-1].replace(":free", "")
        if r.get("effort"):
            lbl += f" ({r['effort']})"
        lines.append(f'<text x="{gcx:.1f}" y="{pt + ph + 24}" text-anchor="middle" font-size="11" font-weight="600" fill="#0f172a">{html.escape(lbl)}</text>')

    lx, ly = pl, h - 24
    for c in conds:
        color, label = COLORS[c]
        lines.append(f'<rect x="{lx}" y="{ly - 9}" width="12" height="12" rx="2" fill="{color}"/>')
        lines.append(f'<text x="{lx + 18}" y="{ly + 1}" font-size="11" fill="#334155">{html.escape(label)}</text>')
        lx += 220

    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_charts(run_dir: Path) -> None:
    sp = run_dir / "summary.json"
    if not sp.exists():
        return
    summary = json.loads(sp.read_text(encoding="utf-8"))
    render_pnl_curve(summary, run_dir / "pnl_curve.svg")
    render_brier_bars(summary, run_dir / "brier_bars.svg")
