"""Pure-Python SVG chart generator for jevlin-time-travel-eval.

Zero external dependencies: renders crisp vector charts directly from summary.json.
"""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

COLORS = {
    "no_search": ("#64748b", "No Search (memory)"),
    "dated_search": ("#2563eb", "Dated Search (Jevlin pinned)"),
    "live_search": ("#dc2626", "Live Search (cheating)"),
}


def _svg_header(w: int, h: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'style="font-family: -apple-system, BlinkMacSystemFont, \'Segoe UI\', sans-serif; background: #ffffff;">',
        f'<title>{html.escape(title)}</title>',
        '<rect x="0" y="0" width="100%" height="100%" fill="#ffffff"/>',
    ]


def render_pnl_curve(summary: dict[str, Any], out_path: Path) -> None:
    conditions = summary.get("conditions", {})
    if not conditions:
        return
    w, h = 820, 420
    pad_l, pad_r, pad_t, pad_b = 76, 36, 68, 64
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    all_vals = [1000.0]
    max_n = 1
    for c in conditions.values():
        curve = c["metrics"].get("curve_weighted", [])
        all_vals.extend(curve)
        max_n = max(max_n, max(1, len(curve) - 1))

    y_min = min(all_vals) - 60
    y_max = max(all_vals) + 60
    if y_max - y_min < 200:
        mid = (y_max + y_min) / 2
        y_min, y_max = mid - 120, mid + 120

    def x_of(i: int) -> float:
        return pad_l + (i / max_n) * plot_w

    def y_of(v: float) -> float:
        return pad_t + (1.0 - (v - y_min) / (y_max - y_min)) * plot_h

    lines = _svg_header(w, h, "Simulated $1,000 Bankroll (Confidence-Weighted Bets)")
    lines.append(
        f'<text x="{pad_l}" y="30" font-size="18" font-weight="700" fill="#0f172a">'
        'Simulated $1,000 Bankroll Across 10 Historical Bets</text>'
    )
    lines.append(
        f'<text x="{pad_l}" y="50" font-size="12" fill="#475569">'
        'Confidence-weighted stake = |2p - 1| × $100 at even odds · Lower leakage = fairer eval</text>'
    )

    # Grid lines
    steps = 5
    for k in range(steps + 1):
        val = y_min + (y_max - y_min) * (k / steps)
        y = y_of(val)
        lines.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(
            f'<text x="{pad_l - 10}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#64748b">${val:,.0f}</text>'
        )

    # Starting bankroll baseline ($1,000)
    y0 = y_of(1000.0)
    lines.append(
        f'<line x1="{pad_l}" y1="{y0:.1f}" x2="{w - pad_r}" y2="{y0:.1f}" '
        'stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="5,5"/>'
    )

    # X axis ticks
    for i in range(max_n + 1):
        x = x_of(i)
        label = "Start" if i == 0 else f"Q{i}"
        lines.append(
            f'<text x="{x:.1f}" y="{h - pad_b + 20}" text-anchor="middle" font-size="11" fill="#64748b">{label}</text>'
        )

    # Curves
    for cond in ("no_search", "dated_search", "live_search"):
        if cond not in conditions:
            continue
        color, _ = COLORS[cond]
        curve = conditions[cond]["metrics"].get("curve_weighted", [])
        if not curve:
            continue
        pts = " ".join(f"{x_of(i):.1f},{y_of(v):.1f}" for i, v in enumerate(curve))
        lines.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="3" stroke-linejoin="round" '
            f'stroke-linecap="round" points="{pts}"/>'
        )
        for i, v in enumerate(curve):
            lines.append(f'<circle cx="{x_of(i):.1f}" cy="{y_of(v):.1f}" r="3.5" fill="{color}"/>')
        end_v = curve[-1]
        lines.append(
            f'<text x="{x_of(len(curve) - 1) - 4:.1f}" y="{y_of(end_v) - 10:.1f}" '
            f'text-anchor="end" font-size="11" font-weight="700" fill="{color}">${end_v:,.0f}</text>'
        )

    # Legend
    lx = pad_l
    ly = h - 20
    for cond in ("no_search", "dated_search", "live_search"):
        if cond not in conditions:
            continue
        color, label = COLORS[cond]
        pnl = conditions[cond]["metrics"]["total_pnl_weighted"]
        sign = "+" if pnl >= 0 else ""
        text = f"{label} ({sign}${pnl:,.0f})"
        lines.append(f'<rect x="{lx}" y="{ly - 9}" width="12" height="12" rx="2" fill="{color}"/>')
        lines.append(f'<text x="{lx + 18}" y="{ly + 1}" font-size="11" fill="#334155">{html.escape(text)}</text>')
        lx += 248

    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n")


def render_brier_bars(summary: dict[str, Any], out_path: Path) -> None:
    conditions = summary.get("conditions", {})
    if not conditions:
        return
    w, h = 760, 360
    pad_l, pad_r, pad_t, pad_b = 76, 36, 68, 66
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    order = [c for c in ("no_search", "dated_search", "live_search") if c in conditions]
    max_b = max(0.32, max(conditions[c]["metrics"]["mean_brier"] for c in order) + 0.06)

    def y_of(v: float) -> float:
        return pad_t + (1.0 - v / max_b) * plot_h

    lines = _svg_header(w, h, "Mean Brier Score by Search Mode")
    lines.append(
        f'<text x="{pad_l}" y="30" font-size="18" font-weight="700" fill="#0f172a">'
        'Mean Brier Score (Lower Is Better · 0.00 = Perfect / Full Leakage)</text>'
    )
    lines.append(
        f'<text x="{pad_l}" y="50" font-size="12" fill="#475569">'
        'Dashed line at 0.25 = uninformative 50/50 coin flip baseline</text>'
    )

    for k in range(5):
        val = max_b * (k / 4)
        y = y_of(val)
        lines.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(
            f'<text x="{pad_l - 10}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#64748b">{val:.2f}</text>'
        )

    yc = y_of(0.25)
    lines.append(
        f'<line x1="{pad_l}" y1="{yc:.1f}" x2="{w - pad_r}" y2="{yc:.1f}" '
        'stroke="#f59e0b" stroke-width="1.8" stroke-dasharray="6,4"/>'
    )
    lines.append(
        f'<text x="{w - pad_r - 4}" y="{yc - 6:.1f}" text-anchor="end" font-size="11" font-weight="600" fill="#b45309">'
        'Coin flip (0.25)</text>'
    )

    slot = plot_w / len(order)
    bar_w = min(120, slot * 0.56)
    for i, cond in enumerate(order):
        color, label = COLORS[cond]
        val = conditions[cond]["metrics"]["mean_brier"]
        cx = pad_l + slot * (i + 0.5)
        x = cx - bar_w / 2
        y = y_of(val)
        bh = (pad_t + plot_h) - y
        lines.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="6" fill="{color}"/>')
        lines.append(
            f'<text x="{cx:.1f}" y="{y - 8:.1f}" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">'
            f'{val:.4f}</text>'
        )
        lines.append(
            f'<text x="{cx:.1f}" y="{pad_t + plot_h + 24}" text-anchor="middle" font-size="12" fill="#334155">'
            f'{html.escape(label)}</text>'
        )

    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n")


def render_charts(run_dir: Path) -> None:
    summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        return
    summary = json.loads(summary_path.read_text())
    render_pnl_curve(summary, run_dir / "pnl_curve.svg")
    render_brier_bars(summary, run_dir / "brier_bars.svg")


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        raise SystemExit("Usage: python plot.py <run_dir>")
    render_charts(Path(sys.argv[1]))
    print("Charts written to", sys.argv[1])
