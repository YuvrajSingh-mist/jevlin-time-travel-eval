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
    conds = summary.get("conditions", {})
    order = [c for c in ("no_search", "dated_search") if c in conds]
    if not order:
        return
    w, h, pl, pr, pt, pb = 640, 340, 72, 32, 68, 60
    pw, ph = w - pl - pr, h - pt - pb
    hi = max(0.32, max(conds[c]["metrics"]["mean_brier"] for c in order) + 0.06)
    yo = lambda v: pt + (1 - v / hi) * ph

    lines = _canvas(w, h, "Mean Brier Score (Lower Is Better)", "Dashed line at 0.25 = 50/50 coin flip")
    for k in range(5):
        v = hi * (k / 4)
        lines += [f'<line x1="{pl}" y1="{yo(v):.1f}" x2="{w - pr}" y2="{yo(v):.1f}" stroke="#e2e8f0"/>',
                  f'<text x="{pl - 8}" y="{yo(v) + 4:.1f}" text-anchor="end" font-size="11" fill="#64748b">{v:.2f}</text>']
    lines.append(f'<line x1="{pl}" y1="{yo(0.25):.1f}" x2="{w - pr}" y2="{yo(0.25):.1f}" stroke="#f59e0b" stroke-width="1.6" stroke-dasharray="6,4"/>')

    slot = pw / len(order)
    bw = min(130, slot * 0.48)
    for i, cond in enumerate(order):
        color, label = COLORS[cond]
        val = conds[cond]["metrics"]["mean_brier"]
        cx = pl + slot * (i + 0.5)
        lines += [
            f'<rect x="{cx - bw / 2:.1f}" y="{yo(val):.1f}" width="{bw:.1f}" height="{(pt + ph) - yo(val):.1f}" rx="5" fill="{color}"/>',
            f'<text x="{cx:.1f}" y="{yo(val) - 8:.1f}" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">{val:.4f}</text>',
            f'<text x="{cx:.1f}" y="{pt + ph + 24}" text-anchor="middle" font-size="12" fill="#334155">{html.escape(label)}</text>',
        ]
    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_comparison_svg(runs: list[dict[str, Any]], out_path: Path) -> None:
    if not runs:
        return
    w, h, pl, pr, pt, pb = 880, 390, 72, 32, 68, 82
    pw, ph = w - pl - pr, h - pt - pb
    conds = ("no_search", "dated_search")
    hi = max(0.35, max(r["summary"]["conditions"][c]["metrics"]["mean_brier"] for r in runs for c in conds if c in r["summary"]["conditions"]) + 0.06)
    yo = lambda v: pt + (1 - v / hi) * ph

    lines = _canvas(w, h, "Multi-Model Brier Comparison", "Identical 20 questions & saved Jevlin evidence (dashed = 0.25)")
    for k in range(5):
        v = hi * (k / 4)
        lines += [f'<line x1="{pl}" y1="{yo(v):.1f}" x2="{w - pr}" y2="{yo(v):.1f}" stroke="#e2e8f0"/>',
                  f'<text x="{pl - 8}" y="{yo(v) + 4:.1f}" text-anchor="end" font-size="11" fill="#64748b">{v:.2f}</text>']
    lines.append(f'<line x1="{pl}" y1="{yo(0.25):.1f}" x2="{w - pr}" y2="{yo(0.25):.1f}" stroke="#f59e0b" stroke-width="1.6" stroke-dasharray="6,4"/>')

    gw = pw / len(runs)
    bw, gap = min(54, (gw * 0.68) / 2), 8
    for gi, r in enumerate(runs):
        cx = pl + gw * (gi + 0.5)
        sx = cx - (2 * bw + gap) / 2
        for ci, c in enumerate(conds):
            if c not in r["summary"]["conditions"]:
                continue
            val = r["summary"]["conditions"][c]["metrics"]["mean_brier"]
            x = sx + ci * (bw + gap)
            lines += [
                f'<rect x="{x:.1f}" y="{yo(val):.1f}" width="{bw:.1f}" height="{(pt + ph) - yo(val):.1f}" rx="4" fill="{COLORS[c][0]}"/>',
                f'<text x="{x + bw / 2:.1f}" y="{yo(val) - 6:.1f}" text-anchor="middle" font-size="10" font-weight="700" fill="#0f172a">{val:.2f}</text>',
            ]
        lbl = r["model"].split("/")[-1].replace(":free", "") + (f" ({r['effort']})" if r.get("effort") else "")
        lines.append(f'<text x="{cx:.1f}" y="{pt + ph + 22}" text-anchor="middle" font-size="11" font-weight="600" fill="#0f172a">{html.escape(lbl)}</text>')
    lines += _legend([(COLORS[c][0], COLORS[c][1]) for c in conds], h - 22) + ["</svg>"]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_charts(run_dir: Path) -> None:
    sp = run_dir / "summary.json"
    if sp.exists():
        summary = json.loads(sp.read_text(encoding="utf-8"))
        render_pnl_curve(summary, run_dir / "pnl_curve.svg")
        render_brier_bars(summary, run_dir / "brier_bars.svg")
