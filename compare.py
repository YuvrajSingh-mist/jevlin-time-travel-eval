"""Aggregate multiple model runs under runs/ into a comparison table + SVG chart."""
from __future__ import annotations

import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "runs"

COLORS = {
    "no_search": ("#64748b", "No Search"),
    "dated_search": ("#2563eb", "Dated Search"),
    "live_search": ("#dc2626", "Live Search"),
}


def load_runs() -> list[dict]:
    rows = []
    for d in sorted(RUNS_DIR.iterdir()):
        if not d.is_dir():
            continue
        m_path = d / "manifest.json"
        s_path = d / "summary.json"
        if not (m_path.exists() and s_path.exists()):
            continue
        manifest = json.loads(m_path.read_text())
        if manifest.get("mode") != "llm_eval" or not manifest.get("complete"):
            continue
        summary = json.loads(s_path.read_text())
        if not summary.get("conditions"):
            continue
        rows.append({"dir": d.name, "model": manifest["model"], "effort": manifest.get("reasoning_effort"), "summary": summary})
    return rows


def render_comparison_svg(runs: list[dict], out_path: Path) -> None:
    if not runs:
        return
    w, h = 860, 400
    pad_l, pad_r, pad_t, pad_b = 76, 36, 72, 86
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    conds = ("no_search", "dated_search", "live_search")
    max_b = 0.35
    for r in runs:
        for c in conds:
            if c in r["summary"]["conditions"]:
                max_b = max(max_b, r["summary"]["conditions"][c]["metrics"]["mean_brier"] + 0.06)

    def y_of(v: float) -> float:
        return pad_t + (1.0 - v / max_b) * plot_h

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        'style="font-family: -apple-system, BlinkMacSystemFont, \'Segoe UI\', sans-serif; background: #ffffff;">',
        '<rect x="0" y="0" width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{pad_l}" y="30" font-size="18" font-weight="700" fill="#0f172a">'
        'Multi-Model Brier Score Comparison (Lower Is Better)</text>',
        f'<text x="{pad_l}" y="50" font-size="12" fill="#475569">'
        'Same 10 questions &amp; exact same Jevlin evidence · Dashed line = 0.25 coin flip</text>',
    ]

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

    group_w = plot_w / len(runs)
    bar_w = min(46, (group_w * 0.72) / 3)
    gap = 6
    for gi, r in enumerate(runs):
        gcx = pad_l + group_w * (gi + 0.5)
        start_x = gcx - (3 * bar_w + 2 * gap) / 2
        for ci, c in enumerate(conds):
            if c not in r["summary"]["conditions"]:
                continue
            val = r["summary"]["conditions"][c]["metrics"]["mean_brier"]
            color, _ = COLORS[c]
            x = start_x + ci * (bar_w + gap)
            y = y_of(val)
            bh = (pad_t + plot_h) - y
            lines.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="4" fill="{color}"/>')
            lines.append(
                f'<text x="{x + bar_w / 2:.1f}" y="{y - 6:.1f}" text-anchor="middle" font-size="10" '
                f'font-weight="700" fill="#0f172a">{val:.2f}</text>'
            )
        short_label = r["model"].split("/")[-1].replace(":free", "")
        if r.get("effort"):
            short_label += f" ({r['effort']})"
        lines.append(
            f'<text x="{gcx:.1f}" y="{pad_t + plot_h + 24}" text-anchor="middle" font-size="12" '
            f'font-weight="600" fill="#0f172a">{html.escape(short_label)}</text>'
        )

    lx = pad_l
    ly = h - 24
    for c in conds:
        color, label = COLORS[c]
        lines.append(f'<rect x="{lx}" y="{ly - 9}" width="12" height="12" rx="2" fill="{color}"/>')
        lines.append(f'<text x="{lx + 18}" y="{ly + 1}" font-size="11" fill="#334155">{html.escape(label)}</text>')
        lx += 150

    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    runs = load_runs()
    if not runs:
        raise SystemExit("No completed llm_eval runs found.")
    lines = [
        "# Multi-Model Comparison",
        "",
        "| Model | `no_search` Brier (P&L) | `dated_search` Brier (P&L) | `live_search` Brier (P&L) | Leakage Gap (Δ Brier) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for r in runs:
        conds = r["summary"]["conditions"]
        cells = []
        for c in ("no_search", "dated_search", "live_search"):
            if c in conds:
                m = conds[c]["metrics"]
                cells.append(f"{m['mean_brier']:.4f} (${m['total_pnl_weighted']:+,.0f})")
            else:
                cells.append("—")
        gap = r["summary"].get("gaps", {}).get("search_leakage_brier_delta")
        gap_str = f"{gap:+.4f}" if gap is not None else "—"
        m_label = f"`{r['model']}`" + (f" ({r['effort']})" if r.get("effort") else "")
        lines.append(f"| {m_label} | {cells[0]} | {cells[1]} | {cells[2]} | {gap_str} |")
    lines += ["", "![Multi-Model Brier Comparison](model_comparison.svg)", ""]
    (RUNS_DIR / "comparison.md").write_text("\n".join(lines) + "\n")
    render_comparison_svg(runs, RUNS_DIR / "model_comparison.svg")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
