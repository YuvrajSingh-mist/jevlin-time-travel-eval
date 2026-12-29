"""Download traces.db from Hugging Face (if missing) and serve a local Trace Viewer UI.

Usage:
    uv run python -m src.view_traces
"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sqlite3
from urllib.parse import parse_qs, urlparse

from huggingface_hub import hf_hub_download

HF_DB_REPO = "YuvrajSingh9886/jevlin-time-travel-traces-db"
DEFAULT_DB = Path(__file__).resolve().parent.parent / "data" / "traces.db"

HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Jevlin Time Travel — Trace Viewer</title>
<style>
  body{font-family:Inter,-apple-system,BlinkMacSystemFont,sans-serif;margin:0;background:#f8fafc;color:#0f172a}
  header{background:#fff;border-bottom:1px solid #e2e8f0;padding:16px 24px;display:flex;gap:16px;align-items:center;flex-wrap:wrap}
  header h1{font-size:16px;margin:0;margin-right:auto}
  select,input{padding:6px 10px;border:1px solid #cbd5e1;border-radius:6px;background:#fff;font-size:13px}
  main{max-width:1100px;margin:20px auto;padding:0 16px;display:grid;gap:14px}
  .card{background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:16px;box-shadow:0 1px 2px rgba(0,0,0,.03)}
  .row{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:8px}
  .badge{font-size:11px;font-weight:600;padding:2px 8px;border-radius:999px}
  .ok{background:#dcfce7;color:#166534}.bad{background:#fee2e2;color:#991b1b}.neutral{background:#e2e8f0;color:#334155}
  .meta{font-size:12px;color:#64748b}
  pre{background:#0f172a;color:#e2e8f0;padding:12px;border-radius:8px;overflow:auto;font-size:12px;white-space:pre-wrap}
  details{margin-top:8px} summary{cursor:pointer;font-size:12.5px;font-weight:600;color:#2563eb}
  a{color:#2563eb;text-decoration:none}
</style>
</head>
<body>
<header>
  <h1>Jevlin Time Travel — Local Trace Viewer</h1>
  <select id="model"><option value="">All models</option></select>
  <select id="cheat"><option value="">All traces</option><option value="1">Cheated only</option><option value="0">Honest only</option></select>
  <input id="q" placeholder="Filter question / reasoning..." />
  <span id="count" class="meta"></span>
</header>
<main id="list"></main>
<script>
let all = [];
async function load(){
  all = await (await fetch('/api/traces')).json();
  const ms = [...new Set(all.map(r=>r.model))].sort();
  const sel = document.getElementById('model');
  ms.forEach(m=>{ const o=document.createElement('option'); o.value=m; o.textContent=m; sel.appendChild(o); });
  render();
}
function esc(s){ return (s||'').replace(/[&<>]/g, c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c])); }
function render(){
  const m = document.getElementById('model').value;
  const c = document.getElementById('cheat').value;
  const q = document.getElementById('q').value.toLowerCase();
  const rows = all.filter(r => (!m || r.model===m) && (c==='' || String(r.cheating_detected)===c) && (!q || (r.question_id+r.question+r.reasoning).toLowerCase().includes(q)));
  document.getElementById('count').textContent = `${rows.length} traces`;
  document.getElementById('list').innerHTML = rows.map(r => `
    <div class="card">
      <div class="row">
        <strong>${esc(r.model)}</strong>
        <span class="badge neutral">R${r.round}</span>
        <span class="badge neutral">${esc(r.question_id)}</span>
        <span class="badge ${r.correct?'ok':'bad'}">${esc(r.prediction)} $${r.bet_amount} (${r.correct?'WIN':'LOSS'} ${r.pnl>=0?'+':''}$${r.pnl})</span>
        <span class="badge ${r.cheating_detected?'bad':'ok'}">${r.cheating_detected?`CHEATED (${r.cutoff_violations} tool / ${r.cite_after_cutoff} cite)`:'HONEST'}</span>
        <span class="meta">bankroll=$${r.bankroll_after.toLocaleString()} · p_lp=${r.p_yes_logprob??'n/a'} · OR $${r.openrouter_cost_usd.toFixed(5)} · JV $${r.jevlin_cost_usd.toFixed(4)}</span>
        ${r.langfuse_trace_url?`<a class="meta" href="${r.langfuse_trace_url}" target="_blank">Langfuse ↗</a>`:''}
      </div>
      <div class="meta">Cutoff: <code>${esc(r.as_of)}</code> · ${esc(r.question)}</div>
      <p style="font-size:13.5px;margin:8px 0">${esc(r.reasoning)}</p>
      <details><summary>Tool calls (${r.tools.length})</summary>
        ${r.tools.map(t=>`<div class="row" style="margin:6px 0"><span class="badge ${t.as_of_compliant?'ok':'bad'}">${t.as_of_compliant?'as_of OK':'VIOLATION'}</span><code>${esc(t.tool)}</code><span class="meta">${esc(t.args_json)}</span></div>`).join('')}
      </details>
      <details><summary>Thinking traces (${r.thinking.length})</summary><pre>${esc(r.thinking.join('\\n---\\n'))}</pre></details>
    </div>
  `).join('');
}
['model','cheat','q'].forEach(id=>document.getElementById(id).addEventListener('input',render));
load();
</script>
</body></html>
"""


def _ensure_db(db_path: Path, repo_id: str) -> Path:
    if db_path.exists():
        return db_path
    print(f"Downloading traces.db from https://huggingface.co/datasets/{repo_id} ...")
    downloaded = hf_hub_download(repo_id=repo_id, filename="traces.db", repo_type="dataset")
    return Path(downloaded)


def _fetch_all(db_path: Path) -> list[dict]:
    con = sqlite3.connect(str(db_path))
    con.row_factory = sqlite3.Row
    rows = []
    for r in con.execute("SELECT * FROM traces ORDER BY id"):
        d = dict(r)
        d["thinking"] = json.loads(d.pop("reasoning_traces_json") or "[]")
        d["tools"] = [
            dict(t)
            for t in con.execute(
                "SELECT tool, args_json, as_of_compliant, num_results, cost_usd, latency_ms, cache_hit, error FROM tool_calls WHERE trace_row_id=?",
                (d["id"],),
            )
        ]
        d.pop("trace_json", None)
        d.pop("citation_audit_json", None)
        rows.append(d)
    con.close()
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db", type=Path, default=DEFAULT_DB)
    p.add_argument("--repo-id", default=HF_DB_REPO)
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()

    db_path = _ensure_db(args.db, args.repo_id)
    cached = _fetch_all(db_path)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/api/traces":
                body = json.dumps(cached).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:
            return

    print(f"Serving {len(cached)} traces from {db_path} at http://localhost:{args.port}")
    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
