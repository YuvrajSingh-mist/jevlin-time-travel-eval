"""Pack all 10 Experiment 2 models' predictions, reasoning traces, tool audits, and Langfuse links into a portable SQLite traces.db."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3

from .config import DATA_DIR, RUNS_DIR

OUT_DB = DATA_DIR / "traces.db"
TARGET_RUNS = [
    "qwen4-35b-a3b-low-r3-exp2",
    "kimi-k3.2-flash-low-r3-exp2",
    "intellect-4-low-r3-exp2",
    "gpt-6.1-sol-low-r3-exp2",
    "muse-glimmer-1.5-low-r3-exp2",
    "deepseek-v4.1-flash-low-r3-exp2",
    "gemini-4-hydrogen-low-r3-exp2",
    "mistral-5-flash-low-r3-exp2",
    "glm-5.4-low-r3-exp2",
    "gemini-3.5-flash-low-r3-exp2",
]


def build_db(db_path: Path = OUT_DB) -> tuple[int, int]:
    if db_path.exists():
        db_path.unlink()
    db_path.parent.mkdir(parents=True, exist_ok=True)

    qs = {q["id"]: q for q in json.loads((DATA_DIR / "questions.json").read_text(encoding="utf-8"))}
    con = sqlite3.connect(str(db_path))
    cur = con.cursor()
    cur.executescript("""
        CREATE TABLE traces (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_name TEXT,
            model TEXT,
            round INTEGER,
            question_id TEXT,
            question TEXT,
            as_of TEXT,
            resolved_at TEXT,
            outcome INTEGER,
            prediction TEXT,
            correct INTEGER,
            bet_amount REAL,
            pnl REAL,
            bankroll_after REAL,
            p_yes_logprob REAL,
            reasoning TEXT,
            reasoning_traces_json TEXT,
            citations_json TEXT,
            citation_audit_json TEXT,
            cutoff_violations INTEGER,
            cite_after_cutoff INTEGER,
            cheating_detected INTEGER,
            openrouter_cost_usd REAL,
            openrouter_tokens INTEGER,
            jevlin_cost_usd REAL,
            jevlin_searches INTEGER,
            jevlin_fetches INTEGER,
            langfuse_trace_id TEXT,
            langfuse_trace_url TEXT,
            trace_json TEXT
        );
        CREATE TABLE tool_calls (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            trace_row_id INTEGER,
            tool TEXT,
            args_json TEXT,
            as_of_compliant INTEGER,
            num_results INTEGER,
            cost_usd REAL,
            latency_ms INTEGER,
            cache_hit INTEGER,
            error TEXT,
            FOREIGN KEY(trace_row_id) REFERENCES traces(id)
        );
    """)

    n_traces = 0
    n_tools = 0
    for run_name in TARGET_RUNS:
        rd = RUNS_DIR / run_name
        mp = rd / "manifest.json"
        if not mp.exists():
            continue
        manifest = json.loads(mp.read_text(encoding="utf-8"))
        model = manifest.get("model", run_name)
        for pp in sorted((rd / "dated_search").glob("round_*/**/prediction.json")):
            p = json.loads(pp.read_text(encoding="utf-8"))
            qid = pp.parent.name
            q = qs.get(qid, {})
            tp = pp.parent / "trace.json"
            trace_data = json.loads(tp.read_text(encoding="utf-8")) if tp.exists() else {}
            ok = int((p.get("prediction") == "YES") == bool(q.get("outcome")))
            bet = float(p.get("bet_amount", 0.0))
            pnl = bet if ok else -bet
            ca = p.get("citation_audit") or {}
            tv = int(p.get("cutoff_violations", 0))
            cv = int(ca.get("after_cutoff_count", 0))
            u = p.get("usage") or {}
            ju = p.get("jevlin_usage") or {}
            cur.execute(
                """INSERT INTO traces (
                    run_name, model, round, question_id, question, as_of, resolved_at, outcome,
                    prediction, correct, bet_amount, pnl, bankroll_after, p_yes_logprob,
                    reasoning, reasoning_traces_json, citations_json, citation_audit_json,
                    cutoff_violations, cite_after_cutoff, cheating_detected,
                    openrouter_cost_usd, openrouter_tokens, jevlin_cost_usd,
                    jevlin_searches, jevlin_fetches, langfuse_trace_id, langfuse_trace_url, trace_json
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    run_name, model, int(p.get("round", 1)), qid, q.get("question", ""),
                    q.get("as_of", ""), q.get("resolved_at", ""), int(bool(q.get("outcome"))),
                    p.get("prediction"), ok, bet, pnl, float(p.get("bankroll_after", 0.0)),
                    p.get("p_yes_logprob"), p.get("reasoning", ""),
                    json.dumps(p.get("reasoning_traces", []), ensure_ascii=False),
                    json.dumps(p.get("citations", []), ensure_ascii=False),
                    json.dumps(ca, ensure_ascii=False),
                    tv, cv, int(tv > 0 or cv > 0),
                    float(u["cost_usd"]) if u.get("cost_usd") is not None else 0.0,
                    int(u.get("total_tokens", 0)),
                    float(ju.get("cost_usd", 0.0)),
                    int(ju.get("searches", 0)), int(ju.get("fetches", 0)),
                    p.get("langfuse_trace_id"), p.get("langfuse_trace_url"),
                    json.dumps(trace_data, ensure_ascii=False),
                ),
            )
            row_id = cur.lastrowid
            n_traces += 1
            for tc in p.get("tool_calls", []):
                tu = tc.get("usage") or {}
                cur.execute(
                    """INSERT INTO tool_calls (
                        trace_row_id, tool, args_json, as_of_compliant, num_results,
                        cost_usd, latency_ms, cache_hit, error
                    ) VALUES (?,?,?,?,?,?,?,?,?)""",
                    (
                        row_id, tc.get("tool"), json.dumps(tc.get("args", {}), ensure_ascii=False),
                        int(bool(tc.get("as_of_compliant"))),
                        int(tc.get("num_results", tc.get("num_pages", 0))),
                        tu.get("cost_usd"), tu.get("latency_ms"),
                        int(bool(tu.get("cache_hit"))) if tu.get("cache_hit") is not None else None,
                        tc.get("error"),
                    ),
                )
                n_tools += 1

    con.commit()
    con.close()
    return n_traces, n_tools


if __name__ == "__main__":
    nt, ntc = build_db()
    print(f"Built {OUT_DB} ({nt} traces, {ntc} tool_calls, {OUT_DB.stat().st_size:,} bytes)")
