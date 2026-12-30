"""Vercel Python serverless endpoint reusing the exact backend Jevlin + OpenRouter + audit code."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jevlin import Client
from jevlin.errors import JevlinError
from langfuse import get_client

from src.helpers import check_citations
from src.models import call_model, resolve_spec
from src.tools import JevlinToolSession

REPO_URL = "https://github.com/YuvrajSingh-mist/jevlin-time-travel-eval"
OUT_OF_CREDITS_MSG = (
    "Oops! The Jevlin API has run out of credits for the live demo. "
    "Grab the code from GitHub, drop in your own free Jevlin credits, and keep playing!"
)


def _is_credit_error(err: Exception) -> bool:
    if isinstance(err, JevlinError) and err.status in (402, 403):
        return True
    msg = str(err).lower()
    return any(tok in msg for tok in ("credit", "insufficient", "quota", "balance", "payment required", "402"))


ALLOWED_ORIGINS = {"https://yuvrajsingh.io", "http://localhost:4000", "http://127.0.0.1:4000"}


class handler(BaseHTTPRequestHandler):
    def _cors_headers(self) -> None:
        origin = self.headers.get("Origin", "")
        allow = origin if origin in ALLOWED_ORIGINS else "https://yuvrajsingh.io"
        self.send_header("Access-Control-Allow-Origin", allow)
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Vary", "Origin")

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._cors_headers()
        self.end_headers()

    def _send(self, code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self._cors_headers()
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        if not os.environ.get("JEVLIN_API_KEY") or not os.environ.get("OPENROUTER_API_KEY"):
            self._send(503, {"error": "missing_keys", "message": "Demo API keys are not configured on this deployment.", "repo_url": REPO_URL})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            question = str(body.get("question", "")).strip()
            as_of = str(body.get("as_of", "")).strip()
            if not question or not as_of:
                self._send(400, {"error": "bad_request", "message": "Please provide both a question and an as_of date."})
                return
            if len(as_of) == 10:
                as_of = f"{as_of}T00:00:00Z"
            bankroll = max(100.0, float(body.get("bankroll", 1000.0)))
            model_alias = str(body.get("model", "deepseek-v4.1-flash"))
            actual_outcome = body.get("outcome")  # "yes", "no", or None

            spec = resolve_spec(model_alias)
            q = {"id": "live-demo", "domain": "live", "question": question, "as_of": as_of}
            session = JevlinToolSession(Client(), as_of)
            langfuse_enabled = bool(os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"))
            pred, _raw, meta = call_model(
                spec,
                q,
                bankroll,
                tool_session=session,
                session_id="vercel-live-demo",
                condition="dated_search",
                round_num=1,
                public_trace=langfuse_enabled,
            )
            cite_audit = check_citations(pred["citations"], session.seen_sources, as_of)

            won = None
            pnl = None
            if actual_outcome in ("yes", "no"):
                won = (pred["prediction"] == "YES") == (actual_outcome == "yes")
                pnl = pred["bet_amount"] if won else -pred["bet_amount"]

            trace_id = meta.get("langfuse_trace_id") if langfuse_enabled else None
            trace_url = meta.get("langfuse_trace_url") if langfuse_enabled else None
            if langfuse_enabled:
                get_client().flush()

            self._send(200, {
                "prediction": pred["prediction"],
                "bet_amount": pred["bet_amount"],
                "reasoning": pred["reasoning"],
                "citations": pred["citations"],
                "p_yes_logprob": meta.get("p_yes_logprob"),
                "won": won,
                "pnl": pnl,
                "cutoff_violations": meta.get("cutoff_violations", 0),
                "citation_audit": cite_audit,
                "tool_calls": meta.get("tool_calls", []),
                "usage": meta.get("usage", {}),
                "jevlin_usage": meta.get("jevlin_usage", {}),
                "model": spec.model_id,
                "langfuse_trace_id": trace_id,
                "langfuse_trace_url": trace_url,
            })
        except Exception as err:
            if _is_credit_error(err):
                self._send(402, {"error": "out_of_credits", "message": OUT_OF_CREDITS_MSG, "repo_url": REPO_URL})
                return
            self._send(500, {"error": "server_error", "message": str(err)})
