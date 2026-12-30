"""Vercel Python serverless endpoint reusing the exact backend Jevlin + OpenRouter + audit code."""
from __future__ import annotations

from collections import defaultdict, deque
from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jevlin import Client
from jevlin.errors import JevlinError
from langfuse import get_client

from src.config import ModelSpec
from src.helpers import check_citations
from src.models import call_model
from src.tools import JevlinToolSession

FREE_DEMO_MODELS: dict[str, ModelSpec] = {
    "gemma-4-31b:free": ModelSpec(alias="gemma-4-31b:free", model_id="google/gemma-4-31b-it:free", default_effort="", supports_seed=False, send_top_p=True),
    "glm-5.3:free": ModelSpec(alias="glm-5.3:free", model_id="z-ai/glm-5.3:free", default_effort="low", supports_seed=False, send_top_p=True),
    "nemotron-3-ultra:free": ModelSpec(alias="nemotron-3-ultra:free", model_id="nvidia/nemotron-3-ultra-550b-a55b:free", default_effort="low", supports_seed=False, send_top_p=True),
    "intellect-4:free": ModelSpec(alias="intellect-4:free", model_id="prime-intellect/intellect-4:free", default_effort="low", supports_seed=False, send_top_p=True),
    "openrouter/free": ModelSpec(alias="openrouter/free", model_id="openrouter/free", default_effort="", supports_seed=False, send_top_p=True),
}
DEFAULT_DEMO_MODEL = "gemma-4-31b:free"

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
MAX_BODY_BYTES = 4096
MAX_QUESTION_CHARS = 300
MAX_TOOL_TURNS = 5
IP_WINDOW_SHORT = (600, 5)     # 5 requests per 10 minutes per IP
IP_WINDOW_DAY = (86400, 20)    # 20 requests per 24 hours per IP
GLOBAL_WINDOW_DAY = (86400, 100)  # 100 requests per 24 hours per warm instance
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}:\d{2}Z)?$")

_rl_lock = threading.Lock()
_ip_hits: dict[str, deque[float]] = defaultdict(deque)
_global_hits: deque[float] = deque()


def _check_rate_limit(ip: str) -> tuple[bool, int, str]:
    """Return (allowed, retry_after_seconds, message) using sliding windows."""
    now = time.monotonic()
    with _rl_lock:
        while _global_hits and now - _global_hits[0] > GLOBAL_WINDOW_DAY[0]:
            _global_hits.popleft()
        if len(_global_hits) >= GLOBAL_WINDOW_DAY[1]:
            retry = max(1, int(GLOBAL_WINDOW_DAY[0] - (now - _global_hits[0])))
            return False, retry, "Live demo daily limit reached. Please try again later or run it locally from GitHub."

        hits = _ip_hits[ip]
        while hits and now - hits[0] > IP_WINDOW_DAY[0]:
            hits.popleft()
        if len(hits) >= IP_WINDOW_DAY[1]:
            retry = max(1, int(IP_WINDOW_DAY[0] - (now - hits[0])))
            return False, retry, "Daily limit reached (20 requests / 24h per visitor). Try again later or run locally from GitHub."

        recent_short = [t for t in hits if now - t <= IP_WINDOW_SHORT[0]]
        if len(recent_short) >= IP_WINDOW_SHORT[1]:
            retry = max(1, int(IP_WINDOW_SHORT[0] - (now - recent_short[0])))
            return False, retry, "Too many requests — limit is 5 forecasts per 10 minutes. Please wait a bit."

        hits.append(now)
        _global_hits.append(now)
        return True, 0, ""


class handler(BaseHTTPRequestHandler):
    def _client_ip(self) -> str:
        fwd = self.headers.get("X-Forwarded-For", "")
        if fwd:
            return fwd.split(",")[0].strip()
        return self.headers.get("X-Real-IP") or (self.client_address[0] if self.client_address else "unknown")

    def _cors_headers(self) -> None:
        origin = self.headers.get("Origin", "")
        if origin in ALLOWED_ORIGINS:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Vary", "Origin")

    def do_OPTIONS(self) -> None:
        origin = self.headers.get("Origin", "")
        if origin and origin not in ALLOWED_ORIGINS:
            self.send_response(403)
            self.end_headers()
            return
        self.send_response(204)
        self._cors_headers()
        self.end_headers()

    def _send(self, code: int, payload: dict[str, Any], extra_headers: dict[str, str] | None = None) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self._cors_headers()
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        origin = self.headers.get("Origin", "")
        if origin and origin not in ALLOWED_ORIGINS:
            self._send(403, {"error": "forbidden_origin", "message": "Origin is not allowed to call this demo endpoint."})
            return
        if not os.environ.get("JEVLIN_API_KEY") or not os.environ.get("OPENROUTER_API_KEY"):
            self._send(503, {"error": "missing_keys", "message": "Demo API keys are not configured on this deployment.", "repo_url": REPO_URL})
            return
        allowed, retry_after, limit_msg = _check_rate_limit(self._client_ip())
        if not allowed:
            self._send(
                429,
                {"error": "rate_limited", "message": limit_msg, "repo_url": REPO_URL},
                extra_headers={"Retry-After": str(retry_after)},
            )
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > MAX_BODY_BYTES:
                self._send(413, {"error": "payload_too_large", "message": "Request body too large."})
                return
            body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            question = str(body.get("question", "")).strip()
            as_of = str(body.get("as_of", "")).strip()
            if not question or not as_of:
                self._send(400, {"error": "bad_request", "message": "Please provide both a question and an as_of date."})
                return
            if len(question) > MAX_QUESTION_CHARS:
                self._send(400, {"error": "bad_request", "message": f"Question must be {MAX_QUESTION_CHARS} characters or fewer."})
                return
            if not DATE_RE.match(as_of):
                self._send(400, {"error": "bad_request", "message": "as_of must be YYYY-MM-DD or RFC 3339 UTC."})
                return
            if len(as_of) == 10:
                as_of = f"{as_of}T00:00:00Z"
            bankroll = min(1000.0, max(100.0, float(body.get("bankroll", 1000.0))))
            model_alias = str(body.get("model", DEFAULT_DEMO_MODEL)).strip() or DEFAULT_DEMO_MODEL
            actual_outcome = body.get("outcome")  # "yes", "no", or None

            spec = FREE_DEMO_MODELS.get(model_alias)
            if spec is None:
                self._send(400, {
                    "error": "model_not_allowed",
                    "message": f"Only free OpenRouter (:free) models are enabled on the live demo. Choose one of: {sorted(FREE_DEMO_MODELS)}",
                })
                return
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
                max_turns=MAX_TOOL_TURNS,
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
