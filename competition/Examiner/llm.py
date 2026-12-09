"""Minimal OpenAI-compatible chat client shared by run_eval.py and judge.py. Keys come only from the repo-root .env."""
import http.client, json, random, re, socket, sys, time, urllib.error, urllib.request
from pathlib import Path

ENV = Path(__file__).resolve().parents[2] / ".env"
OPENROUTER = "https://openrouter.ai/api/v1"
RETRYABLE = {408, 409, 425, 429, 500, 502, 503, 504, 529}


def key(var):
    """The value of var from .env (else from the process environment); never printed."""
    import os
    env = dict(re.findall(r"^([A-Z_]+)=(.*)$", ENV.read_text(encoding="utf-8"), re.M)) if ENV.exists() else {}
    value = (env.get(var) or os.environ.get(var, "")).strip().strip("\"'")
    return value or sys.exit(f"{var} is empty in {ENV} and the environment")


def keep_alive(connect=socket.create_connection):
    """Probe idle connections every 20 s: a call is silent for minutes, and some networks (phone hotspots) drop it."""
    def opened(*args, **kwargs):
        s = connect(*args, **kwargs)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        s.setsockopt(socket.IPPROTO_TCP, getattr(socket, "TCP_KEEPIDLE", None) or socket.TCP_KEEPALIVE, 20)   # macOS name
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 20)
        return s
    socket.create_connection = opened


def chat(base_url, api_key, body, tries=6, timeout=900):
    """One chat completion as a dict; retries rate limits, busy servers and dropped connections."""
    url = base_url.rstrip("/") + "/chat/completions"
    for n in range(tries):
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                         headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"})
            return json.load(urllib.request.urlopen(req, timeout=timeout))
        except urllib.error.HTTPError as e:
            if e.code not in RETRYABLE:
                raise RuntimeError(f"HTTP {e.code}: {e.read()[:300]!r}") from None
            try:                                    # Retry-After may also be an HTTP date; then back off as usual
                delay = float(e.headers.get("Retry-After") or 0)
            except ValueError:
                delay = 0
            delay = delay or min(60, 2 ** n) + random.random()
        except (OSError, ValueError, http.client.HTTPException):
            delay = min(60, 2 ** n) + random.random()
        time.sleep(delay)
    raise RuntimeError(f"gave up after {tries} tries")
