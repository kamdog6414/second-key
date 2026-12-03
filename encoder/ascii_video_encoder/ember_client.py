"""Ember live client — wired to /Users/yourfirstmemory/.musekey (Meta Model API https://api.meta.ai/v1).

The key file contains a single line LLM_* token (see receipts/musekey-file-*).
All live calls use Bearer auth against api.meta.ai/v1/chat/completions (OpenAI-compatible)
and fallback to /responses for lightweight evaluation.

Pricing: $0.10/M input, $0.50/M output (Nov 2026 Ember launch).
This module is dependency-free (stdlib urllib) so train/benchmark never block on pip.
"""
from __future__ import annotations
import json
import os
import pathlib
import time
import urllib.request
import urllib.error
from typing import Dict, List, Optional, Any

DEFAULT_KEY_FILE = pathlib.Path("/Users/yourfirstmemory/.musekey")
BASE_URL = "https://api.meta.ai/v1"
DEFAULT_MODEL = "muse-ember-1.0"
EMBER_INPUT_PER_M = 0.10
EMBER_OUTPUT_PER_M = 0.50

def load_api_key(key_file: Optional[str | pathlib.Path] = None, env_names: tuple[str, ...] = ("META_API_KEY", "MUSE_API_KEY", "LLM_API_KEY", "MUSE_KEY")) -> str:
    """Load API key from explicit file, env, or default ~/.musekey locations. Returns stripped token."""
    candidates: List[pathlib.Path] = []
    if key_file is not None:
        candidates.append(pathlib.Path(key_file))
    # env precedence over file but file is canonical per user request
    for env in env_names:
        if os.environ.get(env):
            return os.environ[env].strip()
    # user-specified canonical path first
    candidates.append(DEFAULT_KEY_FILE)
    candidates.append(pathlib.Path.home() / ".musekey")
    candidates.append(pathlib.Path("~/.musekey").expanduser())
    candidates.append(pathlib.Path("/Users/yourfirstmemory/.musekey"))
    for p in candidates:
        try:
            if p.exists():
                txt = p.read_text().strip()
                # key is single-line LLM_...; may have trailing newline
                lines = [l.strip() for l in txt.splitlines() if l.strip()]
                if lines:
                    return lines[0]
        except Exception:
            continue
    raise FileNotFoundError(
        f"No API key found at {DEFAULT_KEY_FILE} (checked env {env_names} and files {candidates})"
    )

def _http_post_json(url: str, api_key: str, payload: dict, timeout: float = 30.0, retries: int = 3) -> tuple[dict, dict]:
    """POST JSON, returns (json_body, headers). Handles 429/5xx retry with backoff."""
    data = json.dumps(payload).encode("utf-8")
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                data=data,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json", "Accept": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read()
                headers = dict(resp.headers)
                j = json.loads(body.decode("utf-8"))
                return j, headers
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace") if hasattr(e, "read") else str(e)
            last_err = e
            if e.code in (401, 403, 404):
                raise RuntimeError(f"{url} HTTP {e.code}: {body[:2000]}") from e
            # retryable
            if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                wait = 0.8 * (2 ** attempt)
                time.sleep(wait)
                continue
            raise RuntimeError(f"{url} HTTP {e.code}: {body[:2000]}") from e
        except Exception as e:
            last_err = e
            if attempt < retries - 1:
                time.sleep(0.5 * (2 ** attempt))
                continue
            raise
    raise RuntimeError(f"failed {url} after {retries}: {last_err}")

def _cost_usd(prompt_tokens: int, completion_tokens: int) -> float:
    return (prompt_tokens / 1_000_000 * EMBER_INPUT_PER_M) + (completion_tokens / 1_000_000 * EMBER_OUTPUT_PER_M)

class EmberClient:
    """Thin live client for Muse Ember via Meta Model API."""

    def __init__(self, key_file: Optional[str | pathlib.Path] = None, api_key: Optional[str] = None, model: str = DEFAULT_MODEL, base_url: str = BASE_URL):
        self.key_file = key_file
        self.api_key = api_key.strip() if api_key else load_api_key(key_file)
        if not self.api_key:
            raise ValueError("empty API key")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_cost = 0.0
        self.calls = []

    def chat(self, messages: List[Dict[str, str]], max_tokens: int = 512, temperature: float = 0.0, model: Optional[str] = None) -> Dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        payload = {"model": model or self.model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
        t0 = time.perf_counter()
        j, hdr = _http_post_json(url, self.api_key, payload)
        dt = time.perf_counter() - t0
        usage = j.get("usage", {}) or {}
        pt = int(usage.get("prompt_tokens") or j.get("usage", {}).get("input_tokens") or 0)
        # Responses API uses input_tokens/output_tokens
        if not pt and "input_tokens" in usage:
            pt = int(usage["input_tokens"])
        ct = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
        if not ct and "output_tokens" in usage:
            ct = int(usage["output_tokens"])
        cost = _cost_usd(pt, ct)
        self.total_prompt_tokens += pt
        self.total_completion_tokens += ct
        self.total_cost += cost
        self.calls.append({"model": model or self.model, "prompt_tokens": pt, "completion_tokens": ct, "cost": cost, "latency_ms": round(dt*1000,1), "id": j.get("id")})
        return {"raw": j, "usage": usage, "cost": cost, "latency_ms": round(dt*1000,1), "headers": hdr}

    def chat_text(self, messages: List[Dict[str, str]], **kw) -> str:
        out = self.chat(messages, **kw)
        try:
            return out["raw"]["choices"][0]["message"]["content"] or ""
        except Exception:
            return str(out["raw"])[:2000]

    def responses(self, input_text: str, max_output_tokens: int = 512, model: Optional[str] = None) -> Dict[str, Any]:
        url = f"{self.base_url}/responses"
        payload = {"model": model or self.model, "input": [{"role":"user","content":input_text}], "max_output_tokens": max_output_tokens}
        t0 = time.perf_counter()
        j, hdr = _http_post_json(url, self.api_key, payload)
        dt = time.perf_counter() - t0
        usage = j.get("usage", {}) or {}
        pt = int(usage.get("input_tokens") or 0)
        ct = int(usage.get("output_tokens") or 0)
        cost = _cost_usd(pt, ct)
        self.total_prompt_tokens += pt
        self.total_completion_tokens += ct
        self.total_cost += cost
        self.calls.append({"model": model or self.model, "prompt_tokens": pt, "completion_tokens": ct, "cost": cost, "latency_ms": round(dt*1000,1), "id": j.get("id")})
        # extract text
        txt = ""
        try:
            for item in j.get("output", []):
                if item.get("type") == "message":
                    for c in item.get("content", []):
                        if c.get("type") == "output_text":
                            txt += c.get("text","")
        except Exception:
            pass
        return {"raw": j, "text": txt, "usage": usage, "cost": cost, "latency_ms": round(dt*1000,1)}

    def summary(self) -> Dict[str, Any]:
        return {"calls": len(self.calls), "prompt_tokens": self.total_prompt_tokens, "completion_tokens": self.total_completion_tokens, "total_cost_usd": round(self.total_cost,6), "details": self.calls, "key_file": str(self.key_file) if self.key_file else str(DEFAULT_KEY_FILE), "model": self.model}

def verify_key(key_file: Optional[str | pathlib.Path] = None, timeout: float = 15.0) -> Dict[str, Any]:
    """GET /models to prove key is valid without burning tokens."""
    key = load_api_key(key_file)
    url = f"{BASE_URL}/models"
    req = urllib.request.Request(url, method="GET", headers={"Authorization": f"Bearer {key}", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        j = json.loads(r.read().decode())
        ids = [d["id"] for d in j.get("data", [])]
        return {"status": r.status, "models": ids, "has_ember": "muse-ember-1.0" in ids, "key_prefix": key[:12]+"..."}

if __name__ == "__main__":
    import argparse, json as _j
    ap = argparse.ArgumentParser(description="Ember live client verify")
    ap.add_argument("--key-file", default=str(DEFAULT_KEY_FILE))
    ap.add_argument("--verify", action="store_true", help="GET /models to prove key")
    ap.add_argument("--prompt", default="Reply with exactly the single word: pong")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()
    if args.verify:
        print(_j.dumps(verify_key(args.key_file), indent=2))
    else:
        c = EmberClient(key_file=args.key_file, model=args.model)
        out = c.chat_text([{"role":"user","content": args.prompt}], max_tokens=50)
        print(f"reply: {out!r}")
        print(_j.dumps(c.summary(), indent=2))
