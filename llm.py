"""
DeepSeek client for the data pipeline.

Deliberately separate from backend/llm_clients/. That package is on the production
serving path; the data pipeline should not be able to break it, and it has no DeepSeek
provider anyway. This is a thin OpenAI-compatible wrapper over api.deepseek.com.

MEASURED (2026-08-01, deepseek-v4-flash):

    default (thinking on)   3.1s   in=148  reasoning=190  completion=231
    thinking disabled       1.2s   in= 69  reasoning=  0  completion= 44

V4 Flash is a REASONING model. Left alone it spends most of its token budget thinking —
and with a small max_tokens it burns the whole budget and returns EMPTY content. For the
mechanical extraction this pipeline does (pull structured fields out of a profile), the
reasoning adds nothing and costs 5x the output tokens and 2.6x the latency, so thinking
is disabled by default.

Keep it ON for genuinely evaluative work — the relevance grader in data/grade.py asks for
six sub-scores and a holistic judgement, which is exactly the shape reasoning helps with.
Pass `thinking=True` there and measure whether it earns its cost.

Keys load from job_ranker/.env, which is covered by the root .gitignore. Do NOT put keys
in backend/keys.py — that file is tracked and committed.
"""
from __future__ import annotations

import json
import os
import random
import re
import threading
import time
from pathlib import Path
from typing import Any

import httpx

ENV_PATH = Path(__file__).resolve().parent / ".env"

MODEL_FLASH = "deepseek-v4-flash"
MODEL_PRO = "deepseek-v4-pro"
DEFAULT_MODEL = MODEL_FLASH


def load_env(path: Path = ENV_PATH) -> dict[str, str]:
    """Parse a .env without adding a python-dotenv dependency."""
    values: dict[str, str] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            values[key.strip()] = value.strip().strip('"').strip("'")
    for key in ("DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL"):
        if os.environ.get(key):
            values[key] = os.environ[key]
    return values


_FENCE = re.compile(r"^```[a-zA-Z]*\n?|\n?```\s*$")


def parse_json(text: str | None) -> dict | None:
    """Tolerant JSON extraction. Handles fenced blocks and trailing prose."""
    if not text or not isinstance(text, str):
        return None
    stripped = _FENCE.sub("", text.strip()).strip()
    candidates = [stripped]
    start, end = stripped.find("{"), stripped.rfind("}")
    if start >= 0 and end > start:
        candidates.append(stripped[start:end + 1])
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except (json.JSONDecodeError, ValueError):
            continue
    return None


class DeepSeek:
    """Thread-safe chat client with retry, usage accounting and a cost estimate.

    One httpx.Client is shared across threads (httpx is thread-safe and pools
    connections), which matters at the 64-worker concurrency the data pipeline uses.
    """

    def __init__(self, api_key: str | None = None, base_url: str | None = None,
                 model: str = DEFAULT_MODEL, timeout: float = 180.0,
                 max_connections: int = 256):
        # max_connections is a HARD ceiling on real concurrency: httpx queues anything
        # beyond it, so a pool smaller than the caller's worker count silently caps
        # throughput no matter how many threads are running. Callers that scale workers
        # must pass a matching pool — see get_client(max_connections=...).
        env = load_env()
        self.api_key = api_key or env.get("DEEPSEEK_API_KEY")
        if not self.api_key:
            raise RuntimeError(
                "No DeepSeek key. Set DEEPSEEK_API_KEY in job_ranker/.env or the "
                "environment.")
        self.base_url = (base_url or env.get("DEEPSEEK_BASE_URL")
                         or "https://api.deepseek.com").rstrip("/")
        self.model = model
        self.max_connections = max_connections
        self.client = httpx.Client(
            timeout=timeout,
            limits=httpx.Limits(max_connections=max_connections,
                                max_keepalive_connections=max_connections),
        )
        self._lock = threading.Lock()
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.reasoning_tokens = 0
        self.cached_tokens = 0
        self.calls = 0
        self.failures = 0

    # -- core -------------------------------------------------------------------

    def chat(self, system: str, prompt: str, *, temperature: float = 1.0,
             max_tokens: int = 2400, json_mode: bool = True,
             thinking: bool = False, attempts: int = 4,
             model: str | None = None) -> str | None:
        """Return the assistant's content, or None after `attempts` failures."""
        body: dict[str, Any] = {
            "model": model or self.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if not thinking:
            # Verified to work and to zero out reasoning_tokens. Without it a reasoning
            # model can consume the entire max_tokens budget thinking and return "".
            body["thinking"] = {"type": "disabled"}

        for attempt in range(attempts):
            try:
                response = self.client.post(
                    f"{self.base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {self.api_key}",
                             "Content-Type": "application/json"},
                    json=body,
                )
                if response.status_code == 429 or response.status_code >= 500:
                    time.sleep(min(30.0, 2.0 * (2 ** attempt)) * (0.5 + random.random()))
                    continue
                if response.status_code != 200:
                    with self._lock:
                        self.failures += 1
                    if attempt == 0:
                        print(f"  deepseek {response.status_code}: {response.text[:160]}")
                    return None

                payload = response.json()
                self._account(payload.get("usage") or {})
                message = (payload.get("choices") or [{}])[0].get("message") or {}
                content = message.get("content")
                if content:
                    return content
                # Empty content with reasoning tokens burned = the budget ran out mid
                # thought. Retrying with more room is the only fix.
                body["max_tokens"] = min(8000, int(body["max_tokens"] * 1.8))
            except Exception as exc:
                if attempt == attempts - 1:
                    with self._lock:
                        self.failures += 1
                    print(f"  deepseek error: {type(exc).__name__}: {str(exc)[:120]}")
                else:
                    time.sleep(1.5 * (attempt + 1))
        with self._lock:
            self.failures += 1
        return None

    def chat_json(self, system: str, prompt: str, **kwargs) -> dict | None:
        return parse_json(self.chat(system, prompt, **kwargs))

    # -- accounting -------------------------------------------------------------

    def _account(self, usage: dict) -> None:
        details = usage.get("completion_tokens_details") or {}
        with self._lock:
            self.calls += 1
            self.prompt_tokens += usage.get("prompt_tokens", 0)
            self.completion_tokens += usage.get("completion_tokens", 0)
            self.reasoning_tokens += details.get("reasoning_tokens", 0)
            self.cached_tokens += usage.get("prompt_cache_hit_tokens", 0)

    def stats(self) -> dict:
        with self._lock:
            return {
                "calls": self.calls,
                "failures": self.failures,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "reasoning_tokens": self.reasoning_tokens,
                "cached_tokens": self.cached_tokens,
            }

    def balance(self) -> dict | None:
        try:
            response = self.client.get(
                f"{self.base_url}/user/balance",
                headers={"Authorization": f"Bearer {self.api_key}"})
            return response.json() if response.status_code == 200 else None
        except Exception:
            return None

    def report(self) -> None:
        stats = self.stats()
        print(f"  deepseek: {stats['calls']:,} calls, {stats['failures']} failed | "
              f"in {stats['prompt_tokens']:,} (cached {stats['cached_tokens']:,}) | "
              f"out {stats['completion_tokens']:,} "
              f"(reasoning {stats['reasoning_tokens']:,})")
        info = self.balance()
        if info and info.get("balance_infos"):
            print(f"  balance: ${info['balance_infos'][0].get('total_balance')} "
                  f"{info['balance_infos'][0].get('currency')}")


_shared: DeepSeek | None = None
_shared_lock = threading.Lock()


def get_client(model: str = DEFAULT_MODEL,
               max_connections: int | None = None) -> DeepSeek:
    """Process-wide singleton, so the connection pool and usage counters are shared.

    Pass max_connections >= your worker count. The singleton is rebuilt when a LARGER
    pool is asked for, because an undersized pool is invisible — it shows up only as
    throughput that refuses to scale with --workers.
    """
    global _shared
    with _shared_lock:
        if (_shared is None or _shared.model != model
                or (max_connections and _shared.max_connections < max_connections)):
            _shared = DeepSeek(model=model,
                               max_connections=max_connections or 256)
        return _shared


if __name__ == "__main__":
    client = get_client()
    print(client.chat_json(
        "You output strict JSON only.",
        'Return {"ok": true, "model": "<the model you are>"}'))
    client.report()
