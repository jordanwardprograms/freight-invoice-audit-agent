"""Thin wrapper around the Anthropic Messages API with a disk cache.

The cache key is a hash of the full request, so re-running an eval with the
same model, prompt, and data costs nothing and returns identical outputs.
That makes results reproducible and lets anyone re-score a run offline.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

CACHE_DIR = Path(os.environ.get("FREIGHT_AUDIT_CACHE", ".cache/llm"))
DEFAULT_MODEL = os.environ.get("FREIGHT_AUDIT_MODEL", "claude-haiku-5-5")


class LLM:
    def __init__(self, model: str = DEFAULT_MODEL, temperature: float = 0.0, max_tokens: int = 2000,
                 client=None, use_cache: bool = True):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.use_cache = use_cache
        if client is None:
            import anthropic  # imported lazily so the rules baseline runs without it
            client = anthropic.Anthropic()
        self.client = client

    def create(self, system: str, messages: list[dict], tools: list[dict] | None = None) -> dict:
        """Returns {"content": [blocks as dicts], "stop_reason", "usage": {...}, "latency_s", "cached"}."""
        req = {"model": self.model, "system": system, "messages": messages, "max_tokens": self.max_tokens,
               "temperature": self.temperature}
        if tools:
            req["tools"] = tools
        key = hashlib.sha256(json.dumps(req, sort_keys=True).encode()).hexdigest()
        path = CACHE_DIR / f"{key}.json"
        if self.use_cache and path.exists():
            return json.loads(path.read_text()) | {"cached": True}
        t0 = time.time()
        try:
            resp = self.client.messages.create(**req)
        except Exception as e:  # some models reject sampling params; retry once without
            if "temperature" not in str(e):
                raise
            resp = self.client.messages.create(**{k: v for k, v in req.items() if k != "temperature"})
        out = {
            "content": [_clean_block(b.model_dump() if hasattr(b, "model_dump") else dict(b)) for b in resp.content],
            "stop_reason": resp.stop_reason,
            "usage": {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens},
            "latency_s": round(time.time() - t0, 3),
        }
        if self.use_cache:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(out))
        return out | {"cached": False}


def _clean_block(b: dict) -> dict:
    """Keep only the fields the API accepts when a block is sent back in history."""
    if b.get("type") == "text":
        return {"type": "text", "text": b["text"]}
    if b.get("type") == "tool_use":
        return {"type": "tool_use", "id": b["id"], "name": b["name"], "input": b["input"]}
    return b


def text_of(content: list[dict]) -> str:
    return "".join(b.get("text", "") for b in content if b.get("type") == "text")


def parse_json(text: str) -> dict:
    """Pull the first JSON object out of a model reply (tolerates code fences)."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object in model output")
    return json.loads(text[start:end + 1])
