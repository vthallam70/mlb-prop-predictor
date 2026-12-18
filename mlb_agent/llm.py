"""Chat models the agent can use.

OllamaClient runs a free local model (no API key, no cost). ScriptedClient
replays fixed replies so the agent loop can be tested offline.

Every client takes messages in one format and returns one reply dict:
    {"content": str, "tool_calls": [{"name": str, "arguments": dict}, ...]}
"""

from __future__ import annotations

import json
import os

import requests


class OllamaClient:
    def __init__(self, model: str | None = None, host: str | None = None, post=requests.post):
        self.model = model or os.environ.get("MLB_AGENT_MODEL", "qwen2.5:3b")
        self.host = (host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self._post = post

    def chat(self, messages: list[dict], tools: list[dict]) -> dict:
        body = {
            "model": self.model,
            "messages": [self._to_ollama(m) for m in messages],
            "tools": [{"type": "function", "function": t} for t in tools],
            "stream": False,
            "options": {"temperature": 0},
        }
        resp = self._post(f"{self.host}/api/chat", json=body, timeout=300)
        resp.raise_for_status()
        msg = resp.json().get("message", {})
        calls = []
        for c in msg.get("tool_calls") or []:
            fn = c.get("function", {})
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            calls.append({"name": fn.get("name", ""), "arguments": args})
        return {"content": msg.get("content", "") or "", "tool_calls": calls}

    @staticmethod
    def _to_ollama(m: dict) -> dict:
        if m["role"] == "assistant" and m.get("tool_calls"):
            return {"role": "assistant", "content": m.get("content", ""),
                    "tool_calls": [{"function": {"name": c["name"], "arguments": c["arguments"]}}
                                   for c in m["tool_calls"]]}
        if m["role"] == "tool":
            return {"role": "tool", "content": m["content"], "tool_name": m["name"]}
        return {"role": m["role"], "content": m["content"]}


class ScriptedClient:
    """Returns the given replies in order and records what it was sent."""

    def __init__(self, replies: list[dict]):
        self.replies = list(replies)
        self.seen: list[list[dict]] = []

    def chat(self, messages: list[dict], tools: list[dict]) -> dict:
        self.seen.append([dict(m) for m in messages])
        if not self.replies:
            return {"content": "(script ended)", "tool_calls": []}
        r = self.replies.pop(0)
        return {"content": r.get("content", ""), "tool_calls": r.get("tool_calls", [])}
