"""Minimal client for a local Ollama server (https://ollama.com).

Uses only the standard library, so there is no SDK to install.
Run `ollama pull llama3.2:3b` first (small, fast, supports tool calling).
On a machine with 16 GB+ RAM, llama3.1:8b is more accurate: set OLLAMA_MODEL.
"""
from __future__ import annotations

import json
import urllib.request
from typing import Any, Optional

from .config import settings


class OllamaClient:
    def __init__(self, base_url: Optional[str] = None, model: Optional[str] = None, timeout: int = 120):
        self.base_url = (base_url or settings.ollama_url).rstrip("/")
        self.model = model or settings.ollama_model
        self.timeout = timeout

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict]] = None,
        format: Optional[dict | str] = None,
        temperature: float = 0.0,
    ) -> dict:
        """Returns Ollama's `message` dict: {"role", "content", "tool_calls"?}."""
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        }
        if tools:
            body["tools"] = tools
        if format is not None:
            body["format"] = format  # a JSON schema forces structured output
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read())["message"]

    def chat_json(self, messages: list[dict], schema: dict) -> dict:
        msg = self.chat(messages, format=schema)
        return json.loads(msg["content"])
