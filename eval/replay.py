"""Record and replay LLM extraction outputs so evaluations are reproducible.

Modes
  live    call the model, store nothing
  record  call the model for requests not yet recorded and store each raw reply
          in a JSONL file (refresh=True re-records everything, e.g. after a model update)
  replay  never call the model; a missing recording is an error, not a live call

A failed call (timeout, connection error) raises LLMCallError. It is never
stored and must never be mistaken for the model returning bad output.

Each recording is keyed by a hash of (model, messages, schema). The listing text
and the prompt are part of the messages, so changing the prompt or the schema
gives new keys and forces a re-record. Changing only the validators in
app/extract.py keeps the keys, which is what lets us measure validator changes
on exactly the same model outputs.

The raw reply string is stored (not the parsed dict), so replay also reproduces
malformed JSON from the model.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from typing import Any, Optional

MODES = ("live", "record", "replay")


class ReplayMiss(KeyError):
    """Replay mode was asked for an output that was never recorded."""


class LLMCallError(RuntimeError):
    """The model could not be reached or did not answer (not a bad answer)."""


def recording_key(model: str, messages: list[dict], schema: Any) -> str:
    payload = json.dumps({"model": model, "messages": messages, "schema": schema},
                         sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


class RecordingLLM:
    """Drop-in for OllamaClient where extraction only needs `chat_json`.

    `inner` must provide `chat(messages, format=schema) -> {"content": str}`;
    it is not needed (and may be None) in replay mode.
    """

    def __init__(self, path: str, mode: str = "replay", model: Optional[str] = None, inner=None,
                 model_digest: Optional[str] = None, refresh: bool = False):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if mode != "replay" and inner is None:
            raise ValueError(f"mode {mode!r} needs a live client")
        self.path = path
        self.mode = mode
        self.inner = inner
        self.model = model or getattr(inner, "model", None)
        self.model_digest = model_digest  # stored with new recordings; not part of the key
        self.refresh = refresh
        if not self.model:
            raise ValueError("model name is required (it is part of the recording key)")
        self._records: dict[str, dict] = self._load(path) if path and os.path.exists(path) else {}
        self.hits = self.misses = self.calls = 0

    @staticmethod
    def _load(path: str) -> dict[str, dict]:
        records = {}
        with open(path, encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                if not line.strip():
                    continue
                rec = json.loads(line)
                if "key" not in rec or "content" not in rec:
                    raise ValueError(f"{path}:{n}: recording needs 'key' and 'content'")
                records[rec["key"]] = rec
        return records

    def _save(self) -> None:
        """Rewrite the file atomically, sorted by key so diffs stay small."""
        directory = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(directory, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for key in sorted(self._records):
                f.write(json.dumps(self._records[key], ensure_ascii=False, sort_keys=True) + "\n")
        # mkstemp creates the file as 0600; give it normal permissions (0644 minus umask)
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(tmp, 0o644 & ~umask)
        os.replace(tmp, self.path)

    def digests(self) -> list[str]:
        """Distinct model digests in the loaded recordings (to spot a silently re-pulled model)."""
        return sorted({r.get("model_digest") or "unknown" for r in self._records.values()})

    def raw(self, messages: list[dict], schema: Any) -> str:
        """The model's raw reply text for this request."""
        key = recording_key(self.model, messages, schema)
        if self.mode == "replay":
            rec = self._records.get(key)
            if rec is None:
                self.misses += 1
                raise ReplayMiss(f"no recording for key {key[:12]} (model {self.model}) in {self.path}; "
                                 f"re-run with --mode record")
            self.hits += 1
            return rec["content"]
        if self.mode == "record" and not self.refresh and key in self._records:
            self.hits += 1
            return self._records[key]["content"]
        self.calls += 1
        try:
            content = self.inner.chat(messages, format=schema).get("content", "")
        except Exception as e:
            raise LLMCallError(f"{type(e).__name__}: {e}") from e
        if self.mode == "record":
            user = next((m["content"] for m in messages if m.get("role") == "user"), "")
            system = next((m["content"] for m in messages if m.get("role") == "system"), "")
            self._records[key] = {
                "key": key, "model": self.model, "model_digest": self.model_digest, "content": content,
                "prompt_sha": _sha(system + json.dumps(schema, sort_keys=True)),
                "input_sha": _sha(user),
                "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            self._save()
        return content

    def chat_json(self, messages: list[dict], schema: Any) -> dict:
        return json.loads(self.raw(messages, schema))
