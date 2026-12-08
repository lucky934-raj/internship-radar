import json
import os

import pytest

from eval.replay import LLMCallError, RecordingLLM, ReplayMiss, recording_key

MSGS = [{"role": "system", "content": "extract"}, {"role": "user", "content": "Listing: X"}]
SCHEMA = {"type": "object"}


class FakeInner:
    model = "fake:1b"

    def __init__(self, content='{"a": 1}'):
        self.content = content
        self.calls = 0

    def chat(self, messages, format=None):
        self.calls += 1
        return {"role": "assistant", "content": self.content}


def test_record_then_replay_without_the_model(tmp_path):
    path = tmp_path / "rec.jsonl"
    inner = FakeInner()
    rec = RecordingLLM(str(path), "record", inner=inner)
    assert rec.chat_json(MSGS, SCHEMA) == {"a": 1} and inner.calls == 1
    replay = RecordingLLM(str(path), "replay", model="fake:1b")   # no live client at all
    assert replay.chat_json(MSGS, SCHEMA) == {"a": 1} and replay.hits == 1


def test_replay_miss_is_an_error_not_a_live_call(tmp_path):
    rec = RecordingLLM(str(tmp_path / "none.jsonl"), "replay", model="fake:1b")
    with pytest.raises(ReplayMiss):
        rec.chat_json(MSGS, SCHEMA)


def test_prompt_schema_and_model_are_part_of_the_key():
    k = recording_key("m", MSGS, SCHEMA)
    assert k != recording_key("m2", MSGS, SCHEMA)
    assert k != recording_key("m", [{"role": "system", "content": "extract!"}] + MSGS[1:], SCHEMA)
    assert k != recording_key("m", MSGS, {"type": "object", "required": []})
    assert k == recording_key("m", [dict(m) for m in MSGS], dict(SCHEMA))


def test_malformed_model_output_is_replayed_verbatim(tmp_path):
    path = tmp_path / "rec.jsonl"
    RecordingLLM(str(path), "record", inner=FakeInner('{"a": ')).raw(MSGS, SCHEMA)
    replay = RecordingLLM(str(path), "replay", model="fake:1b")
    assert replay.raw(MSGS, SCHEMA) == '{"a": '
    with pytest.raises(json.JSONDecodeError):
        replay.chat_json(MSGS, SCHEMA)


def test_recordings_file_is_not_private(tmp_path):
    # Regression: mkstemp's 0600 mode leaked through os.replace into the committed file.
    path = tmp_path / "rec.jsonl"
    old = os.umask(0o022)
    try:
        RecordingLLM(str(path), "record", inner=FakeInner()).raw(MSGS, SCHEMA)
    finally:
        os.umask(old)
    assert path.stat().st_mode & 0o777 == 0o644


def test_live_mode_writes_nothing(tmp_path):
    path = tmp_path / "rec.jsonl"
    RecordingLLM(str(path), "live", inner=FakeInner()).chat_json(MSGS, SCHEMA)
    assert not path.exists()


def test_recordings_file_is_sorted_and_rerecording_replaces(tmp_path):
    path = tmp_path / "rec.jsonl"
    inner = FakeInner('{"v": 1}')
    rec = RecordingLLM(str(path), "record", inner=inner)
    rec.raw(MSGS, SCHEMA)
    rec.raw([MSGS[0], {"role": "user", "content": "Listing: Y"}], SCHEMA)
    inner.content = '{"v": 2}'
    calls = inner.calls
    RecordingLLM(str(path), "record", inner=inner).raw(MSGS, SCHEMA)          # already recorded: reused
    assert inner.calls == calls
    assert RecordingLLM(str(path), "replay", model="fake:1b").chat_json(MSGS, SCHEMA) == {"v": 1}
    RecordingLLM(str(path), "record", inner=inner, refresh=True).raw(MSGS, SCHEMA)
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    assert len(lines) == 2 and [x["key"] for x in lines] == sorted(x["key"] for x in lines)
    assert RecordingLLM(str(path), "replay", model="fake:1b").chat_json(MSGS, SCHEMA) == {"v": 2}


class TimingOut(FakeInner):
    def chat(self, messages, format=None):
        raise TimeoutError("timed out")


def test_failed_call_is_an_error_and_never_recorded(tmp_path):
    # Regression: timeouts under load were swallowed as "extraction failed" and the run exited 0.
    path = tmp_path / "rec.jsonl"
    with pytest.raises(LLMCallError):
        RecordingLLM(str(path), "record", inner=TimingOut()).raw(MSGS, SCHEMA)
    assert not path.exists()


def test_bad_arguments():
    with pytest.raises(ValueError):
        RecordingLLM("x", "bogus", model="m")
    with pytest.raises(ValueError):
        RecordingLLM("x", "record", model="m")      # record needs a live client
    with pytest.raises(ValueError):
        RecordingLLM("x", "replay")                  # model is part of the key
