"""Offline checks for the voice agent.

Run with:  python tests/test_agent.py

No API keys and no microphone needed. The Groq client and the ElevenLabs HTTP
call are replaced with fakes, so these tests exercise the real pipeline logic:
transcription handling, the LLM tool-calling loop, speech synthesis, the tools,
and that API keys never leak into an error message.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import voice_agent as va  # noqa: E402
import tools as tools_mod  # noqa: E402

failures: list[str] = []


def check(cond: bool, label: str) -> None:
    print(f"  {'PASS' if cond else 'FAIL'}  {label}")
    if not cond:
        failures.append(label)


# ---- fakes ----------------------------------------------------------------


def tool_call(cid, name, **args):
    return SimpleNamespace(id=cid, function=SimpleNamespace(name=name, arguments=json.dumps(args)))


def turn(content="", tool_calls=None):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tool_calls))])


class FakeGroq:
    """Scripts LLM responses and records the transcription request."""

    def __init__(self, scripted=None, transcript="hello there"):
        self._scripted = list(scripted or [])
        self._transcript = transcript
        self.audio = SimpleNamespace(transcriptions=SimpleNamespace(create=self._transcribe))
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._chat))

    def _transcribe(self, **kwargs):
        self.saw_file = kwargs.get("file")
        return SimpleNamespace(text=self._transcript)

    def _chat(self, **kwargs):
        return self._scripted.pop(0)


# ---- tools ----------------------------------------------------------------


def test_calculate():
    print("\ncalculate evaluates safely")
    check(tools_mod.calculate("2 + 3 * 4")["result"] == 14, "respects precedence")
    check(tools_mod.calculate("0.15 * 240")["result"] == 36, "percentage-style math")
    check(tools_mod.calculate("10 / 4")["result"] == 2.5, "division")
    try:
        tools_mod.calculate("__import__('os').system('bad')")
        check(False, "should reject non-arithmetic")
    except tools_mod.ToolError:
        check(True, "rejects non-arithmetic expressions")


def test_get_time():
    print("\nget_current_datetime returns date and time")
    out = tools_mod.get_current_datetime()
    check("date" in out and "time" in out and "iso" in out, "returns date, time and iso")


# ---- ASR ------------------------------------------------------------------


def test_transcribe():
    print("\ntranscribe returns text and validates input")
    client = FakeGroq(transcript="what time is it")
    check(va.transcribe(b"RIFF....", client) == "what time is it", "returns the transcript")
    check(client.saw_file[0] == "speech.wav", "passes a named file to Groq")
    try:
        va.transcribe(b"", client)
        check(False, "should reject empty audio")
    except va.AgentError:
        check(True, "rejects empty audio")


def test_transcribe_empty_result():
    print("\ntranscribe rejects a silent recording")
    client = FakeGroq(transcript="   ")
    try:
        va.transcribe(b"data", client)
        check(False, "should raise on empty transcript")
    except va.AgentError:
        check(True, "raises when no speech is detected")


# ---- LLM + tools ----------------------------------------------------------


def test_respond_plain():
    print("\nrespond returns text when no tool is needed")
    client = FakeGroq([turn(content="Hi, how can I help?")])
    text, used = va.respond([{"role": "user", "content": "hello"}], client)
    check(text == "Hi, how can I help?", "returns the assistant text")
    check(used == [], "no tools used for small talk")


def test_respond_uses_calculator():
    print("\nrespond calls the calculate tool then answers")
    client = FakeGroq([
        turn(tool_calls=[tool_call("c1", "calculate", expression="0.15 * 240")]),
        turn(content="That's 36."),
    ])
    text, used = va.respond([{"role": "user", "content": "what is 15% of 240"}], client)
    check("calculate" in used, "the calculate tool was invoked")
    check(text == "That's 36.", "final spoken answer is returned")


def test_respond_bad_tool_args():
    print("\nrespond survives an invalid tool expression")
    client = FakeGroq([
        turn(tool_calls=[tool_call("c1", "calculate", expression="import os")]),
        turn(content="I couldn't calculate that."),
    ])
    text, used = va.respond([{"role": "user", "content": "calc"}], client)
    check(used == [], "a failing tool is not counted as used")
    check("couldn't" in text.lower(), "the model still produces a reply")


# ---- TTS ------------------------------------------------------------------


def test_synthesize_ok():
    print("\nsynthesize returns audio bytes on success")
    captured = {}
    original = va.requests.post

    def fake_post(url, *a, **k):
        captured["url"] = url
        return SimpleNamespace(status_code=200, content=b"ID3-mp3-bytes")

    va.requests.post = fake_post
    try:
        audio = va.synthesize("hello", api_key="fake", voice_id="voice123")
        check(audio == b"ID3-mp3-bytes", "returns the MP3 bytes")
        check(captured["url"].endswith("/voice123"), "uses the selected voice id")
    finally:
        va.requests.post = original


def test_synthesize_needs_a_voice():
    print("\nsynthesize refuses when no voice is available")
    try:
        va.synthesize("hello", api_key="fake", voice_id=None)
        check(False, "should raise without a voice")
    except va.AgentError as exc:
        check("Voices: Read" in str(exc), "asks the user to enable Voices: Read")


def test_list_voices():
    print("\nlist_voices parses the account voices, premade first")
    original = va.requests.get

    def fake_get(url, *a, **k):
        return SimpleNamespace(
            status_code=200,
            json=lambda: {"voices": [
                {"voice_id": "lib1", "name": "Community", "category": "cloned"},
                {"voice_id": "pre1", "name": "Aria", "category": "premade"},
            ]},
        )

    va.requests.get = fake_get
    try:
        voices = va.list_voices("fake")
        check(len(voices) == 2, "returns all voices")
        check(voices[0]["name"] == "Aria", "premade voice is sorted first")
    finally:
        va.requests.get = original

    # A permission error (non-200) yields an empty list, not a crash.
    va.requests.get = lambda *a, **k: SimpleNamespace(status_code=401, json=lambda: {})
    try:
        check(va.list_voices("fake") == [], "returns empty list when voices cannot be read")
    finally:
        va.requests.get = original


def test_synthesize_needs_key():
    print("\nsynthesize refuses without a key")
    try:
        va.synthesize("hello", api_key="")
        check(False, "should raise without a key")
    except va.AgentError:
        check(True, "raises a clear error when the key is missing")


def test_synthesize_error_hides_key():
    print("\nsynthesize error never leaks the key")
    import os
    os.environ["ELEVENLABS_API_KEY"] = "sk_secretelevenkey123"
    original = va.requests.post

    def boom(*a, **k):
        return SimpleNamespace(
            status_code=401,
            json=lambda: {"detail": {"message": "bad key sk_secretelevenkey123"}},
        )

    va.requests.post = boom
    try:
        va.synthesize("hi", api_key="sk_secretelevenkey123", voice_id="voice123")
        check(False, "should raise on HTTP error")
    except va.AgentError as exc:
        check("sk_secretelevenkey123" not in str(exc), "the key is redacted from the error")
        check("401" in str(exc), "the status code is reported")
    finally:
        va.requests.post = original
        os.environ.pop("ELEVENLABS_API_KEY", None)


if __name__ == "__main__":
    for test in (
        test_calculate,
        test_get_time,
        test_transcribe,
        test_transcribe_empty_result,
        test_respond_plain,
        test_respond_uses_calculator,
        test_respond_bad_tool_args,
        test_synthesize_ok,
        test_synthesize_needs_a_voice,
        test_list_voices,
        test_synthesize_needs_key,
        test_synthesize_error_hides_key,
    ):
        test()

    print()
    if failures:
        print(f"{len(failures)} check(s) failed:")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    print("All checks passed.")
