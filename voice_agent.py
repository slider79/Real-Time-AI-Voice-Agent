"""Core voice-agent pipeline: speech in, speech out.

Three stages, each a thin wrapper over an API:

    transcribe()  audio bytes  -> text     (Groq Whisper)
    respond()     conversation -> text      (Groq LLM, with tool calling)
    synthesize()  text         -> audio      (ElevenLabs)

The stages are separate so each can be tested and swapped independently. The
LLM stage runs a tool-calling loop so the agent can answer questions like
"what time is it" or "what's 15% of 240" by calling a real tool.
"""

from __future__ import annotations

import json
import os

import requests

from tools import TOOL_IMPLS, TOOL_SCHEMAS, ToolError

# --- models -----------------------------------------------------------------

ASR_MODEL = os.environ.get("ASR_MODEL", "whisper-large-v3-turbo")
LLM_MODEL = os.environ.get("LLM_MODEL", "openai/gpt-oss-120b")

# ElevenLabs. flash is their lowest-latency model, which suits a back-and-forth
# voice agent. No voice is hardcoded: many premade IDs are "library voices"
# that free accounts cannot use via the API (HTTP 402), so the app fetches the
# voices the account actually has and uses one of those. This fallback is only
# a last resort if the voices list cannot be read.
TTS_VOICE_ID = os.environ.get("ELEVENLABS_VOICE_ID", "")
TTS_MODEL = os.environ.get("ELEVENLABS_MODEL", "eleven_flash_v2_5")
ELEVENLABS_ENDPOINT = "https://api.elevenlabs.io/v1/text-to-speech"
ELEVENLABS_VOICES_ENDPOINT = "https://api.elevenlabs.io/v1/voices"

MAX_TOOL_STEPS = 5

SYSTEM_PROMPT = (
    "You are a friendly, helpful voice assistant. Your replies are read aloud, "
    "so keep them short, natural and conversational, usually one to three "
    "sentences. Do not use markdown, bullet points, code blocks, emoji, or "
    "symbols that do not read well when spoken. Spell out what you mean in "
    "plain words.\n\n"
    "You have tools: use get_current_datetime for questions about the current "
    "date or time, and calculate for any arithmetic. Do not guess at a "
    "calculation or the time; call the tool. When you have the tool result, "
    "answer in a single spoken sentence."
)


class AgentError(RuntimeError):
    """A user-facing error from any stage of the pipeline."""


def _redact(text: str) -> str:
    """Strip API keys from an error string before it is shown to the user."""
    for var in ("GROQ_API_KEY", "ELEVENLABS_API_KEY"):
        value = os.environ.get(var)
        if value and len(value) >= 8:
            text = text.replace(value, "[redacted]")
    return text


# ---------------------------------------------------------------------------
# Stage 1: speech to text (Groq Whisper)
# ---------------------------------------------------------------------------


def transcribe(audio_bytes: bytes, groq_client, filename: str = "speech.wav") -> str:
    """Transcribe recorded audio to text using Groq-hosted Whisper."""
    if not audio_bytes:
        raise AgentError("No audio was recorded.")
    try:
        result = groq_client.audio.transcriptions.create(
            file=(filename, audio_bytes),
            model=ASR_MODEL,
        )
    except Exception as exc:  # noqa: BLE001 - surface a clean message
        raise AgentError(f"Transcription failed: {_redact(str(exc))}") from None

    text = (getattr(result, "text", None) or "").strip()
    if not text:
        raise AgentError("I could not hear any speech in that recording.")
    return text


# ---------------------------------------------------------------------------
# Stage 2: language model with tool calling (Groq)
# ---------------------------------------------------------------------------


def _run_tool(name: str, args: dict) -> tuple[dict, bool]:
    impl = TOOL_IMPLS.get(name)
    if impl is None:
        return {"error": f"Unknown tool: {name}"}, False
    try:
        return impl(**args), True
    except ToolError as exc:
        return {"error": str(exc)}, False


def respond(history: list[dict], groq_client) -> tuple[str, list[str]]:
    """Given the conversation so far, produce the assistant's text reply.

    Returns (reply_text, tools_used). Runs a tool-calling loop so the model can
    call get_current_datetime / calculate before answering.
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, *history]
    tools_used: list[str] = []

    for _ in range(MAX_TOOL_STEPS):
        try:
            response = groq_client.chat.completions.create(
                model=LLM_MODEL,
                messages=messages,
                tools=TOOL_SCHEMAS,
                tool_choice="auto",
                parallel_tool_calls=False,
                temperature=0.5,
            )
        except Exception as exc:  # noqa: BLE001
            raise AgentError(f"The assistant failed to respond: {_redact(str(exc))}") from None

        message = response.choices[0].message
        if not message.tool_calls:
            return (message.content or "").strip(), tools_used

        messages.append(
            {
                "role": "assistant",
                "content": message.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in message.tool_calls
                ],
            }
        )
        for call in message.tool_calls:
            try:
                args = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            result, ok = _run_tool(call.function.name, args)
            if ok:
                tools_used.append(call.function.name)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": call.function.name,
                    "content": json.dumps(result),
                }
            )

    return ("Sorry, I got stuck working that out. Could you rephrase?", tools_used)


# ---------------------------------------------------------------------------
# Stage 3: text to speech (ElevenLabs)
# ---------------------------------------------------------------------------


def list_voices(api_key: str, timeout: int = 15) -> list[dict]:
    """Return the voices this account can use, premade ones first.

    Free accounts cannot synthesize with community "library" voices, but the
    voices returned here are the account's own, so any of them is safe to use.
    Returns an empty list if the key cannot read voices (needs Voices: Read).
    """
    if not api_key:
        return []
    try:
        response = requests.get(
            ELEVENLABS_VOICES_ENDPOINT, headers={"xi-api-key": api_key}, timeout=timeout
        )
        if response.status_code != 200:
            return []
        voices = response.json().get("voices", [])
    except (requests.RequestException, ValueError):
        return []

    parsed = [
        {"id": v.get("voice_id"), "name": v.get("name", "Voice"), "category": v.get("category", "")}
        for v in voices
        if v.get("voice_id")
    ]
    # Premade/default voices are always usable; put them first.
    parsed.sort(key=lambda v: 0 if v["category"] in ("premade", "default") else 1)
    return parsed


def synthesize(text: str, api_key: str, voice_id: str | None = None, timeout: int = 30) -> bytes:
    """Convert text to spoken audio (MP3 bytes) using ElevenLabs."""
    if not text:
        raise AgentError("There was nothing to say.")
    if not api_key:
        raise AgentError("ELEVENLABS_API_KEY is not set; cannot generate speech.")

    voice = voice_id or TTS_VOICE_ID
    if not voice:
        raise AgentError(
            "No ElevenLabs voice is available. Enable 'Voices: Read' on your API "
            "key so the app can load a voice your account can use."
        )
    url = f"{ELEVENLABS_ENDPOINT}/{voice}"
    try:
        response = requests.post(
            url,
            headers={"xi-api-key": api_key, "Content-Type": "application/json"},
            json={
                "text": text,
                "model_id": TTS_MODEL,
                "voice_settings": {"stability": 0.5, "similarity_boost": 0.75},
            },
            timeout=timeout,
        )
    except requests.RequestException as exc:
        raise AgentError(f"Speech generation failed: {_redact(str(exc))}") from None

    if response.status_code != 200:
        # ElevenLabs returns JSON errors; never echo the request (it has the key).
        detail = ""
        try:
            detail = response.json().get("detail", {})
            detail = detail.get("message", "") if isinstance(detail, dict) else str(detail)
        except ValueError:
            pass
        raise AgentError(
            f"Speech generation failed (HTTP {response.status_code}). {_redact(str(detail))}".strip()
        )

    return response.content
