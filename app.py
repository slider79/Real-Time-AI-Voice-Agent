"""Real-time voice AI agent (Streamlit).

Talk to the agent: it records your microphone, transcribes your speech with
Groq Whisper, answers with a Groq LLM (calling tools when useful), and speaks
the reply back with ElevenLabs. The conversation is remembered for the session.

Turn-based by design: record, then hear the reply. That is the interaction a
browser app can deliver reliably, and it satisfies the user story of talking
to the agent and being answered aloud.
"""

from __future__ import annotations

import hashlib
import os

import streamlit as st
from groq import Groq

import voice_agent as va

st.set_page_config(page_title="Voice Agent", page_icon="🎙️", layout="centered")

# --------------------------------------------------------------------------
# API keys (durable session storage, not widget keys)
# --------------------------------------------------------------------------
#
# The key is mirrored into a plain session entry rather than the text_input's
# own key: Streamlit clears a widget's state once that widget stops rendering,
# and the input is hidden once a key exists, so a widget-keyed value would be
# wiped on the next rerun.

KEY_SPECS = {
    "GROQ_API_KEY": {
        "state": "groq_key",
        "widget": "groq_key_input",
        "label": "Groq API key (speech-to-text + LLM)",
        "help": "Free at console.groq.com/keys",
    },
    "ELEVENLABS_API_KEY": {
        "state": "eleven_key",
        "widget": "eleven_key_input",
        "label": "ElevenLabs API key (text-to-speech)",
        "help": "Free at elevenlabs.io (Profile -> API key)",
    },
}


def resolve_key(env_name: str) -> str | None:
    spec = KEY_SPECS[env_name]
    if st.session_state.get(spec["state"]):
        return st.session_state[spec["state"]]
    try:
        secret = st.secrets.get(env_name)
        if secret:
            return str(secret)
    except Exception:
        pass
    return os.environ.get(env_name)


def key_input(env_name: str) -> None:
    spec = KEY_SPECS[env_name]

    def _remember() -> None:
        typed = (st.session_state.get(spec["widget"]) or "").strip()
        if typed:
            st.session_state[spec["state"]] = typed

    st.text_input(spec["label"], type="password", key=spec["widget"], on_change=_remember)
    st.caption(spec["help"])
    _remember()


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------

with st.sidebar:
    st.title("🎙️ Voice Agent")
    st.caption("Speak, and the agent speaks back. Powered by Groq and ElevenLabs.")

    st.subheader("API keys")
    for env_name in KEY_SPECS:
        if resolve_key(env_name):
            st.caption(f"✅ {env_name.split('_')[0].title()} key set.")
        else:
            key_input(env_name)

    st.divider()

    # Voice selection. Fetched once per session from the account's own voices,
    # so we never offer a "library" voice the free tier cannot use.
    voice_id = None
    if resolve_key("GROQ_API_KEY") and resolve_key("ELEVENLABS_API_KEY"):
        if "voices" not in st.session_state:
            st.session_state["voices"] = va.list_voices(resolve_key("ELEVENLABS_API_KEY"))
        voices = st.session_state["voices"]
        if voices:
            names = [v["name"] for v in voices]
            chosen = st.selectbox("Voice", names, index=0)
            voice_id = next(v["id"] for v in voices if v["name"] == chosen)
        else:
            st.warning(
                "Could not load voices. Enable 'Voices: Read' on your ElevenLabs "
                "API key, then reload.",
                icon="⚠️",
            )

    autoplay = st.toggle("Autoplay replies", value=True, help="Speak the reply as soon as it is ready.")
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.pop("voices", None)
        st.session_state["turns"] = []
        st.session_state.pop("last_audio_hash", None)
        st.rerun()

    st.divider()
    st.caption(
        "Built by Shuja Jamal. Speech-to-text: Groq Whisper. "
        "Reasoning: Groq LLM with tools. Text-to-speech: ElevenLabs. "
        "Conversations stay in your browser session."
    )

# --------------------------------------------------------------------------
# Main pane
# --------------------------------------------------------------------------

st.title("🎙️ Talk to the Agent")

groq_key = resolve_key("GROQ_API_KEY")
eleven_key = resolve_key("ELEVENLABS_API_KEY")

if not groq_key or not eleven_key:
    missing = [n for n in ("GROQ_API_KEY", "ELEVENLABS_API_KEY") if not resolve_key(n)]
    st.info(f"Add your {' and '.join(missing)} in the sidebar to begin.", icon="🔑")
    st.stop()

st.session_state.setdefault("turns", [])

# History renders into this container, which sits above the recorder. It is
# populated further down, after any new recording has been processed, so the
# newest turns are included on the same run.
history_box = st.container()

st.write("")
st.caption("Press record, speak, then stop. The agent will reply out loud.")
recording = st.audio_input("Record your message", label_visibility="collapsed")


def llm_history() -> list[dict]:
    """The role/content view of the conversation for the LLM."""
    return [{"role": t["role"], "content": t["content"]} for t in st.session_state["turns"]]


if recording is not None:
    audio_bytes = recording.getvalue()
    digest = hashlib.sha256(audio_bytes).hexdigest()

    # Only process a genuinely new recording, not every rerun.
    if digest != st.session_state.get("last_audio_hash"):
        st.session_state["last_audio_hash"] = digest
        client = Groq(api_key=groq_key)

        try:
            with st.spinner("Transcribing…"):
                user_text = va.transcribe(audio_bytes, client)
            st.session_state["turns"].append({"role": "user", "content": user_text})

            with st.spinner("Thinking…"):
                reply, tools_used = va.respond(llm_history(), client)

            with st.spinner("Speaking…"):
                reply_audio = va.synthesize(reply, eleven_key, voice_id=voice_id)

            st.session_state["turns"].append(
                {"role": "assistant", "content": reply, "tools": tools_used, "audio": reply_audio}
            )
            # Play the reply automatically on the next render.
            st.session_state["autoplay_pending"] = autoplay
            st.rerun()
        except va.AgentError as exc:
            st.error(str(exc), icon="⚠️")

# Render the conversation. The newest assistant reply autoplays once.
with history_box:
    turns = st.session_state["turns"]
    for i, turn in enumerate(turns):
        with st.chat_message("user" if turn["role"] == "user" else "assistant"):
            st.markdown(turn["content"])
            if turn.get("tools"):
                st.caption("🛠️ used: " + ", ".join(turn["tools"]))
            if turn.get("audio"):
                is_latest = i == len(turns) - 1 and turn["role"] == "assistant"
                do_autoplay = is_latest and st.session_state.pop("autoplay_pending", False)
                st.audio(turn["audio"], format="audio/mp3", autoplay=do_autoplay)
