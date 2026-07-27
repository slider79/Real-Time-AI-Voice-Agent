# Voice AI Agent

**By Shuja Jamal**

Talk to it, and it talks back. The agent records your voice, transcribes it, thinks (calling tools when useful), and replies out loud in a natural voice.

![Python](https://img.shields.io/badge/python-3.11%2B-1f4e79)
![ASR](https://img.shields.io/badge/speech--to--text-Groq_Whisper-f55036)
![LLM](https://img.shields.io/badge/reasoning-Groq_LLM-f55036)
![TTS](https://img.shields.io/badge/text--to--speech-ElevenLabs-000000)
![UI](https://img.shields.io/badge/ui-Streamlit-ff4b4b)

**Live app:** https://real-time-ai-voice-agent-gk4yhsiqeypmipxmxenb8x.streamlit.app

---

## What it does

```mermaid
flowchart LR
    M[🎤 Your voice] --> A[Groq Whisper<br/>speech to text]
    A -->|transcript| L{Groq LLM<br/>+ tools}
    L -->|calls| T[get_time · calculate]
    T -->|result| L
    L -->|reply text| E[ElevenLabs<br/>text to speech]
    E -->|audio| S[🔊 Spoken reply]
```

| Stage | Service | Role |
| :--- | :--- | :--- |
| **Speech-to-Text (ASR)** | Groq Whisper (`whisper-large-v3-turbo`) | Turns your recorded audio into text |
| **AI Agent (LLM)** | Groq (`openai/gpt-oss-120b`) | Understands the request and replies, calling tools when needed |
| **Text-to-Speech (TTS)** | ElevenLabs (`eleven_flash_v2_5`) | Speaks the reply in a natural voice |
| **Tools** | Local | `get_current_datetime`, `calculate` (safe arithmetic) |
| **Memory** | Streamlit session | The conversation is remembered for the session |

Ask it things like *"what time is it?"*, *"what's 15 percent of 240?"*, or just chat. When it uses a tool, the UI shows a `🛠️ used: calculate` note, so tool calls are visible.

---

## Why turn-based, and why Streamlit

This is a **push-to-talk** agent: you record a message, then hear the reply. True always-on streaming voice (interrupting mid-sentence, like a phone call) needs WebRTC and a persistent socket, which a standard web app cannot deliver reliably. Turn-based fully satisfies the user story, talk to the agent and be answered aloud, and it is robust.

Streamlit is the right host because `st.audio_input` captures microphone audio in the browser natively, with no custom JavaScript, and `st.audio(autoplay=True)` plays the reply. A serverless platform such as Vercel would need a hand-built recorder and would fight function time limits.

---

## Setup

**1. Get two free API keys:**

| Key | From |
| :--- | :--- |
| `GROQ_API_KEY` | [console.groq.com/keys](https://console.groq.com/keys) (speech-to-text + LLM) |
| `ELEVENLABS_API_KEY` | [elevenlabs.io](https://elevenlabs.io) → Profile → API key (text-to-speech) |

> **ElevenLabs key permissions:** grant **Text to Speech: Access** and **Voices: Read**, and leave everything else No Access. The app reads your account's voices (so it never offers a community "library" voice, which free accounts cannot use via the API) and lists them in a sidebar picker. Setting a credit cap on the key is recommended.

**2. Install and run:**

```bash
git clone https://github.com/<username>/<repo>.git
cd <repo>

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS or Linux

pip install -r requirements.txt
streamlit run app.py
```

**3. Provide the keys**, either way:

- Paste them into the sidebar (held for the session only, never written to disk), or
- Create `.streamlit/secrets.toml` from the example file:
  ```toml
  GROQ_API_KEY = "gsk_your_key_here"
  ELEVENLABS_API_KEY = "your_elevenlabs_key_here"
  ```

Put keys in `secrets.toml`, never in `secrets.toml.example` (that file is tracked by git). Both `.env` and `secrets.toml` are gitignored.

Your browser will ask for microphone permission the first time. Local `http://localhost` is a secure context, so the mic works locally.

---

## Deploying to Streamlit Cloud (free)

1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, and **Create app → Deploy a public app from a repo**.
3. Select the repository, branch `main`, main file `app.py`.
4. Under **Advanced settings → Secrets**, paste:
   ```toml
   GROQ_API_KEY = "gsk_your_key_here"
   ELEVENLABS_API_KEY = "your_elevenlabs_key_here"
   ```
5. Click **Deploy**.

Streamlit Cloud serves the app over HTTPS, which browsers require before granting microphone access. With the secrets set, visitors do not need their own keys and the sidebar key fields disappear automatically.

---

## Tests

```bash
python tests/test_agent.py
```

No keys or microphone needed. The Groq client and the ElevenLabs HTTP call are faked, so the tests cover the real pipeline: transcription handling, the LLM tool-calling loop (including a tool being invoked and a failing tool being handled), speech synthesis, the calculator's safe evaluator, and that neither API key can leak into an error message.

---

## Project structure

```
.
├── app.py                    Streamlit UI: mic capture, playback, session memory
├── voice_agent.py            The pipeline: transcribe(), respond(), synthesize()
├── tools.py                  get_current_datetime and a safe calculator
├── requirements.txt          streamlit, groq, requests
├── .streamlit/
│   ├── config.toml           theme
│   └── secrets.toml.example  template, copy to secrets.toml
├── tests/
│   └── test_agent.py         offline pipeline tests
└── README.md
```

---

## Design and safety notes

**Why Groq for both ASR and the LLM?** Groq hosts Whisper for transcription and fast LLMs for reasoning behind one API key, so two of the three stages share a key and run quickly, which matters for a conversational feel.

**Why `requests` for ElevenLabs instead of their SDK?** The text-to-speech endpoint is a single documented POST. Going direct keeps dependencies minimal and avoids SDK version churn.

**Keys never leak.** Every error string from the pipeline is passed through a redaction filter that strips the key values. ElevenLabs puts the key in a request header (not the URL), and HTTP errors report only the status code and the provider's message, never the request.

**The calculator is a safe evaluator.** It parses the expression into an AST and allows only numbers and arithmetic operators, so it cannot execute arbitrary code the way `eval()` would.

**A deployed app spends your keys.** As with any hosted agent, anyone who can reach the URL uses your Groq and ElevenLabs quota. Set usage limits in both dashboards and keep the URL reasonably private for a demo.

---

*By Shuja Jamal, July 2026.*
