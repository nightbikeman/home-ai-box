# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A single-file voice assistant (`voice_assistant.py`) for a Raspberry Pi with a Google AIY Voice
Kit. It records audio on a button press, sends it to a self-hosted speech pipeline over the LAN,
and speaks the reply back. There is no build step, no test suite, and no package manager — the
whole app is one Python script plus an Ansible playbook that deploys it.

## Running

```bash
export FEDORA_HOST=192.168.x.x   # LAN IP of the backend box
python3 voice_assistant.py
```

Requires `gpiozero` and `requests`, and must run on hardware with the AIY Voice Bonnet attached —
it will not run usefully off-Pi since it opens `plughw:0,0` and GPIO pins directly.

## Deployment

The Pi-side deployment (system user, dependencies, systemd service) is managed by the Ansible
playbook in `ansible/`, targeting host `elm`:

```bash
cd ansible
ansible-playbook -i inventory.ini playbook.yml -e fedora_host=192.168.1.109
```

This is the only supported way to install/update the service on the target Pi — don't hand-edit
files under `/etc` or `/home/assitant` on `elm` directly, since the playbook will overwrite them
on the next run and is the source of truth for that state. If `voice_assistant.py` or either
template under `ansible/templates/` changes, re-running the playbook copies the new version and
restarts the `voice-assistant` systemd service automatically (see the `notify: restart
voice-assistant` handlers in `ansible/playbook.yml`).

The playbook creates a dedicated `assitant` system user (in the `gpio` and `audio` groups) rather
than running as `pi` or root, and writes `FEDORA_HOST` into `/etc/voice-assistant.env`, which the
systemd unit loads via `EnvironmentFile`.

## Architecture

The script is a single blocking loop (`main()`) that talks to three independent backend services
on a Fedora box on the LAN (address supplied via `FEDORA_HOST`, no service discovery):

- **whisper.cpp** (port 8083) — speech-to-text. Uses the `/inference` endpoint, *not* the
  OpenAI-style `/v1/audio/transcriptions` path — easy to get wrong if extending this by analogy
  with the other two services.
- **llama-server / llama.cpp** (port 8081) — chat completions via the OpenAI-compatible
  `/v1/chat/completions`. Currently serves Qwen3 1.7B, which has a "thinking mode" that must be
  suppressed with `/no_think` in the system prompt (`SYSTEM_PROMPT` in `voice_assistant.py`) or it
  emits a slow `<think>...</think>` block before the real reply.
- **openedai-speech** (port 8000) — text-to-speech via the OpenAI-compatible
  `/v1/audio/speech`.

Conversation history is a plain in-memory list (`conversation`) that grows for the lifetime of the
process — there is no persistence or trimming, so very long-running sessions will keep growing the
context sent to the LLM on every turn.

Flow per turn: `record_audio()` (button-gated `arecord` subprocess, LED on while recording) →
`transcribe()` → append to `conversation` → `stream_and_speak()` (LED blinks throughout).

The Fedora backend has no GPU, so the LLM and TTS stages are the slow part of a turn and
`stream_and_speak()` is built around hiding that latency rather than eating it serially:
`stream_llm_response()` reads the chat completion as an SSE stream and yields content deltas as
the model produces them; `stream_and_speak()` buffers those deltas and, each time a sentence
boundary appears (`SENTENCE_END_RE`), hands the completed sentence off to a background thread
(`speech_worker`) via a `queue.Queue`. That thread runs `strip_markdown()` (the LLM has no notion
it's being spoken aloud, so markdown artifacts have to be stripped before TTS) then `speak()` —
fetch WAV directly from the TTS endpoint (`response_format: wav`, Piper's native format, so no
mp3-decode/re-encode round trip) and pipe it straight into `aplay`'s stdin. The effect: the first
sentence starts playing as soon as it's synthesized, while the LLM is still generating the rest of
the reply, instead of the whole reply being generated and then the whole reply being synthesized
before any audio plays. `stream_and_speak()` returns the full reply text (for `conversation`) only
after the sentence queue has fully drained.

The LED (GPIO 25) is a plain on/off single-color LED, not RGB — don't add color-based status
signaling, only on/off/blink.
