"""
Raspberry Pi Voice Assistant — talks to a local LLM stack over the LAN

Hardware: Raspberry Pi + Google AIY Voice Kit (Voice Bonnet)
  - Mic/speaker: card 0, device plughw:0,0 (requires
    `dtoverlay=googlevoicehat-soundcard` in /boot/firmware/config.txt)
  - Button: GPIO 23 (press to start recording, press again to stop)
  - LED: GPIO 25, plain single-color (green), on/off + blink only — NOT RGB

Backend services (all running on a Fedora box on the LAN, IP set via
the FEDORA_HOST environment variable). The Fedora box is CPU-only (no
GPU), so the LLM and TTS stages are the slow part of each turn:
  - whisper.cpp server on port 8083 — speech-to-text, endpoint is
    /inference (NOT the OpenAI-style /v1/audio/transcriptions path)
  - llama-server (llama.cpp) on port 8081 — chat completions,
    OpenAI-compatible /v1/chat/completions. Currently loaded with
    Qwen3 1.7B (Q4_K_M). Qwen3 supports a "thinking mode" that must
    be disabled with /no_think in the system prompt, or it emits a
    slow, unwanted <think>...</think> reasoning block before the
    actual reply.
  - openedai-speech (Piper-based, CPU-only) on port 8000 —
    text-to-speech, OpenAI-compatible /v1/audio/speech

To keep things feeling responsive despite the slow backend, the LLM
reply is streamed and split into sentences as they arrive; each
sentence is synthesized and played on a background thread while the
LLM keeps generating the next one. This means the user starts hearing
the reply after the first sentence is ready, instead of waiting for
the whole response to be generated AND spoken before anything plays.
TTS audio is requested as WAV directly (Piper's native format) so
there's no mp3-decode/re-encode round trip on the Pi before playback.

Logging: what was heard (STT), the full LLM reply, and each sentence
sent to TTS are all logged via the `logging` module to both stdout
(captured by journald under systemd) and voice_assistant.log next to
this script.

Run with:
    export FEDORA_HOST=192.168.x.x   # Fedora box's LAN IP
    python3 voice_assistant.py

Requires: gpiozero, requests
"""

import json
import logging
import os
import queue
import re
import subprocess
import threading
import requests
from gpiozero import Button, LED

FEDORA_HOST = os.environ["FEDORA_HOST"]
WHISPER_URL = f"http://{FEDORA_HOST}:8083/inference"
LLM_URL = f"http://{FEDORA_HOST}:8081/v1/chat/completions"
TTS_URL = f"http://{FEDORA_HOST}:8000/v1/audio/speech"

LOG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "voice_assistant.log")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler(LOG_FILE)],
)
logger = logging.getLogger("voice_assistant")

button = Button(23)
led = LED(25)
session = requests.Session()

SYSTEM_PROMPT = (
    "Your name is speaker, you can answer all kinds of questions for me. "
    "You are a voice assistant with no visual display, so never use markdown "
    "formatting like asterisks, bullet points, or headers — respond in plain, "
    "natural spoken sentences only. /no_think"
)

SENTENCE_END_RE = re.compile(r'(?<=[.!?])\s+')


def record_audio():
    logger.info("Press the button to start recording...")
    button.wait_for_press()
    logger.info("Recording... press again to stop.")
    led.on()
    proc = subprocess.Popen(["arecord", "-D", "plughw:0,0", "-f", "cd", "-t", "wav", "query.wav"])

    button.wait_for_release()
    button.wait_for_press()

    proc.terminate()
    proc.wait()
    led.off()
    logger.info("Recording stopped.")


def transcribe():
    with open("query.wav", "rb") as f:
        resp = session.post(WHISPER_URL, files={"file": f})
    resp.raise_for_status()
    return resp.json()["text"]


def stream_llm_response(messages):
    """Yield content deltas as the LLM generates them (SSE streaming)."""
    resp = session.post(LLM_URL, json={"messages": messages, "stream": True}, stream=True)
    resp.raise_for_status()
    for line in resp.iter_lines():
        if not line:
            continue
        line = line.decode("utf-8")
        if not line.startswith("data: "):
            continue
        data = line[len("data: "):]
        if data == "[DONE]":
            break
        delta = json.loads(data)["choices"][0]["delta"].get("content")
        if delta:
            yield delta


def strip_markdown(text):
    text = re.sub(r'(\*\*|__)(.*?)\1', r'\2', text)
    text = re.sub(r'(\*|_)(.*?)\1', r'\2', text)
    text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)
    text = re.sub(r'```.*?```', '', text, flags=re.DOTALL)
    text = re.sub(r'`([^`]*)`', r'\1', text)
    text = re.sub(r'^[\s]*[-*+]\s+', '', text, flags=re.MULTILINE)
    text = re.sub(r'^\s*\d+\.\s+', '', text, flags=re.MULTILINE)
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)
    text = re.sub(r'\n{2,}', '. ', text)
    text = re.sub(r'\s{2,}', ' ', text)
    return text.strip()


def synthesize(text):
    resp = session.post(TTS_URL, json={
        "model": "tts-1",
        "voice": "alloy",
        "input": text,
        "response_format": "wav",
    })
    resp.raise_for_status()
    return resp.content


def play(audio_bytes):
    proc = subprocess.Popen(["aplay", "-D", "plughw:0,0", "-q", "-"], stdin=subprocess.PIPE)
    proc.communicate(audio_bytes)


def speak(text):
    text = strip_markdown(text)
    if not text:
        return
    logger.info(f"TTS: {text}")
    play(synthesize(text))


def speech_worker(sentence_queue):
    while True:
        sentence = sentence_queue.get()
        if sentence is None:
            sentence_queue.task_done()
            return
        speak(sentence)
        sentence_queue.task_done()


def stream_and_speak(messages):
    """Stream the LLM reply, speaking each sentence as soon as it's ready.

    Returns the full reply text once generation and speaking are done.
    """
    sentence_queue = queue.Queue()
    worker = threading.Thread(target=speech_worker, args=(sentence_queue,), daemon=True)
    worker.start()

    buffer = ""
    reply_parts = []
    try:
        for delta in stream_llm_response(messages):
            reply_parts.append(delta)
            buffer += delta
            while True:
                match = SENTENCE_END_RE.search(buffer)
                if not match:
                    break
                sentence, buffer = buffer[:match.end()], buffer[match.end():]
                sentence_queue.put(sentence)
        if buffer.strip():
            sentence_queue.put(buffer)
    finally:
        sentence_queue.put(None)
        sentence_queue.join()

    return "".join(reply_parts)


def main():
    conversation = [{"role": "system", "content": SYSTEM_PROMPT}]

    while True:
        record_audio()

        led.blink(on_time=0.3, off_time=0.3)
        try:
            text = transcribe()
            logger.info(f"You said: {text}")
            conversation.append({"role": "user", "content": text})

            reply = stream_and_speak(conversation)
        finally:
            led.off()

        logger.info(f"LLM: {reply}")
        conversation.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
