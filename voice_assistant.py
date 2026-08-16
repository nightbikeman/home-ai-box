"""
Raspberry Pi Voice Assistant — talks to a local LLM stack over the LAN

Hardware: Raspberry Pi + Google AIY Voice Kit (Voice Bonnet)
  - Mic/speaker: card 0, device plughw:0,0 (requires
    `dtoverlay=googlevoicehat-soundcard` in /boot/firmware/config.txt)
  - Button: GPIO 23 (press to start recording, press again to stop)
  - LED: GPIO 25, plain single-color (green), on/off + blink only — NOT RGB

Backend services (all running on a Fedora box on the LAN, IP set via
the FEDORA_HOST environment variable):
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

Run with:
    export FEDORA_HOST=192.168.x.x   # Fedora box's LAN IP
    python3 voice_assistant.py

Requires: gpiozero, requests, pydub (+ ffmpeg installed on the system)
"""

import os
import re
import subprocess
import requests
from pathlib import Path
from pydub import AudioSegment
from gpiozero import Button, LED

FEDORA_HOST = os.environ["FEDORA_HOST"]
WHISPER_URL = f"http://{FEDORA_HOST}:8083/inference"
LLM_URL = f"http://{FEDORA_HOST}:8081/v1/chat/completions"
TTS_URL = f"http://{FEDORA_HOST}:8000/v1/audio/speech"

button = Button(23)
led = LED(25)

SYSTEM_PROMPT = (
    "Your name is speaker, you can answer all kinds of questions for me. "
    "You are a voice assistant with no visual display, so never use markdown "
    "formatting like asterisks, bullet points, or headers — respond in plain, "
    "natural spoken sentences only. /no_think"
)


def record_audio():
    print("Press the button to start recording...")
    button.wait_for_press()
    print("Recording... press again to stop.")
    led.on()
    proc = subprocess.Popen(["arecord", "-D", "plughw:0,0", "-f", "cd", "-t", "wav", "query.wav"])

    button.wait_for_release()
    button.wait_for_press()

    proc.terminate()
    proc.wait()
    led.off()
    print("Recording stopped.")


def transcribe():
    with open("query.wav", "rb") as f:
        resp = requests.post(WHISPER_URL, files={"file": f})
    resp.raise_for_status()
    return resp.json()["text"]


def get_llm_response(messages):
    resp = requests.post(LLM_URL, json={"messages": messages})
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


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


def speak(text):
    text = strip_markdown(text)
    resp = requests.post(TTS_URL, json={
        "model": "tts-1",
        "voice": "alloy",
        "input": text
    })
    resp.raise_for_status()

    speech_mp3 = Path(__file__).parent / "speech.mp3"
    with open(speech_mp3, "wb") as f:
        f.write(resp.content)

    audio = AudioSegment.from_mp3(speech_mp3)
    audio.export("speech.wav", format="wav")
    subprocess.run(["aplay", "-D", "plughw:0,0", "speech.wav"])


def main():
    conversation = [{"role": "system", "content": SYSTEM_PROMPT}]

    while True:
        record_audio()
        text = transcribe()
        print(f"You said: {text}")
        conversation.append({"role": "user", "content": text})

        led.blink(on_time=0.3, off_time=0.3)
        try:
            reply = get_llm_response(conversation)
        finally:
            led.off()

        print(f"Assistant says: {reply}")
        conversation.append({"role": "assistant", "content": reply})

        speak(reply)


if __name__ == "__main__":
    main()
