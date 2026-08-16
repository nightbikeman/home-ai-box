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
  - search-service (search_service.py, deployed alongside the above)
    on port 8090 — gives the LLM a web_search tool call for questions
    about current events / facts that may have changed since its
    training, via llama-server's OpenAI-compatible tool calling. The
    small 1.7B model won't reliably use the tool unless told to in the
    system prompt — it'll happily hallucinate an answer instead of
    calling it, so don't drop that instruction.
  - weather-service (weather_service.py, deployed alongside the above)
    on port 8091 — gives the LLM a get_weather tool call (Open-Meteo,
    no API key). Defaults to Portishead, UK if the model doesn't pass
    a location — SYSTEM_PROMPT also tells it that's our default
    location so it fills that in itself for "what's the weather like"
    style questions with no place named.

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

import datetime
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
SEARCH_URL = f"http://{FEDORA_HOST}:8090/search"
WEATHER_URL = f"http://{FEDORA_HOST}:8091/weather"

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


def build_system_prompt():
    # Interpolating today's date matters beyond just answering "what's the
    # date" questions: without it, the model has no way to know how stale
    # its own training data is, and that leaks into things like the search
    # queries it writes — confirmed live, it searched "UK Prime Minister
    # 2023" (its own guess at the current year) instead of a
    # year-agnostic query, biasing the results toward outdated pages.
    today = datetime.date.today().strftime("%A, %d %B %Y")
    return (
        "Your name is speaker, you can answer all kinds of questions for me. "
        f"Today's date is {today}. "
        "You are a voice assistant with no visual display, so never use markdown "
        "formatting like asterisks, bullet points, or headers — respond in plain, "
        "natural spoken sentences only. You are located in Portishead, UK — use "
        "that as the default location for any question involving a place (like "
        "weather) when no other location is given. You have access to a "
        "web_search tool — use it for any question about current events, people "
        "currently holding a position or office, dates, prices, or other facts "
        "that may have changed since your training — never answer those from "
        "memory, and never put a specific year in the search query itself unless "
        "the user mentioned one — you don't reliably know the current year. You "
        "also have a get_weather tool for current weather/forecast questions — "
        "always use it rather than guessing. /no_think"
    )


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for current, up-to-date information",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "search query"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": (
                "Get the current weather and today's forecast for a location. "
                "If the user doesn't specify a location, omit it — it defaults "
                "to our home location."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "City/place name, e.g. 'Paris'. Omit for our default location.",
                    },
                },
                "required": [],
            },
        },
    },
]
TOOLS_BY_NAME = {t["function"]["name"]: t for t in TOOLS}

# 3 covers the worst case: forced round fails to call a tool (discarded,
# never spoken) -> retry unconstrained decides to call a tool anyway ->
# final round synthesizes an answer from the tool result.
MAX_TOOL_ROUNDS = 3

# How many identical consecutive sentences count as a degenerate repetition
# loop worth aborting generation for — see run_llm_turn().
REPEAT_LIMIT = 3

# Qwen3 1.7B is unreliable about actually calling a tool even with the
# SYSTEM_PROMPT instruction — confirmed live: "who is the current U.S.
# president" and "who's the UK's Prime Minister" both skipped web_search
# and answered from stale memory, while very similar phrasing elsewhere
# correctly triggered it. As a deterministic safety net, force the relevant
# tool call (via tool_choice) when the question obviously matches, instead
# of leaving it entirely to the model's judgment. A false positive here
# just costs one extra tool round trip, not correctness. Checked in order —
# weather is more specific than the general current-events pattern, so it's
# listed first (a query like "current weather" should force get_weather,
# not web_search).
FORCE_TOOL_PATTERNS = [
    (
        re.compile(r'\b(weather|forecast|temperature outside|raining|snowing|sunny|cloudy)\b', re.IGNORECASE),
        "get_weather",
    ),
    (
        re.compile(
            r'\b(current(ly)?|right now|these days|nowadays|latest|today|this year|'
            r'president|prime minister)\b',
            re.IGNORECASE,
        ),
        "web_search",
    ),
]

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


def stream_llm_response(messages, tool_choice="auto", tools=TOOLS):
    """Stream one LLM turn (SSE), yielding content deltas as they arrive.

    When the generator is exhausted, its StopIteration.value holds any tool
    call(s) the model requested instead of (or before) a direct answer, as
    {index: {"id", "name", "arguments"}} — empty if it just answered.
    Tool-call arguments arrive as fragmented JSON text across many deltas
    and are reassembled here by index.
    """
    resp = session.post(
        LLM_URL,
        json={
            "messages": messages,
            "stream": True,
            "tools": tools,
            "tool_choice": tool_choice,
            # Safety cap — confirmed live this model can fall into a
            # degenerate repetition loop (repeating the same short output
            # forever) with no natural stopping point; without this a single
            # bad turn ran for over 25 minutes. Bounds worst-case generation
            # time to roughly max_tokens / (observed ~9-11 t/s) seconds.
            "max_tokens": 400,
        },
        stream=True,
    )
    resp.raise_for_status()
    tool_calls = {}
    try:
        for line in resp.iter_lines():
            if not line:
                continue
            line = line.decode("utf-8")
            if not line.startswith("data: "):
                continue
            data = line[len("data: "):]
            if data == "[DONE]":
                break
            delta = json.loads(data)["choices"][0]["delta"]
            content = delta.get("content")
            if content:
                yield content
            for tc in delta.get("tool_calls") or []:
                slot = tool_calls.setdefault(tc.get("index", 0), {"id": None, "name": None, "arguments": ""})
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["name"] = fn["name"]
                if fn.get("arguments"):
                    slot["arguments"] += fn["arguments"]
    finally:
        resp.close()
    return tool_calls


def web_search(query):
    # n=3: fewer, shorter results keep the synthesis-round prompt small —
    # measured as the dominant cost in a tool-using turn (~39s of ~70s
    # total), see search_service.py's MAX_SNIPPET_CHARS for the other half
    # of this fix.
    resp = session.get(SEARCH_URL, params={"q": query, "n": 3}, timeout=15)
    resp.raise_for_status()
    return json.dumps(resp.json()["results"])


def get_weather(location):
    resp = session.get(WEATHER_URL, params={"location": location} if location else {}, timeout=15)
    resp.raise_for_status()
    return json.dumps(resp.json())


def execute_tool(name, arguments_json):
    try:
        arguments = json.loads(arguments_json) if arguments_json else {}
    except json.JSONDecodeError:
        arguments = {}
    try:
        if name == "web_search":
            return web_search(arguments.get("query", ""))
        if name == "get_weather":
            return get_weather(arguments.get("location", ""))
    except requests.RequestException as e:
        return json.dumps({"error": str(e)})
    return json.dumps({"error": f"unknown tool: {name}"})


# Piper can't pronounce these — it either skips them silently or reads out
# a garbled description depending on the voice. Covers the Unicode ranges
# actually seen in live output (flags, weather/star/emphasis symbols, etc)
# plus the joiner/variation-selector codepoints used to combine them.
EMOJI_RE = re.compile(
    "["
    "\U0001F1E6-\U0001F1FF"  # regional indicators (flag emoji, e.g. \U0001F1EC\U0001F1E7)
    "\U0001F300-\U0001FAFF"  # symbols & pictographs, emoticons, transport, supplemental, extended-A
    "\U00002600-\U000027BF"  # misc symbols and dingbats
    "\U00002B00-\U00002BFF"  # misc symbols and arrows
    "\U00002300-\U000023FF"  # misc technical
    "\U0000FE0F"             # variation selector-16 (emoji presentation)
    "\U0000200D"             # zero-width joiner (combines multi-part emoji)
    "]+",
    flags=re.UNICODE,
)


def strip_markdown(text):
    text = re.sub(r'(\*\*|__)(.*?)\1', r'\2', text)
    text = re.sub(r'(\*|_)(.*?)\1', r'\2', text)
    text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)
    text = re.sub(r'```.*?```', '', text, flags=re.DOTALL)
    text = re.sub(r'`([^`]*)`', r'\1', text)
    text = re.sub(r'^[\s]*[-*+]\s+', '', text, flags=re.MULTILINE)
    text = re.sub(r'^\s*\d+\.\s+', '', text, flags=re.MULTILINE)
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)
    text = EMOJI_RE.sub('', text)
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


def run_llm_turn(messages, tool_choice="auto", tools=TOOLS, speak_live=True):
    """Stream one LLM turn.

    If speak_live, sentences are spoken as they complete (the normal
    low-latency path). If not — used for forced tool_choice rounds — content
    is never spoken, live or otherwise: confirmed live that with *all* tools
    offered, a forced round's content can't be trusted even when a tool call
    also comes back — it can leak reasoning (a stray "</think>", wrong
    answer spoken alongside/before the real tool call), or spiral into a
    repeating loop instead. Restricting `tools` to just the one relevant
    tool during a forced round (see stream_and_speak) made this reliable in
    testing (4/4), which is the preferred fix — this speak_live=False path
    is a defensive fallback in case forcing still fails for some other
    question/phrasing.

    Also guards against a confirmed real failure mode: this model can fall
    into a degenerate loop repeating the same short output forever (seen
    live: the same sentence verbatim, repeatedly). If the same sentence
    appears REPEAT_LIMIT times in a row, generation is aborted early
    (closing the streaming connection so the server stops computing too).
    Note this only catches exact immediate repeats, not slower cycles —
    also seen live, a ~3-sentence loop repeating in rotation — so it's a
    partial defense; max_tokens in stream_llm_response is the real backstop
    bounding worst-case generation time regardless of the repeat pattern.

    Returns (reply_text, tool_calls) — tool_calls is empty if the model
    produced a direct answer instead of calling a tool.
    """
    sentence_queue = queue.Queue()
    worker = None
    if speak_live:
        worker = threading.Thread(target=speech_worker, args=(sentence_queue,), daemon=True)
        worker.start()

    buffer = ""
    reply_parts = []
    recent_sentences = []
    tool_calls = {}
    aborted = False
    try:
        gen = stream_llm_response(messages, tool_choice=tool_choice, tools=tools)
        try:
            while True:
                delta = next(gen)
                reply_parts.append(delta)
                buffer += delta
                while True:
                    match = SENTENCE_END_RE.search(buffer)
                    if not match:
                        break
                    sentence, buffer = buffer[:match.end()], buffer[match.end():]

                    if len(recent_sentences) >= REPEAT_LIMIT - 1 and all(
                        s == sentence for s in recent_sentences[-(REPEAT_LIMIT - 1):]
                    ):
                        logger.info(f"Detected repeated output ({sentence!r} x{REPEAT_LIMIT}) — aborting this turn")
                        aborted = True
                        gen.close()
                        break
                    recent_sentences.append(sentence)

                    if speak_live:
                        sentence_queue.put(sentence)
                if aborted:
                    break
        except StopIteration as stop:
            tool_calls = stop.value or {}
        if not aborted and speak_live and buffer.strip():
            sentence_queue.put(buffer)
    finally:
        if speak_live:
            sentence_queue.put(None)
            sentence_queue.join()

    reply = "" if aborted else "".join(reply_parts)

    if not speak_live and reply:
        logger.info(f"Discarding forced-round content (never spoken): {reply!r}")

    return reply, tool_calls


FORCED_RETRY_LIMIT = 2

# Spoken only if every forced attempt fails to call the matched tool. For a
# query we specifically know needs a tool (that's *why* it was forced), an
# unconstrained fallback round previously answered directly from stale
# memory instead of retrying the search — confirmed live, spoke a wrong
# answer instead of correcting itself. Saying we don't know is better than
# confidently repeating a hallucination.
FALLBACK_UNAVAILABLE_MESSAGE = "Sorry, I'm having trouble looking that up right now."


def stream_and_speak(messages):
    """Run the LLM, resolving any tool calls, until it speaks a direct
    answer (or gives up — see FALLBACK_UNAVAILABLE_MESSAGE).

    `messages` is mutated in place with any tool-call round trips, so the
    conversation history reflects what was actually searched. Returns the
    final reply text for the caller to append as the assistant's turn.
    """
    last_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    forced_tool = next((name for pattern, name in FORCE_TOOL_PATTERNS if pattern.search(last_user)), None)
    if forced_tool:
        # tool_choice forcing a *specific* named function was unreliable on
        # this llama-server build when the full tools list was offered
        # (confirmed: identical requests sometimes ignored it and answered
        # directly anyway, or leaked reasoning, or spiralled into a
        # repeating loop). Restricting `tools` to just this one function
        # AND using tool_choice="required" together was reliable in testing
        # (4/4) — no ambiguity left for the model to get wrong — but still
        # not 100%, hence FORCED_RETRY_LIMIT below rather than a single try.
        logger.info(f"Forcing a tool call (matched pattern suggests {forced_tool!r})")

    reply = ""
    forced_retries_left = FORCED_RETRY_LIMIT if forced_tool else 0
    tool_call_obtained = False
    for _ in range(MAX_TOOL_ROUNDS):
        is_forced_round = forced_tool and not tool_call_obtained and forced_retries_left > 0
        if is_forced_round:
            forced_retries_left -= 1
        tool_choice = "required" if is_forced_round else "auto"
        tools = [TOOLS_BY_NAME[forced_tool]] if is_forced_round else TOOLS
        reply, tool_calls = run_llm_turn(messages, tool_choice=tool_choice, tools=tools, speak_live=not is_forced_round)

        if tool_calls:
            tool_call_obtained = True
            messages.append({
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {"name": tc["name"], "arguments": tc["arguments"]},
                    }
                    for tc in tool_calls.values()
                ],
            })
            for tc in tool_calls.values():
                logger.info(f"Tool call: {tc['name']}({tc['arguments']})")
                result = execute_tool(tc["name"], tc["arguments"])
                logger.info(f"Tool result: {result}")
                messages.append({"role": "tool", "tool_call_id": tc["id"], "content": result})
            continue

        if not is_forced_round:
            return reply  # a genuine direct answer, already spoken live

        # Forced round produced no tool call — its (unspoken, discarded)
        # content can't be trusted as an answer either.
        if forced_retries_left > 0:
            logger.info("Forced tool call didn't happen — retrying forced")
            continue
        logger.info("Forced tool call failed after retries — giving a fallback response instead of guessing")
        speak(FALLBACK_UNAVAILABLE_MESSAGE)
        return FALLBACK_UNAVAILABLE_MESSAGE

    logger.info("Max tool-call rounds reached without a direct answer.")
    return reply


def main():
    conversation = [{"role": "system", "content": build_system_prompt()}]

    while True:
        record_audio()

        conversation[0]["content"] = build_system_prompt()  # keep the date current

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
