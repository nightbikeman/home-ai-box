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

### Backend stack (`ansible/backend.yml`)

The whisper.cpp/llama.cpp/TTS stack on the Fedora inference box (`llm_backend` group in
`ansible/inventory.ini`, currently host `fedora` / 192.168.1.109) is *also* Ansible-managed, kept
in a separate playbook since it's a different host with a different purpose:

```bash
cd ansible
ansible-playbook -i inventory.ini backend.yml
```

It builds `llama-server` and `whisper-server` from source (pinned commits, `-march=native`,
CPU-only — no BLAS/CUDA, this box has no GPU), downloads the pinned GGUF/ggml models, runs
openedai-speech (TTS) as a Docker container, and deploys `search_service.py` and
`weather_service.py` (small FastAPI apps giving the LLM web-search and weather tool calls — see
"Tool calling" below). All five land at the exact ports/paths `voice_assistant.py` already
expects, and each runs as its own dedicated unprivileged system user (`llama-server`,
`whisper-server`, `openedai-speech`, `search-service`, `weather-service`) rather than a shared
human login. Rebuilding
takes several minutes and restarts `llama-server`/`whisper-server`, so the Pi assistant is briefly
unavailable while it runs — but that only happens when the pinned commit actually changes
(`creates` guards + git-changed-triggers-rebuild); confirmed idempotent (`changed=0`) on a rerun
with nothing to do. Swapping the model is decoupled from the build entirely — change
`llama_model_file`/`llama_model_url` and re-run; it's just a download + unit-template + restart,
never a recompile.

Passwordless sudo is configured on this box, so no `--ask-become-pass` is needed (unlike when this
playbook was first written).

The two C++ projects are cloned into `<dir>/repo` (not `<dir>/src`) deliberately — both projects
have their own top-level `src/` directory in their repo layout, which collided with an `src`-named
clone destination on whisper.cpp (whose source already lived unpacked directly in `/opt/whisper.cpp`
from the original manual setup) the first time this playbook ran for real.

Also running on this box: `ollama.service` and an `open-webui` container. Neither is referenced
anywhere in `backend.yml` — they're intentionally left alone, not part of this project's stack.

### Performance tuning notes

This box's CPU (AMD FX-8120, Bulldozer-era, AVX only — no AVX2/FMA) is old and weak, and that's
the actual bottleneck, not thread count: `-t 8` was benchmarked against `-t 4` for both
llama-server and whisper-server and 8 threads won both times (whisper especially: 18.6s → 31.4s
encode time going from 8 to 4 threads), so don't "optimize" by dropping thread count.

STT (whisper.cpp) was the dominant source of latency, not the LLM — real transcription of a
~3s clip took ~19-33s with plain fp16 `base.en`. Quantizing to `base.en-q5_1` (same base model,
just quantized — `whisper_model` var in `backend.yml`) measured ~6x faster (down to ~3-5s) with
no meaningful accuracy loss, and was faster than even downgrading to `tiny.en`. If you need to go
faster still, `tiny.en` or `tiny.en-q5_1` are the next things to try, in that order — but try a
quantized variant of whatever size you're considering before assuming you need a smaller model,
CPU without AVX2 seems to specifically dislike llama.cpp/whisper.cpp's fp16 kernels here.

The LLM (Qwen3 1.7B, 11 t/s generation) was benchmarked against Qwen3 0.6B (~16 t/s, but high
variance) — a real but modest win not worth the quality trade-off given STT was the actual
bottleneck. `llama-bench`/`whisper-bench` (both already built at `<dir>/build/bin/`) are the right
tools to re-check this if the model or hardware changes.

TTS (`alloy` → `en_US-lessac-low`, chosen in `ansible/templates/voice_to_speaker.yaml.j2` /
`tts_default_voice` var) was already fast (Piper, ~0.7x realtime on the original medium-quality
voice) — switching to a low-quality voice only saved ~15%. Don't expect much more from tuning TTS
further; it was never the bottleneck.

## Architecture

The script is a single blocking loop (`main()`) that talks to four independent backend services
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
- **search-service** (port 8090) — `search_service.py`, a small FastAPI app (deployed to the
  Fedora box, not the Pi) exposing `GET /search?q=...&n=...`, giving the LLM a `web_search` tool
  call. See "Tool calling" below.
- **weather-service** (port 8091) — `weather_service.py`, wraps Open-Meteo (geocoding + forecast,
  no API key) as `GET /weather?location=...`, giving the LLM a `get_weather` tool call. Defaults
  to Portishead, UK if no location is given — `SYSTEM_PROMPT` tells the model that's our default
  location so it omits the argument itself for unqualified questions, but the service defaults too
  as a backstop. Note: Open-Meteo's geocoder wants a bare place name, not `"City, Country"` — the
  service strips at the first comma before geocoding.

### Tool calling

Qwen3 1.7B supports OpenAI-style tool calling (verified against the actual deployed build), but a
model this small won't reliably choose to call a tool on its own — it'll confidently hallucinate
an answer instead (confirmed: asked who the UK PM is, it invented a nonexistent name with
self-contradictory dates). `SYSTEM_PROMPT` explicitly instructs it to use `web_search`/`get_weather`
for current-events/weather questions rather than answer from memory — don't drop that instruction,
tool availability alone isn't enough with a model this size.

Even with that instruction, tool-call invocation is inconsistent, not just occasionally wrong —
confirmed live on the Pi's own log: "who is the current U.S. president" and "who's the UK's Prime
Minister" both silently skipped the tool and answered from stale memory, while near-identical
phrasing elsewhere correctly triggered it. Prompting alone isn't reliable enough at this model
size, so `FORCE_TOOL_PATTERNS` in `voice_assistant.py` is a deterministic backstop: a list of
`(regex, tool_name)` pairs checked against the latest user message (weather patterns first, since
they're more specific than the general current-events pattern — "current weather" should force
`get_weather`, not `web_search`). Intentionally broad rather than narrowly precise — a
false-positive match just costs one extra tool round trip, not correctness.

**Important gotcha, worth re-testing after any llama.cpp version bump**: forcing a *specific named*
function via `tool_choice: {"type": "function", "function": {"name": "web_search"}}` while *all*
tools are offered is unreliable on this llama-server build — confirmed by repeatedly sending the
*exact same request* and getting inconsistent results (sometimes a proper tool call; sometimes it
just answered directly anyway with `tool_calls: null`, no error; sometimes it produced *both*
free-text content and a tool call in the same response, including a stray leaked `</think>` —
likely a `/no_think` + forced-`tool_choice` interaction; sometimes it spiralled into a degenerate
repetition loop instead of ever producing a tool call — reproduced a **25-minute** runaway
generation this way before `max_tokens` was added, see below). `tool_choice: "required"` with the
full tools list was more reliable but still not fully — and when it did misfire, it sometimes
picked the *wrong* tool from the two available (e.g. answered a Prime Minister question by calling
`get_weather`). The fix that actually made this reliable in testing (4/4, and holds up across
repeated runs since): when `FORCE_TOOL_PATTERNS` matches, **restrict the `tools` array itself to
just that one matched tool** (not both), still with `tool_choice: "required"`. With no other tool
to possibly pick, there's no ambiguity left for the model to get wrong. See the `TOOLS_BY_NAME`
lookup and `tools=[TOOLS_BY_NAME[forced_tool]]` in `stream_and_speak()`.

Even the single-tool-restricted forced round can *still* occasionally degenerate (seen live, more
rarely) — so `run_llm_turn()` treats *all* content from a forced round (`speak_live=False`) as
untrustworthy no matter what: it's never spoken, live or as a fallback. If the round doesn't
produce a tool call, `stream_and_speak()` discards that content outright and retries the same turn
completely unconstrained (`tool_choice="auto"`, all tools available) rather than assuming leftover
content is a real answer — this is why `MAX_TOOL_ROUNDS` is 3, not 2: forced attempt, retry (which
may itself call a tool), then a final round to synthesize from any tool result.

Two more backstops layered on top, both driven by the same real 25-minute-hang incident:
- `max_tokens: 400` on every LLM request (`stream_llm_response()`) — bounds worst-case generation
  time to roughly `max_tokens / (observed ~9-11 t/s)` regardless of what the model does.
- `REPEAT_LIMIT = 3` in `run_llm_turn()` — if the same sentence appears 3 times in a row, generation
  is aborted early (closes the streaming connection). This only catches exact immediate repeats,
  not slower cycles — also seen live, a ~3-sentence loop repeating in rotation slipped past it, and
  separately a single repeated token with no sentence-ending punctuation accumulated inside one
  never-terminated "sentence" and slipped past it too. `max_tokens` is the real backstop that
  covers those gaps; treat `REPEAT_LIMIT` as a nice-to-have that shortens the *common* case, not a
  complete guarantee.

A single forced attempt still isn't 100% reliable, so `stream_and_speak()` retries the forced round
up to `FORCED_RETRY_LIMIT = 2` times total before giving up. Critically, the retries stay *forced*
(same restricted tool, `tool_choice="required"`) rather than falling back to `"auto"` — an earlier
version fell back to unconstrained on the first failure, and confirmed live this defeats the whole
point: for a query specifically identified as needing a tool, an unconstrained round just answered
wrong from stale memory instead of retrying the search. If every forced attempt fails,
`FALLBACK_UNAVAILABLE_MESSAGE` ("Sorry, I'm having trouble looking that up right now.") is spoken
instead — saying we don't know beats confidently repeating a hallucination.

`web_search`'s result count was dropped from 5 to `n=3`, and `search_service.py` now truncates each
snippet to `MAX_SNIPPET_CHARS = 200`. Measured why this matters: in a real timed run, the
synthesis-round prompt (system + conversation + tool-call message + tool result) ballooned past a
thousand tokens because `ddgs` sometimes returns a full paragraph as one "snippet" (~1700 chars from
a single result seen live), and prompt processing at this box's ~29 tok/s dominated the turn — 39s
of a 70s total. The fact being asked about is almost always near the start of a snippet anyway, so
truncating trades a little completeness for a lot of latency.

None of the above fixes answer *quality*, only reliability/safety and latency. Even with a
successful, relevant search every time, the final synthesis can still be wrong in ways that have
nothing to do with tool-calling: blend a correct search-confirmed name with stale memorized detail
(a still-open, older finding); conflate two *different* search-result snippets about different
points in time into one confused sentence (seen live: correctly named a cycling race's 2026 winner,
but appended a detail lifted from a different snippet about that same rider's earlier career, worded
so it read as if both applied to 2026); give a technically-not-wrong but unhelpfully generic
non-answer when it correctly decides no tool call is needed (seen live: asked "where is Australia",
got continent-and-culture filler with no actual location); or, worst seen so far, pick the *wrong*
person's name out of several mentioned across the search results — "who's the UK PM" retested 3x
with a successful, relevant search every time, and got 3 different answers, two of them wrong (one
with a nonsensical date, one naming the *previous* office-holder). That last one in particular reads
like a genuine capability ceiling for this model size on multi-hop "who currently holds X, given a
noisy multi-document trail of several recent holders" reasoning, not a fixable plumbing bug — a
bigger/better-instruction-following model is the likely real fix if this needs revisiting, not
another mechanical patch to this pipeline.

`build_system_prompt()` (not a static constant — called fresh each turn in `main()`, so the date
stays current) interpolates today's date. This isn't just for "what's the date" questions: without
it, the model has no way to know how stale its own training data is, and that leaked into things
like the search queries it wrote — confirmed live, it searched `"UK Prime Minister 2023"` (its own
guess at the current year) instead of a year-agnostic query, which biased results toward outdated
pages. The system prompt also explicitly tells it not to guess a year in search queries.

`stream_llm_response()` sends the (possibly restricted, see above) tools list on every request and, while streaming, reassembles
tool-call argument fragments by index (OpenAI streaming tool-calls arrive as many small JSON-text
deltas, not one chunk — verified against the real SSE output). It yields content deltas as before,
but now also *returns* any accumulated tool calls via `StopIteration.value` once exhausted (a
generator can `return` a value that's readable from the `StopIteration` raised when it's driven
manually with `next()`, which is how `run_llm_turn()` consumes it) — chosen so tool-call fragments
piggyback on the existing streaming path (preserving the sentence-by-sentence speaking for the
common non-tool case) instead of falling back to non-streaming requests, which would have
reintroduced the "wait for the whole reply before speaking anything" latency this project
specifically moved away from earlier.

`stream_and_speak()` now loops (bounded by `MAX_TOOL_ROUNDS = 2`): if a turn ends in tool calls
instead of spoken content, it appends the assistant's tool-call message and each tool's result
(role `"tool"`) to the conversation — mutating the list in place, so the round trip is preserved in
history — and runs another turn. `execute_tool()` is a single-tool dispatch (`web_search` only for
now, add more the same way if needed) and every call/result is logged at INFO level specifically so
the tool-use flow is visible in `voice_assistant.log`, not just the final answer.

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
