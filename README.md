# Home AI box: voice assistant, photo library and LAN services

A self-hosted, CPU-only home lab. One old Linux box on the LAN runs local speech-to-text, an
LLM, text-to-speech and a set of small HTTP services. A Raspberry Pi voice assistant and a
photo/video classification pipeline use them, and nothing depends on a cloud API or API key.

Ansible deploys everything, and each service is a single Python file. There's no build step,
package manager or test suite.

> **Hardware note:** the backend this was built for has no GPU and a 2011-era CPU (AMD FX-8120:
> AVX, no AVX2/FMA). Every model choice and timeout here is sized for that. On newer hardware
> everything will simply run faster.

## What's in here

### 1. Voice assistant (Raspberry Pi)

`voice_assistant.py` runs on a Raspberry Pi with a Google AIY Voice Kit:

1. Press the button and speak. Recording stops when you release it.
2. **whisper.cpp** transcribes the audio.
3. **llama.cpp** (Qwen3 1.7B) streams a reply. It can call tools for **web search**
   (DuckDuckGo) and **weather** (Open-Meteo).
4. **Piper TTS** (via openedai-speech) speaks the reply sentence by sentence, so speech starts
   before generation finishes.

Small models don't reliably decide to call a tool on their own. A regex backstop
(`FORCE_TOOL_PATTERNS`) forces the right tool for weather and current-events questions;
[`CLAUDE.md`](CLAUDE.md#tool-calling) has the details.

### 2. Photo/video library

Two scanner CLIs classify a local photo and video collection into a SQLite database. A read-only
API then lets you query it by category, for example to feed a slideshow.

| Script | What it does |
|---|---|
| `photo_scan.py` | Object detection (YOLOv8n), face recognition (insightface), scene classification (Places365), orientation fix-up, and place tagging from EXIF GPS (nearest hill, national park). |
| `video_scan.py` | The same for videos, from a few sampled frames per clip. |

Both skip unchanged files, so re-runs are cheap. `face_review.html` provides a browser workflow
for naming unrecognised faces.

### 3. Immich

A Docker Compose deployment of [Immich](https://immich.app), independent of everything above.
It reads the photo collection as a read-only external library, with machine learning disabled.

## Services

All of these run on the backend box, each under its own unprivileged system user.
[`openapi.yaml`](openapi.yaml) documents every HTTP endpoint in one spec.

| Service | Port | Purpose |
|---|---|---|
| llama-server (llama.cpp) | 8081 | OpenAI-compatible chat completions (Qwen3 1.7B, Q4_K_M) |
| whisper-server (whisper.cpp) | 8083 | Speech-to-text (`base.en-q5_1`) |
| openedai-speech | 8000 | OpenAI-compatible TTS (Piper voices), Docker |
| `search_service.py` | 8090 | Web search (DuckDuckGo via `ddgs`) |
| `weather_service.py` | 8091 | Weather (Open-Meteo geocoding and forecast) |
| `image_service.py` | 8092 | Object detection and face recognition/enrollment (ONNX Runtime) |
| `scene_service.py` | 8093 | Scene classification, Places365 ResNet18 (ONNX Runtime) |
| playground | 8094 | Static server for `services_playground.html`, `face_review.html` and `openapi.yaml` |
| `photo_library_service.py` | 8095 | Read-only query API over the photo-library database |
| `orientation_service.py` | 8096 | 0/90/180/270° rotation detection for images without usable EXIF |
| `laya_service.py` | 8097 | Laya AI intent classifier: deployed for evaluation, deliberately unused |
| `photo_prefs_service.py` | 8098 | Read/write per-photo preferences (rotation, hidden, location, description, date) |
| `map_service.py` | 8099 | Caching proxy for [OpenFreeMap](https://openfreemap.org) vector tiles |
| `place_service.py` | 8100 | Nearest named hill and containing protected area for a lat/lon (UK and Ireland) |
| Immich | 2283 | Self-hosted photo/video management |

`services_playground.html` (served on port 8094) is a tabbed browser UI for trying every service,
including speech, transcription, chat and a live map.

## Deploying

You need Ansible on a control machine, SSH access to both hosts, and passwordless sudo on the
backend. The backend playbook was written for Fedora and uses `dnf`, firewalld and SELinux.

1. **Edit `ansible/inventory.ini`** with your own hosts and users.
2. **Provide the models that can't be downloaded automatically.** The YOLO, Places365 and
   orientation ONNX files must be exported once on any machine with PyTorch and placed in
   `ansible/files/`. See [`ansible/files/README.md`](ansible/files/README.md) for the exact
   commands. The LLM, Whisper and Piper models are downloaded by the playbook.
3. **Optional: hill data for place-service.** Download `hillcsv.zip` by hand from the
   [Database of British and Irish Hills](https://www.hill-bagging.co.uk/dobih/downloads/) into
   `ansible/files/`. The site refuses scripted downloads.
4. **Run the playbooks:**

   ```bash
   cd ansible
   ansible-playbook -i inventory.ini backend.yml                                # backend services
   ansible-playbook -i inventory.ini playbook.yml -e fedora_host=<backend-ip>   # Raspberry Pi
   ```

The first backend run builds llama.cpp and whisper.cpp from source, which takes a while on slow
CPUs. Later runs only rebuild when the pinned commit changes. The playbooks are the source of
truth for both hosts, so don't hand-edit deployed files, because the next run overwrites them.

After the first deploy, create Immich's admin account in its web UI and add the external library
there (`/mnt/pictures`).

### Running the scanners

On the backend:

```bash
cd /opt/photo-library
python3 photo_scan.py      # --force, --only-unresolved, --retry-errors, --places-only, --limit N, --dry-run
python3 video_scan.py
```

## Data sources and licences

- **Map tiles:** [OpenFreeMap](https://openfreemap.org), OpenStreetMap data © OpenStreetMap
  contributors (ODbL). This proxy deliberately does not front `tile.openstreetmap.org`, whose
  usage policy forbids it.
- **Hills:** [Database of British and Irish Hills](https://www.hill-bagging.co.uk/dobih), CC BY 4.0.
- **Protected areas:** ONS, Natural England, Natural Resources Wales and Scottish Government
  boundary data, Open Government Licence v3.
- **Weather:** [Open-Meteo](https://open-meteo.com) (CC BY 4.0).
- **Models:** Qwen3 (Apache-2.0), Whisper (MIT), Piper voices, YOLOv8n (AGPL-3.0, Ultralytics),
  insightface `buffalo_s` (non-commercial research use), Places365 ResNet18,
  ternaus/check_orientation (Apache-2.0), Laya (Apache-2.0). Check each licence before reusing
  any of them beyond personal use.

## More detail

[`CLAUDE.md`](CLAUDE.md) holds the in-depth design notes: why each decision was made, known
gaps, benchmark results, and SELinux and Docker gotchas.

## Licence

The code in this repository is released under the [MIT License](LICENSE). This covers only the
code here, not the third-party models, datasets or services it deploys or calls; those keep their
own licences, listed under [Data sources and licences](#data-sources-and-licences).
