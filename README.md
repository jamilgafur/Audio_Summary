# Paper Reader

Drop a research paper (PDF, TXT, TeX, or Word) in — get an MP3 you can listen to, out. A local LLM (Qwen2.5-7B by default) writes a *spoken narration* script — ideas explained, equations/tables/citations skipped — then [Kokoro](https://github.com/thewh1teagle/kokoro-onnx) TTS renders it to audio. Plus a read-aloud editor, follow-along highlighting, per-paper voices, and podcast RSS feeds.

Everything runs on your machine by default: **no cloud, no telemetry, no API keys.** Prefer a hosted model? Bring your own key — narrate through any OpenAI-compatible API while PDF parsing, audio rendering, and everything else stay local.

[![CI](https://github.com/jamilgafur/Audio_Summary/actions/workflows/ci.yml/badge.svg)](https://github.com/jamilgafur/Audio_Summary/actions/workflows/ci.yml)
[![License: BUSL-1.1](https://img.shields.io/badge/license-BUSL--1.1-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
[![GHCR](https://img.shields.io/badge/ghcr.io-image-2ea44f.svg)](https://github.com/jamilgafur/Audio_Summary/pkgs)

## Features

- **Paper → podcast pipeline** — PDF / TXT / TeX / DOCX in, MP3 out, with live progress, crash recovery, and retry.
- **Two narration modes** — *summary* (LLM explainer) and *verbatim* (the paper's exact words, no LLM — for reviewing your own drafts aloud).
- **Bring your own key (BYOK)** — narrate with any OpenAI-compatible chat API (OpenAI, OpenRouter, Ollama, LM Studio, …) instead of the local GGUF, configured in Settings with a one-click connection test.
- **Web UI** — **📚 Library** (upload, arXiv/URL paste, search, tag filters, playlists), **✍️ Write** (a read-aloud editor with live highlighting, click-to-seek, and pause→edit→resume that re-renders only changed sentences), **⚙️ Settings** (voice/mode/engine defaults that follow every device), **📡 Feeds** (per-tag podcast RSS).
- **Cleaner PDF text** — column-aware reading order for 2-column papers, words rejoined across line wraps, table rows / page numbers / citations stripped. LaTeX drafts read as speech: `\%` reads “percent”, comments stay silent, `\cite`/`\ref`/math are skipped, `\textbf{…}` unwraps.
- **Read & listen** — the reader tab pairs document + audio with sentence-level follow-along and a script editor (Ctrl+Enter = listen from ~2 sentences back).
- **Per-paper voice + fast re-renders** — every rendered sentence is disk-cached by content, so a one-sentence edit touches one piece, not the whole file.
- **Podcast feeds** — point any podcast app (or Audiobookshelf) at the base feed or one filtered by tag.
- **First-run onboarding** — live model-download progress, a one-click sample paper, and failed cards that say what to do.

## How it works

```
input/ ──watcher──▶ queue ──▶ worker (single thread)
                         │
        extract ──▶ narrate ──▶ TTS ──▶ output/<slug>.mp3 + follow.json
        (pymupdf/   (GGUF child    (Kokoro,
         txt/tex/   proc, or       per-sentence
         docx)      BYOK API)      pieces)
```

- Status lives in `output/<stem>.status.json`, so a crash mid-job re-queues the paper on restart (twice at most, then it's marked failed).
- Narration runs the GGUF in a **spawned child process** — llama.cpp can hard-abort; a crash costs one automatic CPU retry instead of killing the app. With BYOK it's a plain HTTPS call instead.
- TTS caches sentence-sized pieces by (model, voice, speed, text) and writes exact sentence→time marks (`<stem>.follow.json`) for follow-along.
- The UI is vanilla JS (no build step) served by FastAPI; it polls `/api/jobs` every 2 s while a job is busy.

## Quick start

Requires Docker + Compose. GPU is optional but recommended (NVIDIA driver ≥ 525 + [nvidia-container-toolkit](https://docs.nvidia.com/datacenter/container-toolkit/install-guide.html)): the LLM runs at ~20–30 tok/s on GPU (TTS is CPU either way). CPU-only works too — script generation just takes ~20–30 min per paper.

```bash
git clone <your-repo-url> && cd <repo>
docker compose up --build   # first build: ~10 min (compiles llama.cpp for your GPU)
```

Then open <http://localhost:8123> and upload (or drag-drop) a paper. The provided `docker-compose.yml` is tuned for a GTX 1660 Ti — the one hardware-specific knob is the CUDA architecture ([table](https://developer.nvidia.com/cuda-gpus)):

```yaml
CMAKE_ARGS: "-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=75"   # 7.5 Turing, 8.6 Ampere, 8.9/9.0 Ada/Hopper
```

First run downloads ~5 GB of models into `models/` (mounted, so it happens once).

### CPU-only

```bash
docker build -t paper-reader --build-arg BASE=python:3.12-slim --build-arg CMAKE_ARGS="" .
docker run -p 8000:8000 \
  -v "$PWD/input:/data/input" -v "$PWD/output:/data/output" -v "$PWD/models:/data/models" \
  paper-reader
```

## Configuration

Environment variables (see `docker-compose.yml` for an annotated set) plus the **⚙️ Settings** tab, which stores its picks in `output/settings.json` — Settings-tab values win.

| Var | Default | Notes |
|---|---|---|
| `INPUT_DIR` / `OUTPUT_DIR` / `MODELS_DIR` | `./input` / `./output` / `./models` | Remapped to `/data/*` by compose. |
| `GGUF_REPO` / `GGUF_FILE` | Qwen2.5-7B-Instruct Q4_K_M | Any instruct GGUF works; a 14B fits on CPU with `N_GPU_LAYERS=0`. |
| `N_GPU_LAYERS` | `-1` (all on GPU) | Lower it if the GPU OOMs while sharing VRAM. |
| `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY` | unset | **BYOK:** an OpenAI-compatible endpoint + model id + bearer key; setting `LLM_BASE_URL` switches narration to the API engine. Optional key for keyless gateways (Ollama, LM Studio). |
| `VOICE` / `SPEED` | `af_heart` / `1.1` | Kokoro voice + TTS speed; per-paper and per-player overrides win. |
| `KOKORO_MODEL` | `kokoro-v1.0.onnx` | The `.fp16.onnx` variant halves model RAM (~177 MB vs ~325 MB) for ~5% slower renders. |
| `NARRATE_MOCK` | unset | `1` = skip the LLM entirely (dev/test). |
| `HF_HOME` | unset | Where model weights cache (compose points it inside `models/`). |

The port (default `8123`) is deliberately non-default — change it to anything free on your box.

### Bring your own key (BYOK)

Open **⚙️ Settings → Narration engine → OpenAI-compatible API** and set the **base URL** (endpoint root — `/chat/completions` is appended), **model id**, and **API key** (optional for local gateways). **Test connection** verifies all three before you commit a paper to it.

What stays local either way: PDF parsing, the Kokoro render, follow-along marks, the web UI. What leaves the machine: only the paper excerpts sent to *your* endpoint for narration (~one chat completion per 1200 words). The key is stored in `output/settings.json`, never echoed back to the browser; env vars `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY` work too (Settings wins). GGUF model downloads are skipped while the API engine is active.

## Troubleshooting

- **Port already in use** — change the left side of `ports:` in `docker-compose.yml`.
- **GPU OOM mid-job** — another service holds VRAM; lower `N_GPU_LAYERS` (e.g. `12` on a shared 6 GB card). The job auto-retries once on CPU.
- **Job stuck in "narrating"** — the LLM child process died; the crash-retry handles it, or hit ↻ retry.
- **`Not enough readable text in this file`** — scanned PDF (no text layer) or a very short file. No OCR by design.
- **`narration API error: …`** — the BYOK endpoint rejected the request (bad key / model / URL); check ⚙️ Settings and “test connection”.
- **Follow-along missing on an old paper** — timing marks were added after the render; re-render once.
- **UI looks stale after code changes** — `app/` is mounted read-only: HTML/JS is live on refresh, `.py` needs `docker compose restart`, and only `requirements.txt` / `Dockerfile` changes need a rebuild.
- **Disk growing** — `output/samples/` (voice samples, preview + per-sentence caches) grows unboundedly; wiping it is safe, everything regenerates.
- **Unusual PDF layouts jumble** — 2-column ordering, hyphen joining, and reference-stripping are heuristics (3-column and exotic journal styles can still confuse them — see the `shortcut:` comments in `extract.py`).

## Podcast feeds

`<origin>/feed.xml` (all finished papers) and `<origin>/feed.xml?tag=<tag>` (one tag) — the Feeds tab lists them with copy buttons.

## Security notes

This is a **local/LAN tool by design**. Three deliberate boundaries to know about before exposing it anywhere:

- `POST /api/upload-url` fetches arbitrary URLs (arXiv, etc.) — an SSRF surface on a LAN. Exposing beyond your LAN? Add IP allowlisting first (see `SECURITY.md`).
- The web UI assumes the browser is trusted; there is no authentication.
- A BYOK API key sits in `output/settings.json` in clear text (the API masks it, but anyone who can reach the app can drive your narration engine — and paper excerpts go to your configured endpoint). Keep the app on your LAN, or add auth before configuring a key.

## Development

```bash
python3 -m venv .venv && source .venv/bin/activate    # Python 3.10–3.13 (kokoro-onnx requirement)
pip install -r requirements-dev.txt   # runtime deps + pytest (prod image uses requirements.txt only)
pytest tests/ -v                      # extraction + mocked-LLM → real TTS → MP3 smoke test
NARRATE_MOCK=1 uvicorn main:app --app-dir app   # run the app without the LLM
```

The GPU-fallback test skips where the CUDA-built llama.cpp won't load. Can't make a venv? Run the suite inside the built image:

```bash
docker run --rm -v "$PWD":/w -w /w <image-name> bash -c "pip install -q pytest && python -m pytest tests/ -q"
```

Lint, format check, and running the exact CI checks locally: [CONTRIBUTING.md](CONTRIBUTING.md). Conduct and security policy: [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), [SECURITY.md](SECURITY.md).

## Project layout

```
app/
  main.py      FastAPI routes + Pipeline (queue, status files, settings, watcher, crash recovery)
  extract.py   source → {title, authors, sections} (PDF/TXT/TeX/DOCX)
  narrate.py   narration script via local GGUF (spawned child) or a BYOK API
  tts.py       Kokoro → MP3 + per-piece disk cache + follow-along marks
  static/      index.html (library UI), view.html (reader/editor), pico.min.css
tests/         pytest suite (heavy deps mocked except the real-TTS smoke test)
Dockerfile     CPU or CUDA image from one file (build args select the path)
```

## Roadmap

Tracked in [issues](https://github.com/jamilgafur/Audio_Summary/issues): IP allowlisting on the URL-fetch endpoint, word-level follow-along (needs phoneme timing Kokoro doesn't expose), OCR for scanned PDFs.

## Acknowledgments

Built on [Kokoro](https://github.com/thewh1teagle/kokoro-onnx) (TTS), [llama.cpp](https://github.com/ggml-org/llama.cpp) (local LLM), [PyMuPDF](https://pymupdf.readthedocs.io/) (PDF), [FastAPI](https://fastapi.tiangolo.com/) (web layer), and [Pico.css](https://picocss.com/) (UI).

## License

[Business Source License 1.1 (BUSL-1.1)](LICENSE) — full text in `LICENSE`, in plain terms:

- **Today**: everything is allowed — use, self-host, modify, redistribute, even commercial use for your own work.
- **Not allowed**: running it as a competing commercial “paper-to-audio service” (a business converting *third parties'* documents on *your* infrastructure). That needs a commercial license from the maintainer.
- **2030-11-07**: it automatically re-licenses to **Apache License 2.0** — fully open source, no action required.

Why BUSL: source-available and free for individuals and internal use, while reserving the managed-service niche from a cloud re-host. Runtime dependencies are MIT/BSD, compatible with both license states. *(Self-applied BUSL text — have counsel review the Additional Use Grant if you're building a commercial product.)*
