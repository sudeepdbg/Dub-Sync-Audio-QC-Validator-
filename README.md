# Dub Sync & Audio QC Validator

**Author:** Sudeep Kumar

A Flask application for comparing dubbed audio with a master reference and for
running standalone audio QC checks. It uses FFmpeg/FFprobe for media analysis,
Python audio libraries for signal processing, and optional `faster-whisper`
for speech-related checks.

The app analyzes audio only; it does not perform video or lip-sync validation.
QC results are automated indicators, not a replacement for listening review
or a mastering/broadcast compliance workflow.

## Modes

- **Dub Sync (`/upload`)** — upload one reference and one or more comparison
  files to estimate start offset, drift/speed difference, and audio similarity,
  then run the applicable QC checks.
- **Standalone QC (`/qc`)** — check one or more files without a reference.

Available checks include full-file loudness and true peak, silence/dropouts,
level statistics, hum/buzz, low-frequency rumble, dual-mono, phase risk,
audio-stream metadata, and optional language/profanity checks. An optional
M&E stem enables an experimental DME structural comparison.

## Requirements

- Python 3.9 or newer.
- FFmpeg and FFprobe installed and available on `PATH`.
- Python packages used by the application:
  `Flask`, `Flask-Limiter`, `librosa`, `soundfile`, `pyloudnorm`, `numpy`, and
  `scipy`.
- Optional: `faster-whisper` for ASR-based language identification and
  profanity scanning. The model is loaded on demand and may be downloaded on
  first use.

This repository does not currently include a `requirements.txt`. Install the
runtime dependencies explicitly:

```bash
git clone https://github.com/sudeepdbg/Dub-Sync-Audio-QC-Validator-.git
cd Dub-Sync-Audio-QC-Validator-
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install Flask Flask-Limiter librosa soundfile pyloudnorm numpy scipy
# Optional ASR:
pip install faster-whisper
```

Install FFmpeg separately, for example:

```bash
# Debian/Ubuntu
sudo apt-get install ffmpeg

# macOS
brew install ffmpeg
```

## Run locally

```bash
python app.py
```

By default, the application is available at <http://127.0.0.1:5001>. The
development server binds to loopback by default; use a production WSGI server
and an appropriate reverse proxy before exposing it to a network. The app
stores temporary session files under `data/` by default and removes session
directories older than an hour.

## HTTP API

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/` | Web interface |
| `GET` | `/health` | Health response |
| `GET` | `/metrics` | Prometheus-style process counters |
| `POST` | `/upload` | Reference-based synchronization and QC |
| `POST` | `/qc` | Standalone QC |
| `POST` | `/wipe` | Remove stored session data |

Both analysis routes accept `multipart/form-data`.

For `/upload`, provide:

- `reference`: one reference audio file
- `comparison[]`: one or more comparison audio files
- Optional `me_stem`: an M&E stem for the experimental DME check
- Optional `run_asr=true`, `expected_language`, and `vocal_logic=true`

For `/qc`, provide:

- `files[]`: one or more audio files
- Optional `me_stem`, `run_asr=true`, and `expected_language`

Supported file extensions are WAV, MP3, FLAC, AAC, OGG, M4A, AIFF/AIF, Opus,
MXF, ADM, EC3, and AC3. The default per-file limit is 200 MiB and the default
request-body limit is 1 GiB.

Example standalone request:

```bash
curl -X POST http://127.0.0.1:5001/qc \
  -F 'files[]=@mix.wav' \
  -F 'run_asr=false'
```

## Configuration

Configuration is read from environment variables in `app.py` and
`capability_extensions.py`.

| Variable | Default | Purpose |
| --- | --- | --- |
| `FLASK_HOST` / `FLASK_PORT` | `127.0.0.1` / `5001` | Development-server bind address |
| `FLASK_DEBUG` | `false` | Enable Flask debug mode |
| `DATA_DIR` | `./data` | Temporary session-file directory |
| `FFMPEG_PATH` / `FFPROBE_PATH` | `ffmpeg` / `ffprobe` | Executable paths |
| `MAX_CONTENT_LENGTH` | `1073741824` | Maximum request body in bytes |
| `MAX_FILE_SIZE` | `209715200` | Maximum individual file in bytes |
| `MAX_WORKERS` | `4` | Parallel file-processing workers |
| `RATE_LIMIT` | `10 per minute` | Default Flask-Limiter rate |
| `UPLOAD_RATE_LIMIT` / `QC_RATE_LIMIT` | `10 per minute` | Route-specific limits |
| `LIMITER_STORAGE` | `memory://` | Flask-Limiter storage URI |
| `WHISPER_MODEL_SIZE` | `base` | Optional faster-whisper model |
| `WHISPER_DEVICE` | `cpu` | ASR device |
| `WHISPER_COMPUTE_TYPE` | `int8` | ASR compute type |

If deploying multiple application workers or instances, configure a shared
rate-limit storage backend instead of the in-memory default.

## Limitations

- Hum, rumble, and dual-mono analysis sample only the beginning of a file, so
  intermittent issues later in the program may be missed.
- Level-spike detection is statistical; it is not sample-accurate click/pop
  detection.
- DME structural analysis is heuristic and experimental, not a full stem
  separation or mix-compliance test.
- Atmos/DTS:X stream metadata can identify some bed information but cannot
  report object counts/positions. Unavailable measurements are reported as
  informational or unmeasured rather than a verified pass.
- Whisper inference is optional, resource-intensive, and serialized by the
  transcription engine.
- The routes do not implement authentication, and `/wipe` removes stored
  session data. Keep the development deployment on a trusted network and
  protect administrative/cleanup operations in any production deployment.
- No automated test suite is included in this repository.

## Repository layout

```text
app.py                    Flask routes and audio-analysis pipeline
capability_extensions.py  Optional ASR, DME, audio-description, and loudness checks
templates/index.html      Browser UI
```
