# Viva AI Analyzer

Turns Google Drive / Google Meet viva (oral exam) recordings into graded, TA-ready
**Markdown** and **HTML** reports.

It fetches the recording's captions/transcript, chunks it into 15-minute segments,
digests each segment with an LLM, then synthesizes a full assessment: executive
summary, action items, performance scorecard, topic competency matrix, key technical
questions, audit notes, and a chronological chapter log.

## Setup (one-time)

### 1. Log in to Google (required)

```
python analyzer.py --login
```

A Chrome window opens. Sign in with the Google account that can access your
Drive recordings, then close the window. The authenticated session is saved to
`browser_profile/` and reused on later runs. This step is required before
processing any recording.

### 2. Add your API keys

The pipeline uses either **Groq** and/or **OpenRouter** models. Keys are read from
the `GROQ_API_KEYS` environment variable as a comma-separated list, and the code
**automatically detects** which provider each key belongs to by its prefix:

| Provider    | Key prefix | Where to get one          |
|-------------|------------|---------------------------|
| Groq        | `gsk_...`  | https://console.groq.com/keys |
| OpenRouter  | `sk-or-...`| https://openrouter.ai/keys    |

You may mix both providers in the same list — the router round-robins across all
keys and routes each to the right endpoint.

PowerShell:
```powershell
$env:GROQ_API_KEYS = "gsk_xxx,sk-or-yyy"
```

Bash:
```bash
export GROQ_API_KEYS="gsk_xxx,sk-or-yyy"
```

Alternatively, create a `.env` file in this folder (next to `config.py`) with
`GROQ_API_KEYS=gsk_xxx,sk-or-yyy`; quotes and a leading `export` are fine. It
is loaded automatically, and real environment variables win over it. Never
commit `.env` or your real keys. The Whisper fallback needs at least one Groq
key (`gsk_...`); with OpenRouter keys only, it is skipped.

### 3. Install dependencies

```bash
pip install -r requirements.txt
playwright install chromium   # optional, only if system Chrome is unavailable
```

`ffmpeg` must be on your PATH (used only for audio transcription fallback).

## Usage

```bash
python analyzer.py "https://drive.google.com/file/d/FILE_ID/view"
python analyzer.py "LINK_1" "LINK_2" ...        # multiple links
python analyzer.py --file links.txt             # one link per line, # comments allowed
python analyzer.py --force LINK                 # ignore checkpoints, regenerate everything
```

### Resumable runs

Every analyzed 15-minute segment is checkpointed to
`transcripts/{file_id}_digest_segNN.json` as soon as it validates. If a run is
interrupted (quota limit, crash), re-running the same command digests only the
segments that are still missing — finished segments cost nothing. The final
synthesis pass runs once all segments are complete and its output is cached too,
so a fully cached re-run makes zero LLM calls. A cached synthesis that is missing
sections (or has a cut-off table) is regenerated on the next run while the
segments stay cached, so you do not need `--force` for that.

### Outputs

- `reports/{file_id}_report.md` — the full graded report
- `reports/{file_id}_report.html` — interactive visual dashboard
- `transcripts/{file_id}_transcript.txt` — cached transcript (fast re-runs)
- `transcripts/{file_id}_digest_segNN.json` — per-segment checkpoints (resume)

## How it works

1. **Transcript fetch** — local cache first, then the public Drive timedtext
   endpoint (srv3/legacy XML or JSON captions), then the authenticated browser
   session; falls back to downloading the video + Whisper transcription if no
   captions exist.
2. **Report generation (2-pass)** — digests each 15-min segment (Pass 1), then
   synthesizes the full scorecard with token-aware grounding (Pass 2). Chapters and
   metrics are checked against actual dialogue coverage so silent stretches don't
   skew the report.
3. **HTML dashboard** — renders the report as an interactive page.

## Project layout

```
analyzer.py            CLI entry point
transcript_fetcher.py  transcript acquisition (cache → timedtext → browser → whisper)
report_generator.py    2-pass LLM report generation + key/model router
html_generator.py      interactive HTML dashboard
browser_scraper.py     authenticated browser session (--login) + caption scraping
gdrive_downloader.py   video download (public or authenticated)
audio_extractor.py     ffmpeg audio extraction for whisper fallback
config.py              configuration + API key loading (env / .env)
```

## Tests

Offline tests cover caption parsing, the transcript cache, link/file-id
handling, `.env` loading, the key/model router (with scripted fake clients)
and `generate_report` end to end against a scripted router. Nothing calls
Groq, OpenRouter, Google or a browser, and no keys are needed. CI runs them
with ruff on every push.

```bash
pip install -r requirements-dev.txt
ruff check .
python -m pytest -q
```

## Notes

- Reports and transcripts are cached; re-running a link skips network/Whisper work.
- Never commit `browser_profile/`, `cookies.txt`, `.env`, or anything under
  `transcripts/`, `audio/`, `downloads/`, `reports/` (all gitignored).