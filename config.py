"""
Configuration — reads everything from environment variables, never hardcodes keys.

API KEYS (auto-detected by prefix, mixed pools allowed):
    - Groq keys      start with "gsk_"    (https://console.groq.com/keys)
    - OpenRouter keys start with "sk-or-" (https://openrouter.ai/keys)

Set them via the GROQ_API_KEYS environment variable as a comma-separated list.
The pipeline rotates across all keys and picks the correct provider per key.

    PowerShell:  $env:GROQ_API_KEYS = "gsk_...,sk-or-..."
    Bash:        export GROQ_API_KEYS="gsk_...,sk-or-..."

You may also put them in a `.env` file (one KEY=VALUE per line); it is loaded
if present. Never commit `.env` or real keys — see `.gitignore`.
"""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _load_dotenv(path: str) -> None:
    """Load KEY=VALUE lines from `path` into os.environ without overriding it.

    Accepts the usual .env spellings: `export KEY=...` and values wrapped in
    single or double quotes. Quotes used to be kept, so GROQ_API_KEYS="gsk_a"
    became the key '"gsk_a' and every call failed authentication.
    """
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            if key.startswith("export "):
                key = key[len("export "):].strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
                value = value[1:-1]
            os.environ.setdefault(key, value)


# API keys (Groq and/or OpenRouter), from the environment or the .env next to
# this file (not the current directory, so running from elsewhere still works).
_load_dotenv(os.path.join(BASE_DIR, ".env"))

raw_keys = os.environ.get("GROQ_API_KEYS", os.environ.get("GROQ_API_KEY", ""))
GROQ_API_KEYS = [k.strip() for k in raw_keys.split(",") if k.strip()]



def first_groq_key(keys: list[str]) -> str:
    """The first Groq key in `keys`, or "" when there is none.

    Whisper transcription only exists on Groq. Taking keys[0] sent an
    OpenRouter key (sk-or-...) to Groq whenever it was listed first, and
    the audio fallback failed with an auth error.
    """
    return next((k for k in keys if not k.startswith("sk-or-")), "")


# Key for the Whisper transcription fallback (Groq only)
GROQ_API_KEY = first_groq_key(GROQ_API_KEYS)

WHISPER_MODEL = "whisper-large-v3"

# Directories (runtime data is gitignored)
DOWNLOADS_DIR = os.path.join(BASE_DIR, "downloads")
AUDIO_DIR = os.path.join(BASE_DIR, "audio")
TRANSCRIPTS_DIR = os.path.join(BASE_DIR, "transcripts")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
BROWSER_PROFILE_DIR = os.path.join(BASE_DIR, "browser_profile")

for d in [DOWNLOADS_DIR, AUDIO_DIR, TRANSCRIPTS_DIR, REPORTS_DIR]:
    os.makedirs(d, exist_ok=True)


def google_profile_ready() -> bool:
    """True if the user has run `python analyzer.py --login` (a Chrome profile
    with a saved Google session exists). Single source of truth shared by the
    CLI, transcript fetcher, and browser scraper."""
    return os.path.isdir(BROWSER_PROFILE_DIR) and os.path.exists(
        os.path.join(BROWSER_PROFILE_DIR, "Default")
    )
