import html
import os
import urllib.request
import xml.etree.ElementTree as ET
from config import TRANSCRIPTS_DIR, google_profile_ready
from gdrive_downloader import download_from_gdrive, extract_file_id
from audio_extractor import extract_audio
from browser_scraper import _save_transcript
from timedtext import parse as parse_timedtext_json


def fetch_transcript_from_gdrive(file_id_or_url: str) -> dict:
    """
    Get the transcript for a Google Drive / YouTube video using a multi-tiered
    strategy. Publicly accessible files need NO login at all:

    1. Local Cache Check (reads existing .txt or auto-parses raw TimedText JSON).
    2. Google Drive TimedText API endpoint (public captions).
    3. Authenticated Browser Scraper — ONLY if `python analyzer.py --login` has
       been run (needed for domain/org-restricted files).
    4. Fallback: Download video -> ffmpeg audio -> Groq Whisper.

    Returns:
        dict: {
            "text": str (full transcript text),
            "segments": list (optional timestamp segments),
            "method": str (which strategy succeeded),
            "file_id": str
        }
    """
    file_id = extract_file_id(file_id_or_url)
    print(f"\n{'='*60}")
    print(f"[Transcript] Processing GDrive file: {file_id}")
    print(f"{'='*60}")

    # 1. Local cache: the parsed .txt, else a raw TimedText JSON payload
    #    (the browser scraper keeps one as _raw_json.json) re-parsed here.
    cached = _load_cached_transcript(file_id)
    if cached:
        return {
            "text": cached,
            "segments": [],
            "method": "local_cache",
            "file_id": file_id
        }

    # 2. TimedText Direct API Endpoint (public captions, no login)
    print("[Attempt] Trying Google Drive timedtext endpoint...")
    timedtext_result = _try_timedtext_endpoint(file_id)
    if timedtext_result:
        _save_transcript(file_id, timedtext_result)
        return {
            "text": timedtext_result,
            "segments": [],
            "method": "timedtext_api",
            "file_id": file_id
        }

    # 3. Browser Scraper (authenticated session, only if --login was run)
    if google_profile_ready():
        try:
            from browser_scraper import scrape_gdrive_transcript
            scraped_text = scrape_gdrive_transcript(file_id)
            if scraped_text and len(scraped_text) > 100:
                print("[Browser Scraper] Successfully extracted full transcript!")
                return {
                    "text": scraped_text,
                    "segments": [],
                    "method": "browser_scraper",
                    "file_id": file_id
                }
        except Exception as e:
            print(f"[Browser Scraper] Scraper notice: {e}")

    # 4. Fallback: Download Video -> Compress Audio -> Groq Whisper
    print("\n[Fallback] Downloading video and transcribing with Groq Whisper...")
    try:
        from groq import Groq
        from config import GROQ_API_KEY, WHISPER_MODEL

        # Check before downloading: the video can be gigabytes.
        if not GROQ_API_KEY:
            raise RuntimeError("Whisper transcription needs a Groq key (gsk_...); "
                               "only OpenRouter keys are configured")
        video_path = download_from_gdrive(file_id)
        audio_path = extract_audio(video_path, file_id)

        client = Groq(api_key=GROQ_API_KEY)
        with open(audio_path, "rb") as audio_file:
            transcription = client.audio.transcriptions.create(
                file=(os.path.basename(audio_path), audio_file.read()),
                model=WHISPER_MODEL,
                response_format="verbose_json",
                language="en"
            )

        transcript_text = transcription.text
        segments = getattr(transcription, "segments", [])

        # Format segments with timestamps
        if segments:
            formatted_lines = []
            for seg in segments:
                start = seg.get("start", 0) if isinstance(seg, dict) else getattr(seg, "start", 0)
                text = seg.get("text", "") if isinstance(seg, dict) else getattr(seg, "text", "")
                mins = int(start // 60)
                secs = int(start % 60)
                formatted_lines.append(f"[{mins:02d}:{secs:02d}] {text.strip()}")
            transcript_text = "\n".join(formatted_lines)

        _save_transcript(file_id, transcript_text)

        return {
            "text": transcript_text,
            "segments": segments,
            "method": "whisper_fallback",
            "file_id": file_id
        }
    except Exception as e:
        print(f"[Error] Audio extraction fallback failed: {e}")

    # All tiers failed — give the user actionable guidance
    hint = (
        "\n[Hint] No public transcript/captions were found for this file.\n"
        "    - If the file is PUBLIC, it may have no auto-generated captions "
        "(only a video download is possible, which already failed).\n"
        "    - If the file is RESTRICTED to your org/domain, authenticate once with:\n"
        "          python analyzer.py --login\n"
        "      then re-run this same command."
    )
    print(hint)
    return {"text": "", "segments": [], "method": "failed", "file_id": file_id}


def _load_cached_transcript(file_id: str):
    """Return a cached transcript for file_id, or None.

    A JSON cache that does not parse into dialogue is skipped rather than
    returned: handing raw JSON to the LLM as "the transcript" produced a
    report about caption metadata instead of the viva.
    """
    candidates = [
        os.path.join(TRANSCRIPTS_DIR, f"{file_id}_transcript.txt"),
        os.path.join(TRANSCRIPTS_DIR, f"{file_id}_transcript.json"),
        os.path.join(TRANSCRIPTS_DIR, f"{file_id}_raw_json.json"),
    ]
    for path in candidates:
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            content = f.read().strip()

        if content.startswith("{"):
            print("[Cache] Found raw Google TimedText JSON in cache: parsing dialogue...")
            parsed = parse_timedtext_json(content)
            if not parsed:
                print(f"[Cache] Ignoring {path}: no caption dialogue in it")
                continue
            content = parsed
            _save_transcript(file_id, content)

        if len(content) > 50:
            print(f"[Cache] Loaded validated transcript: {path}")
            return content
    return None


def _try_timedtext_endpoint(file_id: str) -> str:
    """Try fetching captions from Google Drive's timedtext endpoint."""
    urls = [
        f"https://drive.google.com/timedtext?v={file_id}&lang=en&fmt=srv3",
        f"https://drive.google.com/timedtext?v={file_id}&lang=en&fmt=vtt",
        f"https://drive.google.com/timedtext?v={file_id}&lang=en",
        f"https://video.google.com/timedtext?v={file_id}&lang=en&fmt=vtt",
    ]

    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                content = resp.read().decode("utf-8")
                if content.lstrip().startswith("{"):
                    parsed = parse_timedtext_json(content)
                elif content.lstrip().startswith("<"):
                    parsed = _parse_caption_xml(content)
                else:
                    parsed = None
                if parsed:
                    return parsed
        except Exception:
            continue
    return None


def _parse_caption_xml(content: str):
    """'[MM:SS] text' lines from a TimedText XML track, or None.

    Handles both XML shapes the endpoint serves: the legacy
    <transcript><text start="12.5"> (seconds) and srv3
    <timedtext><body><p t="12500"> (milliseconds). srv3 is what the first
    URL asks for, and it used to be thrown away because it has no <text>.
    """
    try:
        root = ET.fromstring(content)
    except ET.ParseError:
        return None
    lines = []
    for elem in root.iter():
        if elem.tag == "text" and "start" in elem.attrib:
            start = float(elem.attrib["start"])
        elif elem.tag == "p" and "t" in elem.attrib:
            start = int(elem.attrib["t"]) / 1000
        else:
            continue
        # The legacy track double-escapes entities ("&amp;#39;").
        text = " ".join(html.unescape("".join(elem.itertext())).split())
        if text:
            lines.append(f"[{int(start // 60):02d}:{int(start % 60):02d}] {text}")
    return "\n".join(lines) or None
