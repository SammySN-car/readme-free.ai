import json

import timedtext
import transcript_fetcher


def payload(*events):
    return json.dumps({"events": list(events)})


def ev(t_ms, text, d_ms=1000, speaker_change=False):
    seg = {"utf8": text}
    if speaker_change:
        seg["isSpeakerChange"] = True
    return {"tStartMs": t_ms, "dDurationMs": d_ms, "segs": [seg]}


def test_parse_formats_turns_and_splits_on_pause_and_speaker():
    out = timedtext.parse(payload(
        ev(0, "Hello, can you share your screen?"),
        ev(1500, "a bit more"),
        ev(10_000, "Sure, sharing now."),          # long pause -> new turn
        ev(11_000, ">> What is a ReLU?"),           # speaker marker -> new turn
    ))
    turns = [t.strip() for t in out.split("\n\n") if t.strip().startswith("[")]
    assert turns == [
        "[00:00] Hello, can you share your screen? a bit more",
        "[00:10] Sure, sharing now.",
        "[00:11] What is a ReLU?",
    ]
    assert "# Total Dialogue Turns: 3" in out


def test_parse_returns_none_for_tracks_without_text():
    assert timedtext.parse(payload()) is None
    assert timedtext.parse(payload(ev(0, "  "), ev(10, "\n"))) is None
    assert timedtext.parse("not json") is None


def test_cache_prefers_txt(transcripts_dir):
    (transcripts_dir / "f1_transcript.txt").write_text("[00:00] " + "words " * 20, encoding="utf-8")
    assert transcript_fetcher._load_cached_transcript("f1").startswith("[00:00] words")


def test_cache_skips_json_without_dialogue(transcripts_dir):
    (transcripts_dir / "f2_transcript.json").write_text(
        json.dumps({"events": [], "wireMagic": "pb3", "pens": [{}] * 20}), encoding="utf-8")
    assert transcript_fetcher._load_cached_transcript("f2") is None


def test_cache_reparses_raw_scraper_payload(transcripts_dir):
    (transcripts_dir / "f3_raw_json.json").write_text(
        payload(ev(0, "First question about the project architecture."),
                ev(30_000, "Second answer about the training loop.")),
        encoding="utf-8")
    text = transcript_fetcher._load_cached_transcript("f3")
    assert "[00:30] Second answer" in text
    # and it is now cached as .txt for the next run
    assert (transcripts_dir / "f3_transcript.txt").read_text(encoding="utf-8") == text
