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


def test_srv3_xml_track_is_parsed():
    xml = ('<?xml version="1.0" encoding="utf-8" ?><timedtext format="3"><body>'
           '<p t="1500" d="2000">Can you <s>explain</s> backprop?</p>'
           '<p t="75250" d="900">  </p>'
           '<p t="75250" d="900">It&#39;s the chain rule.</p>'
           '</body></timedtext>')
    assert transcript_fetcher._parse_caption_xml(xml) == (
        "[00:01] Can you explain backprop?\n[01:15] It's the chain rule.")


def test_legacy_xml_track_is_parsed_and_unescaped():
    xml = ('<transcript><text start="0" dur="1">Hi &amp;#39;there&amp;#39;</text>'
           '<text start="61.9" dur="1">bye</text></transcript>')
    assert transcript_fetcher._parse_caption_xml(xml) == "[00:00] Hi 'there'\n[01:01] bye"


def test_unusable_xml_returns_none():
    assert transcript_fetcher._parse_caption_xml("<html><body>Sign in</body></html>") is None
    assert transcript_fetcher._parse_caption_xml("<broken") is None


def test_endpoint_uses_srv3_reply(monkeypatch):
    class Reply:
        def __init__(self, body):
            self.body = body.encode()

        def read(self):
            return self.body

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    seen = []

    def fake_urlopen(req, timeout):
        seen.append(req.full_url)
        return Reply('<timedtext><body><p t="0">only line</p></body></timedtext>')

    monkeypatch.setattr(transcript_fetcher.urllib.request, "urlopen", fake_urlopen)
    assert transcript_fetcher._try_timedtext_endpoint("abc") == "[00:00] only line"
    assert len(seen) == 1 and "fmt=srv3" in seen[0]
