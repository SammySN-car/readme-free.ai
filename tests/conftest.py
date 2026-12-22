import os

import pytest

# Never let a developer's real keys reach code under test.
os.environ["GROQ_API_KEYS"] = "gsk_test_key_aaaaaa,sk-or-test_key_bbbbbb"


@pytest.fixture
def transcripts_dir(tmp_path, monkeypatch):
    import browser_scraper
    import transcript_fetcher

    monkeypatch.setattr(transcript_fetcher, "TRANSCRIPTS_DIR", str(tmp_path))
    monkeypatch.setattr(browser_scraper, "TRANSCRIPTS_DIR", str(tmp_path))
    return tmp_path
