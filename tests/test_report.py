import pytest

import report_generator as rg

FULL_SYNTHESIS = "\n\n".join(
    f"## {name}\n- Grounded point about the candidate." for name in rg.REQUIRED_SECTIONS)

TRANSCRIPT = "\n".join(
    f"[{m:02d}:{s:02d}] Examiner asks question number {m * 60 + s} about the project?"
    for m in range(0, 3) for s in range(0, 60, 10))


class FakeRouter:
    def __init__(self, synthesis):
        self.synthesis = list(synthesis)
        self.calls = []

    def call(self, messages, max_tokens, is_synthesis=False, **_kw):
        self.calls.append("synthesis" if is_synthesis else "digest")
        if is_synthesis:
            return self.synthesis.pop(0) if len(self.synthesis) > 1 else self.synthesis[0]
        return ("### [00:00 – 03:00] — Questions\n"
                "- **Discussion & Events:** The examiner asks about the project.")


@pytest.fixture
def offline(tmp_path, monkeypatch):
    monkeypatch.setattr(rg, "REPORTS_DIR", str(tmp_path))
    monkeypatch.setattr(rg, "TRANSCRIPTS_DIR", str(tmp_path))
    monkeypatch.setattr(rg, "_estimate_tokens", lambda text: len(text or "") // 4)
    monkeypatch.setattr(rg.time, "sleep", lambda _s: None)

    def install(router):
        monkeypatch.setattr(rg, "ModelRouter", lambda api_keys, models: router)
        return router

    return tmp_path, install


def test_better_synthesis_keeps_the_more_complete_output():
    partial = "## Executive Summary\n- only this."
    assert rg._better_synthesis(FULL_SYNTHESIS, partial) == FULL_SYNTHESIS
    assert rg._better_synthesis(partial, FULL_SYNTHESIS) == FULL_SYNTHESIS
    assert rg._better_synthesis(None, partial) == partial
    assert rg._better_synthesis(partial, None) == partial


def test_incomplete_synthesis_cache_is_not_reused(tmp_path):
    path = tmp_path / "x_synthesis.md"
    assert rg._load_cached_synthesis(str(path)) is None
    path.write_text("## Executive Summary\n- partial", encoding="utf-8")
    assert rg._load_cached_synthesis(str(path)) is None
    path.write_text(FULL_SYNTHESIS + "\n| a | b", encoding="utf-8")
    assert rg._load_cached_synthesis(str(path)) is None
    path.write_text(FULL_SYNTHESIS, encoding="utf-8")
    assert rg._load_cached_synthesis(str(path)) == FULL_SYNTHESIS


def test_rerun_with_cached_segments_regenerates_incomplete_synthesis(offline):
    tmp, install = offline
    first = install(FakeRouter(["## Executive Summary\n- partial only."]))
    rg.generate_report(TRANSCRIPT, "vid")
    assert first.calls[0] == "digest"

    second = install(FakeRouter([FULL_SYNTHESIS]))
    report = rg.generate_report(TRANSCRIPT, "vid")
    assert "digest" not in second.calls          # segments came from checkpoints
    assert "synthesis" in second.calls           # but the partial synthesis was redone
    assert all(name in report for name in rg.REQUIRED_SECTIONS)

    third = install(FakeRouter([FULL_SYNTHESIS]))
    rg.generate_report(TRANSCRIPT, "vid")
    assert third.calls == []                     # complete cache: zero LLM calls


def test_missing_section_retry_cannot_make_the_report_worse(offline):
    _, install = offline
    five = "\n\n".join(f"## {n}\n- Point." for n in rg.REQUIRED_SECTIONS[:-1])
    router = install(FakeRouter([five, "## Executive Summary\n- worse retry.", ""]))
    report = rg.generate_report(TRANSCRIPT, "vid2")
    assert "worse retry" not in report
    for name in rg.REQUIRED_SECTIONS[:-1]:
        assert f"## {name}" in report
    assert router.calls.count("synthesis") >= 2


def test_condense_never_moves_bullets_under_another_chapter(monkeypatch):
    monkeypatch.setattr(rg, "_estimate_tokens", lambda text: len(text or "") // 4)
    text = "\n".join([
        "### [00:00 – 05:00] — Intro",
        "- **Discussion:** " + "intro words " * 60,
        "### [05:00 – 10:00] — " + "Very long chapter title " * 40,
        "- **Discussion:** B-ONLY bullet.",
        "### [10:00 – 12:00] — Wrap-up",
        "- **Discussion:** closing remarks.",
    ])
    out = rg._condense_chapters_for_synthesis(text, max_tokens=300)
    assert "B-ONLY" not in out
    assert "Wrap-up" in out and "closing remarks" in out
    assert rg._budget_tokens(out) <= 300


def test_condense_returns_short_text_unchanged(monkeypatch):
    monkeypatch.setattr(rg, "_estimate_tokens", lambda text: len(text or "") // 4)
    short = "### [00:00] — A\n- x."
    assert rg._condense_chapters_for_synthesis(short, max_tokens=100) == short
