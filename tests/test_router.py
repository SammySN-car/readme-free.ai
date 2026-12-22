from types import SimpleNamespace

import pytest

import report_generator as rg

CHAPTER = "### [00:00 – 01:00] — Intro\n- **Discussion:** Opening remarks."


class FakeClient:
    """Answers chat.completions.create from a per-(key, model) script."""

    def __init__(self, key, script, calls):
        self.key = key
        self.script = script
        self.calls = calls
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, model, **_kw):
        self.calls.append((self.key, model))
        outcome = self.script.get((self.key, model), self.script.get(self.key, ""))
        if isinstance(outcome, list):          # successive outcomes, last one repeats
            outcome = outcome.pop(0) if len(outcome) > 1 else outcome[0]
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=outcome))])


@pytest.fixture
def make_router(monkeypatch):
    slept = []
    monkeypatch.setattr(rg.time, "sleep", slept.append)

    def build(keys, models, script):
        calls = []
        monkeypatch.setattr(rg, "_make_client", lambda key: FakeClient(key, script, calls))
        router = rg.ModelRouter(api_keys=keys, models=models)
        return router, calls, slept

    return build


def test_success_returns_cleaned_chapter(make_router):
    router, calls, _ = make_router(["gsk_a"], ["m1"], {"gsk_a": "thinking...\n" + CHAPTER})
    assert router.call([], max_tokens=10) == CHAPTER
    assert calls == [("gsk_a", "m1")]


def test_daily_limit_skips_without_waiting(make_router):
    tpd = RuntimeError("Error code: 429 - Rate limit reached for model `m1` on tokens per day (TPD): "
                       "Limit 500000, Used 499990. Please try again in 7m.")
    script = {("gsk_a", "m1"): tpd, ("gsk_a", "m2"): CHAPTER}
    router, calls, slept = make_router(["gsk_a"], ["m1", "m2"], script)
    assert router.call([], max_tokens=10, allow_tpm_wait=True) == CHAPTER
    assert calls == [("gsk_a", "m1"), ("gsk_a", "m2")]
    assert slept == []
    assert ("gsk_a", "m1") in router._exhausted_key_models


def test_tpm_limit_waits_and_retries(make_router):
    tpm = RuntimeError("429 Rate limit reached on tokens per minute (TPM): Limit 6000")
    router, calls, slept = make_router(["gsk_a"], ["m1"], {"gsk_a": [tpm, CHAPTER]})
    assert router.call([], max_tokens=10, allow_tpm_wait=True) == CHAPTER
    assert calls == [("gsk_a", "m1"), ("gsk_a", "m1")]
    assert slept and slept[0] >= 60


def test_exhausted_key_does_not_hand_back_a_key_already_tried(make_router):
    # Key b fails with an auth error; key a has every model exhausted for the
    # day. The request must end after trying b once, not try b again.
    auth = RuntimeError("Error code: 401 - invalid api key")
    router, calls, _ = make_router(["gsk_a", "gsk_b"], ["m1"], {"gsk_b": auth})
    router._exhausted_key_models.add(("gsk_a", "m1"))
    router._call_count = 1  # start the rotation at key b
    with pytest.raises(RuntimeError, match="invalid api key"):
        router.call([], max_tokens=10)
    assert calls == [("gsk_b", "m1")]


def test_openrouter_key_uses_openrouter_pool(make_router):
    router, calls, _ = make_router(["sk-or-x"], ["groq-only"], {"sk-or-x": CHAPTER})
    router.call([], max_tokens=10)
    assert calls[0][1] in rg.OPENROUTER_MODEL_POOL
