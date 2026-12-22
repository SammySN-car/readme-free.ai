import os

import config


def test_dotenv_strips_quotes_and_export(tmp_path, monkeypatch):
    for name in ("VIVA_T_A", "VIVA_T_B", "VIVA_T_C", "VIVA_T_D"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("VIVA_T_D", "from-env")
    env = tmp_path / ".env"
    env.write_text(
        "\ufeff# keys\n"
        'VIVA_T_A="gsk_one,sk-or-two"\n'
        "export VIVA_T_B='gsk_three'\n"
        "VIVA_T_C = plain=value \n"
        "VIVA_T_D=from-file\n"
        "not a pair\n",
        encoding="utf-8")
    config._load_dotenv(str(env))
    assert os.environ["VIVA_T_A"] == "gsk_one,sk-or-two"
    assert os.environ["VIVA_T_B"] == "gsk_three"
    assert os.environ["VIVA_T_C"] == "plain=value"
    assert os.environ["VIVA_T_D"] == "from-env"


def test_missing_dotenv_is_ignored(tmp_path):
    config._load_dotenv(str(tmp_path / "nope.env"))


def test_whisper_key_is_the_first_groq_key():
    assert config.first_groq_key(["sk-or-a", "gsk_b", "gsk_c"]) == "gsk_b"
    assert config.first_groq_key(["sk-or-a"]) == ""
    assert config.first_groq_key([]) == ""
