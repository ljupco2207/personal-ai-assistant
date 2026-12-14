import sys
from importlib import metadata

import pytest

from personal_ai_assistant import main


@pytest.mark.parametrize("args", [[], ["--help"]])
def test_cli_help(monkeypatch, capsys, args):
    monkeypatch.setattr(metadata, "version", lambda name: "0.1.0")
    monkeypatch.setattr(sys, "argv", ["personal-ai-assistant", *args])
    if args:
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 0
    else:
        main()
    assert "docker compose up" in capsys.readouterr().out


def test_cli_version(monkeypatch, capsys):
    monkeypatch.setattr(metadata, "version", lambda name: "0.1.0")
    monkeypatch.setattr(sys, "argv", ["personal-ai-assistant", "--version"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == "personal-ai-assistant 0.1.0"
