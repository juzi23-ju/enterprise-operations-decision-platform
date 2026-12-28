"""The standalone release uses the documented neighbouring Harness checkout."""

import sys

import pytest

from scripts import serve_stack


def test_default_harness_root_matches_public_sibling_layout(tmp_path, monkeypatch):
    platform = tmp_path / "enterprise-operations-decision-platform"
    harness = tmp_path / "AegisAgent-Harness"
    interpreter = harness / (
        ".venv/Scripts/python.exe" if sys.platform == "win32" else ".venv/bin/python"
    )
    interpreter.parent.mkdir(parents=True)
    interpreter.touch()
    execution = harness / "aegis_agent/service/execution.py"
    execution.parent.mkdir(parents=True)
    execution.touch()
    monkeypatch.setattr(serve_stack, "ROOT", platform)
    monkeypatch.setattr(sys, "argv", ["serve_stack"])

    class ReachedPortCheck(Exception):
        pass

    def mark_reached(_port):
        raise ReachedPortCheck

    monkeypatch.setattr(serve_stack, "free_port", mark_reached)
    with pytest.raises(ReachedPortCheck):
        serve_stack.main()
