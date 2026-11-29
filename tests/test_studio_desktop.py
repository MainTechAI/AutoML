"""The desktop launcher: server in a thread, and the self-test the packaged builds run (no window needed)."""
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")


def test_desktop_self_test_trains_a_model(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOML_STUDIO_HOME", str(tmp_path / "studio"))
    from automl_studio.desktop import main
    assert main(["--self-test"]) == 0
    log = (tmp_path / "studio" / "selftest.log").read_text(encoding="utf-8")
    assert "self-test passed" in log
