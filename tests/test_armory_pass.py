"""The Armory pass: sent when the file is there, and nothing changes when it is not."""
import io
import json
from unittest import mock

from estate_brain import keys, registry


def _calls(monkeypatch, tmp_path, with_pass):
    monkeypatch.setenv("HOME", str(tmp_path))
    if with_pass:
        folder = tmp_path / ".config" / "armory" / "passes"
        folder.mkdir(parents=True)
        (folder / "model-layer").write_text("X-Armory-Pass: model-layer.test.abc\n")
    seen = []

    def fake(req, timeout):
        seen.append(req.get_header("X-armory-pass"))
        return io.BytesIO(json.dumps({"profiles": {}, "openai_api_key": "k"}).encode())

    monkeypatch.setattr(registry, "url", lambda: "http://armory.test")
    monkeypatch.setattr(keys, "_resolver", None)
    monkeypatch.setitem(keys._keys, "at", -1e9)
    with mock.patch("urllib.request.urlopen", fake):
        registry.fetch("http://armory.test")
        assert keys.keyring("openai_api_key") == "k"
    return seen


def test_pass_is_sent(monkeypatch, tmp_path):
    assert _calls(monkeypatch, tmp_path, True) == ["model-layer.test.abc"] * 2


def test_no_pass_file(monkeypatch, tmp_path):
    assert _calls(monkeypatch, tmp_path, False) == [None, None]


def test_keys_are_fetched_right_after_a_restart():
    """The clock counts from boot: a start value of 0 hid the keys for the first five minutes."""
    import subprocess
    import sys
    code = ("import io, time, urllib.request as u; time.monotonic = lambda: 10.0\n"
            "from estate_brain import keys, registry; registry.url = lambda: 'http://armory.test'\n"
            "u.urlopen = lambda req, timeout: io.BytesIO(b'{\"openai_api_key\": \"k\"}')\n"
            "assert keys.keyring('openai_api_key') == 'k'")
    subprocess.run([sys.executable, "-c", code], check=True)
