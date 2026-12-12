from hashlib import sha256

import pytest

from inksweep.readers import load_plugin


@pytest.mark.parametrize("key", ["''", "42"])
def test_plugin_rejects_invalid_resume_key(tmp_path, key):
    plugin = tmp_path / "reader.py"
    plugin.write_text(f"from test_sweep import fake_spec\nREADER = fake_spec()\nREADER_RESUME_KEY = {key}\n")
    with pytest.raises(TypeError, match="READER_RESUME_KEY must be a non-empty string"):
        load_plugin(str(plugin))


def test_file_plugin_key_tracks_loaded_state(tmp_path, monkeypatch):
    plugin = tmp_path / "reader.py"
    source = "import os\nfrom test_sweep import fake_spec\nREADER = fake_spec()\n"
    plugin.write_text(source)
    assert load_plugin(str(plugin))._plugin_source_sha256 == sha256(source.encode()).hexdigest()
    plugin.write_text(source + "READER_RESUME_KEY = os.environ['INK_TEST_RESUME_KEY']\n")
    monkeypatch.setenv("INK_TEST_RESUME_KEY", "alpha")
    first = load_plugin(str(plugin))._plugin_source_sha256
    assert load_plugin(str(plugin))._plugin_source_sha256 == first
    monkeypatch.setenv("INK_TEST_RESUME_KEY", "beta")
    assert load_plugin(str(plugin))._plugin_source_sha256 != first
