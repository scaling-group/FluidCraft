"""Where D3-5 and D3-8 find their stored reference results (CPU only, no extension needed)."""

from pathlib import Path

import pytest

from tests.checks import channel_cylinder_3d


def test_refs_unset_is_a_clear_error(monkeypatch):
    monkeypatch.delenv(channel_cylinder_3d.REFS_ENV, raising=False)
    with pytest.raises(RuntimeError, match=channel_cylinder_3d.REFS_ENV):
        channel_cylinder_3d._refs()


def test_refs_folder_and_plain_names(monkeypatch, tmp_path):
    monkeypatch.setenv(channel_cylinder_3d.REFS_ENV, str(tmp_path))
    assert channel_cylinder_3d._refs() == Path(tmp_path)
    names = [*channel_cylinder_3d.REFERENCE_RUNS.values()]
    for name in names:
        assert "/" not in name and "\\" not in name, name
    assert len(set(channel_cylinder_3d.REFERENCE_RUNS.values())) == len(channel_cylinder_3d.REFERENCE_RUNS)
