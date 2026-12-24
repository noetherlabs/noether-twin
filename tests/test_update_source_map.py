import hashlib
import json
import runpy
from pathlib import Path

import pytest

example = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/update_source_map.py"))


def test_updates_only_named_release_files(tmp_path, monkeypatch):
    target = tmp_path / "source-map.json"
    target.write_text(json.dumps({"files": {"README.md": {"origin_sha256": "original"},
                                           "uv.lock": {"acquisition_source_sha256": "retained"},
                                           "results/data.json": {}}}))
    monkeypatch.setattr(example["subprocess"], "check_output",
                        lambda *args, **kwargs: "README.md\0uv.lock\0results/data.json\0")
    (tmp_path / "README.md").write_bytes(b"example")
    before = target.read_bytes()
    for name in ("uv.lock", "results/data.json", "../outside"):
        with pytest.raises(ValueError):
            example["update"](tmp_path, ["README.md", name], "New example")
        assert target.read_bytes() == before
    example["update"](tmp_path, ["README.md"], "New example")
    entry = json.loads(target.read_text())["files"]["README.md"]
    assert entry == {"origin_sha256": "original", "change": "New example", "snapshot_bytes": 7,
                     "snapshot_sha256": hashlib.sha256(b"example").hexdigest()}
