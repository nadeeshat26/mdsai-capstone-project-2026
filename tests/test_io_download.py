import io
import tarfile

import pytest

from ctfilter.data.download import safe_extract, sha256_file
from ctfilter.utils.io import load_config


def test_config_base_merge(tmp_path):
    (tmp_path / "base.yaml").write_text("paths:\n  a: 1\n  b: 2\nother: x\n")
    (tmp_path / "child.yaml").write_text("base: base.yaml\npaths:\n  b: 3\n")
    cfg = load_config(tmp_path / "child.yaml")
    assert cfg == {"paths": {"a": 1, "b": 3}, "other": "x"}


def test_real_configs_load():
    local = load_config("configs/data.yaml")
    colab = load_config("configs/data_colab.yaml")
    assert colab["expected_split_sizes"] == local["expected_split_sizes"]
    assert colab["paths"]["images_root"].startswith("/content")
    assert [d["url"] for d in colab["downloads"]] == [d["url"] for d in local["downloads"]]


def _tar(path, name, data=b"hi"):
    with tarfile.open(path, "w:gz") as t:
        info = tarfile.TarInfo(name)
        info.size = len(data)
        t.addfile(info, io.BytesIO(data))


def test_safe_extract_ok(tmp_path):
    arc = tmp_path / "ok.tar.gz"
    _tar(arc, "folder/file.txt")
    safe_extract(arc, tmp_path / "out")
    assert (tmp_path / "out" / "folder" / "file.txt").read_bytes() == b"hi"


def test_safe_extract_rejects_traversal(tmp_path):
    arc = tmp_path / "bad.tar.gz"
    _tar(arc, "../evil.txt")
    with pytest.raises(RuntimeError, match="Unsafe path"):
        safe_extract(arc, tmp_path / "out")


def test_sha256(tmp_path):
    p = tmp_path / "f"
    p.write_bytes(b"abc")
    assert sha256_file(p).startswith("ba7816bf")
