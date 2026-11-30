import importlib.util
import zipfile
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("fetch", Path(__file__).parents[1] / "data" / "fetch.py")
fetch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fetch)


def test_safe_extract_accepts_a_normal_archive(tmp_path):
    archive = tmp_path / "ok.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("a/b.txt", "hello")
    dest = tmp_path / "out"
    dest.mkdir()
    assert fetch.safe_extract(archive, dest) == 1
    assert (dest / "a" / "b.txt").read_text() == "hello"


@pytest.mark.parametrize("name", ["../evil.txt", "a/../../evil.txt"])
def test_safe_extract_rejects_path_traversal(tmp_path, name):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr(name, "x")
    dest = tmp_path / "out"
    dest.mkdir()
    with pytest.raises(SystemExit, match="unsafe path"):
        fetch.safe_extract(archive, dest)
    assert not (tmp_path / "evil.txt").exists()
    assert not any(dest.iterdir())


def test_verify_rejects_a_wrong_file(tmp_path):
    wrong = tmp_path / "wrong.zip"
    wrong.write_bytes(b"not the archive")
    with pytest.raises(SystemExit, match="size mismatch"):
        fetch.verify(wrong)
