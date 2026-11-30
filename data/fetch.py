"""Download, verify and extract the SiO2-GAP-22 archive.

Source: Erhard, Rohrer, Albe & Deringer, npj Comput. Mater. 8, 90 (2022),
doi:10.1038/s41524-022-00768-w. Data: Zenodo record 6353684 (CC BY 4.0).

Usage:
    python -I data/fetch.py            # -> data/raw/sio2_potential_data.zip
                                       #    data/raw/sio2_gap22/ (extracted)

Standard library only, so it runs before the environment is built (e.g. on a
cluster login node).
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://zenodo.org/api/records/6353684/files/sio2_potential_data.zip/content"
ARCHIVE = "sio2_potential_data.zip"
MD5 = "6a16de69b5e17fd18160d9b55972a3e1"  # from the Zenodo record, 2026-11-30
SIZE = 157_430_123  # bytes, same source
EXTRACT_DIR = "sio2_gap22"


def md5sum(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def verify(path: Path) -> None:
    size = path.stat().st_size
    if size != SIZE:
        raise SystemExit(f"size mismatch for {path}: {size} != {SIZE}")
    digest = md5sum(path)
    if digest != MD5:
        raise SystemExit(f"md5 mismatch for {path}: {digest} != {MD5}")


def download(dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(URL, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)
    tmp.replace(dest)


def safe_extract(archive: Path, dest: Path) -> int:
    """Extract into ``dest``, refusing any member that would land outside it."""
    root = dest.resolve()
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            target = (root / info.filename).resolve()
            if not target.is_relative_to(root):
                raise SystemExit(f"unsafe path in archive: {info.filename!r}")
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise SystemExit(f"symlink in archive: {info.filename!r}")
        zf.extractall(root)
        return len(zf.infolist())


def main() -> None:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw-dir", type=Path, default=here / "raw")
    args = ap.parse_args()

    raw: Path = args.raw_dir
    raw.mkdir(parents=True, exist_ok=True)
    archive = raw / ARCHIVE
    if not archive.exists():
        print(f"downloading {URL}", file=sys.stderr)
        download(archive)
    verify(archive)
    print(f"ok  {archive}  md5 {MD5}")

    dest = raw / EXTRACT_DIR
    if dest.exists() and any(dest.iterdir()):
        print(f"ok  {dest} already extracted")
        return
    dest.mkdir(exist_ok=True)
    n = safe_extract(archive, dest)
    print(f"ok  extracted {n} members to {dest}")


if __name__ == "__main__":
    main()
