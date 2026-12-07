"""Download the raw data of the paper from Zenodo (with resume, MD5 verification against the record, zip support).

    nett data download [--only nielsen bone ...] [--dest DIR]

Zenodo is queried at run time (``/api/records/<id>``) for the file list and checksums, so nothing is hard-coded
except the record ids in :mod:`nett.data.sources`. If a record packages the files in a ``.zip``, the archive is
downloaded and the wanted files are extracted from it by basename.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, Iterable, Optional

from .registry import data_root
from .sources import SOURCES

API = "https://zenodo.org/api/records/{record}"
UA = {"User-Agent": "nett-data-downloader/0.1"}


def _get_json(url: str) -> dict:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return json.load(r)


def _md5(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


def _download(url: str, dest: Path, size: Optional[int] = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    have = tmp.stat().st_size if tmp.exists() else 0
    req = urllib.request.Request(url, headers={**UA, **({"Range": f"bytes={have}-"} if have else {})})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "ab" if have and r.status == 206 else "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    tmp.replace(dest)


def download_source(name: str, dest: Optional[Path] = None, verbose: bool = True) -> Dict[str, Path]:
    """Fetch the files of one source into ``<dest>/raw/<name>/`` and return ``{filename: path}``."""
    spec = SOURCES[name]
    out = (dest or data_root()) / "raw" / name
    out.mkdir(parents=True, exist_ok=True)
    rec = _get_json(API.format(record=spec["record"]))
    remote = {f["key"]: f for f in rec["files"]}
    got: Dict[str, Path] = {}
    wanted = list(spec["files"])
    for fname in wanted:
        target = out / fname
        entry = next((f for k, f in remote.items() if Path(k).name == fname), None)
        if entry is not None:
            md5 = entry["checksum"].split(":")[-1]
            if target.exists() and _md5(target) == md5:
                got[fname] = target
                continue
            if verbose:
                print(f"[{name}] downloading {fname} ({entry['size'] / 1e6:.0f} MB)")
            _download(entry["links"]["self"], target, entry["size"])
            if _md5(target) != md5:
                raise IOError(f"MD5 mismatch for {fname} (record {spec['record']}); delete {target} and retry")
            got[fname] = target
    missing = [f for f in wanted if f not in got]
    if missing:  # maybe the files live inside a zip archive of the record
        for k, entry in remote.items():
            if not k.lower().endswith(".zip") or (spec.get("archive") and k != spec["archive"]):
                continue
            zpath = out / Path(k).name
            if verbose:
                print(f"[{name}] downloading archive {k} ({entry['size'] / 1e6:.0f} MB)")
            if not (zpath.exists() and _md5(zpath) == entry["checksum"].split(":")[-1]):
                _download(entry["links"]["self"], zpath, entry["size"])
            with zipfile.ZipFile(zpath) as z:
                for member in z.namelist():
                    if Path(member).name in missing:
                        (out / Path(member).name).write_bytes(z.read(member))
                        got[Path(member).name] = out / Path(member).name
            missing = [f for f in wanted if f not in got]
            if not missing:
                break
    if missing:
        raise FileNotFoundError(f"record {spec['record']} does not contain {missing}")
    return got


def download(only: Optional[Iterable[str]] = None, dest: Optional[Path] = None, verbose: bool = True) -> None:
    for name in (only or SOURCES):
        download_source(name, dest, verbose)
