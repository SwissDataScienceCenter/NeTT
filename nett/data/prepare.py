"""Derive the files the experiments read from the raw Zenodo downloads.

``raw/<name>/*`` -> ``<name>/*``: most files are used as they are (symlinked); two receive a documented
modification that the paper's results depend on:

* **aragonite** (``aragonite_221.h5``): the Zenodo file has 96 azimuthal bins; the experiments use 48, obtained by
  averaging adjacent pairs of bins (data and bin-centre angles). This is the binning of the steel-wire and
  beaver-tooth files, and it keeps the SH reconstruction of the baselines within memory.
* **steel wire** (``gamma_220.h5``): one detector pixel (projection 166, pixel (46, 58)) is a hot pixel with value
  6.9e8 (all other pixels < 5e3) and valid weight 1. It would dominate any squared-error loss, so its weight is set
  to 0. Nothing else is changed.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Optional

import h5py
import numpy as np

from .registry import data_root

STEEL_HOT_PIXELS = {"gamma_220.h5": [(166, 46, 58)]}      # (projection index, j, k)


def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(src.resolve(), dst)


def rebin_azimuth(src: Path, dst: Path, factor: int = 2) -> None:
    """Average ``factor`` adjacent azimuthal bins of every projection (data) and of ``detector_angles``."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(src, "r") as fi, h5py.File(dst, "w") as fo:
        for key in fi:
            if key == "projections":
                continue
            if key == "detector_angles":
                a = fi[key][()]
                fo.create_dataset(key, data=a.reshape(-1, factor).mean(axis=1))
            else:
                fi.copy(key, fo)
        for k, grp in fi["projections"].items():
            g = fo.create_group(f"projections/{k}")
            for name, ds in grp.items():
                if name == "data":
                    d = ds[()]
                    g.create_dataset(name, data=d.reshape(*d.shape[:-1], d.shape[-1] // factor, factor).mean(axis=-1))
                else:
                    grp.copy(name, g)
        for attr, v in fi.attrs.items():
            fo.attrs[attr] = v


def patch_hot_pixels(src: Path, dst: Path, pixels) -> None:
    """Copy ``src`` to ``dst`` and set the weight of the listed ``(projection, j, k)`` pixels to 0."""
    import shutil
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    with h5py.File(dst, "r+") as f:
        for p, j, k in pixels:
            w = f[f"projections/{p}/weights"]
            arr = w[()]
            arr[j, k] = 0
            w[...] = arr


def content_hash(path: Path) -> str:
    """Hash of the *contents* (dataset names, shapes, dtypes, values) of an HDF5 file; independent of file layout."""
    h = hashlib.sha256()

    def visit(name, obj):
        if isinstance(obj, h5py.Dataset):
            h.update(name.encode())
            a = np.ascontiguousarray(obj[()])
            h.update(str((a.shape, str(a.dtype))).encode())
            h.update(a.tobytes())

    with h5py.File(path, "r") as f:
        names = []
        f.visititems(lambda n, o: names.append(n))
        for n in sorted(names):
            visit(n, f[n])
    return h.hexdigest()


def prepare(root: Optional[Path] = None, verbose: bool = True) -> None:
    root = Path(root) if root else data_root()
    raw = root / "raw"

    def log(msg):
        if verbose:
            print(msg, flush=True)

    for f in raw.glob("nielsen/*.h5"):
        _link(f, root / "nielsen" / f.name)
    for f in raw.glob("bone/*"):
        _link(f, root / "bone" / f.name)
    for f in raw.glob("beaver_tooth/*.h5"):
        _link(f, root / "beaver_tooth" / f.name)
    for f in raw.glob("steel_wire/*.h5"):
        px = STEEL_HOT_PIXELS.get(f.name)
        if px:
            log(f"[steel_wire] masking hot pixel(s) {px} in {f.name}")
            patch_hot_pixels(f, root / "steel_wire" / f.name, px)
        else:
            _link(f, root / "steel_wire" / f.name)
    for f in raw.glob("aragonite/*.h5"):
        log(f"[aragonite] rebinning {f.name}: 96 -> 48 azimuthal bins")
        rebin_azimuth(f, root / "aragonite_b48" / f.name)
