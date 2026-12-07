"""The datasets of the paper: loaders, band limits and (where it exists) ground truth.

Data live under ``$NETT_DATA`` (default ``./data``); ``nett data download`` fills it from Zenodo and
``nett data prepare`` creates the derived files (see :mod:`nett.data.prepare`). Layout::

    $NETT_DATA/nielsen/{M,T,mammoth}_sim_<rate>.h5          Zenodo 7673985  (simulated phantoms, with ground truth)
    $NETT_DATA/bone/{data_set_1,data_set_2}.h5, full_geometry.geo           Zenodo 10995088 (trabecular bone, two mounts)
    $NETT_DATA/steel_wire/gamma_220.h5                      Zenodo 10889439 (WAXS)  [+ hot-pixel patch, see prepare]
    $NETT_DATA/aragonite/aragonite_221.h5                   Zenodo 14800063 (WAXS, 96 bins)
    $NETT_DATA/aragonite_b48/aragonite_221.h5               derived: 96 -> 48 azimuthal bins
    $NETT_DATA/beaver_tooth/apatite_002.h5                  Zenodo 15826720 (WAXS)
"""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional

import numpy as np


def data_root() -> Path:
    return Path(os.environ.get("NETT_DATA", "data")).expanduser().resolve()


@dataclass(frozen=True)
class Dataset:
    key: str
    kind: str                      # "phantom" (ground truth), "real" (held-out projections), "bone" (two mounts)
    ell_max: int                   # SH band limit used in the paper
    description: str
    load: Callable[[], object]     # -> mumott DataContainer
    ground_truth: Optional[Callable[[], np.ndarray]] = None
    volume_mask: Optional[Callable[[], np.ndarray]] = None
    is_waxs: bool = False

    def dc(self):
        return self.load()


# ------------------------------------------------------------------------------------------------------
# Nielsen et al. 2023 simulated phantoms (ground truth in the file)
# ------------------------------------------------------------------------------------------------------
NIELSEN_RATES = ("1.0e+00", "3.2e+00", "1.0e+01", "3.2e+01", "1.0e+02")   # larger = less noise


def _nielsen_path(sample: str, rate: str) -> Path:
    if rate not in NIELSEN_RATES:
        raise ValueError(f"poisson_rate must be one of {NIELSEN_RATES}, got {rate!r}")
    return data_root() / "nielsen" / f"{sample}_sim_{rate}.h5"


def _nielsen(key: str, sample: str, ell_max: int, vol, n_coeff: int, desc: str, rate: str = "1.0e+02") -> Dataset:
    _nielsen_path(sample, rate)  # validates the rate early; the path itself is resolved lazily (NETT_DATA may change)

    def load():
        from mumott.data_handling import DataContainer
        return DataContainer(str(_nielsen_path(sample, rate)))

    def gt():
        import h5py
        with h5py.File(_nielsen_path(sample, rate), "r") as f:
            g = f["model"]["coefficients"][()]
        assert g.shape == (*vol, n_coeff), (g.shape, vol, n_coeff)
        return g

    def mask():
        import h5py
        with h5py.File(_nielsen_path(sample, rate), "r") as f:
            return np.asarray(f["model"]["main_volume"][()]) > 0

    return Dataset(key, "phantom", ell_max, desc, load, gt, mask)


# ------------------------------------------------------------------------------------------------------
# Public experimental datasets (mumott file format)
# ------------------------------------------------------------------------------------------------------

def _mumott_file(key: str, rel: str, ell_max: int, desc: str, waxs: bool) -> Dataset:
    def load():
        from mumott.data_handling import DataContainer
        p = data_root() / rel
        if not p.exists():
            raise FileNotFoundError(f"{p} not found; run `nett data download` / `nett data prepare`")
        # a few real frames contain non-finite pixels; they are zeroed (the weights mask them out where needed)
        return DataContainer(str(p), nonfinite_replacement_value=0)

    return Dataset(key, "real", ell_max, desc, load, is_waxs=waxs)


# ------------------------------------------------------------------------------------------------------
# Trabecular bone (two mounts of the same sample)
# ------------------------------------------------------------------------------------------------------
_BONE_J, _BONE_K = 65, 66   # both mounts are padded (at the start) to a common detector shape


def _bone_pad(dc) -> None:
    for frame in dc.projections:
        jp, kp = _BONE_J - frame.data.shape[0], _BONE_K - frame.data.shape[1]
        frame.diode = np.pad(frame.diode, ((jp, 0), (kp, 0)))
        frame.data = np.pad(frame.data, ((jp, 0), (kp, 0), (0, 0)))
        frame.weights = np.pad(frame.weights, ((jp, 0), (kp, 0), (0, 0)))


def _bone_combined():
    from mumott.data_handling import DataContainer
    d = data_root() / "bone"
    combined = DataContainer(str(d / "data_set_1.h5"))
    _bone_pad(combined)
    dc2 = DataContainer(str(d / "data_set_2.h5"))
    _bone_pad(dc2)
    for _ in range(len(dc2.projections)):
        frame = dc2.projections[0]
        del dc2.projections[0]
        combined.projections.append(frame)
    combined.geometry.read(str(d / "full_geometry.geo"))
    return combined


def _bone_mount(which: str):
    from mumott.data_handling import DataContainer
    n1 = len(DataContainer(str(data_root() / "bone" / "data_set_1.h5")).projections)
    combined = _bone_combined()
    sub = copy.deepcopy(combined)
    drop = range(n1, len(combined.projections)) if which == "main" else range(n1)
    for i in sorted(drop, reverse=True):
        del sub.projections[i]
    return sub


def _registry() -> Dict[str, Dataset]:
    R = [
        _nielsen("nielsen-m", "M", 12, (50, 50, 50), 91, "Zonal phantom M, 417 projections, tilt <= 45 deg (simulated)"),
        _nielsen("nielsen-t", "T", 2, (50, 50, 50), 6, "Fibre-like phantom T, rank-2 tensors (simulated)"),
        _nielsen("nielsen-mammoth", "mammoth", 8, (60, 60, 80), 45, "Phantom with unrestricted symmetry (simulated)"),
        _mumott_file("steel-wire", "steel_wire/gamma_220.h5", 12, "Knot of steel wire, austenite (220) WAXS peak", True),
        _mumott_file("aragonite", "aragonite_b48/aragonite_221.h5", 8, "Snail-shell aragonite (221) WAXS, 48 azimuthal bins", True),
        _mumott_file("beaver-tooth", "beaver_tooth/apatite_002.h5", 12, "Beaver tooth, apatite (002) WAXS", True),
        Dataset("bone-main", "bone", 8, "Trabecular bone, mount 1 (SAXS)", lambda: _bone_mount("main")),
        Dataset("bone-remount", "bone", 8, "Trabecular bone, mount 2 (SAXS)", lambda: _bone_mount("remount")),
        Dataset("bone-combined", "bone", 8, "Trabecular bone, both mounts (no missing wedge)", _bone_combined),
    ]
    return {d.key: d for d in R}


DATASETS: Dict[str, Dataset] = _registry()


def get(key: str, poisson_rate: Optional[str] = None) -> Dataset:
    """Dataset by key. ``poisson_rate`` (phantoms only) selects the noise level (default ``1.0e+02``, the cleanest)."""
    if key not in DATASETS:
        raise KeyError(f"unknown dataset {key!r}; available: {sorted(DATASETS)}")
    if poisson_rate is None or not key.startswith("nielsen"):
        return DATASETS[key]
    sample = {"nielsen-m": "M", "nielsen-t": "T", "nielsen-mammoth": "mammoth"}[key]
    base = DATASETS[key]
    vol, ncoef = {"nielsen-m": ((50,) * 3, 91), "nielsen-t": ((50,) * 3, 6), "nielsen-mammoth": ((60, 60, 80), 45)}[key]
    return _nielsen(key, sample, base.ell_max, vol, ncoef, base.description, poisson_rate)
