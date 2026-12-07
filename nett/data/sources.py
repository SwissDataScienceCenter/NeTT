"""Where the data of the paper come from (Zenodo) and which files are needed.

``PAPER_FILES`` lists only what the paper's experiments use. Raw downloads go to ``$NETT_DATA/raw/<name>/`` and are
turned into the layout expected by :mod:`nett.data.registry` by :func:`nett.data.prepare.prepare`.
"""
from __future__ import annotations

# name -> (Zenodo record id, citation/licence note, files needed for the paper)
SOURCES = {
    "nielsen": dict(
        record="7673985",
        note="Nielsen et al., Acta Cryst. A79, 515-526 (2023); simulated phantoms M, T, mammoth with ground truth",
        files=[f"{s}_sim_{r}.h5" for s in ("M", "T", "mammoth") for r in ("1.0e+01", "3.2e+01", "1.0e+02")],
    ),
    "bone": dict(
        record="10995088",
        note="Trabecular bone, two mounts (Zenodo 10995088)",
        files=["data_set_1.h5", "data_set_2.h5", "full_geometry.geo"],
        archive="investigating_missing_wedge.zip",     # the record is a single 1.9 GB zip; the files are extracted by basename
    ),
    "steel_wire": dict(
        record="10889439",
        note="Carlsen et al., J. Appl. Cryst. 57, 986-1000 (2024); steel-wire WAXS (MPL-2.0)",
        files=["gamma_220.h5"],
    ),
    "aragonite": dict(
        record="14800063",
        note="Helix pomatia shell piece, cSAXS scanning WAXS (aragonite reflections)",
        files=["aragonite_221.h5"],
    ),
    "beaver_tooth": dict(
        record="15826720",
        note="Beaver tooth cylinder, cSAXS WAXS (apatite 002/004)",
        files=["apatite_002.h5"],
    ),
}
