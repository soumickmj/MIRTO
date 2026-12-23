"""Pack the calibration tables of the study into data/calibration.

  python convert_calibration.py <folder with the tables> <method_max.json> <tau_zT.json> <src/mirto/data/calibration>
"""
import json
import sys
from pathlib import Path

import numpy as np

NAMES = {"REFLECT": "reflect", "UCCD": "uccd", "cDDPM": "cddpm", "AnomalyDINO": "anomalydino", "SCRD4AD": "scrd4ad",
         "MADAD": "madad", "Dinomaly2": "dinomaly2", "IterMask3D": "itermask3d", "StRegA": "strega"}


def main(tables, maxima, taus, out):
    tables, out = Path(tables), Path(out)
    top, tau = json.loads(Path(maxima).read_text()), json.loads(Path(taus).read_text())["taus"]
    for old, new in NAMES.items():
        if (tables / f"{old}.npz").exists():
            with np.load(tables / f"{old}.npz") as f:
                lut, edges = f["lut"], f["edges"]
            lo, hi = edges[0], edges[-1]
            assert np.array_equal(edges, np.linspace(lo, hi, len(lut) + 1)), old
        else:
            lut, lo, hi = np.load(tables / f"{old}.npy"), 0.0, top[old] * (1 + 1e-6)
        np.savez_compressed(out / f"{new}.npz", lut=lut.astype(np.float32), lo=lo, hi=hi)
    keep = {new: {b: tau[old][b] for b in ("5", "10", "20", "40")} for old, new in NAMES.items()}
    (out / "thresholds.json").write_text(json.dumps(keep, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
