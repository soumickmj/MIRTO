"""Runs one method over prepared scans in a process of its own.

A separate process for every method: the authors' code uses clashing module names, and the GPU memory is given back when it ends.
usage: python -m mirto.inference.worker JOB.json     (written by inference/infer.py)
"""
from __future__ import annotations

import contextlib
import importlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")  # on a busy CPU, waiting threads would block the working ones for minutes
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")  # full single precision on Ampere and later, as on the GPUs of the study


def main(job_file: str) -> None:
    import nibabel as nib
    import numpy as np
    import torch

    from mirto.core import calibration, geometry
    from mirto.core.preprocess import Prepared, tissue
    from mirto.registry import upstream_root, weights_root

    job = json.loads(Path(job_file).read_text())
    card, device = job["card"], torch.device(job["device"])
    quiet = contextlib.redirect_stdout(sys.stderr)  # upstream code prints a lot; it is shown only if the worker stops
    with quiet:
        adapter = importlib.import_module(card["module"]).Adapter(weights_root() / card["id"], upstream_root() / card["id"], device)
    outcome = {}
    for folder, out in job["cases"]:
        start = time.time()
        try:
            p = Prepared.load(Path(folder))
            z0, z1 = p.z
            extra = {"tissue": tissue(p, Path(folder))[:, :, z0:z1]} if "tissue" in card["needs"] else {}
            extra["z0"] = z0  # slice of the atlas at which the cropped volume starts
            for name in set(card["needs"]) - {"t2", "tissue"}:  # further images a package that extends MIRTO has put there
                extra[name] = np.asarray(nib.load(Path(folder) / f"{name}_sri24.nii.gz").dataobj, np.float64)[:, :, z0:z1]
            for name in card.get("uses", []):
                with np.load(Path(out).parents[1] / name / "z.npz") as f:
                    extra[name] = f["z"][:, :, z0:z1]
            brain = p.brain[:, :, z0:z1]
            with quiet:
                bank = adapter.run(p.t2[:, :, z0:z1].copy(), extra)
            amap, valid = geometry.to_common_grid(card["id"], bank, brain, z0)
            if card["calibration"] and card.get("table", True):
                z = calibration.calibrate(card["id"], amap, valid, Path(card["calibration"]))
            else:  # calibrated by the adapter, or weights of the user without calibration
                z = np.where(valid, amap, np.nan)
            np.savez_compressed(out, z=z.astype(np.float32), coverage=float(valid.sum() / p.brain.sum()))
            outcome[out] = "ok"
            print(f"    {Path(out).parent.parent.name}: {time.time() - start:.0f} s", flush=True)
        except torch.cuda.OutOfMemoryError:
            outcome[out] = "the GPU has too little free memory for this method. Use --device cpu, or a larger GPU"
        except Exception as e:  # one bad scan must not stop the others
            outcome[out] = f"{type(e).__name__}: {e}"
        if outcome[out] != "ok":
            print(f"    {Path(out).parent.parent.name}: FAILED, {outcome[out]}", flush=True)
    Path(job_file).with_suffix(".done").write_text(json.dumps(outcome))


if __name__ == "__main__":
    main(sys.argv[1])
