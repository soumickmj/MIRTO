"""Calibrate weights you trained yourself, and run them with the MIRTO pipeline.

  export MIRTO_WEIGHTS=my_weights                                       # holds <method>/model.safetensors, and backbones/ if needed
  python own_weights.py calibrate --method madad --input-folder healthy --output calibration
  python own_weights.py infer --method madad --input-folder scans --output results

``calibrate`` writes the table (<method>.npz) and thresholds.json next to the weights; ``infer`` reads them there. The calibration
scans are scans of healthy people that were not used for training. Runs in a Python
installation of MIRTO or in its container image.
"""
import argparse
from pathlib import Path

import numpy as np

from mirto.cli import scans_of
from mirto.core import calibration
from mirto.inference.infer import infer, make_tissue_maps, new_output, pick_device, prepare_cases, run_method
from mirto.registry import every_method, weights_root


def calibrate(card: dict, folder: Path, args) -> None:
    output, device = new_output(args.output), pick_device(args.device)
    cases = prepare_cases(scans_of(args.input_folder, True), output, device, args.preprocessed, False, False)
    if "tissue" in card["needs"]:
        make_tissue_maps(cases, output)
    outcome = run_method(dict(card, calibration=None), cases, output, device)  # without a table: raw maps, NaN where the method does not look
    maps = []
    for name in cases:
        if outcome[name] != "ok":
            print(f"{name}: {outcome[name]}")
            continue
        with np.load(output / name / card["id"] / "z.npz") as f:
            maps.append((np.nan_to_num(f["z"]), np.isfinite(f["z"])))
    if not maps:
        raise SystemExit("no scan could be used, see the lines above")
    print(f"{len(maps)} scan(s). Threshold per mean false-positive volume (cm3): {calibration.fit(card['id'], maps, folder)}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["calibrate", "infer"])
    p.add_argument("--method", required=True, choices=list(every_method()))
    p.add_argument("--input-folder", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--preprocessed", action="store_true", help="the scans are skull-stripped and in SRI24 space")
    p.add_argument("--device", default="auto")
    p.add_argument("--budget", type=int, choices=calibration.BUDGETS)
    args = p.parse_args()
    folder = weights_root() / args.method
    card = dict(every_method()[args.method], calibration=str(folder), own_weights=True)
    if args.step == "calibrate":
        calibrate(card, folder, args)
    elif not (folder / f"{args.method}.npz").exists():
        raise SystemExit(f"{folder} holds no {args.method}.npz. Run the step calibrate first")
    else:
        raise SystemExit(min(1, infer(scans_of(args.input_folder, True), args.output, [card], args.device, args.budget, preprocessed=args.preprocessed)))


if __name__ == "__main__":
    main()
