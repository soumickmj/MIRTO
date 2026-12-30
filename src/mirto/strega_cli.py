"""The ``strega`` command: prepare scans, train, calibrate, and run a network the user supplies."""
from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

from mirto import __version__, cli
from mirto.core.calibration import BUDGETS
from mirto.core.io import InputError, scratch_in
from mirto.registry import every_method, select, weights_root

BANNER = f"StRegA {__version__} (part of MIRTO)    Research use only. Non-commercial (contains FSL)."
DATA = "folder of scans, or the output folder of strega preprocess. Scans that are not prepared are prepared first"
RAW_THRESHOLD = 0.2  # of the original StRegA code, on the uncalibrated map
WEIGHTS = "folder with model.safetensors, or a checkpoint file (default: the network that comes with the container)"


def staged(weights: Path, root: Path) -> Path:
    """``root/strega`` with the weights as model.safetensors, and their calibration if there is one."""
    from safetensors.torch import load_file, save_file

    from mirto.methods.strega import convert

    if not weights.exists():
        raise InputError(f"{weights} does not exist. Inside a container only bound folders can be seen: add --bind")
    folder, target = weights if weights.is_dir() else weights.parent, root / "strega"
    file = weights if weights.is_file() else folder / "model.safetensors"
    if not file.exists():
        raise InputError(f"{weights} holds no model.safetensors. Give the file itself if it has another name")
    target.mkdir(parents=True)
    if file.suffix == ".safetensors":
        state = load_file(file)
        if all(k.startswith("model.") for k in state):  # the format of the Hugging Face page
            save_file({k.removeprefix("model."): v for k, v in state.items()}, target / "model.safetensors")
        else:
            (target / "model.safetensors").symlink_to(file.resolve())
    else:
        convert(file, target)
    for name in ("strega.npz", "thresholds.json"):
        if (folder / name).exists():
            (target / name).symlink_to((folder / name).resolve())
    return target


def run_infer(args) -> int:
    from mirto.inference.infer import infer, new_output

    paths = cli.scans_of(args.input_folder or args.input, bool(args.input_folder))
    if not args.weights:
        return infer(paths, args.output, select(["strega"]), args.device, args.budget, args.threshold, args.preprocessed, args.keep_names,
                     args.force, min_volume=args.min_volume)  # fmt: skip
    new_output(args.output)  # first, because the weights may need 3 GB of temporary space there
    with tempfile.TemporaryDirectory() as tmp:
        folder = staged(args.weights, Path(tmp))
        os.environ["MIRTO_WEIGHTS"] = tmp
        calibrated = (folder / "strega.npz").exists() and (folder / "thresholds.json").exists()
        card = dict(every_method()["strega"], calibration=str(folder) if calibrated else None, own_weights=True)
        threshold = args.threshold
        if not calibrated:
            print("These weights have no calibration: the map is the plain difference, not a number of standard deviations.\n"
                  f"Threshold: {threshold or RAW_THRESHOLD}. Better: strega calibrate, with scans of healthy people")  # fmt: skip
            threshold = threshold or RAW_THRESHOLD
        return infer(paths, args.output, [card], args.device, args.budget, threshold, args.preprocessed, args.keep_names, args.force,
                     min_volume=args.min_volume)  # fmt: skip


def run_preprocess(args) -> int:
    from mirto.inference.infer import new_output, pick_device, prepare_folder

    paths = cli.scans_of(args.input_folder or args.input, bool(args.input_folder))
    good = prepare_folder(paths, new_output(args.output), pick_device(args.device), args.preprocessed, args.keep_names, args.force, True)
    return len(paths) - good


def holds_prepared(folder: Path) -> bool:
    return any(folder.glob("*/preprocessing/preprocessing.json"))


def healthy_scans(args, place: Path) -> Path:
    """The folder of prepared scans: ``--data`` itself, or ``place``, where the scans of ``--data`` are prepared first."""
    from mirto.inference.infer import pick_device, prepare_folder

    if holds_prepared(args.data):
        return args.data
    if place.exists():
        print(f"Using the scans prepared earlier in {place}. Delete that folder to prepare them again")
        return place
    paths = cli.scans_of(args.data, True)
    place.parent.mkdir(parents=True, exist_ok=True)
    scratch_in(place.parent)
    with tempfile.TemporaryDirectory(dir=place.parent) as tmp:  # renamed when complete, so half a set is never used
        folder = Path(tmp) / "scans"
        folder.mkdir()
        if prepare_folder(paths, folder, pick_device(args.device), args.preprocessed, False, False, True) < 2:
            raise InputError(f"{args.data}: fewer than two scans can be used, see the lines above")
        folder.rename(place)
    print(f"The prepared scans are in {place}. They are images of people: take them out before you share the network")
    return place


def run_train(args) -> int:
    from mirto.inference.infer import pick_device
    from mirto.train_strega import train

    scans = healthy_scans(args, args.output / "prepared_scans")
    with tempfile.TemporaryDirectory() as tmp:
        start = staged(args.weights or weights_root() / "strega", Path(tmp)) / "model.safetensors" if args.tune else None
        return train(scans, args.output, args.epochs, args.batch, args.rate, args.context, args.beta, pick_device(args.device), args.seed, start, args.lora)


def run_calibrate(args) -> int:
    from mirto.inference.infer import pick_device
    from mirto.train_strega import calibrate, prepared_folders

    if not args.weights.is_dir() or not (args.weights / "model.safetensors").exists():
        raise InputError("--weights must be a folder with model.safetensors, and it must be writable")
    scratch_in(args.weights)
    scans = healthy_scans(args, args.weights / "calibration_scans")
    with tempfile.TemporaryDirectory() as tmp:
        folder = staged(args.weights, Path(tmp))
        for name in ("strega.npz", "thresholds.json"):
            (folder / name).unlink(missing_ok=True)
        calibrate(folder, prepared_folders(scans), pick_device(args.device))
        for name in ("strega.npz", "thresholds.json"):
            (args.weights / name).write_bytes((folder / name).read_bytes())
    return 0


def training_options(p: argparse.ArgumentParser, epochs: int, rate: float) -> None:
    p.add_argument("--data", type=Path, required=True, metavar="FOLDER", help=DATA)
    p.add_argument("--preprocessed", action="store_true", help="the scans are skull-stripped and in SRI24 space already")
    p.add_argument("--output", type=Path, required=True, metavar="FOLDER", help="folder for the network; an interrupted training goes on")
    p.add_argument("--epochs", type=int, default=epochs, help=f"default {epochs}")
    p.add_argument("--batch", type=int, default=64, help="slices per step (default 64)")
    p.add_argument("--rate", type=float, default=rate, help=f"learning rate (default {rate:g})")
    p.add_argument("--context", type=float, default=0.5, help="weight of the context-encoding part, 0 to 1 (default 0.5)")
    p.add_argument("--beta", type=float, default=0.01, help="weight of the KL divergence (default 0.01)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", metavar="auto|cuda|cpu")


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser("strega", description=BANNER, epilog="Without a command, in a terminal: a menu.")
    top.add_argument("--version", action="version", version=__version__)
    sub = top.add_subparsers(dest="command", metavar="command")

    def add(name, function, text):
        p = sub.add_parser(name, help=text, description=text)
        p.set_defaults(run=function)
        return p

    add("menu", lambda _: _menu(), "choose everything step by step")
    p = add("preprocess", run_preprocess, "prepare scans: skull stripping, registration to SRI24, tissue map (FSL FAST)")
    cli.common(p)
    p.add_argument("--preprocessed", action="store_true", help="the scans are skull-stripped and in SRI24 space already")
    for name, text, epochs, rate in (("train", "train on scans of healthy people", 100, 1e-4),
                                     ("finetune", "train a network further on scans of healthy people", 10, 1e-5)):  # fmt: skip
        p = add(name, run_train, text)
        p.set_defaults(tune=name == "finetune", weights=None, lora=0)
        if name == "finetune":
            p.add_argument("--weights", type=Path, metavar="FOLDER", help=WEIGHTS)
            cli.lora_option(p)
        training_options(p, epochs, rate)
    p = add("calibrate", run_calibrate, "make the thresholds of a trained network, from other scans of healthy people")
    p.add_argument("--weights", type=Path, required=True, metavar="FOLDER")
    p.add_argument("--data", type=Path, required=True, metavar="FOLDER", help=DATA)
    p.add_argument("--preprocessed", action="store_true", help="the scans are skull-stripped and in SRI24 space already")
    p.add_argument("--device", default="auto", metavar="auto|cuda|cpu")
    p = add("infer", run_infer, "run a trained network on scans: map, mask and a report")
    cli.common(p)
    p.add_argument("--weights", type=Path, metavar="FOLDER", help=WEIGHTS)
    p.add_argument("--preprocessed", action="store_true", help="the scans are skull-stripped and in SRI24 space (as in BraTS)")
    cut = p.add_mutually_exclusive_group()
    cut.add_argument("--budget", type=int, choices=BUDGETS,
                     help="threshold with this mean false-positive volume in cm3 on the calibration scans (default 20)")  # fmt: skip
    cut.add_argument("--threshold", type=float, metavar="X", help=f"own threshold (without calibration the default is {RAW_THRESHOLD})")
    cli.min_volume(p)
    add("licences", lambda _: cli.show_licences(only="strega"), "licences and how to cite")
    return top


def _menu() -> int:
    from mirto.menu import strega_menu

    return strega_menu()


def main(argv: list[str] | None = None) -> None:
    cli.run(parser(), argv, _menu, lambda: parser().print_help())


if __name__ == "__main__":
    main()
