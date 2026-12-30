"""The ``mirto`` command. Without arguments it opens a menu; every choice in the menu is one of the commands below."""
from __future__ import annotations

import argparse
import os
import sys
import textwrap
from pathlib import Path

from mirto import __version__
from mirto.core.calibration import BUDGETS, DATA
from mirto.core.io import InputError, find_scans
from mirto.registry import every_method, methods, select

NAME = "mirto"  # a package that extends MIRTO sets its own
BANNER = f"MIRTO {__version__}    Research use only."
READY = "the scans are skull-stripped and in SRI24 space (as in BraTS)"


def scans_of(path: Path, many: bool) -> list[Path]:
    if not many:
        return [path]
    if not path.is_dir():
        raise InputError(f"{path} is not a folder. For one scan use --input, for a folder of scans --input-folder")
    return find_scans(path)


def show_list(_=None) -> int:
    have, known = methods(), every_method()
    print(BANNER + "\n")
    wide = max(13, *(len(k) + 2 for k in have)) if have else 13
    print(f"{'method':<{wide}}{'input':<10}{'time per scan':<16}{'GPU memory':<12}what it does")
    for key, card in have.items():
        text = textwrap.wrap(card["what"], 78)
        print(f"{key:<{wide}}{'+'.join(n.upper() for n in card['needs'] if n != 'tissue'):<10}{card.get('time', ''):<16}{card.get('gpu', ''):<12}{text[0]}")
        for line in text[1:]:
            print(" " * (wide + 38) + line)
    if len(have) < len(known):
        print(f"\nNot in this installation (weights or code missing): {', '.join(k for k in known if k not in have)}")
        print("Outside the containers, get them with: mirto weights fetch ; mirto upstream fetch")
    one = next(iter(have), "reflect")
    print(f"\nRun one:   {NAME} infer --method {one} --input t2.nii.gz --output results")
    print(f"Train:     {NAME} finetune --method {one} --data healthy --output my_{one}")
    print(f"More:      {NAME} info {one} | {NAME} --help")
    return 0


def show_info(args) -> int:
    cards = every_method()
    key = args.method.lower().replace("-", "").replace("_", "")
    if key not in cards:
        raise InputError(f"unknown method {args.method!r}. Known: {', '.join(cards)}")
    card = cards[key]
    print(f"{card['name']}\n\n{textwrap.fill(card['what'], 100)}\n")
    rows = dict(input="T2-weighted scan", training="trained on", coverage="looks at", random="repeatable", time="time per scan", gpu="GPU memory",
                licence="licence", citation="cite", url="code of the authors")  # fmt: skip
    for k, label in rows.items():
        if card.get(k):
            print(textwrap.fill(f"{label + ':':<22}{card[k]}", 100, subsequent_indent=" " * 22))
    if card.get("uses"):
        print(f"{'runs these first:':<22}{', '.join(cards[u]['name'] for u in card['uses'])}")
    return 0


def run_infer(args) -> int:
    from mirto.inference.infer import infer

    paths = scans_of(args.input_folder or args.input, bool(args.input_folder))

    def on(cards):
        return infer(paths, args.output, cards, args.device, args.budget, args.threshold, args.preprocessed,
                     args.keep_names, args.force, min_volume=args.min_volume)  # fmt: skip

    if not args.weights:
        return on(select(args.method))
    from mirto.training import own_weights

    if len(args.method) > 1:
        raise InputError("--weights is the folder of one network: give one --method")
    with own_weights(one_method(args.method[0]), args.weights) as card:
        return on([card])


def one_method(name: str) -> str:
    return select([name])[0]["id"]


def run_train(args) -> int:
    from mirto.training import train

    tune = args.command == "finetune"
    return train(one_method(args.method), args.data, args.output, tune, args.weights if tune else None, args.lora if tune else 0,
                 args.epochs, args.iterations, args.batch, args.rate, args.preprocessed, args.device)  # fmt: skip


def run_calibrate(args) -> int:
    from mirto.inference.infer import pick_device
    from mirto.training import calibrate

    calibrate(one_method(args.method), args.weights, scans_of(args.data, True), args.preprocessed, pick_device(args.device))
    return 0


def run_convert(args) -> int:
    from mirto.training import convert

    convert(one_method(args.method), args.checkpoint, args.output)
    print(f"{args.output / 'model.safetensors'} written. Next: mirto calibrate --method {args.method} --weights {args.output} --data ...")
    return 0


def run_preprocess(args) -> int:
    from mirto.inference.infer import new_output, pick_device, prepare_folder

    paths = scans_of(args.input_folder or args.input, bool(args.input_folder))
    good = prepare_folder(paths, new_output(args.output), pick_device(args.device), False, args.keep_names, args.force, False)
    print(f"{good} of {len(paths)} scan(s) prepared. The files are in <case>/preprocessing")
    return len(paths) - good


def show_licences(_=None, only: str | None = None) -> int:
    root = Path(os.environ.get("MIRTO_LICENCES", DATA.parent / "licences"))
    files = sorted(p for p in root.rglob("*") if p.is_file()) if root.is_dir() else []
    print("Licence of each method (code of the authors; weights):\n")
    for card in [every_method()[only]] if only else every_method().values():
        print(textwrap.fill(f"{card['name'] + ':':<15}{card['licence']}", 110, subsequent_indent=" " * 15))
    print(
        "\nFSL (registration, tissue segmentation) may be used for non-commercial purposes only, and paid services to others count as\n"
        "commercial. Because of FSL the containers as a whole are for non-commercial use, whatever the other parts allow.\n"
    )
    print("Full texts:" if files else "Full texts: LICENSE and NOTICE in the repository")
    for p in files:
        print(f"  {p}")
    return 0


def run_check(args) -> int:
    from mirto.check import check

    return check(args.method, args.device, args.output)


def run_weights(args) -> int:
    from mirto.hub.weights import fetch, verify

    return fetch(args.method, args.folder) if args.action == "fetch" else verify(args.folder)


def run_upstream(args) -> int:
    from mirto.hub.upstream import fetch

    return fetch(args.method, args.folder)


def common(p: argparse.ArgumentParser) -> None:
    """Options that every command on scans has."""
    where = p.add_mutually_exclusive_group(required=True)
    where.add_argument("--input", type=Path, metavar="SCAN", help="T2 scan: a NIfTI file, or the folder of one DICOM series")
    where.add_argument("--input-folder", type=Path, metavar="FOLDER", help="folder of scans: NIfTI files, or one subfolder per scan")
    p.add_argument("--output", type=Path, required=True, metavar="FOLDER", help="new folder for the results")
    p.add_argument("--device", default="auto", metavar="auto|cuda|cpu", help="default: the GPU if there is one")
    p.add_argument("--keep-names", action="store_true", help="name the results after the input files instead of case_001, case_002, ...")
    p.add_argument("--force", action="store_true", help="go on although a scan failed a check; every result says so")


def min_volume(p: argparse.ArgumentParser) -> None:
    p.add_argument("--min-volume", type=float, metavar="CM3", help="a volume is called anomalous above this volume over the threshold, "
                   "and a slice above its share of it (default: the budget)")  # fmt: skip


def lora_option(p: argparse.ArgumentParser) -> None:
    p.add_argument("--lora", type=int, nargs="?", const=8, default=0, metavar="RANK",
                   help="LoRA: keep the weights fixed and train a small addition of this rank (without a number: 8)")  # fmt: skip


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser("mirto", description=BANNER, epilog="Without a command, in a terminal: a menu.")
    top.add_argument("--version", action="version", version=__version__)
    sub = top.add_subparsers(dest="command", metavar="command")

    def add(name, function, text):
        p = sub.add_parser(name, help=text, description=text)
        p.set_defaults(run=function)
        return p

    add("menu", lambda _: _menu(), "choose everything step by step")
    add("list", show_list, "the methods of this installation")
    add("info", show_info, "everything about one method").add_argument("method")
    p = add("infer", run_infer, "run methods on scans: maps, masks and a report")
    common(p)
    p.add_argument("--method", nargs="+", required=True, metavar="NAME", help="one or more methods, or all")
    p.add_argument("--weights", type=Path, metavar="FOLDER", help="a network of your own, from mirto train or finetune, in place of the released one")
    p.add_argument("--preprocessed", action="store_true", help=READY)
    cut = p.add_mutually_exclusive_group()
    cut.add_argument("--budget", type=int, choices=BUDGETS,
                     help="threshold with this mean false-positive volume in cm3 on our validation scans (default 20)")  # fmt: skip
    cut.add_argument("--threshold", type=float, metavar="Z", help="own threshold, in standard deviations")
    min_volume(p)
    common(add("preprocess", run_preprocess, "only prepare scans: skull stripping and registration to SRI24"))
    for name, text in (("train", "train a method on scans of healthy people"), ("finetune", "train the released weights further on scans of healthy people")):
        p = add(name, run_train, text)
        p.add_argument("--method", required=True, metavar="NAME")
        p.add_argument("--data", type=Path, required=True, metavar="FOLDER", help="T2 scans of healthy people. A tenth of them is kept for the calibration")
        p.add_argument("--output", type=Path, required=True, metavar="FOLDER", help="folder for the network. The same command again goes on with a training that was stopped")
        p.add_argument("--preprocessed", action="store_true", help=READY)
        if name == "finetune":
            p.add_argument("--weights", type=Path, metavar="FOLDER", help="a network of your own to start from (default: the released weights)")
            lora_option(p)
        p.add_argument("--epochs", type=int, help="length of the training")
        p.add_argument("--iterations", type=int, help="the same for SCRD4AD and Dinomaly2")
        p.add_argument("--batch", type=int, help="slices (IterMask3D: volumes) per step. Lower it if the GPU memory is full")
        p.add_argument("--rate", type=float, help="learning rate")
        p.add_argument("--device", default="auto", metavar="auto|cuda|cpu", help=argparse.SUPPRESS)
    p = add("calibrate", run_calibrate, "make the thresholds of your own network again, from other scans of healthy people")
    p.add_argument("--method", required=True, metavar="NAME")
    p.add_argument("--weights", type=Path, required=True, metavar="FOLDER", help="folder of the network. The thresholds are written there")
    p.add_argument("--data", type=Path, required=True, metavar="FOLDER", help="T2 scans of healthy people that were not used for training")
    p.add_argument("--preprocessed", action="store_true", help=READY)
    p.add_argument("--device", default="auto", metavar="auto|cuda|cpu")
    p = add("convert", run_convert, "turn a checkpoint of the training code of the authors into a network for MIRTO")
    p.add_argument("--method", required=True, metavar="NAME")
    p.add_argument("--checkpoint", type=Path, required=True, metavar="FILE", help="from a trusted source: it can hold program code")
    p.add_argument("--output", type=Path, required=True, metavar="FOLDER")
    p = add("check", run_check, "test this installation on a built-in scan")
    p.add_argument("--method", nargs="+", default=["all"], metavar="NAME")
    p.add_argument("--device", default="auto", metavar="auto|cuda|cpu")
    p.add_argument("--output", type=Path, metavar="FOLDER", help="keep the results here")
    add("licences", show_licences, "licences and how to cite")
    p = add("weights", run_weights, "download or verify the weights (not needed in the containers)")
    p.add_argument("action", choices=["fetch", "verify"])
    p.add_argument("--method", nargs="+", default=["all"], metavar="NAME")
    p.add_argument("--folder", type=Path)
    p = add("upstream", run_upstream, "download the code of the authors at the tested version (not needed in the containers)")
    p.add_argument("action", choices=["fetch"])
    p.add_argument("--method", nargs="+", default=["all"], metavar="NAME")
    p.add_argument("--folder", type=Path)
    return top


def _menu() -> int:
    from mirto.menu import menu

    return menu()


def run(commands: argparse.ArgumentParser, argv: list[str] | None, menu, without_terminal) -> None:
    """Parse, run, and end the process with an exit code. Problems of the input are shown as one plain sentence."""
    argv = sys.argv[1:] if argv is None else argv
    try:
        if not argv:
            code = menu() if sys.stdin.isatty() and sys.stdout.isatty() else without_terminal()
        else:
            args = commands.parse_args(argv)
            code = min(args.run(args), 1)  # these return the number of failures
    except InputError as e:
        print(f"{commands.prog}: {e}", file=sys.stderr)
        code = 2
    except (KeyboardInterrupt, EOFError):
        print("\nstopped", file=sys.stderr)
        code = 130
    sys.exit(int(code or 0))


def main(argv: list[str] | None = None) -> None:
    run(parser(), argv, _menu, show_list)


if __name__ == "__main__":
    main()
