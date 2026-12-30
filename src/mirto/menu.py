"""The menu: numbers and Enter only, so it works in every terminal. It builds a normal command, shows it and runs it."""
from __future__ import annotations

import shlex
from pathlib import Path
from types import SimpleNamespace

from mirto.core.calibration import BUDGETS
from mirto.core.io import InputError, find_scans
from mirto.registry import methods


def ask(question: str, default: str = "") -> str:
    answer = input(f"{question}{f' [{default}]' if default else ''}: ").strip().strip("'\"")
    return answer or default


def yes(question: str, default: bool) -> bool:
    answer = input(f"{question} [{'Y/n' if default else 'y/N'}] ").strip().lower()
    return default if not answer else answer.startswith("y")


def ask_prepared() -> bool:
    print("  Scans must be skull-stripped and in SRI24 space (the format of BraTS). If they are not, or you are not sure, answer n:\n"
          "  the brain is then extracted and registered for you, and the results come back on your own scan.")  # fmt: skip
    return yes("Is that done already?", False)


def ask_path(question: str) -> Path:
    while True:
        path = Path(ask(question)).expanduser()
        if str(path) != "." and path.exists():
            return path
        print(
            f"  {path} cannot be found here. In a container only bound folders are visible. If the start line had\n"
            "  --bind /home/me/scans:/data, then the file /home/me/scans/t2.nii.gz is /data/t2.nii.gz here."
        )


def ask_methods(cards: list[dict], heads: dict[int, str] | None = None, further: int = 0) -> list[str]:
    """``heads``: lines to print before the card of that number. The last ``further`` cards are shown only after the answer ``more``."""
    width, shown = max(len(c["name"]) for c in cards) + 2, len(cards) - further
    by_name = {c["id"]: c for c in cards}

    def show(first: int, last: int) -> None:
        print()
        for i, card in enumerate(cards[first:last], first + 1):
            if heads and i in heads:
                print(f"  {heads[i]}")
            print(f"  {i:>2}  {card['name']:<{width}}{card.get('time', ''):<16}{card.get('gpu', ''):<10}{card['short']}")

    def find(word: str) -> dict | None:
        if word.isdigit():
            return cards[int(word) - 1] if 1 <= int(word) <= len(cards) else None
        return by_name.get(word.replace("-", "").replace("_", ""))

    show(0, shown)
    print("\nNumbers or names, for example 1,3. all: every method listed above. ?1: details of method 1."
          + (f" more: {further} further methods." if further else ""))  # fmt: skip
    while True:
        words = ask("Choose methods").lower().replace("? ", "?").replace(",", " ").split()
        if words == ["all"]:
            return ["all"] if shown == len(cards) else [c["id"] for c in cards[:shown]]
        if words == ["more"] and shown < len(cards):
            show(shown, len(cards))
            shown = len(cards)
            continue
        found = [find(w.removeprefix("?")) for w in words]
        if words and None not in found:
            if not any(w.startswith("?") for w in words):
                return list(dict.fromkeys(c["id"] for c in found))
            if all(w.startswith("?") for w in words):
                from mirto.cli import show_info

                for card in found:
                    print()
                    show_info(SimpleNamespace(method=card["id"]))
                print()
                continue
        print(f"  Not understood. Numbers from 1 to {len(cards)} or names of methods, separated by commas")


def ask_budget() -> list[str]:
    print("  The threshold is set by the volume that a method marks by mistake in a healthy brain, on average. Lower is stricter.")
    choices = [str(b) for b in BUDGETS]
    while (answer := ask(f"Volume in cm3: {', '.join(choices)}", "20")) not in choices:
        pass
    return [] if answer == "20" else ["--budget", answer]


def new_folder(start: str) -> str:
    n, name = 1, start
    while Path(name).exists() and any(Path(name).iterdir()):
        n += 1
        name = f"{start}_{n}"
    return name


def ask_healthy() -> tuple[Path, list[str]]:
    data = ask_path("Folder of T2 scans of healthy people")
    return data, ["--preprocessed"] if ask_prepared() else []


def ask_lora() -> list[str]:
    print("  All weights can be trained, or LoRA: the weights stay fixed and a small addition is trained.")
    return ["--lora"] if yes("Use LoRA?", False) else []


def one_method() -> str:
    while len(chosen := ask_methods(list(methods().values()))) > 1 or chosen == ["all"]:
        print("  Choose one method")
    return chosen[0]


def train_method(tune: bool) -> list[str]:
    method = one_method()
    data, prepared = ask_healthy()
    start = []
    if tune:
        if not yes("Start from the weights that come with MIRTO?", True):
            start = ["--weights", str(ask_path("Folder of your own network"))]
        start += ask_lora() if method != "anomalydino" else []
    output = ask("Folder for the network", f"my_{method}")
    return ["finetune" if tune else "train", "--method", method, "--data", str(data), *start, "--output", output, *prepared]


def run_own() -> list[str]:
    method = one_method()
    weights = ask_path("Folder of your network")
    path = ask_path("T2 scan, or folder of T2 scans")
    many = path.is_dir() and yes("Does this folder hold several scans?", True)
    prepared = ["--preprocessed"] if ask_prepared() else []
    return ["infer", "--method", method, "--weights", str(weights), "--input-folder" if many else "--input", str(path),
            "--output", ask("Folder for the results", new_folder("results")), *prepared]  # fmt: skip


def run_methods(folder: bool) -> list[str] | None:
    cards = list(methods().values())
    if not cards:
        raise InputError("this installation holds no weights. Fetch them with: mirto weights fetch ; mirto upstream fetch")
    path = ask_path("\nFolder of T2 scans" if folder else "\nT2 scan (NIfTI file, or folder of one DICOM series)")
    if folder:
        print(f"  {len(find_scans(path))} scan(s) found")
    prepared = ask_prepared()
    chosen = ask_methods(cards)
    budget = ask_budget()
    output = ask("Folder for the results", new_folder("results"))
    command = ["infer", "--method", *chosen, "--input-folder" if folder else "--input", str(path), *budget, "--output", output]
    return command + (["--preprocessed"] if prepared else [])


def gpu_line() -> str:
    import torch

    if not torch.cuda.is_available():
        return "GPU: none found, methods will run slowly on the CPU (in a container: is --nv in the start line?)"
    free, total = torch.cuda.mem_get_info()
    return f"GPU: {torch.cuda.get_device_name()}, {free / 1e9:.0f} of {total / 1e9:.0f} GB free"


def loop(banner: str, name: str, choices: list, main) -> int:
    """``choices``: (text, function that returns the arguments of the command, or None to come back here)."""
    print(f"\n{banner}\n{gpu_line()}")
    while True:
        print("\nWhat do you want to do?")
        for i, (text, _) in enumerate(choices, 1):
            print(f"  {i}  {text}")
        print("  q  Quit")
        answer = ask(">").lower()
        if answer in ("q", "quit", "exit"):
            return 0
        if not answer.isdigit() or not 1 <= int(answer) <= len(choices):
            continue
        try:
            command = choices[int(answer) - 1][1]()
        except InputError as e:
            print(f"  {e}")
            continue
        if command is None:
            continue
        if len(command) > 1:
            print(f"\nThe same as a command, for scripts:\n  {name} {shlex.join(command)}\n")
            if not yes("Start?", True):
                continue
        try:
            main(command)
        except SystemExit as e:
            if e.code:
                print("\nSomething was not done: see the lines above.")


def menu() -> int:
    from mirto.cli import BANNER, main

    return loop(BANNER, "mirto", [
        ("Run methods on one scan", lambda: run_methods(False)),
        ("Run methods on a folder of scans", lambda: run_methods(True)),
        ("Fine-tune a method on scans of healthy people", lambda: train_method(True)),
        ("Train a method from the start", lambda: train_method(False)),
        ("Run a network that was trained here", run_own),
        ("Show the methods", lambda: ["list"]),
        ("Check that everything works here", lambda: ["check"]),
        ("Licences and how to cite", lambda: ["licences"]),
    ], main)  # fmt: skip


def strega_menu() -> int:
    from mirto.strega_cli import BANNER, holds_prepared, main

    def scans() -> list[str]:
        path = ask_path("\nFolder of scans, or one scan (NIfTI file)")
        many = path.is_dir() and yes("Does this folder hold several scans?", True)
        prepared = ask_prepared()
        return ["--input-folder" if many else "--input", str(path)] + (["--preprocessed"] if prepared else [])

    def own() -> list[str]:
        if yes("\nUse the network that comes with the container?", True):
            return []
        return ["--weights", str(ask_path("Folder of your network (with model.safetensors)"))]

    def infer() -> list[str]:
        return ["infer", *own(), *scans(), "--output", ask("Folder for the results", new_folder("results"))]

    def preprocess() -> list[str]:
        return ["preprocess", *scans(), "--output", ask("Folder for the prepared scans", new_folder("prepared"))]

    def train(tune: bool) -> list[str]:
        start = [*own(), *ask_lora()] if tune else []
        data = ask_path("\nFolder of T2 scans of healthy people, prepared with choice 5 or not")
        ready = holds_prepared(data) or not ask_prepared()
        output = ask("Folder for the network", "my_strega")
        return ["finetune" if tune else "train", *start, "--data", str(data), "--output", output] + ([] if ready else ["--preprocessed"])

    def calibrate() -> list[str]:
        weights = ask_path("\nFolder of the trained network (with model.safetensors)")
        data = ask_path("Folder of T2 scans of healthy people that were not used for training, prepared or not")
        ready = holds_prepared(data) or not ask_prepared()
        return ["calibrate", "--weights", str(weights), "--data", str(data)] + ([] if ready else ["--preprocessed"])

    return loop(BANNER, "strega", [
        ("Run StRegA on scans", infer),
        ("Fine-tune on scans of healthy people", lambda: train(True)),
        ("Train from the start on scans of healthy people", lambda: train(False)),
        ("Calibrate a trained network on other healthy people", calibrate),
        ("Only prepare scans", preprocess),
        ("Licences and how to cite", lambda: ["licences"]),
    ], main)  # fmt: skip
