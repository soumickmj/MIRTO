"""The methods: what each one is, needs and may be used for. One YAML entry per method.

Another package can add methods: it declares an entry point of the group ``mirto.methods`` that returns the path of its own YAML file.
An entry then also names ``module`` (the adapter) and ``calibration`` (the folder with its table and thresholds.json, relative to the
YAML file). ``uses`` lists methods that must run first: the adapter gets their calibrated maps in ``extra``. ``table: false`` means that
the maps of the adapter are in standard deviations already. ``cut`` and ``cut_origin`` name another entry of thresholds.json as the default threshold. ``unit`` says
what the values are if not standard deviations; such a method ignores the budget.
"""
from __future__ import annotations

import json
import os
from functools import cache
from importlib.metadata import entry_points
from pathlib import Path

import yaml

from mirto.core.calibration import DATA
from mirto.core.io import InputError


@cache
def every_method() -> dict[str, dict]:
    files = [Path(e.load()()) for e in sorted(entry_points(group="mirto.methods"), key=lambda e: e.name)]
    files.append(Path(__file__).with_name("methods.yaml"))
    cards = {}
    for file in files:
        for card in yaml.safe_load(file.read_text()):
            card.setdefault("module", f"mirto.methods.{card['id']}")
            card["calibration"] = str((file.parent / card.get("calibration", DATA / "calibration")).resolve())
            card.setdefault("needs", ["t2"])
            card["reference"] = str((file.parent / "../data/check/reference.npz").resolve())
            cards[card["id"]] = card
    return cards


def weights_root() -> Path:
    return Path(os.environ.get("MIRTO_WEIGHTS") or Path.home() / ".cache" / "mirto" / "weights")


def upstream_root() -> Path:
    return Path(os.environ.get("MIRTO_UPSTREAM") or Path.home() / ".cache" / "mirto" / "upstream")


def is_ready(card: dict) -> bool:
    own = not card.get("weights", True) or (weights_root() / card["id"]).is_dir()
    code = not card.get("upstream") or (upstream_root() / card["id"]).is_dir()
    return own and code and all(name in every_method() and is_ready(every_method()[name]) for name in card.get("uses", []))


def methods() -> dict[str, dict]:
    """The methods that can run here: weights and code of the authors are present."""
    return {k: c for k, c in every_method().items() if is_ready(c)}


def select(names: list[str]) -> list[dict]:
    """Cards for the names given on the command line; ``all`` means every method that is present."""
    have, known = methods(), every_method()
    if [n.lower() for n in names] == ["all"]:
        if not have:
            raise InputError("no weights found. Fetch them with: mirto weights fetch")
        return with_inputs(list(have.values()))
    cards = []
    for name in names:
        key = name.lower().replace("-", "").replace("_", "")
        if key not in known:
            raise InputError(f"unknown method {name!r}. Known: {', '.join(known)}")
        if key not in have:
            raise InputError(f"{known[key]['name']} is not in this installation: its weights or its code are missing")
        cards.append(known[key])
    return with_inputs(cards)


def with_inputs(cards: list[dict]) -> list[dict]:
    """The cards in running order, every method after the ones it uses."""
    ordered = {}

    def add(card):
        for name in card.get("uses", []):
            if name not in methods():
                raise InputError(f"{card['name']} needs {name}, which is not in this installation")
            add(methods()[name])
        ordered.setdefault(card["id"], card)

    for card in cards:
        add(card)
    return list(ordered.values())


@cache
def lock() -> dict[str, dict]:
    """Released weights: files with their SHA-256."""
    file = DATA / "weights.lock.json"
    return json.loads(file.read_text()) if file.exists() else {}
