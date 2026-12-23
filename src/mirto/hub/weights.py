"""Download the released weights from Hugging Face and compare every file with data/weights.lock.json."""
from __future__ import annotations

import hashlib
from pathlib import Path

from mirto.core.io import InputError
from mirto.registry import lock, weights_root


def _problems(root: Path, names) -> list[str]:
    bad = []
    for name in names:
        for file, want in lock()[name]["files"].items():
            path = root / name / file
            if not path.is_file():
                bad.append(f"{name}/{file} is missing")
                continue
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != want["sha256"]:
                    bad.append(f"{name}/{file} is damaged or changed")
    return bad


def verify(folder: Path | None = None) -> int:
    root = Path(folder or weights_root())
    present = [n for n in lock() if (root / n).is_dir()]
    bad = _problems(root, present)
    print("\n".join(bad) or f"{len(present)} weight folders verified in {root}")
    return len(bad) or (0 if present else 1)


def fetch(names: list[str], folder: Path | None = None) -> int:
    from huggingface_hub import snapshot_download

    root = Path(folder or weights_root())
    have = lock()
    wanted = [n for n in have if n != "backbones"] if [n.lower() for n in names] == ["all"] else [n.lower() for n in names]
    if unknown := [n for n in wanted if n not in have]:
        raise InputError(f"no released weights for: {', '.join(unknown)}")
    for name in wanted:
        print(f"{name}: {have[name]['repo']}")
        snapshot_download(have[name]["repo"], revision=have[name].get("revision"), local_dir=root / name)
    shared = sorted({b for n in wanted for b in have[n].get("backbones", [])})
    if shared:
        snapshot_download(have["backbones"]["repo"], local_dir=root / "backbones", allow_patterns=[f"{b}*" for b in shared])
    bad = _problems(root, wanted)
    print("\n".join(bad) or "verified")
    return len(bad)
