"""Fetch the code of each method's authors, at the version that was tested, and apply our patches.

It is fetched and not copied into this repository because it is not ours, and some of it carries no licence.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from mirto.core.calibration import DATA
from mirto.core.io import InputError
from mirto.registry import upstream_root


def fetch(names: list[str], folder: Path | None = None) -> int:
    sources = json.loads((DATA / "upstream.json").read_text())
    root = Path(folder or upstream_root())
    wanted = list(sources) if [n.lower() for n in names] == ["all"] else [n.lower() for n in names]
    if unknown := [n for n in wanted if n not in sources]:
        raise InputError(f"unknown method: {', '.join(unknown)}. Known: {', '.join(sources)}")
    wanted += [extra for n in wanted for extra in sources[n].get("also", []) if extra not in wanted]
    for name in wanted:
        source, target = sources[name], root / name
        if target.exists():
            print(f"{name}: present")
            continue
        half = root / f".{name}.part"
        shutil.rmtree(half, ignore_errors=True)
        half.mkdir(parents=True)

        def git(*args, where=half):
            subprocess.run(["git", "-C", str(where), *args], check=True)

        git("init", "-q")
        git("fetch", "-q", "--depth", "1", source["url"], source["commit"])
        git("checkout", "-q", "FETCH_HEAD")
        patch = DATA / "patches" / f"{name}.patch"
        if patch.exists():
            git("apply", "--whitespace=nowarn", str(patch))
        shutil.rmtree(half / ".git")
        for path in source.get("drop", []):  # pictures and notebooks that nothing here uses
            shutil.rmtree(half / path) if (half / path).is_dir() else (half / path).unlink(missing_ok=True)
        half.rename(target)
        print(f"{name}: {source['url']} at {source['commit'][:7]}" + (", patched" if patch.exists() else ""))
    return 0
