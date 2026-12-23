"""For maintainers: write src/mirto/data/weights.lock.json from the folder of released weights.

  python -m mirto.hub.make_lock weights/mirto src/mirto/data/weights.lock.json
"""
import hashlib
import json
import sys
from pathlib import Path

NAMES = {"reflect": "REFLECT", "uccd": "UCCD", "cddpm": "cDDPM", "anomalydino": "AnomalyDINO", "scrd4ad": "SCRD4AD", "madad": "MAD-AD",
         "dinomaly2": "Dinomaly2", "itermask3d": "IterMask3D", "strega": "StRegA", "backbones": "backbones"}  # fmt: skip
BACKBONES = {"reflect": ["vae_medical_kl_f8"], "madad": ["vae_medical_kl_f8"], "anomalydino": ["dinov2_vits14"]}


def main(root: Path, target: Path) -> None:
    lock = {}
    for name, title in NAMES.items():
        if not (root / name).is_dir():
            continue
        files = {}
        for file in sorted(p for p in (root / name).iterdir() if p.suffix in (".safetensors", ".json")):
            with file.open("rb") as f:
                files[file.name] = dict(sha256=hashlib.file_digest(f, "sha256").hexdigest(), bytes=file.stat().st_size)
        lock[name] = dict(repo=f"soumickmj/MIRTO-{title}", files=files) | ({"backbones": BACKBONES[name]} if name in BACKBONES else {})
    target.write_text(json.dumps(lock, indent=1) + "\n")
    print(f"{len(lock)} folders, {sum(f['bytes'] for e in lock.values() for f in e['files'].values()) / 1e9:.1f} GB")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
