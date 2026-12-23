"""Install the three FSL programs MIRTO uses (flirt, fast, bet) with their source code, without the FSL installer.

usage: install_fsl.py fsl.lock.json /opt/fsl
The lock file names the official packages (https://fsl.fmrib.ox.ac.uk) and the libraries they need, with their SHA-256. FSL may only be
passed on together with its source and its licence: the packages bring the source (<root>/src), the licence is licences/FSL.txt.
Needs the Python package zstandard, at build time only.
"""
import hashlib
import io
import json
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

import zstandard


def download(url: str, tries: int = 5) -> bytes:
    for left in reversed(range(tries)):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except OSError as e:  # dropped connections are common in a long build
            if not left:
                raise
            print(f"{url}: {e}, trying again", flush=True)
            time.sleep(10)


lock, root = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2])
root.mkdir(parents=True, exist_ok=True)
prefixed = []
for package in lock:
    data = download(package["url"])
    if hashlib.sha256(data).hexdigest() != package["sha256"]:
        sys.exit(f"{package['url']}: the SHA-256 differs from the lock file")
    if package["url"].endswith(".conda"):
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            parts = [zstandard.ZstdDecompressor().stream_reader(z.read(n)).read() for n in z.namelist() if n.endswith(".tar.zst")]
        archives = [tarfile.open(fileobj=io.BytesIO(p)) for p in parts]
    else:
        archives = [tarfile.open(fileobj=io.BytesIO(data), mode="r:bz2")]
    for archive in archives:
        for member in archive.getmembers():
            if member.name == "info/has_prefix":
                prefixed += archive.extractfile(member).read().decode().splitlines()
        archive.extractall(root, members=[m for m in archive.getmembers() if not m.name.startswith("info/")], filter="tar")
for line in prefixed:  # the build machine's folder name inside files
    placeholder, mode, name = line.rsplit(" ", 2) if line.count(" ") >= 2 else ("/opt/anaconda1anaconda2anaconda3", "text", line)
    file = root / name.strip('"')
    old, new = placeholder.strip('"').encode(), str(root).encode()
    content = file.read_bytes()
    if mode == "binary":  # the string must keep its length
        while (i := content.find(old)) >= 0:
            end = content.index(b"\0", i)
            text = content[i:end].replace(old, new)
            content = content[:i] + text + b"\0" * (end - i - len(text)) + content[end:]
    else:
        content = content.replace(old, new)
    file.write_bytes(content)
for program in ("flirt", "fast", "bet2", "convert_xfm"):
    if not (root / "bin" / program).exists():
        sys.exit(f"{program} is missing")
print(f"FSL programs and source in {root}: {len(lock)} packages verified")
