#!/usr/bin/env bash
# The training code of the eight methods, and the fixed networks and files that it would download when it starts:
#   containers/fetch_training.sh <folder>        (becomes MIRTO_TRAINING)
# mirto.def runs it. Needs git and python3.
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
root=${1:?usage: fetch_training.sh <folder>}
mkdir -p "$root" && root=$(cd "$root" && pwd)

for method in reflect uccd cddpm anomalydino scrd4ad madad dinomaly2 itermask3d; do
    [ -e "$root/$method" ] || NO_PACKAGES=1 bash "$repo/experiments/training/setup.sh" "$method" "$root/$method"
    rm -rf "$root/$method/.git"
done
rm -rf "$root/cddpm/notebooks" "$root"/*/{figures,assets/*.png,assets/*.gif}
cp "$repo/experiments/training/make_splits.py" "$root/"

get() {  # get <SHA-256> <file below the folder> <address>
    mkdir -p "$(dirname "$root/$2")"
    [ -e "$root/$2" ] || python3 - "$3" "$root/$2" <<'END'
import shutil, sys, urllib.request
with urllib.request.urlopen(urllib.request.Request(sys.argv[1], headers={"User-Agent": "mirto"})) as page, open(sys.argv[2], "wb") as file:
    shutil.copyfileobj(page, file)
END
    echo "$1  $root/$2" | sha256sum --check --quiet
}
. "$repo/containers/training_files.sh"
touch "$root/cache/torch/hub/trusted_list"  # torch.hub creates it when it is missing, and the image is read only
echo "ready: $root"
