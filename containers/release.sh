#!/usr/bin/env bash
# Publish weights and the image on Hugging Face. Nothing is uploaded unless --push is given: the default prints every command.
#   containers/release.sh [--push] weights|image [method ...]
#     weights   one model page per method and one for the shared backbones: files, card, licence
#     image     dist/mirto-<version>.sif, with its SHA-256 and page text
# Needs MIRTO installed (for the pages) and a login: hf auth login. New pages are created private: make them public by hand after checking them.
set -euo pipefail
cd "$(dirname "$0")/.."
push=0; [ "${1:-}" = --push ] && { push=1; shift; }
step=${1:?usage: release.sh [--push] weights|image [method ...]}; shift
version=$(sed -n 's/^__version__ = "\(.*\)"/\1/p' src/mirto/__init__.py)
[ $push = 1 ] || echo "# dry run: commands are printed, not executed (add --push to run them)"
python3 -m mirto.hub.cards dist/cards   # the pages
run() { echo "+ $*"; if [ $push = 1 ]; then "$@"; fi; }

case $step in
  weights)
    mirto weights verify --folder weights/mirto
    for m in ${@:-$(python3 -c 'import json; print(*json.load(open("src/mirto/data/weights.lock.json")))')}; do
      repo=$(python3 -c 'import json, sys; print(json.load(open("src/mirto/data/weights.lock.json"))[sys.argv[1]]["repo"])' "$m")
      run hf repos create "$repo" --private --exist-ok
      run hf upload "$repo" "weights/mirto/$m" . --commit-message "MIRTO $version"
      run hf upload "$repo" "dist/cards/$m.md" README.md --commit-message "Card"
    done ;;
  image)
    sif=mirto-$version.sif repo=soumickmj/MIRTO-containers
    [ -f "dist/$sif.sha256" ] || (cd dist && sha256sum "$sif" > "$sif.sha256")
    run hf repos create "$repo" --private --exist-ok
    run hf upload "$repo" "dist/$sif" "$sif" --commit-message "MIRTO $version"
    run hf upload "$repo" "dist/$sif.sha256" "$sif.sha256" --commit-message "SHA-256"
    run hf upload "$repo" dist/cards/mirto-containers.md README.md --commit-message "Page" ;;
  *) echo "unknown step $step" >&2; exit 2 ;;
esac
