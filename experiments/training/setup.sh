#!/usr/bin/env bash
# Everything that training REFLECT or SCRD4AD needs, in one step: the authors' code at the right version, our changes and scripts,
# the Python packages (into the active environment) and, for REFLECT, the texture file of the authors.
#
#     bash setup.sh reflect|scrd4ad [folder]
set -euo pipefail

method=${1:-}
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
case $method in
    reflect) url=https://github.com/farzad-bz/REFLECT commit=6e05909e42390fedbaadc57a472c8e4a07f946d2 ;;
    scrd4ad) url=https://github.com/MedAITech/SCRD4AD commit=cc64fa946ee22b4f43639b8b5a6597fce0d7f00b ;;
    *) echo "usage: bash setup.sh reflect|scrd4ad [folder]" >&2; exit 2 ;;
esac
folder=${2:-$method}
[ ! -e "$folder" ] || { echo "$folder exists already: name another folder" >&2; exit 1; }

git clone --quiet "$url" "$folder"
git -C "$folder" checkout --quiet "$commit"
git -C "$folder" apply --whitespace=nowarn "$here/$method/changes.patch"
cp "$here/$method"/*.py "$folder/"
python -m pip install -r "$here/$method/requirements.txt"
if [ "$method" = reflect ]; then
    python -m gdown 1I7jmzsHxC5IBm719dNVpWl5_zGFSVsM4 -O "$folder/assets/dtd_embeddings_medical_kl_f8.npy"
fi
echo "ready: $folder"
