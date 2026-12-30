#!/usr/bin/env bash
# Everything that training a method needs, in one step: the authors' code at the right version, our changes and scripts, and the
# Python packages, which go into the active environment (uv, venv, conda or Poetry).
#
#     bash setup.sh <method> [folder]
#
# Methods: reflect uccd cddpm anomalydino scrd4ad madad dinomaly2 itermask3d
set -euo pipefail

method=${1:-}
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
case $method in
    reflect) url=https://github.com/farzad-bz/REFLECT commit=6e05909e42390fedbaadc57a472c8e4a07f946d2 ;;
    uccd) url=https://github.com/CristianoPatricio/unsupervised-contrastive-cond-diff commit=a14f764c7d63698ff3f1d0785f09ee1921ea366d ;;
    cddpm) url=https://github.com/FinnBehrendt/Conditioned-Diffusion-Models-UAD commit=c5904a71ffd76900a0fd05da9d8a571fbeb2a146 ;;
    anomalydino) url=https://github.com/dammsi/AnomalyDINO commit=b9d1c2648e3a5247437d4d953d907a8f3d994457 ;;
    scrd4ad) url=https://github.com/MedAITech/SCRD4AD commit=cc64fa946ee22b4f43639b8b5a6597fce0d7f00b ;;
    madad) url=https://github.com/farzad-bz/MAD-AD commit=df05cd070100e83c07e3b433e263ebdd4bbe1175 ;;
    dinomaly2) url=https://github.com/guojiajeremy/Dinomaly2 commit=1745c613a7079117798fdba42c6664d9f45820ce ;;
    itermask3d) url=https://github.com/ZiyunLiang/IterMask3D commit=3082266aee078797ced8fac6ddb24628810ad279 ;;
    *) sed -n '2,7p' "$0" | cut -c3- >&2; exit 2 ;;
esac
folder=${2:-$method}
[ ! -e "$folder" ] || { echo "$folder exists already: name another folder" >&2; exit 1; }
python=$(command -v python) || { echo "no python found: activate an environment first" >&2; exit 1; }

git clone --quiet "$url" "$folder"
git -C "$folder" checkout --quiet "$commit"
[ ! -e "$here/$method/changes.patch" ] || git -C "$folder" apply --whitespace=nowarn "$here/$method/changes.patch"
# LoRA: the gradient checkpoints in the code of the authors must leave out weights that are fixed
grep -rl --include='*.py' 'args = tuple(inputs) + tuple(params)' "$folder" |
    xargs -r sed -i 's/args = tuple(inputs) + tuple(params)/args = tuple(inputs) + tuple(p for p in params if p.requires_grad)/' || true
cp "$here/../../src/mirto/core/lora.py" "$folder/"
for item in "$here/$method"/*; do
    case ${item##*/} in README.md | changes.patch | requirements.txt) ;; *) cp -r "$item" "$folder/" ;; esac
done

if [ -n "${NO_PACKAGES:-}" ]; then  # the container image installs them all at once
    echo "ready: $folder"; exit
fi
if command -v uv >/dev/null; then
    uv pip install --python "$python" -r "$here/$method/requirements.txt"
else
    "$python" -m pip install -r "$here/$method/requirements.txt"
fi
if [ "$method" = reflect ]; then
    "$python" -m gdown 1I7jmzsHxC5IBm719dNVpWl5_zGFSVsM4 -O "$folder/assets/dtd_embeddings_medical_kl_f8.npy"
fi
echo "ready: $folder"
