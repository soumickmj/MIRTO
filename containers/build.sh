#!/usr/bin/env bash
# Build the image from the repository root, without root rights and without Docker:
#   containers/build.sh base|mirto
# Needs apptainer (or singularity), uv, and ./weights (hdbet and mirto). See docs/containers.md.
# SIF_BUILD_FLAGS=--fakeroot builds as a normal user (needs user namespaces). BASE_IMAGE=<registry image> replaces python:3.12-slim.
# APPTAINER_TMPDIR / SINGULARITY_TMPDIR should be on a disk with 60 GB free. Output: dist/<name>-<version>.sif
set -euo pipefail
cd "$(dirname "$0")/.."
target=${1:?usage: build.sh base|mirto}
case $target in base|mirto) ;; *) echo "unknown target $target" >&2; exit 2 ;; esac
version=$(sed -n 's/^__version__ = "\(.*\)"/\1/p' src/mirto/__init__.py)
sing=$(command -v apptainer || command -v singularity) || { echo "apptainer or singularity is needed" >&2; exit 1; }
mkdir -p dist
base=dist/mirto-base-$version.sif
def=$(mktemp); trap 'rm -f "$def"' EXIT

build() {  # build <output> <definition> : fills in the base image or the base SIF (a relative path, because the image keeps this line)
  sed -e "s#^From: python:3.12-slim#From: ${BASE_IMAGE:-python:3.12-slim}#" -e "s#^From: {{ BASE }}#From: $base#" "$2" > "$def"
  "$sing" build --force ${SIF_BUILD_FLAGS:-} "$1" "$def"
}

if [ "$target" = base ] || [ ! -f "$base" ]; then
  [ -f weights/hdbet/fold_all/checkpoint_final.pth ] || { echo "weights/hdbet is missing, see docs/containers.md" >&2; exit 1; }
  build "$base" containers/base.def
fi
[ "$target" = base ] && exit
rm -f dist/mirto_uad-*.whl
uv build --wheel
build "dist/$target-$version.sif" "containers/$target.def"
