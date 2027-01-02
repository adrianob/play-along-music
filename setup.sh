#!/bin/bash
# Installs the two sheet-music readers next to this script: our forks of homr and copisteria.
# Changes to a reader belong in its fork: commit and push there, then put the new commit here.
# Safe to run again: moves both to the commits below, but never touches a copy with changes of its own.
# Needs uv (https://docs.astral.sh/uv/). homr fetches its models the first time it reads a page, or now with --models.
# The versions are the newest with ready-made packages for Intel Macs.
set -euo pipefail
cd "$(dirname "$0")"
UV=${UV:-uv}
HOMR=c2569da0cd72f4bd21c0f746611ed4ebcc6fefaa        # branch scan-reader
COPISTERIA=28748c6949a80bb2054b637a82f097cbccfbd736        # branch play-along

# get <folder> <repository> <commit>
get() {
  [ -d "$1" ] || git clone -q "$2" "$1"
  [ "$(git -C "$1" rev-parse HEAD)" = "$3" ] && return
  if [ -n "$(git -C "$1" status --porcelain)" ]; then
    echo "$1 has changes that aren't committed, so it was left alone. Expected commit: $3" >&2
    exit 1
  fi
  git -C "$1" cat-file -e "$3^{commit}" 2>/dev/null || git -C "$1" fetch -q origin
  git -C "$1" checkout -q "$3"
}
get homr "${HOMR_FROM:-https://github.com/adrianob/homr}" "$HOMR"
get copisteria "${COPISTERIA_FROM:-https://github.com/adrianob/copisteria}" "$COPISTERIA"

[ -d homr-env ] || "$UV" venv -q --python 3.12 homr-env
"$UV" pip install -q --python homr-env/bin/python "numpy>=2.4,<3" "opencv-python-headless>=4.13" "pillow>=12.1" \
  "typing-extensions>=4.15" "rapidocr==3.10.1" "requests>=2.32" "pypdfium2>=4,<6" "onnxruntime==1.23.2"

# Outside the Mac the usual package brings gigabytes for graphics cards
TORCH=("torch==2.2.2" "torchvision==0.17.2")
[ "$(uname)" = Darwin ] || TORCH=("torch==2.2.2+cpu" "torchvision==0.17.2+cpu" --extra-index-url https://download.pytorch.org/whl/cpu)
[ -d copisteria-env ] || "$UV" venv -q --python 3.12 copisteria-env
"$UV" pip install -q --python copisteria-env/bin/python "numpy<2" "pillow" "scipy" "opencv-python-headless<4.12" \
  "${TORCH[@]}"

# model <file> <sha256>
model() {
  if [ ! -f "copisteria/models/$1" ]; then
    mkdir -p "$(dirname "copisteria/models/$1")"
    curl -fsSL --retry 3 -o "copisteria/models/$1.part" "https://huggingface.co/kobimusic/copista-28m/resolve/main/$1"
    mv "copisteria/models/$1.part" "copisteria/models/$1"
  fi
  if command -v sha256sum >/dev/null; then echo "$2  copisteria/models/$1" | sha256sum -c --quiet
  else echo "$2  copisteria/models/$1" | shasum -a 256 -c --quiet; fi
}
model evidence-2m.pt 7a3eb0362b44016e941680c5df1e133239576592ab134057c3dbac8e9f3b8838
model small/v7_obj-recall-30m_best.pt 9f1db282271fb1064461387da4a2e15de14b099c49b619c21429cdc45be85cfe
if [ "${1:-}" = --models ]; then (cd homr && "$OLDPWD/homr-env/bin/python" -m homr.main --init); fi
echo "Both readers are installed."
