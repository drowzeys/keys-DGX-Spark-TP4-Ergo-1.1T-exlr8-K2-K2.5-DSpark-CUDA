#!/usr/bin/env bash
# Build tf-ergo-cuda from source: upstream TensorFold at the pinned commit + this repo's patches (applied in order):
#   CKPT=k2   patches 0001-0003 (= engine branch ergo-exlr8 at 9fa54788, code only)
#   CKPT=k25  patches 0001-0004 (= engine branch ergo-exlr8-k25 at af7fb44b, code only)
# CKPT comes from the environment, else from cluster.env, else k2. Run it on a Spark (or any aarch64 Linux with
# CUDA 13). Needs Zig 0.17.0, CUDA 13 (nvcc) and git.
# Usage: [CKPT=k2|k25] scripts/build.sh [WORKDIR]   (default: ./build); the binary lands in bin/tf-ergo-cuda-CKPT.
# Do not build on a Spark while the model is loaded there (memory).
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${1:-$HERE/build}"
if [ -z "${CKPT:-}" ] && [ -f "${CLUSTER_ENV:-$HERE/cluster.env}" ]; then CKPT=$(. "${CLUSTER_ENV:-$HERE/cluster.env}"; echo "${CKPT:-}"); fi
CKPT=${CKPT:-k2}
BASE=038b7a6a96ec5ed8de0964ee78aeec52b1c858b0
ZIG="${ZIG:-zig}"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"
SM="${SM:-121}"
"$ZIG" version | grep -q '^0\.17\.' || { echo "Zig 0.17.x is required (found: $("$ZIG" version))"; exit 1; }
[ -x "$NVCC" ] || { echo "nvcc not found at $NVCC (set NVCC=...)"; exit 1; }
if [ ! -d "$WORK/TensorFold/.git" ]; then
  mkdir -p "$WORK"
  git clone https://github.com/ashhart/TensorFold.git "$WORK/TensorFold"
fi
cd "$WORK/TensorFold"
case "$CKPT" in
  k2) PATCHES=("$HERE"/patches/000[123]-*.patch) ;;
  k25) PATCHES=("$HERE"/patches/000[1234]-*.patch) ;;
  *) echo "CKPT must be k2 or k25 (found $CKPT)"; exit 1 ;;
esac
git cat-file -e "$BASE^{commit}" 2>/dev/null || git fetch -q origin
# a tree this script made already holds the patches: the commits after BASE are exactly theirs
pid() { git patch-id --stable | cut -d' ' -f1; }
applied() {
  git merge-base --is-ancestor "$BASE" HEAD 2>/dev/null && [ "$(git rev-list --count "$BASE..HEAD")" = "${#PATCHES[@]}" ] \
    && git diff --quiet HEAD || return 1
  local i=0 c
  for c in $(git rev-list --reverse "$BASE..HEAD"); do
    [ "$(git show "$c" | pid)" = "$(pid < "${PATCHES[$i]}")" ] || return 1
    i=$((i+1))
  done
}
if applied; then
  echo "source: $BASE + ${#PATCHES[@]} patch(es) ($CKPT), already applied"
else
  git checkout -q --detach "$BASE"
  git -c user.name=recipe -c user.email=recipe@localhost am -q "${PATCHES[@]}"
  echo "source: $BASE + ${#PATCHES[@]} patch(es) ($CKPT)"
fi
"$ZIG" build tf-ergo-cuda -Doptimize=ReleaseFast -Dnvcc="$NVCC" -Dsm="$SM" -Dtp-nvcc="$NVCC"
mkdir -p "$HERE/bin"
cp zig-out/bin/tf-ergo-cuda "$HERE/bin/tf-ergo-cuda-$CKPT.new"
mv -f "$HERE/bin/tf-ergo-cuda-$CKPT.new" "$HERE/bin/tf-ergo-cuda-$CKPT"
echo "built ($CKPT, $(git rev-parse --short=8 HEAD)): $HERE/bin/tf-ergo-cuda-$CKPT"
