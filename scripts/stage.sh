#!/usr/bin/env bash
# stage.sh: on the controller, download the exlr8 release for CKPT into STAGE_DIR and cut it into the four ranks'
# expert slices (tf-ergo-cuda x8slice). Run scripts/build.sh first: slicing uses the engine binary
# (bin/tf-ergo-cuda-CKPT, so the controller must be able to run it: a Spark, or any aarch64 Linux with the NVIDIA
# driver). Resumable: finished downloads and complete slices are skipped.
#
#   k2   kindlingai/amazon-ergo-exlr8-k2-k3-k4, main @ ef196f63: the k2 expert files, the index files, dense/, the k2
#        manifest and the small files (~290 GiB, not the whole 1.1 TiB repository), plus the shared expert's K4
#        tensors by HTTP range (scripts/fetch_k4shared.py, ~4 GiB). Slices: 64.08 GiB a rank.
#   k25  the same repository's k2.5 branch @ bea34766 (all but its drafter/, ~351 GiB). Slices: 79.83 GiB a rank.
#
# The slicer checks every routed and shared half against the index's xxh64 as it reads it, and each rank's part's
# xxh64 goes into the slice (checked again at load). The tokenizer files come from the main branch for both (the
# k2.5 branch has no tokenizer.json; Ergo's tokenizer is the same). Set HF_TOKEN if your account needs one.
set -euo pipefail
. "$(dirname "$0")/common.sh"
: "${STAGE_DIR:?cluster.env: STAGE_DIR is not set}"
REPO=kindlingai/amazon-ergo-exlr8-k2-k3-k4
REV_MAIN=ef196f633e3b3ee43c0053be4b1b2c50d3380c95
REV_K25=bea3476608623dd7b089842d7b1eb17557299d22
BIN="$HERE/bin/tf-ergo-cuda-$CKPT"
[ -x "$BIN" ] || { echo "no $BIN: run scripts/build.sh first (CKPT=$CKPT)"; exit 1; }
mkdir -p "$STAGE_DIR"
VENV="$STAGE_DIR/venv"
[ -x "$VENV/bin/hf" ] || { python3 -m venv "$VENV" && "$VENV/bin/python" -m pip install -q -U pip huggingface_hub; }
HF="$VENV/bin/hf"
SMALL=(config.json generation_config.json chat_template.jinja tokenizer_config.json LICENSE.md README.md)
if [ "$CKPT" = k2 ]; then
  REL="$STAGE_DIR/release-k2"
  "$HF" download "$REPO" --revision "$REV_MAIN" --local-dir "$REL" \
    --include "experts/exlr8-layer-*.index.safetensors" "experts/exlr8-layer-*.k2.safetensors" "dense/*" \
    "manifests/exlr8-manifest-k2.json" "${SMALL[@]}" tokenizer.json tokenizer.model
  "$VENV/bin/python" "$HERE/scripts/fetch_k4shared.py" "$STAGE_DIR/k4shared"
  SHARED="$STAGE_DIR/k4shared"; MANIFEST=k2
else
  REL="$STAGE_DIR/release-k25"
  "$HF" download "$REPO" --revision "$REV_K25" --local-dir "$REL" --exclude "drafter/*"
  # the k2.5 branch has no tokenizer.json / tokenizer.model: take them from the main branch
  "$HF" download "$REPO" --revision "$REV_MAIN" --local-dir "$REL" tokenizer.json tokenizer.model
  SHARED="$REL"; MANIFEST=exlr8-2p5
fi
OUT="$STAGE_DIR/slices-$CKPT"
echo "slicing $REL ($MANIFEST) into $OUT/r0..r3"
"$BIN" x8slice "$REL" "$SHARED" "$OUT" 4 1 63 "$MANIFEST" 2>&1 | tee "$STAGE_DIR/x8slice-$CKPT.log"
for r in 0 1 2 3; do
  n=$(ls "$OUT/r$r"/moe_L*.x8s 2>/dev/null | wc -l)
  [ "$n" = 63 ] || { echo "rank $r has $n of 63 slices: see $STAGE_DIR/x8slice-$CKPT.log, then run again"; exit 1; }
  echo "rank $r: 63 slices, $(du -sh "$OUT/r$r" | cut -f1)"
done
echo "staged: next scripts/place_ranks.sh"
