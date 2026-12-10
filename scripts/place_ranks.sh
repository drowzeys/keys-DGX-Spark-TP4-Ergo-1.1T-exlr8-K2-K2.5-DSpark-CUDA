#!/usr/bin/env bash
# place_ranks.sh: from the controller, write each Spark's rank folder (RANK_DIR) from STAGE_DIR (scripts/stage.sh),
# then download the DSpark draft on every Spark at once (scripts/fetch_draft.py), if DRAFT_DIR is set.
# Run scripts/install.sh first (it puts fetch_draft.py and a Python venv on every Spark).
#
# A rank folder holds what the engine and the front end read:
#   config.json, generation_config.json, chat_template.jinja, tokenizer.json, tokenizer.model, tokenizer_config.json
#   dense/        the release's dense side (31.8 GiB; for k25 its own post-quantisation tuned dense/ and router)
#   moe_LNN.x8s   this rank's expert slices, 63 files (k2 64.08 GiB, k25 79.83 GiB); skipped when FETCH_HOST is set
#   ergo_tp_slice "4 RANK split"
# rsync resumes; run it again after an interruption. Keep big copies off a Spark while the model is loaded there.
set -euo pipefail
. "$(dirname "$0")/common.sh"
: "${STAGE_DIR:?cluster.env: STAGE_DIR is not set}"
REL="$STAGE_DIR/release-$CKPT"; OUT="$STAGE_DIR/slices-$CKPT"
[ -d "$REL/dense" ] && [ -d "$OUT/r0" ] || { echo "nothing staged in $STAGE_DIR for $CKPT: run scripts/stage.sh first"; exit 1; }
SMALL=(config.json generation_config.json chat_template.jinja tokenizer.json tokenizer.model tokenizer_config.json)
for r in 0 1 2 3; do
  h=${HOSTS[$r]}; d=$(rank_dir "$r")
  echo "--- rank $r on $h -> $d"
  on "$h" "mkdir -p $d && echo '4 $r split' > $d/ergo_tp_slice"
  dst="$(login "$h"):$(on "$h" "echo $d")"
  (cd "$REL" && rsync -a --info=progress2 "${SMALL[@]}" dense "$dst/")
  if [ -z "$FETCH_HOST" ]; then
    rsync -a --info=progress2 "$OUT/r$r/" "$dst/"
  fi
done
if [ -n "$DRAFT_DIR" ]; then
  pids=()
  for r in 0 1 2 3; do
    h=${HOSTS[$r]}
    T=""; [ -n "${HF_TOKEN:-}" ] && T="HF_TOKEN=$HF_TOKEN"
    on "$h" "$T $EH/venv/bin/python -u $EH/tools/fetch_draft.py $(rpath "$DRAFT_DIR")" > >(sed "s/^/[rank $r] /") 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || { echo "a draft download failed: run again"; exit 1; }; done
fi
echo "all four rank folders are ready: scripts/serve.sh start"
