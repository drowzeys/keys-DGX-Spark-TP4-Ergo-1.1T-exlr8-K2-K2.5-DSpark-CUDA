#!/usr/bin/env bash
# One shot from a controller (a Spark is the natural one) that reaches the four DGX Sparks of cluster.env over ssh:
#   1. build:   TensorFold at the pinned commit + patches 0001-0003 (k2) or 0001-0004 (k25)      (scripts/build.sh)
#   2. install: the engine, NCCL 2.30.4, the front end, a Python venv and a shared rank key on every Spark
#                                                                                                 (scripts/install.sh)
#   3. stage:   download the exlr8 release into STAGE_DIR and cut the four ranks' expert slices   (scripts/stage.sh)
#   4. place:   copy each rank's folder (slices, dense/, small files) to its Spark, fetch the draft (scripts/place_ranks.sh)
#   5. start the four ranks and the OpenAI-style endpoint on rank 0's node                         (scripts/serve.sh start)
# Start scripts/memguard.sh in another terminal before step 5. Usage: ./oneshot.sh [--no-build] [--no-start]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
BUILD=1; START=1
while [ $# -gt 0 ]; do case "$1" in
  --no-build) BUILD=0 ;; --no-start) START=0 ;;
  *) sed -n 2,10p "$0"; exit 1 ;; esac; shift; done
[ -f "$HERE/cluster.env" ] || { cp "$HERE/cluster.env.example" "$HERE/cluster.env"; echo "made cluster.env from the example: edit it (CKPT, hosts, RoCE port, STAGE_DIR), then run again"; exit 1; }
[ "$BUILD" = 1 ] && "$HERE/scripts/build.sh"
"$HERE/scripts/install.sh"
"$HERE/scripts/stage.sh"
"$HERE/scripts/place_ranks.sh"
if [ "$START" = 1 ]; then "$HERE/scripts/serve.sh" start; fi
