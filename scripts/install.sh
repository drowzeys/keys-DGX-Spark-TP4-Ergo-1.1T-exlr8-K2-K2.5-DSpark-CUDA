#!/usr/bin/env bash
# install.sh: put the engine, NCCL, the front end and a shared rank key on every Spark in cluster.env.
#   - the engine: bin/tf-ergo-cuda-CKPT from scripts/build.sh (this repo ships no prebuilt binary; build it first)
#   - NCCL 2.30.4 (libnccl.so.2 from NVIDIA's nvidia-nccl-cu13 wheel on PyPI, checked against its sha256)
#   - tools/: the OpenAI-style front end, the draft fetcher and the benchmark prompts
#   - venv/: a Python venv with huggingface_hub, jinja2 and tokenizers (needs python3-venv on the Spark)
#   - rank.key: a random key the ranks prove to each other when they connect (made once, kept in this folder)
set -euo pipefail
. "$(dirname "$0")/common.sh"
NCCL_WHEEL_URL=https://files.pythonhosted.org/packages/65/32/ff4e28cbed87f99fed63df446ef1986e0617842258a3535eaa2ee92d6226/nvidia_nccl_cu13-2.30.4-py3-none-manylinux_2_18_aarch64.whl
NCCL_WHEEL_SHA256=e99308a3a89fba78918d50886e81072a6c8b0b4199feb02c3903e63713a6525a
NCCL_LIB_SHA256=0bf24802ae809c796f216ec2a789c74e3dde8d31ac3c27aa068c8ef67e2436dc
BIN="$HERE/bin/tf-ergo-cuda-$CKPT"
[ -x "$BIN" ] || { echo "no $BIN: run scripts/build.sh first (CKPT=$CKPT)"; exit 1; }
mkdir -p "$HERE/bin/nccl"
if ! echo "$NCCL_LIB_SHA256  $HERE/bin/nccl/libnccl.so.2" | sha256sum -c --status - 2> /dev/null; then
  curl -fL -o "$HERE/bin/nccl/nccl.whl" "$NCCL_WHEEL_URL"
  echo "$NCCL_WHEEL_SHA256  $HERE/bin/nccl/nccl.whl" | sha256sum -c -
  python3 - "$HERE/bin/nccl" <<'PY'
import sys, zipfile
d = sys.argv[1]
z = zipfile.ZipFile(d + "/nccl.whl")
open(d + "/libnccl.so.2", "wb").write(z.read("nvidia/nccl/lib/libnccl.so.2"))
for n in z.namelist():
    if n.endswith("License.txt"):
        open(d + "/NCCL-License.txt", "wb").write(z.read(n))
PY
  rm -f "$HERE/bin/nccl/nccl.whl"
  echo "$NCCL_LIB_SHA256  $HERE/bin/nccl/libnccl.so.2" | sha256sum -c -
fi
if [ ! -f "$HERE/rank.key" ]; then
  (umask 077; head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n' > "$HERE/rank.key"; echo >> "$HERE/rank.key")
fi
chmod 600 "$HERE/rank.key"
for h in "${HOSTS[@]}"; do
  echo "--- $h"
  on "$h" "mkdir -p $EH/bin/nccl $EH/tools $EH/logs"
  dst="$(login "$h"):$(on "$h" "echo $EH")"
  scp -q "$BIN" "$dst/bin/tf-ergo-cuda-$CKPT.new"
  scp -q "$HERE/bin/nccl/libnccl.so.2" "$dst/bin/nccl/libnccl.so.2"
  scp -q "$HERE/scripts/ergo_openai.py" "$HERE/scripts/ergo_openai_pc.py" "$HERE/scripts/mkchat.py" "$HERE/scripts/fetch_draft.py" "$HERE"/prompts/*.ids "$dst/tools/"
  scp -q -p "$HERE/rank.key" "$dst/rank.key"
  on "$h" "[ -x $EH/venv/bin/python ] || python3 -m venv $EH/venv; $EH/venv/bin/python -m pip install -q -U pip huggingface_hub jinja2 tokenizers" \
    || { echo "could not make the Python venv on $h (sudo apt install python3-venv)"; exit 1; }
  on "$h" "chmod 600 $EH/rank.key && mv -f $EH/bin/tf-ergo-cuda-$CKPT.new $EH/bin/tf-ergo-cuda-$CKPT && chmod +x $EH/bin/tf-ergo-cuda-$CKPT && $EH/bin/tf-ergo-cuda-$CKPT 2>&1 | head -1"
done
echo "installed on ${HOSTS[*]}"
