# sourced by the other scripts: reads cluster.env and defines the helpers they share
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${CLUSTER_ENV:-$HERE/cluster.env}"
[ -f "$ENV_FILE" ] || { echo "no $ENV_FILE: copy cluster.env.example to cluster.env and edit it"; exit 1; }
# CKPT, ERGO_CONTEXT and ERGO_SPEC_* given in the environment win over cluster.env's (e.g. ERGO_CONTEXT=16384 scripts/bench_gen.sh T)
_ENV_CKPT=${CKPT:-}; _ENV_CTX=${ERGO_CONTEXT:-}
_ENV_SF=${ERGO_SPEC_FMT:-}; _ENV_SR=${ERGO_SPEC_ROWS:-}; _ENV_SC=${ERGO_SPEC_CONF:-}; _ENV_SA=${ERGO_SPEC_ADAPT:-}
# shellcheck disable=SC1090
. "$ENV_FILE"
[ -n "$_ENV_CKPT" ] && CKPT=$_ENV_CKPT; [ -n "$_ENV_CTX" ] && ERGO_CONTEXT=$_ENV_CTX
[ -n "$_ENV_SF" ] && ERGO_SPEC_FMT=$_ENV_SF; [ -n "$_ENV_SR" ] && ERGO_SPEC_ROWS=$_ENV_SR
[ -n "$_ENV_SC" ] && ERGO_SPEC_CONF=$_ENV_SC; [ -n "$_ENV_SA" ] && ERGO_SPEC_ADAPT=$_ENV_SA
: "${CKPT:=k2}" "${RANK_HOSTS:?cluster.env: RANK_HOSTS is not set}" "${RANK_DIR:?cluster.env: RANK_DIR is not set}"
case "$CKPT" in k2|k25) ;; *) echo "cluster.env: CKPT must be k2 or k25 (found $CKPT)"; exit 1 ;; esac
: "${SSH_USER:=}" "${NCCL_SOCKET_IFNAME:=}" "${NCCL_IB_HCA:=}" "${TF_TP_ROCE_HCA:=}" "${FETCH_HOST:=}" "${STAGE_DIR:=}"
: "${ERGO_BIND:=}" "${ERGO_API_KEY:=}" "${ERGO_FRONT:=ergo_openai_pc.py}"; DRAFT_DIR=${DRAFT_DIR-}
read -r -a HOSTS <<< "$RANK_HOSTS"
N=${#HOSTS[@]}
[ "$N" -eq 4 ] || { echo "RANK_HOSTS must name four Sparks (found $N)"; exit 1; }
H0=${HOSTS[0]}
# context: the preset's unless cluster.env sets it (k2: 1M, measured; k25: 640K = 655360, measured; 768K does not fit)
if [ -z "${ERGO_CONTEXT:-}" ]; then
  if [ "$CKPT" = k2 ]; then ERGO_CONTEXT=1048576; else ERGO_CONTEXT=655360; fi
fi
: "${ERGO_HOME:=ergo}" "${ERGO_HTTP_PORT:=8401}" "${ERGO_CTL_PORT:=8189}" "${ERGO_CHUNK:=1024}"
# a path on a Spark: absolute as given, else under the login's home directory (left for the remote shell to expand)
rpath() { case "$1" in /*) echo "$1" ;; *) echo "\$HOME/$1" ;; esac; }
EH=$(rpath "$ERGO_HOME")
: "${FRONT_PYTHON:=$EH/venv/bin/python}"
rank_dir() { rpath "${RANK_DIR//\{rank\}/$1}"; }
login() { if [ -n "$SSH_USER" ]; then echo "$SSH_USER@$1"; else echo "$1"; fi; }
on() { ssh -o ConnectTimeout=8 -o BatchMode=yes "$(login "$1")" "$2" < /dev/null; }
# The engine settings every rank gets: the measured serve configuration (README, "Settings"). Both presets are the
# float-activation (TFQ5-style) expert path with every exact lever on, plus the long-context decode attention
# (ERGO_ATTN_LONG=1024: key ranges of 1,024 once a row has more than 16 x 1,024 keys; same bits below that) and the
# FA2 prompt attention variant (ERGO_FA2, same bits).
ENGINE_ENV="ERGO_FMT=q8 ERGO_HEAD_FMT=q8 ERGO_GATHER_REDUCE=1 ERGO_SPLIT=1 ERGO_SPLIT_UP=8 ERGO_SPLIT_DOWN=8 ERGO_GRAPH=1 ERGO_PICK_BATCH=1024 ERGO_MEM_FLOOR_GIB=8 ERGO_CHUNK=$ERGO_CHUNK ERGO_CONTEXT=$ERGO_CONTEXT TF_TP_MAILBOX_MAX_KB=1024 ERGO_TFQ5_MMA=1 ERGO_XCHG=1 ERGO_OVERLAP=1 ERGO_ROUTER8=1 ERGO_MMA_PF=1 ERGO_XCHG_GROUP=1 ERGO_QMM2=1 ERGO_ATTN_OVERLAP=1 ERGO_FUSE_PACK=1 ERGO_SHARED_EARLY=1 ERGO_ATTN_FA=1 ERGO_GSQ_ASYNC=1 ERGO_GATHER16=1 ERGO_MMA_LDSM=1 ERGO_SHARED_OVL=1 ERGO_EMB_CACHE=256 ERGO_EMB_BCAST=1 ERGO_EMB_WARM_OWN=1 ERGO_EMB_SKIP0=1 ERGO_VERIFY_GROUP=1 ERGO_SPEC_TRIM=1 ERGO_QMM3=1 ERGO_PDL=1 ERGO_FUSE_NORM=1 ERGO_PP=1 ERGO_WIRE_BF16=1 ERGO_SHARED_PIECES=4 ERGO_ATTN_LONG=1024 ERGO_FA2=1 ERGO_X8=1"
# DSpark draft defaults, the fastest measured a recipe: k2 Q4 draft, 7 rows; k25 Q8 draft, 8 rows (README, "Fastest K2.5
# settings"); both adaptive rows on, confidence 0.5. ERGO_SPEC_FMT / _ROWS / _CONF / _ADAPT (environment or cluster.env)
# override them, e.g. ERGO_SPEC_FMT=q4 ERGO_SPEC_ROWS=7 for K2.5's v1.0 settings.
if [ "$CKPT" = k25 ]; then _SF=q8; _SR=8; else _SF=q4; _SR=7; fi
if [ -n "$DRAFT_DIR" ]; then
  ENGINE_ENV="$ENGINE_ENV ERGO_SPEC=$(rpath "$DRAFT_DIR") ERGO_SPEC_FMT=${ERGO_SPEC_FMT:-$_SF} ERGO_SPEC_ROWS=${ERGO_SPEC_ROWS:-$_SR} ERGO_SPEC_CONF=${ERGO_SPEC_CONF:-0.5} ERGO_SPEC_ADAPT=${ERGO_SPEC_ADAPT:-1}"
fi
# rank r's transport settings (TF_TP_PORT is chosen by the caller), and the slice fetch when FETCH_HOST is set
rank_env() {
  local r=$1
  local e="TF_TP_WORLD=$N TF_TP_RANK=$r TF_TP_MASTER=$H0 TF_COMM_BACKEND=roce TF_TP_ROCE_FALLBACK=error"
  e="$e TF_NCCL_LIB=$EH/bin/nccl/libnccl.so.2 TF_RANK_SECRET_FILE=$EH/rank.key"
  [ -n "$NCCL_SOCKET_IFNAME" ] && e="$e NCCL_SOCKET_IFNAME=$NCCL_SOCKET_IFNAME"
  [ -n "$NCCL_IB_HCA" ] && e="$e NCCL_IB_HCA=$NCCL_IB_HCA"
  [ -n "$TF_TP_ROCE_HCA" ] && e="$e TF_TP_ROCE_HCA=$TF_TP_ROCE_HCA"
  if [ -n "$FETCH_HOST" ]; then
    e="$e ERGO_X8_FETCH='ssh -o BatchMode=yes -o Compression=no $FETCH_HOST cat' ERGO_X8_FETCH_DIR=$STAGE_DIR/slices-$CKPT/r$r"
  fi
  echo "$e"
}
