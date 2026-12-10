#!/usr/bin/env bash
# bench_gen.sh TAG [PROMPTS] [NEW]   engine-level benchmark: one full-model load on the four Sparks with the serve
# settings, then each prompt (token-id files in $ERGO_HOME/tools, comma-separated) from position 0, NEW greedy tokens
# (default 128). Stop the server first (scripts/serve.sh stop): both do not fit in memory.
#   default prompts: prose_chat.ids,code_chat.ids,p2k_text.ids,p16k_text.ids (README "Engine benchmark")
#   the 8-prompt set: pr1.ids,pr2.ids,pr3.ids,pr4.ids,prose_chat.ids,cd1.ids,cd2.ids,code_chat.ids
#   PLAIN=1 benchmarks without the DSpark draft. ERGO_SERVE_ENV="..." adds engine settings.
# Logs: runs/TAG/rankN.log; the summary (memory drop a node, TTFT and decode tok/s a prompt, the residual hashes,
# DSpark acceptance) goes to runs/TAG.sum.
set -uo pipefail
. "$(dirname "$0")/common.sh"
TAG=${1:?usage: bench_gen.sh TAG [PROMPTS] [NEW]}
P=${2:-prose_chat.ids,code_chat.ids,p2k_text.ids,p16k_text.ids}
NEW=${3:-128}
OUT="$HERE/runs/$TAG"; mkdir -p "$OUT"
[ "${PLAIN:-0}" = 1 ] && ENGINE_ENV=$(sed -E 's/ ERGO_SPEC[A-Z_]*=[^ ]*//g' <<< "$ENGINE_ENV")
for r in $(seq 0 $((N-1))); do
  [ -n "$(on "${HOSTS[$r]}" 'p=$(cat '"$EH"'/logs/serve.pid 2>/dev/null); [ -n "$p" ] && kill -0 "$p" 2>/dev/null && echo up')" ] && { echo "a served rank runs on ${HOSTS[$r]}: scripts/serve.sh stop first"; exit 1; }
done
PORT=$((29800 + RANDOM % 2000))
for r in $(seq 0 $((N-1))); do
  E="$(rank_env "$r") TF_TP_PORT=$PORT $ENGINE_ENV ERGO_HASH=1 ${ERGO_SERVE_ENV:-}"
  timeout "${TP_TIMEOUT:-3600}" ssh -o BatchMode=yes "$(login "${HOSTS[$r]}")" "ulimit -l unlimited; cd $EH/tools && $E $EH/bin/tf-ergo-cuda-$CKPT gen $(rank_dir "$r") $P 64 $NEW" < /dev/null > "$OUT/rank$r.log" 2>&1 &
  [ "$r" -eq 0 ] && sleep 2
done
wait
{
  echo "##### $TAG ($CKPT, context $ERGO_CONTEXT): prompts $P, $NEW new tokens$([ "${PLAIN:-0}" = 1 ] && echo ", no draft")"
  echo "drop: $(grep -h 'RESULT rank . of' "$OUT"/rank*.log | sed -E 's/.*rank ([0-9]) of.*MemAvailable ([0-9.]+) -> ([0-9.]+).*/\1 \2 \3/' | sort | awk '{printf "r%s %.2f GiB  ", $1, $2-$3}')"
  grep -h "DSpark draft" "$OUT/rank0.log"
  grep -h "RESULT rank 0: prompt [0-9]\|RESULT rank 0 spec:\|HASH rank 0 all\|GUARD\|error" "$OUT/rank0.log" | sed -E 's/RESULT rank 0: prompt ([0-9]+) tokens in ([0-9.]+) s.*first token after ([0-9.]+) s; .* = ([0-9.]+) tok\/s \(([0-9.]+) ms a token\)/prompt \1: TTFT \3 s, decode \4 tok\/s (\5 ms)/; s/; tokens a round:.*//' | cut -c1-230
  echo "rank hashes agree: $(for r in 0 1 2 3; do grep -h 'HASH rank . all' "$OUT/rank$r.log" | awk '{print $NF}' | tr '\n' ,; echo; done | sort -u | wc -l) distinct sequence(s)"
} > "$OUT.sum"
cat "$OUT.sum"
