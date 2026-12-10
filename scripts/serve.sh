#!/usr/bin/env bash
# serve.sh start|stop|status|log [N]   Ergo exlr8 (CKPT=k2 or k25 in cluster.env) on the four Sparks of cluster.env,
# with an OpenAI-style endpoint on rank 0's node.
#
#   start   loads the four ranks (measured with slices streamed from a USB disk: 25 min k2, 41 min k25; up to an
#           hour is waited for), then starts the front end: http://RANK0:PORT/v1
#   stop    asks the ranks to unload and exit, and stops the front end
#   status  what runs on each node, and the endpoint's health
#   log     the last N lines (default 5) of every rank's log and the front end's
#
# Each node keeps its rank's log in $ERGO_HOME/logs/serve-rankN.log and its process id in $ERGO_HOME/logs/serve.pid.
# ERGO_SERVE_ENV="..." adds engine settings (e.g. ERGO_PCACHE=0: no prompt cache); ERGO_SPEC_FMT/ROWS/CONF/ADAPT
# override the draft's. ERGO_FRONT picks the front end: ergo_openai_pc.py (default, prompt-cache aware: cache_prompt,
# cached_tokens) or ergo_openai.py (the engine's prompt cache still applies).
set -uo pipefail
. "$(dirname "$0")/common.sh"
BIND=${ERGO_BIND:-$H0}
alive() { on "$1" 'p=$(cat '"$EH"'/logs/'"$2"' 2>/dev/null); [ -n "$p" ] && kill -0 "$p" 2>/dev/null && echo "$p"'; }

case "${1:-}" in
start)
  for r in $(seq 0 $((N-1))); do
    h=${HOSTS[$r]}
    if [ -n "$(alive "$h" serve.pid)" ]; then echo "rank $r on $h is already running; run '$0 stop' first"; exit 1; fi
  done
  PORT=$((29800 + RANDOM % 2000))
  for r in $(seq 0 $((N-1))); do
    h=${HOSTS[$r]}
    E="$(rank_env "$r") TF_TP_PORT=$PORT $ENGINE_ENV ${ERGO_SERVE_ENV:-}"
    # timeout: an ssh session whose remote end keeps a descriptor open can hang; the rank is detached either way
    timeout 30 ssh -o ConnectTimeout=8 -o BatchMode=yes "$(login "$h")" "mkdir -p $EH/logs; cd $EH/tools && ulimit -l unlimited; $E setsid nohup $EH/bin/tf-ergo-cuda-$CKPT serve $(rank_dir "$r") $ERGO_CTL_PORT 0 > $EH/logs/serve-rank$r.log 2>&1 < /dev/null & echo \$! > $EH/logs/serve.pid" < /dev/null
    [ "$r" -eq 0 ] && sleep 2
  done
  echo "ranks started ($CKPT, context $ERGO_CONTEXT); loading"
  for i in $(seq 1 720); do
    if on "$H0" "grep -q 'serving on control port' $EH/logs/serve-rank0.log"; then break; fi
    for r in $(seq 0 $((N-1))); do
      if [ -z "$(alive "${HOSTS[$r]}" serve.pid)" ]; then echo "rank $r stopped while loading:"; on "${HOSTS[$r]}" "tail -5 $EH/logs/serve-rank$r.log"; exit 1; fi
    done
    sleep 5
  done
  for r in $(seq 0 $((N-1))); do on "${HOSTS[$r]}" "grep -h 'RESULT rank' $EH/logs/serve-rank$r.log | head -2 | cut -c1-220"; done
  K=""; [ -n "${ERGO_API_KEY:-}" ] && K="ERGO_API_KEY=$ERGO_API_KEY"
  timeout 30 ssh -o ConnectTimeout=8 -o BatchMode=yes "$(login "$H0")" "cd $EH/tools && $K setsid nohup $FRONT_PYTHON $ERGO_FRONT --model-dir $(rank_dir 0) --ctl 127.0.0.1:$ERGO_CTL_PORT --host $BIND --port $ERGO_HTTP_PORT > $EH/logs/serve-http.log 2>&1 < /dev/null & echo \$! > $EH/logs/serve-http.pid" < /dev/null
  for i in $(seq 1 30); do
    if on "$H0" "curl -sf -m 2 http://$BIND:$ERGO_HTTP_PORT/health > /dev/null"; then echo "ready: http://$BIND:$ERGO_HTTP_PORT/v1"; exit 0; fi
    sleep 1
  done
  echo "the front end did not answer:"; on "$H0" "tail -5 $EH/logs/serve-http.log"; exit 1
  ;;
stop)
  p=$(alive "$H0" serve-http.pid); [ -n "$p" ] && on "$H0" "kill $p"
  on "$H0" "pkill -f '[e]rgo_openai(_pc)?.py .*--port $ERGO_HTTP_PORT'" || true
  if [ -n "$(alive "$H0" serve.pid)" ]; then
    on "$H0" "python3 -c \"import socket; s = socket.create_connection(('127.0.0.1', $ERGO_CTL_PORT), timeout=5); s.sendall(b'QUIT\\n'); s.settimeout(60); s.recv(1)\"" 2> /dev/null
  fi
  for i in $(seq 1 30); do
    left=0
    for r in $(seq 0 $((N-1))); do [ -n "$(alive "${HOSTS[$r]}" serve.pid)" ] && left=$((left+1)); done
    [ "$left" -eq 0 ] && break
    sleep 2
  done
  for r in $(seq 0 $((N-1))); do
    h=${HOSTS[$r]}; p=$(alive "$h" serve.pid)
    if [ -n "$p" ]; then echo "rank $r on $h did not exit; ending process $p"; on "$h" "kill $p; sleep 3; kill -9 $p 2>/dev/null"; fi
  done
  echo stopped
  ;;
status)
  for r in $(seq 0 $((N-1))); do
    h=${HOSTS[$r]}; p=$(alive "$h" serve.pid)
    echo "rank $r on $h: $([ -n "$p" ] && echo "running, process $p" || echo "not running")"
  done
  p=$(alive "$H0" serve-http.pid); echo "front end on $H0: $([ -n "$p" ] && echo "running, process $p" || echo "not running")"
  on "$H0" "curl -s -m 3 http://$BIND:$ERGO_HTTP_PORT/health; echo"
  ;;
log)
  for r in $(seq 0 $((N-1))); do echo "--- rank $r"; on "${HOSTS[$r]}" "tail -${2:-5} $EH/logs/serve-rank$r.log | cut -c1-240"; done
  echo "--- front end"; on "$H0" "tail -${2:-5} $EH/logs/serve-http.log | cut -c1-240"
  ;;
*)
  sed -n 2,14p "$0"; exit 2
  ;;
esac
