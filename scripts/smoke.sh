#!/bin/bash
# smoke.sh [BASE_URL]: benign requests against the Ergo endpoint: a one-line fact, a streamed answer (TTFT and
# decode tok/s from the stream), a short code request (whole-request tok/s)
U=${1:-http://127.0.0.1:8401/v1}
# ERGO_API_KEY in the environment is sent as a bearer token
export ERGO_API_KEY="${ERGO_API_KEY:-}"
AUTH=(); [ -n "$ERGO_API_KEY" ] && AUTH=(-H "Authorization: Bearer $ERGO_API_KEY")
echo "--- models"; curl -s -m 10 "${AUTH[@]}" "$U/models"; echo
whole() {
  python3 - "$U" "$1" "$2" <<'PY'
import json, os, sys, time, urllib.request
u, prompt, mx = sys.argv[1], sys.argv[2], int(sys.argv[3])
body = json.dumps({"model": "ergo", "messages": [{"role": "user", "content": prompt}], "max_tokens": mx, "temperature": 0}).encode()
t0 = time.time()
r = json.load(urllib.request.urlopen(urllib.request.Request(u + "/chat/completions", body, dict({"Content-Type": "application/json"}, **({"Authorization": "Bearer " + os.environ["ERGO_API_KEY"]} if os.environ.get("ERGO_API_KEY") else {}))), timeout=900))
dt = time.time() - t0
c = r["choices"][0]["message"]; us = r.get("usage", {})
print("reply:", repr((c.get("content") or "")[:600]))
n = us.get("completion_tokens", 0)
print("usage", us, "| %.2f s, %.2f tok/s over the whole request" % (dt, n / dt if dt else 0))
PY
}
echo "--- fact"; whole "In one line: what is the capital of Australia?" 40
echo "--- streamed"
python3 - "$U" <<'PY'
import json, os, sys, time, urllib.request
u = sys.argv[1]
body = json.dumps({"model": "ergo", "messages": [{"role": "user", "content": "Describe how a rainbow forms, in three sentences."}], "max_tokens": 200, "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}).encode()
t0 = time.time(); first = None; times = []; text = ""; usage = None
with urllib.request.urlopen(urllib.request.Request(u + "/chat/completions", body, dict({"Content-Type": "application/json"}, **({"Authorization": "Bearer " + os.environ["ERGO_API_KEY"]} if os.environ.get("ERGO_API_KEY") else {}))), timeout=900) as r:
    for line in r:
        line = line.decode().strip()
        if not line.startswith("data:"): continue
        d = line[5:].strip()
        if d == "[DONE]": break
        o = json.loads(d)
        if o.get("usage"): usage = o["usage"]
        for ch in o.get("choices", []):
            dl = ch.get("delta") or {}
            c = dl.get("content") or dl.get("reasoning_content")
            if c:
                now = time.time() - t0
                if first is None: first = now
                times.append(now); text += c
end = time.time() - t0
n = (usage or {}).get("completion_tokens", len(times))
print("reply:", repr(text[:600]))
print("usage", usage, "| TTFT %.2f s, %.2f tok/s after the first (%d tokens in %.2f s)" % (first or -1, (n - 1) / (end - first) if first and n > 1 else 0, n, end))
PY
echo "--- code"; whole "Write a short Python function that returns the n-th Fibonacci number iteratively." 200
