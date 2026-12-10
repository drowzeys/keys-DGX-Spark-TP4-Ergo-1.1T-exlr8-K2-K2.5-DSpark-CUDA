#!/usr/bin/env python3
"""apineedle.py BASE_URL NEEDLE.txt NEEDLE.json [max_tokens] [temperature] [top_k]: one streamed chat request with the
needle text as the user message; prints TTFT, decode tok/s, usage (prompt/cached tokens, timings) and the needle check."""
import json, sys, time, urllib.request
U, txt, meta = sys.argv[1], open(sys.argv[2]).read(), json.load(open(sys.argv[3]))
mx = int(sys.argv[4]) if len(sys.argv) > 4 else 256
temp = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
tk = int(sys.argv[6]) if len(sys.argv) > 6 else 0
req = {"model": "ergo", "messages": [{"role": "user", "content": txt}], "max_tokens": mx, "temperature": temp,
       "stream": True, "stream_options": {"include_usage": True}}
if tk: req["top_k"] = tk
t0 = time.time(); first = None; usage = None; out = []
with urllib.request.urlopen(urllib.request.Request(U + "/chat/completions", json.dumps(req).encode(), {"Content-Type": "application/json"}), timeout=14400) as r:
    for line in r:
        line = line.decode().strip()
        if not line.startswith("data:") or line == "data: [DONE]": continue
        d = json.loads(line[5:])
        if d.get("usage"): usage = d["usage"]
        for c in d.get("choices", []):
            dl = c.get("delta") or {}
            piece = (dl.get("content") or "") + (dl.get("reasoning_content") or "")
            if piece:
                if first is None: first = time.time()
                out.append(piece)
t1 = time.time(); text = "".join(out); n = (usage or {}).get("completion_tokens", 0)
hits = {k: v in text for k, v in meta["codes"].items()}
print(json.dumps({"ttft_s": round(first - t0, 2), "decode_tok_s": round((n - 1) / (t1 - first), 2) if n > 1 else 0, "completion_tokens": n,
                  "temperature": temp, "top_k": tk, "usage": usage, "needle": "%d/3" % sum(hits.values()), "answer_head": text[:200]}))
