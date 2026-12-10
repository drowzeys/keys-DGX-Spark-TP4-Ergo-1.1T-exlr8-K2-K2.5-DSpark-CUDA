#!/usr/bin/env python3
"""apibench.py [BASE_URL] [--ttft]: greedy streamed decode tok/s for a prose and a code request (300 tokens, two
passes each), and with --ttft the time to first token for ~2k and ~13k-token prompts. Benign prompts only.
The TTFT requests are sent cold (cache_prompt false: the two prompts share their first ~2,000 tokens) after a 10 s
pause, so the prompt cache's idle refill of the reply before has finished.
BASE_URL defaults to http://127.0.0.1:8401/v1; ERGO_API_KEY in the environment is sent as a bearer token."""
import json, os, sys, time, urllib.request
U = next((a for a in sys.argv[1:] if a.startswith("http")), "http://127.0.0.1:8401/v1")
H = {"Content-Type": "application/json"}
if os.environ.get("ERGO_API_KEY"): H["Authorization"] = "Bearer " + os.environ["ERGO_API_KEY"]
def run(msg, mx, cache=True):
    body = json.dumps({"model": "ergo", "messages": [{"role": "user", "content": msg}], "max_tokens": mx, "temperature": 0,
                       "stream": True, "stream_options": {"include_usage": True}, "cache_prompt": cache}).encode()
    t0 = time.time(); first = None; usage = None
    with urllib.request.urlopen(urllib.request.Request(U + "/chat/completions", body, H), timeout=1800) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]": continue
            d = json.loads(line[5:])
            if d.get("usage"): usage = d["usage"]
            for c in d.get("choices", []):
                dl = c.get("delta") or {}
                if (dl.get("content") or dl.get("reasoning_content")) and first is None: first = time.time()
    t1 = time.time(); n = (usage or {}).get("completion_tokens", 0)
    return first - t0, (n - 1) / (t1 - first) if n > 1 else 0, n, (usage or {}).get("prompt_tokens", 0)
P = {"prose": "Write a calm, detailed essay about the history of lighthouses and the people who kept them.",
     "code": "Write a Python module with a class that implements an LRU cache with get, put and a capacity, with docstrings and a short test."}
for name, msg in P.items():
    for p in range(2):
        tt, tps, n, _ = run(msg, 300)
        print(f"{name} pass {p}: {tps:.2f} tok/s over {n} tokens (TTFT {tt:.2f} s)", flush=True)
if "--ttft" in sys.argv:
    para = ("The river valley was settled by farmers who grew wheat, barley and beans along the terraces. "
            "Each spring the snowmelt raised the water, and the villagers repaired the stone channels that fed the fields. ")
    for reps in (50, 330):
        time.sleep(10)
        tt, _, n, pt = run(para * reps + "\nSummarise the text above in two sentences.", 16, cache=False)
        print(f"TTFT prompt {pt} tokens: {tt:.2f} s", flush=True)
