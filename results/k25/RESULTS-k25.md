# Ergo exlr8 K2.5 (Kindling AI "exlr8-2p5", pmul1x-f16) on four DGX Sparks, 2026-12-09

Measured unless marked "est.". Binary tf-ergo-cuda.k25-81a16a70 (16K run, quality), k25-fa43d1ea (serves; adds the range
server's reconnect, same kernels). Harness: a lab launcher (memory guard 104.8 GiB on all four nodes, 0.5 s
meminfo sampler, nvidia-smi log on rank 3's node). Logs: k25a = 16K run, k25q = quality, s768 / s640 = serves.
Dense side: the release's own dense/ (post-quant tuned, docs/K25-FORMAT.md 1b) read from a USB disk on a fifth machine
through a range server (ERGO_DENSE_REMOTE); expert slices from the same disk through ERGO_X8_FETCH.

## 16K run (k25a, one load: 2497 s = 41.6 min; 85.20 GiB device buffers a rank)
- Peak drop (sampler) 88.58 / 88.59 / 88.59 / 88.65 GiB (est. was 88.2).
- Every lever exact on K2.5 (same 128-step hash 43986fb82c3597d6 for p2k, f13d83723ec4f7ff for p16k, in every
  variant): all off; all on; SHARED_PIECES=4 alone; PP alone; WIRE_BF16 alone; FA2 alone; ATTN_LONG alone; spec = plain
  hashes for every prompt; the four ranks agree (1 distinct sequence).
- TTFT 2k: all off 5.58 s, all on 4.40 s (single levers 4.84-5.12). TTFT 16k: all off 43.0 s, all on 37.6 s.
- Plain decode 19.0-19.6 tok/s (51.1-52.6 ms). Spec (Q4 DSpark, 7 rows, conf 0.5, adaptive): pr1-4 22.2 / 28.5 /
  22.8 / 26.2, prose_chat 23.4 (mean 24.6); cd1 42.5, cd2 35.8, code_chat 22.3 (mean 33.5); 2k 30.0-31.8.
- Output sane (English prose, Python code, story text; decoded in the session).

## Quality (k25q vs a fresh TFQ-3.00 run qt3c, same real-text harness; qt3c reproduces qt3b exactly)
| | TFQ-3.00 | K2 (12-08, qx8) | K2.5 | K3 (12-08) |
|---|---|---|---|---|
| PPL all | 2.015 | 2.165 (+7.5 %) | 2.091 (+3.8 %) | 1.982 (-1.6 %) |
| PPL prose / code / chat | 2.379 / 1.163 / 3.455 | +10.7 / +4.8 / +0.9 % | +6.4 / +1.6 / +0.03 % | -2.9 / +0.1 / +0.05 % |
| top-1 vs real text | 0.812 | 0.785 | 0.803 | 0.817 |
| top-1 agreement with TFQ-3.00 / KL | - | 0.898 / 0.162 | 0.923 / 0.113 | 0.936 / 0.096 |

## Long context
- 768K (786432) serve load (s768): device buffers 96.97 GiB a rank; sampler peak drops right after load, before any
  prompt: 103.13 / 104.63 / 104.19 / 104.16 GiB; the guard (baseline at its start) saw 104.89 GiB on rank 0's node and
  stopped the ranks. 768K does NOT fit the 105.0 GiB limit with margin.
- 640K (655360) serve (s640, context 655360, prompt-cache front end): draft
  3.67 GiB a rank; sampler peaks after load 101.52-101.78 GiB, after the 100K needle 101.68-102.06 GiB.
  - Smoke: "The three traditional primary colors are red, yellow, and blue."
  - apibench (thinking on, 300 tokens, greedy/spec): prose 24.21 / 24.68 tok/s, code 28.80 / 28.80 (28.67);
    TTFT 2009-token 5.31 s, 12929-token 17.88 s.
  - API 100K needle (99,573 tokens): TTFT 232.0 s, decode 19.42 tok/s, 3/3.
  - API 450K needle (449.5K tokens): not measured. One node dropped off the network ~15 min into the prefill (its
    last guard reading 101.79 GiB, not memory) and the ranks stopped by fail-fast. The same node hung once before, during
    K2's 900K prefill. A node hang during long prefill, under investigation. No 450K result.

## TFQ-3.00 vs K2 vs K2.5 (four Sparks; measured; K2/TFQ-3.00 from RESULTS-k2-k3.md / RESULTS-k2-1m.md)
| | TFQ-3.00 | K2 | K2.5 |
|---|---|---|---|
| routed bits | 3.0 | 2.0 | 2.5 (mixed 2/2.5/3/4 per projection) |
| PPL all (vs TFQ-3.00) | 2.015 | +7.5 % | +3.8 % |
| PPL prose / code / chat | 2.379 / 1.163 / 3.455 | +10.7 / +4.8 / +0.9 % | +6.4 / +1.6 / +0.03 % |
| top-1 agree with TFQ-3.00 | - | 0.898 | 0.923 |
| plain decode (16K) | ~18.1 | 20.7-21.1 | 19.0-19.6 |
| spec prose / code (gen, 16K) | 23.2 / 32.5 | 25.7 / 35.9 | 24.6 / 33.5 |
| API prose / code | 22.1-22.4 / 27.8-28.3 | 24.4 / 30.5 (1M serve) | 24.2-24.7 / 28.7-28.8 (640K serve) |
| TTFT 2k / 16k (gen, all levers) | 3.16-3.46 / 26.4-26.9 s | 3.26-3.31 / 26.5-27.4 s | 4.40 / 37.6 s |
| API TTFT 100K needle | - | 183.9 s | 232.0 s |
| device buffers @16K | 101.25 GiB | 69.44 | 85.20 |
| peak drop @16K | 104.6-104.9 | 72.4-72.5 | 88.6-88.7 (qual run 89.5) |
| max context in 105 GiB | 16K | 1M (93.4-93.8) | 640K verified at load (101.5-102.2); 768K NOT (104.2-104.9 at load) |
| load time | ~5 min | ~25 min | ~42 min (dense + slices streamed from a USB disk) |
