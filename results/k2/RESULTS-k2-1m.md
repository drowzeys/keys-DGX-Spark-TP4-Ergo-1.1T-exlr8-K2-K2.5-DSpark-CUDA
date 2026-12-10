# Ergo exlr8 K2 (Kindling AI mul1, keys' Campfire contribution) at long context, 4 DGX Sparks, 2026-12-08

Measured numbers unless marked "est.". Harness: the lab harness (gen via x8mrun.sh / xlaunch.sh), rank 0 logs in
the lab harness/runs/{ab16,k128,k512,k1m}/, summaries: runsum.py, cmpruns.py, needlecheck.py.
Sampler (0.5 s meminfo, all 4 nodes) + memkill guard (104.8 GiB) on every run; no guard trips.

## Engine (branch ergo-exlr8, local commits, not pushed)
- 0c88b0b5 merge of ergo-cuda 58610346 (MMA6_PF, exact prompt cache, ROUTER16, SPEC_ADAPT)
- 291d6d64 ERGO_PP + ERGO_SHARED_PIECES on the TFQ5/exlr8 overlap path; gen ERGO_SPEC_ON (per-run plain decode)
- 2f6a9f81 per-run lists up to 64; bdist.sh
- 9b270b93 ERGO_ATTN_LONG: tf_ergo_attn_part_gqa (decode/verify + DSpark draft): one block per (KV head, key range) for its 8 query heads,
  ranges of <= ATTN_LONG keys once a row has > 16 x ATTN_LONG keys; bit-identical to the split-16 kernel below that
- edc420e0 partials buffer sized for the ranges; f4f6449c per-run range sizes
- 7ac55295 tf_ergo_attn_merge_long (merge only the row's own ranges; same sums), tf_ergo_attn_fa2 (ERGO_FA2: V by cp.async,
  widened in registers; same bits)

## 16K lever A/B (one load, binary 2f6a9f81; all hashes = K2 baseline x8spec)
| run | 2k TTFT | 16k TTFT |
|---|---|---|
| K2 baseline settings (pieces 0, pp 0, bf16 0) | 4.339 s | 33.83 / 33.17 s |
| + SHARED_PIECES=4 + WIRE_BF16 (no PP) | 3.657 | 30.05 |
| + PP + WIRE_BF16 (pieces 0) | 3.478 | 28.66 |
| all three | 3.261 / 3.305 | 27.41 / 27.28 |
| + FA2 (1M-context load, same-load A/B) | 3.565 -> 3.387 | 27.46 -> 26.54 |
SPEC_ADAPT: prose 25.77 (off) vs 25.69 (on), code 35.56 vs 35.89: neutral (kept on, as on TFQ-3.00). Plain decode 20.7-21.1.
Peaks 72.36-72.46 GiB.

## TFQ-3.00 vs K2 baseline vs K2 tuned (16K-context harness unless noted)
| | TFQ-3.00 | K2 baseline | K2 tuned |
|---|---|---|---|
| TTFT 2k | 3.16-3.46 s | 4.04-4.39 s | 3.26-3.31 s (FA2: 3.39 at 1M ctx vs 3.57 without) |
| TTFT 16k | 26.4-26.9 s | 33.3-33.9 s | 27.3-27.4 s; FA2 26.5 s |
| spec prose (pr1-4, prose_chat) | 23.2 | 25.8 | 25.7 |
| spec code (cd1, cd2, code_chat) | 32.5 | 35.8 | 35.9 |
| plain decode | ~18.1 | ~20.9 | 20.7-21.1 |
| peak drop @16K | 104.6-104.9 | 71.7-72.5 | 72.4-72.5 |
| max context in 105 GiB | 16K | - | 1M (93.4-93.8 GiB) |

## Long context (needles: 3 codes at 10/50/90 % depth in Python-stdlib haystack)
| ctx (load) | device buffers | peak drop r0..r3 GiB | short-prompt exactness | needle | prefill / TTFT | decode at long ctx |
|---|---|---|---|---|---|---|
| 128K (9b270b93, R 4096) | 71.20 | 77.72* / 74.74 / 74.71 / 74.70 (*nsys on r0) | pr1, cd1, prose_chat, p2k: full 128-step hashes = 16K | 100K: 3/3 (x4) | 100K: 193.3-195.4 s (509-515 tok/s) | 100K, 24-tok answers: plain 13.5, spec 16.7-19.2 |
| 512K (f4f6449c) | 77.24 | 82.85 / 82.76 / 82.85 / 82.90 | tokens + step hashes = 16K (256-tok runs) | 100K: 3/3 (x4); 450K: 3/3 | 100K 193-195 s; 450K 1402.5 s (320.6 tok/s) | 100K plain: old kernel 13.43, R1024 15.71, R512 15.60; spec 18.51; 450K spec 7.7 (before merge fix) |
| 1M (7ac55295, R 1024, FA2) | 85.24 | 93.43 / 93.36 / 93.42 / 93.78 | pr1, cd1, prose_chat, p2k: full 128-step hashes = 16K; FA2 = FA hashes | 100K: 3/3 (x2) | 100K FA2 181.3 s (549 tok/s) vs FA 193.7 s | 100K plain 16.0, spec 18.4; short-prompt plain 21.1, spec prose 26.2 / code 42.7 |

nsys, 100K prompt, rank 0 (9b270b93): window 195.5 s; x8 K2 MMA 64.1 s (32.8 %), attn_fa 32.7 s (16.7 %), qmm3 21.5 s,
comm on other streams (AllGather 60.7, SendRecv 33.6, roce 28.3 s); main stream busy 161.8 s. K2 MMA per 1024-row chunk
~0.65 s vs TFQ-3.00's TFQ6 MMA ~0.69 s: not the gap; a new expert kernel was not built (P(>=5 % end to end) ~0.15).
1M TTFT est. (fit T = a n + b n^2 to 100K/450K, before FA2): 900K ~69 min, 1M ~83 min.

## K2 1M serve (ERGO_CKPT=k2 ./serve5.sh start; binary 7ac55295, ctx 1048576, prompt-cache front end)
- Load 2026-12-08 23:07-23:33; DSpark draft 5.54 GiB a rank at 1M (its KV is not in "device buffers").
- Smoke OK ("The three primary colors are red, yellow, and blue."). apibench (thinking on, 300 tokens, greedy/spec):
  prose 24.36 / 24.29 tok/s, code 30.52 / 30.25 tok/s, TTFT 0.29-0.97 s.
- API 100K needle (99,603 tokens): TTFT 183.9 s, spec decode 21.41 tok/s over 256 tokens, 3/3.
- API 900K needle: rank 3's node went unreachable ~31 min into the 900K prefill (a silent hang or power loss: no
  kernel panic, Xid or OOM in its log; it came back after a power cycle); ranks exited by fail-fast. Sampler peaks
  before that: rank 0 94.23, rank 1 93.58, rank 2 93.55 GiB; rank 3 93.45 GiB at the guard's last reading (guard
  104.8 never fired).
- No 900K/1M-scale needle or 1M TTFT measured (estimate only, see above).
