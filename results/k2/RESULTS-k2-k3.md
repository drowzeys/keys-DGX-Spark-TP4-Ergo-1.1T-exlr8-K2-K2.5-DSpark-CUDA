# Ergo exlr8 (Kindling AI mul1, keys' Campfire contribution) vs Ergo-TFQ-3.00, 4 DGX Sparks, 2026-12-08

All numbers measured. Harness: the lab harness (sweep/fullab x5 prompt set, qrun quality sets).
TFQ-3.00 spec numbers: runs/x5.sum (live binary, chunk 1024, its TFQ6 levers); TFQ-3.00 quality: qt3b (= qt3, same bits).
K2: binary exlr8-3d993e27, chunk 1024. K3: binary exlr8-d8bd6167 (streamed load), spec run at chunk 512 (memory), plain/quality at chunk 1024.

| | TFQ-3.00 | exlr8 K2 (K4 shared) | exlr8 K3 (K4 shared) |
|---|---|---|---|
| bits / routed weight | 3.0 | 2.0 | 3.0 |
| device buffers / rank | 101.25 GiB | 69.44 GiB | 100.94 GiB |
| peak MemAvailable drop, spec | 104.61-104.71 (x5), serve 104.74-104.89 | 71.7-72.5 (MEMLOG) | 104.07-104.93 @chunk1024 (kill-switch 104.8 fired on rank 1's node); 104.07-104.28 @chunk512 |
| peak drop, plain (no draft) | 103.80-103.85 (qt3b) | ~72 | 103.58-103.83 |
| load time | ~5 min (local NVMe) | 25 min (slices streamed from a USB disk) | 40 min (slices streamed from a USB disk) |
| spec decode prose (pr1-4, prose_chat) mean | 23.2 tok/s | 25.8 | 23.0 (chunk 512 run) |
| spec decode code (cd1, cd2, code_chat) mean | 32.5 | 35.8 | 29.6 (chunk 512 run) |
| spec decode, 2k prompt | 30.0-30.6 | 30.4 | 29.6 |
| plain greedy decode (forced runs) | 17.5-18.6 (mean ~18.1) | 20.5-21.0 (~20.9) | 18.4-18.7 (~18.6) |
| TTFT 2k, chunk 1024 | 3.16-3.46 s | 4.04-4.39 s | (plain run: 4.50 s) |
| TTFT 16k, chunk 1024 | 26.4-26.9 s | 33.3-33.9 s | n/a (spec run tripped at chunk 1024) |
| TTFT 2k / 16k, chunk 512 | 4.23-4.57 / 34.0-34.9 s (t3c512, no x5 RUNVAR levers) | n/a | 4.85-5.13 / 39.5-40.1 s |
| PPL all (rel. TFQ-3.00) | 2.015 | 2.165 (+7.5%) | 1.982 (-1.6%) |
| PPL prose / code / chat | 2.379 / 1.163 / 3.455 | +10.7% / +4.8% / +0.9% | -2.9% / +0.1% / +0.05% |
| top-1 vs real text (all) | 0.812 | 0.785 | 0.817 |
| top-1 agreement with TFQ-3.00 / KL(TFQ3||x) | - | 0.898 / 0.162 | 0.936 / 0.096 |
