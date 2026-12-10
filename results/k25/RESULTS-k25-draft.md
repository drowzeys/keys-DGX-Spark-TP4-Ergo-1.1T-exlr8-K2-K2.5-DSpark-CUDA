# K2.5 draft precision A/B (12-10, 4 ranks, 16K context, 128 new tokens, binary tf-ergo-cuda.k25-fa43d1ea)

Question: does Kindling's 1.70 GiB "K4" DFlash drafter (kindlingai/amazon-ergo-exlr8-k2-k3-k4@ef196f63, used by
nates.build/ergo-1t) beat our Q4 draft? It is the same network as Amazon's Ergo-dspark (docs/K25-FORMAT.md section 4),
stored as ~4.5-bit exlr8 trellis. The engine does not load that file; it packs the same draft as Q4, Q8 or bf16.
Q8 is at least as close to bf16 as the K4 trellis, so Q8 bounds what K4 can do here. bf16 was not run: offline it
is within 1-3 % of Q4 acceptance and costs +1.2 GiB a rank, which the 640K serve cannot spare.

Q4 = k25a (12-09), Q8 = k25dq8 (12-10). Same 8 prompts, spec rows 7, conf 0.5, adaptive rows on (tok/s):

| prompt | Q4 | Q8 | Q8 rows 8 | Q8 adapt off |
|---|---|---|---|---|
| pr1 | 22.17 | 23.12 | 23.41 | 23.23 |
| pr2 | 28.54 | 29.93 | 30.28 | 28.34 |
| pr3 | 22.78 | 24.00 | 23.96 | 23.73 |
| pr4 | 26.16 | 25.91 | 26.25 | 25.66 |
| prose_chat | 23.40 | 24.42 | 24.28 | 22.67 |
| cd1 | 42.47 | 43.74 | 45.20 | 44.60 |
| cd2 | 35.77 | 36.25 | 35.90 | 37.06 |
| code_chat | 22.32 | 24.42 | 24.29 | 25.01 |
| prose mean (5) | 24.61 | 25.48 | 25.64 | 24.73 |
| code mean (3) | 33.52 | 34.80 | 35.13 | 35.56 |
| 2k text | 30.0-31.8 | 33.47 | | |

- Mean acceptance up: e.g. 2k 3.26-3.43 -> 3.74, pr3 1.79 -> 1.95, code_chat 2.05 -> 2.35. Draft time unchanged (~10 ms).
- Exact: every spec hash equals its plain hash (pr1 329f9ef4..., cd1 4370131b..., 2k 43986fb8...); 4 ranks agree.
- Plain decode 19.3-19.9 tok/s (unchanged).
- Memory: peak drop 88.93-89.00 GiB (Q4: 88.58-88.65), +0.35 GiB a rank.
- Adopted: the K2.5 preset now uses ERGO_SPEC_FMT=q8 (ERGO_SPEC_FMT=q4 to go back), context default 655360.
