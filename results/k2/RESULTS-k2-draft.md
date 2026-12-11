# K2 draft Q8 (12-10, k2q8, binary tf-ergo-cuda.exlr8-7ac55295, 16K, all ported levers + ERGO_ATTN_LONG=1024 ERGO_FA2=1)

Q4 reference is the 12-08 K2 lever run (prose 25.7, code 35.9 tok/s): a cross-day comparison, the Q4 draft was not
re-run in this load (the draft format is set at load).

| prompt | Q8 rows 7 | Q8 rows 8 |
|---|---|---|
| pr1 | 25.29 | 26.13 |
| pr2 | 28.68 | 28.93 |
| pr3 | 22.06 | 22.27 |
| pr4 | 28.30 | 27.72 |
| prose_chat | 25.95 | 25.28 |
| cd1 | 43.27 | 42.90 |
| cd2 | 37.23 | 35.94 |
| code_chat | 31.29 | 32.15 |
| prose mean (5) | 26.06 | 26.07 |
| code mean (3) | 37.26 | 37.00 |
| 2k text | 31.76 | 31.71 |

- vs Q4 (12-08): prose 25.7 -> 26.1 (+1.4 %), code 35.9 -> 37.3 (+3.8 %).
- Mean acceptance (rows 7): pr1 2.08, pr2 2.44, pr3 1.69, pr4 2.44, prose_chat 2.08, cd1 5.29, cd2 3.85,
  code_chat 2.95, 2k 3.18. Draft 9.2-10.1 ms, verify 67-118 ms a round.
- Exact: spec hashes equal plain hashes (pr1 de8e46e6..., cd1 f7b23f3d..., 2k 6a746ee5...); 4 ranks agree.
- Plain decode 20.7-21.2 tok/s. Memory peak drop 72.71-72.79 GiB (Q4 12-08: 72.36-72.46).
- Adopted: the K2 preset now uses ERGO_SPEC_FMT=q8 with 7 rows (rows 8 ties; ERGO_SPEC_FMT=q4 to go back).
