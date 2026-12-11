# Results files

Raw run outputs from the measured runs (four DGX Sparks, 2026-12-08 to 2026-12-09). Node addresses are replaced by
`node-r0`..`node-r3` (the node running rank 0..3) and `storage-host` (the machine the slices were streamed from);
paths are generalised. Nothing else is changed.

## K2 (`k2/`, engine branch ergo-exlr8: binaries at 2f6a9f81 / 9b270b93 / f4f6449c / 7ac55295; code = patches 0001-0003)

| file | what |
|---|---|
| `RESULTS-k2-1m.md` | the K2 long-context report: lever A/B at 16K, 128K / 512K / 1M loads, needles, the 1M API serve |
| `RESULTS-k2-k3.md` | K2 and K3 against TFQ-3.00 at 16K (before the levers were ported): memory, speed, quality |
| `ab16.sum` | 16K lever A/B, one load (`ERGO_RUNVAR` per-run settings) |
| `x8spec.sum` | K2 baseline settings, 16K, 8-prompt DSpark set |
| `k128.sum`, `k512.sum`, `k1m.sum` | 128K / 512K / 1M-context loads: short-prompt exactness, 2k/16k TTFT, 100K (and at 512K 450K) needles |
| `*.mkpeaks` | the memory guard's peak MemAvailable drop a node (GiB) for that run |
| `s1m.api.jsonl`, `s1m.mkpeaks` | the 1M API serve: the 100K needle request (3/3), then the 900K request that ended when rank 3's node hung (tracebacks are the client's) |
| `RESULTS-k2-draft.md`, `k2q8.sum`, `k2q8.env`, `k2q8.peak`, `k2q8.mkpeaks` | K2 with the Q8 draft at 16K (2026-12-10): 8 prompts with 7 rows, then with 8 rows, 2k with 7 and 8, then plain |
| `quality_tfq3_vs_exlr8k2.txt`, `quality_tfq3_vs_exlr8k3.txt` | teacher-forced quality: **A = Ergo-TFQ-3.00, B = exlr8 K2 / K3** |

## K2.5 (`k25/`, engine branch ergo-exlr8-k25: binary 81a16a70 = code of af7fb44b = patches 0001-0004; serves: fa43d1ea, which adds only a reconnect to the remote dense read)

| file | what |
|---|---|
| `k25a.plan` | the 28 runs of the k25a load: prompt, `ERGO_RUNVAR` (shared pieces : - : PP : bf16 wire), FA2, ATTN_LONG, DSpark on/off |
| `k25a.sum` | those runs in that order (TTFT, decode tok/s, DSpark acceptance, residual hashes) |
| `k25q.sum` | the quality load: plain forced decodes of the quality set |
| `k25a.peak`, `k25q.peak`, `k25a.mkpeaks` | memory: per-node peak drop from the 0.5 s sampler and from the guard |
| `quality_tfq3_vs_k25.txt` | teacher-forced quality: **A = Ergo-TFQ-3.00, B = exlr8 K2.5** |
| `RESULTS-k25.md` | the K2.5 report: 16K run, quality, the 768K load over the limit, the 640K serve, the three-way table |
| `s768.mkpeaks` | the 768K load: the guard's peak drop a node when it stopped the ranks |
| `RESULTS-k25-draft.md`, `k25dq8.sum`, `k25dq8.env`, `k25dq8.peak`, `k25dq8.mkpeaks` | the Q8 vs Q4 draft A/B at 16K (28 runs: Q8 rows 7 adaptive, rows 7 adaptive off, rows 8 adaptive; then plain) |
| `s640q8.apibench.txt`, `s640q8.mkpeaks` | the 640K serve with the Q8 draft, 8 rows: API speed, memory |
| `s640.mkpeaks`, `s640.apibench.txt`, `s640.n100k.txt`, `s640.n450k.txt` | the 640K serve: memory, API speed and TTFT, the 100K needle (3/3), the 450K needle request that ended when a node hung (traceback is the client's) |

The quality sets (all three files): 4 WikiText-2 test passages, 2 Python standard-library files, 2 UltraChat
conversations (256 tokens each) and 3 forced-answer texts (128 tokens), the same engine, greedy, teacher-forced.
