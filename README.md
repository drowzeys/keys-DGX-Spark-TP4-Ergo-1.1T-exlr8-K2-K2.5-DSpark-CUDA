# Amazon Ergo 1.1T on four DGX Sparks (TP=4), exlr8 K2 and K2.5 + DSpark, with TensorFold CUDA

Serves Amazon Ergo (1.1T total parameters, 55B active, 64 layers, 256 routed experts plus a shared expert) on
**four NVIDIA DGX Sparks** (GB10, 128 GB each) at tensor parallel 4, from **Kindling AI's exlr8 quantizations**
in [`kindlingai/amazon-ergo-exlr8-k2-k3-k4`](https://huggingface.co/kindlingai/amazon-ergo-exlr8-k2-k3-k4), with
Amazon's DSpark draft [`Amazon-FMR/Ergo-dspark`](https://huggingface.co/Amazon-FMR/Ergo-dspark) for lossless
speculative decoding, behind an OpenAI-compatible API. Two recipes:

| | **K2** | **K2.5** |
|---|---|---|
| Release | main branch @ `ef196f63`, manifest `k2` | `k2.5` branch @ `bea34766` ("exlr8-2p5", Kindling's optimized quant) |
| Codebook | `mul1`, values rounded to FP8 E4M3 | `pmul1x-f16`, exact fp32 values |
| Routed experts | 2 bits | 2 / 2.5 / 3 / 4 bits per layer and projection (up and down both average 2.5) |
| Shared expert | 4 bits | 4 bits |
| Dense side and router | the release's `dense/` (byte-identical to the BF16 model's) | its own `dense/`, retuned after quantization |
| Engine | patches 0001–0003 (engine branch `ergo-exlr8` @ `9fa54788`) | patches 0001–0004 (branch `ergo-exlr8-k25` @ `af7fb44b`) |
| Context | **up to 1M tokens** (measured) | up to **640K** (655,360, measured); 768K does not fit |
| Memory a node | 72.4–72.5 GiB at 16K, 93.4–93.8 at 1M | 88.6–89.5 GiB at 16K, 101.5–102.2 at 640K |
| Perplexity vs Ergo-TFQ-3.00 | +7.5 % (prose +10.7 %) | **+3.8 %** (prose +6.4 %) |

The engine is `tf-ergo-cuda`, a tensor-parallel CUDA engine for Ergo written for
[TensorFold](https://github.com/ashhart/TensorFold). Upstream TensorFold does not have it: this repository carries it
as four patches on a pinned upstream commit (0001–0002 are the
[TFQ-3.00 recipe](https://github.com/drowzeys/keys-DGX-Spark-TP4-Ergo-1.1T-TFQ-3.00-DSpark-CUDA)'s v1.1 engine; 0003 adds
the exlr8 K2 path and long context; 0004 the K2.5 path), scripts that download the release, cut it into four rank
folders, start and stop the four ranks and benchmark them, and the measured results.

**Powered by [Kindling AI](https://huggingface.co/kindlingai)'s exlr8 quantizations and
[TensorFold](https://github.com/ashhart/TensorFold).** The main-branch quant was computed on
[Campfire](https://campfire.kindlingai.dev) by its contributors (keys among them).

## Fastest settings

Both recipes' defaults (`scripts/common.sh`; set by `scripts/serve.sh` and `scripts/bench_gen.sh`) are the fastest
measured DSpark settings: the draft packed as **Q8** instead of Q4, adaptive rows on, confidence 0.5; **8** verify rows
on K2.5 and **7** on K2.

**K2.5:**

```bash
ERGO_SPEC_FMT=q8
ERGO_SPEC_ROWS=8
ERGO_SPEC_ADAPT=1
ERGO_SPEC_CONF=0.5
```

Measured at 16K on four Sparks, the same 8 prompts ([`results/k25/RESULTS-k25-draft.md`](results/k25/RESULTS-k25-draft.md)):
DSpark prose **25.64** tok/s, code **35.13** tok/s (Q4, 7 rows, the v1.0 settings: 24.61 / 33.52). Most of the gain is
the Q8 draft (Q8 with 7 rows: 25.48 / 34.80); 8 rows over 7 adds +0.6 % prose / +0.9 % code in a single run, within
noise. Adaptive rows off was best on code (35.56) but worst on prose (24.73), so it stays on. The Q8 draft takes
+0.35 GiB a rank. Back to v1.0's settings: `ERGO_SPEC_FMT=q4 ERGO_SPEC_ROWS=7` (environment or `cluster.env`).
On the 640K serve, the Q8 draft with 8 rows peaked at 101.92–102.57 GiB a node (Q4: ≤102.2).

**K2:**

```bash
ERGO_SPEC_FMT=q8
ERGO_SPEC_ROWS=7
ERGO_SPEC_ADAPT=1
ERGO_SPEC_CONF=0.5
```

Measured at 16K, the same 8 prompts ([`results/k2/k2q8.sum`](results/k2/k2q8.sum)): DSpark prose **26.1** tok/s, code
**37.3** tok/s with the Q8 draft (Q4: 25.7 / 35.9). This is a cross-day comparison: Q4 is from 2026-12-08, Q8 from
2026-12-10, same harness and prompts. 7 rows was picked from the data: 8 rows gave prose 26.07 / code 37.00 against
7 rows' 26.06 / 37.26 in the same load. Exact (every DSpark hash equals its plain hash, all four ranks agree); plain
decode 20.7–21.2 tok/s; +0.35 GiB a rank (16K peak 72.71–72.79 GiB). Back to v1.0's settings on either recipe:
`ERGO_SPEC_FMT=q4 ERGO_SPEC_ROWS=7`.

**Engine benchmark vs API numbers.** The engine-benchmark rows (`scripts/bench_gen.sh`: 16K load, fixed token-id
prompts, 128 new tokens) and the API rows (`scripts/apibench.py` through the front end: chat template, streaming, 300
tokens, on the long-context serve) are different methods. Compare within one method, not across.

## Measured

Four DGX Sparks (GB10, driver 580.173.02, CUDA 13.0), one 200G QSFP cable each into a 200G switch, RoCE over one
NIC function a Spark, the serve settings below (1,024 prompt rows a call, Q8 dense layers and head, Q4 DSpark draft,
7 draft rows a round, confidence threshold 0.5, cost-aware rows), measured 2026-12-08 (K2) and 2026-12-09 (K2.5); the
K2.5 Q8-draft runs on 2026-12-10 (same settings with `ERGO_SPEC_FMT=q8`, rows 7 and 8).
Greedy decoding; tok/s counted after the first token. In these runs the expert slices were streamed at load from a
USB disk on a fifth machine (`FETCH_HOST`); K2's dense tensors came from Ergo-TFQ-3.00's non-MoE shards (the same
bytes as the release's `dense/`, checked) and K2.5's `dense/` from the same USB disk through a range server. The K2.5
serves ran engine `fa43d1ea`, which only adds a reconnect to that remote dense read (not used by this recipe's local
rank folders, so not in patch 0004; same kernels). Raw files: [`results/`](results).

**TFQ-3.00 vs K2 vs K2.5** (engine rows: `scripts/bench_gen.sh` at 16K, one load, each prompt from position 0, 128
new tokens; API rows: `scripts/apibench.py`, 300 streamed tokens, thinking on, on the long-context serve;
[`results/k25/RESULTS-k25.md`](results/k25/RESULTS-k25.md)):

| | TFQ-3.00 (v1.1 recipe, reference) | **K2** | **K2.5** |
|---|---:|---:|---:|
| Routed bits | 3.0 | 2.0 | 2.5 (mixed 2/2.5/3/4 per projection) |
| Perplexity vs TFQ-3.00, all / prose / code / chat | 2.015 (reference) | +7.5 / +10.7 / +4.8 / +0.9 % | **+3.8 / +6.4 / +1.6 / +0.03 %** |
| Top-1 agreement with TFQ-3.00 | – | 0.898 | **0.923** |
| Plain decode (no draft), 16K | ~18.1 tok/s | **20.7–21.1** tok/s | 19.0–19.6 tok/s |
| DSpark, prose (mean of 5 requests), 16K | 23.2–23.7 tok/s | **26.1** (Q8, 7 rows); Q4: 25.7 ² | **25.64** (Q8, 8 rows); 25.48 (Q8, 7 rows); Q4: 24.6 (22.2–28.5) |
| DSpark, code (mean of 3 requests), 16K | 32.5–32.8 tok/s | **37.3** (Q8, 7 rows); Q4: 35.9 ² | **35.13** (Q8, 8 rows); 34.80 (Q8, 7 rows); Q4: 33.5 (22.3–42.5) |
| DSpark, summarise a 2,048-token document | 30.0–30.6 tok/s | 31.7–31.8 (Q8); Q4: 30.4 | 33.47 (Q8, 7 rows); Q4: 30.0–31.8 |
| API prose / code (a different method, see above) | 22.1–22.4 / 27.8–28.3 tok/s (16K) | **24.3–24.4 / 30.3–30.5** (1M serve, Q4 draft) | 640K serve: Q8 draft, 8 rows 23.72 / 24.80 prose, 30.59 / 30.62 code; Q4 draft 24.21 / 24.68 prose, 28.80 code |
| Time to first token, 2,048 / 16,383 tokens (engine, all levers) | 3.16–3.46 / 26.4–26.9 s | **3.26–3.31 / 26.5–27.4 s** | 4.40 / 37.6 s ¹ |
| API time to first token, 2,009 / 12,929 tokens, cold | 3.52 / 19.2 s | – | 5.31 / 17.88 s |
| API time to first token, 100K-token needle | – | **183.9 s** | 232.0 s |
| Peak MemAvailable drop a node at 16K (limit 105 GiB) | 104.6–104.9 GiB | **Q4 draft 72.4–72.5 GiB**; Q8 72.71–72.79 | Q4 draft 88.6–89.5 GiB; Q8 88.93–89.00 |
| Max context in 105 GiB (measured) | 16K | **1M** (93.4–93.8 GiB) | 640K (101.5–102.2 GiB); 768K over (103.1–104.9 at load) |
| Load time (slices streamed from a USB disk) | ~5 min (local NVMe) | ~25 min | ~42 min |

² K2 Q4 measured 2026-12-08, Q8 2026-12-10: a cross-day comparison, same harness and prompts.
¹ One run each with every lever on ([`results/k25/k25a.sum`](results/k25/k25a.sum), runs 2 and 4); the levers-off
runs took 5.58 s and 43.0 s. K2.5's prompts are about 35 % slower than K2's; not investigated yet.

- **Every lever is hash-exact on K2.5** (and on K2): all off, all on, and each of `ERGO_SHARED_PIECES=4`, `ERGO_PP`,
  `ERGO_WIRE_BF16`, `ERGO_FA2` and `ERGO_ATTN_LONG` alone give the same 128-step residual hash (2k and 16k prompts),
  and all four ranks agree. DSpark is lossless: the same tokens as plain greedy decoding, for every prompt.
- K2 is faster than TFQ-3.00 at decode (fewer bytes a token) and needs 32 GiB less a node; K2.5 has 25 % more expert
  bytes than K2 (79.83 vs 64.08 GiB a rank).

**K2 at long context** ([`results/k2/RESULTS-k2-1m.md`](results/k2/RESULTS-k2-1m.md)): needle-in-a-haystack prompts
(Python standard-library sources, three codes at 10 / 50 / 90 % depth, `scripts/needle.py`):

| Context of the load | Peak drop a node | Short prompts | Needle | Time to first token | Decode at that length |
|---|---|---|---|---|---|
| 128K | 74.7–74.7 GiB (77.7 on rank 0 under a profiler) | same hashes as 16K | 100K tokens: 3/3 | 193–195 s | plain 13.5, DSpark 16.7–19.2 tok/s |
| 512K | 82.8–82.9 GiB | same hashes as 16K | 100K: 3/3; **450K: 3/3** | 100K 193–195 s; **450K 1,402.5 s** | 100K plain 15.6–15.7, DSpark 18.5 tok/s |
| **1M** | 93.4–93.8 GiB | same hashes as 16K | 100K: 3/3 | 181.3 s (`ERGO_FA2`) | plain 16.0, DSpark 18.4 tok/s |

**K2 through the API at 1M context** (`scripts/serve.sh`, `scripts/apibench.py`, 300 streamed tokens, thinking on):
prose **24.3** tok/s, code **30.3–30.5** tok/s, time to first token 0.29–0.97 s for short prompts. A 99,603-token
needle request: time to first token 183.9 s, then 21.4 tok/s, 3/3 codes
([`results/k2/s1m.api.jsonl`](results/k2/s1m.api.jsonl)). **Not measured:** a 900K-token request (rank 3's node hung
31 minutes into that prefill, at 93.5 GiB, under the 104.8 GiB guard; its log has no panic, GPU error or OOM, and it
came back after a power cycle). Time to first token near 1M is estimated at about 70–85 minutes (a fit to the 100K
and 450K runs).

**K2.5 at long context** ([`results/k25/RESULTS-k25.md`](results/k25/RESULTS-k25.md)):

- **768K (786,432) does not fit.** Right after the load, before any prompt, the memory drop was 103.1–104.9 GiB a
  node (96.97 GiB of device buffers a rank) and the 104.8 GiB guard stopped the ranks.
- **640K (655,360) fits:** 101.5–101.8 GiB a node after the load, at most 102.2 GiB after the 100K needle. This is the
  K2.5 long-context preset (`ERGO_CONTEXT=655360`).
- API on the 640K serve: prose 24.2–24.7 tok/s, code 28.7–28.8 tok/s; cold time to first token 5.31 s (2,009
  tokens) and 17.88 s (12,929 tokens) ([`results/k25/s640.apibench.txt`](results/k25/s640.apibench.txt)).
- 100K-token needle (99,573 tokens): time to first token 232 s, then 19.4 tok/s, 3/3 codes
  ([`results/k25/s640.n100k.txt`](results/k25/s640.n100k.txt)).
- **450K needle: not measured.** A node hang during long prefill, under investigation: one node dropped off the
  network about 15 minutes into the 450K prefill (its last memory reading 101.8 GiB, not memory), and the ranks
  stopped by fail-fast. The same kind of hang ended K2's 900K request.
- Load time about 42 minutes (slices and `dense/` streamed from a USB disk).

**Quality** (teacher-forced on real text with the same engine: 4 WikiText-2 passages, 2 Python standard-library
files, 2 UltraChat conversations, 256 tokens each; 3 forced answers of 128 tokens;
[`k2/quality_tfq3_vs_exlr8k2.txt`](results/k2/quality_tfq3_vs_exlr8k2.txt),
[`k25/quality_tfq3_vs_k25.txt`](results/k25/quality_tfq3_vs_k25.txt)):

| Perplexity | TFQ-3.00 | K2 | K2.5 |
|---|---:|---:|---:|
| Prose | 2.379 | 2.633 (+10.7 %) | 2.531 (+6.4 %) |
| Code | 1.163 | 1.218 (+4.8 %) | 1.181 (+1.6 %) |
| Chat | 3.455 | 3.487 (+0.9 %) | 3.456 (+0.0 %) |
| All | 2.015 | 2.165 (+7.5 %) | **2.091 (+3.8 %)** |
| Top-1 agreement with TFQ-3.00 / KL(TFQ-3.00 ‖ x) | – | 0.898 / 0.162 | **0.923 / 0.113** |

So: **K2** is the long-context and lowest-memory choice (1M measured); **K2.5** is closer to TFQ-3.00 in quality,
needs 16 GiB more a node, has slower prompts and reaches 640K; **TFQ-3.00** (the sister recipe) is still the most
accurate, at 16K.

**About the higher community numbers.** The 140.9 tok/s code, 55.6 tok/s plain and 88.6 tok/s overnight figures for
Ergo K2.5 published at [nates.build/ergo-1t](https://nates.build/ergo-1t) (thanks to its author) come from a single
workstation with **4x RTX PRO 6000 Blackwell Max-Q** GPUs running Tessera v0.6.3, with the same exlr8 k2.5 weights
and Kindling's 1.70 GiB K4 DSpark drafter. That is not a DGX Spark result; no DGX Spark result of 38 tok/s prose or
50 tok/s decode is known to us. Measured here on four Sparks, K2.5: DSpark prose 25.64 tok/s, code 35.13 (Q8 draft,
8 rows; best request 45.2), plain 19.3–19.9; K2: prose 26.1, code 37.3 (Q8 draft, 7 rows; best request 43.3). Our cost fit of this
engine on the Sparks (draft 8.9 ms + verify 34.7 ms + 13.5 ms a verified row) puts 50 tok/s out of reach of the
current DSpark draft here ([`docs/K25-FORMAT.md`](docs/K25-FORMAT.md) §4, estimate).

**Kindling's K4 drafter.** The 1.70 GiB "K4" drafter in the release (the one nates.build used) is the same network as
`Amazon-FMR/Ergo-dspark` (byte-identical config and tensor set), stored as ~4.5-bit exlr8 trellis. This engine does
not load that file; it packs the same draft as Q4, Q8 or bf16 (`ERGO_SPEC_FMT`). Q8 is at least as close to bf16 as
the K4 trellis, so the Q8 numbers above bound what the K4 drafter can do here: acceptance rises with Q8 (2k summary
3.26–3.43 → 3.74 tokens a round) with the same ~10 ms draft time, and every DSpark hash equals its plain hash on all
four ranks. bf16 was not run: offline it is within 1–3 % of Q4's acceptance and costs +1.2 GiB a rank.

## What you need

- **Four DGX Sparks** (GB10, 128 GB unified memory), DGX OS / Ubuntu 24.04, NVIDIA driver R580 or newer, and on the
  machine that builds: Zig 0.17.0, CUDA 13 (nvcc) and git. **There is no prebuilt binary in this release**:
  `scripts/build.sh` builds it (on a Spark, while no model is loaded there).
- **A 200G switch** with the four Sparks on it (one QSFP cable each) and RoCE working between them; the four fabric
  addresses on one subnet. The ranks use one NIC function (one RoCE device) a Spark.
- **Disk, a Spark:** K2 about 102 GiB (64.1 GiB of expert slices + 31.8 GiB `dense/` + 6.0 GiB draft); K2.5 about
  118 GiB (79.8 + 31.8 + 6.0).
- **Disk on the controller (staging):** K2 about 290 GiB of downloads (k2 experts 253 GiB, index 0.9 GiB, `dense/`
  31.8 GiB, shared K4 tensors 4 GiB, fetched by HTTP range) + 256 GiB of slices; K2.5 about 351 GiB + 320 GiB. The
  downloads can be deleted after slicing, the slices after placing.
- **Memory:** a loaded rank takes 72–94 GiB (K2, by context) or 89–102 GiB (K2.5, 16K to 640K) of a Spark; keep other programs
  and big copies off the Sparks while the model is loaded.
- **A controller** that reaches the Sparks by ssh without a password (one of the Sparks works, and it is the natural
  place to build, download and slice), with bash, curl, rsync and python3 (+ `python3-venv`). `ulimit -l unlimited`
  must be allowed for the login on the Sparks (`/etc/security/limits.d`: memlock unlimited).

## Steps

```bash
git clone https://github.com/drowzeys/keys-DGX-Spark-TP4-Ergo-1.1T-exlr8-K2-K2.5-DSpark-CUDA
cd keys-DGX-Spark-TP4-Ergo-1.1T-exlr8-K2-K2.5-DSpark-CUDA
cp cluster.env.example cluster.env      # edit: CKPT (k2 or k25), RANK_HOSTS, the RoCE device/interface, STAGE_DIR
scripts/memguard.sh &                   # optional but recommended: the 104.8 GiB guard (see Known issues)
./oneshot.sh                            # = the five scripts below
```

1. **Build** (`scripts/build.sh`): clones TensorFold, checks out `038b7a6a96ec5ed8de0964ee78aeec52b1c858b0`, applies
   patches 0001–0003 (`CKPT=k2`) or 0001–0004 (`CKPT=k25`) and runs `zig build tf-ergo-cuda -Doptimize=ReleaseFast
   -Dsm=121`; the binary is `bin/tf-ergo-cuda-k2` or `bin/tf-ergo-cuda-k25`. The two recipes need their own build.
2. **Install** (`scripts/install.sh`): NCCL 2.30.4 (from NVIDIA's `nvidia-nccl-cu13` wheel on PyPI, checked against
   its sha256), a random rank key (`rank.key`, mode 600; the ranks prove it to each other when they connect), the
   engine, the front end, the scripts and a Python venv (`huggingface_hub jinja2 tokenizers`) under `ERGO_HOME` on
   every Spark.
3. **Stage** (`scripts/stage.sh`, on the controller): downloads the pinned release revision into `STAGE_DIR` (for
   K2 only the files it uses, plus the shared expert's K4 tensors by HTTP range, `scripts/fetch_k4shared.py`), then
   `tf-ergo-cuda x8slice RELEASE SHARED OUT 4 1 63 MANIFEST` cuts every rank's slice of every layer
   (`moe_LNN.x8s`: a rank holds whole 128-row blocks of every expert). Every routed and shared half is checked
   against the release index's xxh64 as it is read; each rank part's xxh64 goes into the slice and is checked again
   at load. The k2.5 branch has no `tokenizer.json`, so it comes from the main branch (same tokenizer).
4. **Place** (`scripts/place_ranks.sh`): rsyncs each rank's folder to its Spark (`RANK_DIR`: the small files,
   `dense/`, `ergo_tp_slice` and its 63 slices), then downloads the DSpark draft on every Spark at once
   (`scripts/fetch_draft.py`: checked against its SHA256SUMS). With `FETCH_HOST` set the slices stay on the
   controller and the ranks stream them at load (`ERGO_X8_FETCH`), as in the measured runs.
5. **Serve** (`scripts/serve.sh start|stop|status|log`): starts one rank a Spark (rank 0 first), waits for the load
   (25 min for K2 and 41 min for K2.5 with streamed slices; up to an hour is waited for), then the front end on rank 0's
   node: `http://RANK0:8401/v1`.

```bash
curl http://RANK0:8401/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "ergo", "temperature": 0, "max_tokens": 300, "stream": true,
  "messages": [{"role": "user", "content": "Explain how a lighthouse lens works."}]}'
```

The front end (`scripts/ergo_openai_pc.py`) serves `/v1/chat/completions` (streamed or whole), `/v1/completions`,
`/v1/models` and `/health`; it renders the checkpoint's chat template, returns the model's thinking as
`reasoning_content` (`"enable_thinking": false` or `chat_template_kwargs` turn it off), and with `ERGO_API_KEY` set
asks for `Authorization: Bearer <key>`. One request runs at a time; others wait. The ranks keep an exact prompt
cache of the last conversation (as in the TFQ-3.00 recipe v1.1): `"cache_prompt": false` starts a request cold,
`usage.prompt_tokens_details.cached_tokens` says how many prompt positions came from it.

6. **Check and benchmark:** `scripts/smoke.sh http://RANK0:8401/v1` (three short benign requests),
   `python3 scripts/apibench.py http://RANK0:8401/v1 --ttft` (the API numbers). With the server stopped,
   `ERGO_CONTEXT=16384 scripts/bench_gen.sh TAG prose_chat.ids,code_chat.ids,p2k_text.ids,p16k_text.ids` (the engine
   table; `PLAIN=1` without the draft; the 8-prompt set is in its header) writes `runs/TAG.sum`. Long context:
   `python3 scripts/needle.py RANK0_DIR n100k.ids 100000` writes a needle prompt (`.ids`, `.txt`, `.json`), and
   `python3 scripts/apineedle.py http://RANK0:8401/v1 n100k.txt n100k.json` sends it and checks the three codes.

## Settings

`scripts/common.sh` holds the engine settings every rank gets; they are the measured configuration, the same for K2
and K2.5:

- Split-expert layout (`ERGO_SPLIT=1`): every rank holds a quarter of every routed expert (whole 128-row blocks of
  up, whole 128-output blocks of down), so the ranks are balanced whatever the router picks. `ERGO_X8=1` reads the
  exlr8 slices. The expert decode is the TFQ5-schedule float-activation path with the exlr8 tile decode
  (`ERGO_TFQ5_MMA`, `ERGO_MMA_LDSM`, `ERGO_MMA_PF`; K2: `mul1` byte sum into a 1,021-entry table; K2.5: `pmul1x`
  pair state, LUT-free `dp4a`), the kernel picked per projection by codebook and width.
- Dense layers, attention and the output head packed to Q8 at load (`ERGO_FMT=q8 ERGO_HEAD_FMT=q8`), split over the
  ranks.
- Prompts (all exact): 1,024 rows a call (`ERGO_CHUNK`), attention/boundaries/routers as two halves of rows so one
  half's exchange runs under the other's compute (`ERGO_PP`), rounded exchange sums as bf16 (`ERGO_WIRE_BF16`), the
  shared expert's sum in 4 pieces (`ERGO_SHARED_PIECES=4`), flash-style prompt attention (`ERGO_ATTN_FA`) in its FA2
  variant (`ERGO_FA2`: V by cp.async, widened in registers; same bits).
- Decode: one CUDA graph a step (`ERGO_GRAPH`), shared expert on a second stream, embedding rows read by their owning
  rank, programmatic dependent launch (`ERGO_PDL`), the attention sum inside the next norm (`ERGO_FUSE_NORM`).
- Long context (`ERGO_ATTN_LONG=1024`): decode and verify attention of the global layers in key ranges of 1,024
  once a row has more than 16 × 1,024 keys (one block a key/value head and range for its 8 query heads), merged over
  the row's own ranges only; below that the same bits as the 16-way split kernel.
- DSpark (`ERGO_SPEC=<draft dir>`; K2: `ERGO_SPEC_FMT=q8 ERGO_SPEC_ROWS=7`; K2.5: `ERGO_SPEC_FMT=q8
  ERGO_SPEC_ROWS=8`; both `ERGO_SPEC_CONF=0.5 ERGO_SPEC_ADAPT=1`): the draft is split over the ranks like the target; verify rows chosen by expected accepted
  tokens over a measured cost table. Only greedy requests (temperature 0) are drafted.
- `ERGO_CONTEXT`: the prompt plus the reply; default 1,048,576 for K2 and 655,360 for K2.5 (`cluster.env`; the 16K
  engine numbers were measured with `ERGO_CONTEXT=16384`).
- `ERGO_MEM_FLOOR_GIB=8`: a rank ends itself if its node's MemAvailable falls under 8 GiB.

## Known issues

- **Memory limit.** Keep a node's use under 105 GiB: run `scripts/memguard.sh` (ends the ranks on all four Sparks if
  any node's MemAvailable drop passes 104.8 GiB; it never fired in the K2 and K2.5 runs here, it did end a K3 run at
  1,024 prompt rows) and keep other GPU programs, big file copies and anything that fills the page cache off the
  Sparks while the model is loaded.
- **K2.5 tops out at 640K**: 768K's load alone reached 103.1–104.9 GiB a node. At 640K the margin is ~3 GiB.
- **A node hang during long prefill, under investigation**: a node dropped off the network twice during very long
  prefills (K2 900K at 93.5 GiB, K2.5 450K at 101.8 GiB; no panic, GPU error or OOM in its log). So K2's 900K/1M-scale
  needle and K2.5's 450K needle are not measured. 100K needles passed on both; K2's 450K passed at a 512K load.
- **Prompts are slow at long context**: 100K tokens take about 3 minutes (K2) or 4 minutes (K2.5), 450K about 23
  minutes (K2).
- **No prebuilt binary**; build with `scripts/build.sh` (one per recipe).
- Load times above are with slices streamed from a USB disk; from local NVMe they were not measured.
- One request at a time; the prompt cache holds one conversation.
- **Dual-rail RoCE did not help on our switch** (see the TFQ-3.00 recipe); use one NIC function a Spark.

## Credits

- **Kindling AI** ([huggingface.co/kindlingai](https://huggingface.co/kindlingai)): the exlr8 format, the manifests,
  the K2 (main branch) and K2.5 (`k2.5` branch, "the optimized quant", with its retuned dense side and router)
  quantizations this recipe runs, and the exllamav3-derived reference loader; and **the Campfire contributors**
  ([campfire.kindlingai.dev](https://campfire.kindlingai.dev)), keys among them, who computed the main-branch quant.
- **Tessera** ([github.com/kindlingai/tessera](https://github.com/kindlingai/tessera), MIT, Matt Mastracci): the
  side-vector assembly and the `pmul1x-f16` pair-state decode follow its `experts.rs`, `trellis_elem.h`
  (`scalar_elem`) and `trellis.h`; our tile decode was checked bit for bit against Tessera's own `scalar_elem`. Also
  the ideas behind `ERGO_PDL`, `ERGO_FUSE_NORM` and `ERGO_SPEC_ADAPT`. No Tessera code is included.
- **ExLlamaV3** ([github.com/turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3), MIT, turboderp):
  the trellis codebook, bit order, tile placement and rotation lineage of exlr8.
- **TensorFold** by Ash Hart ([github.com/ashhart/TensorFold](https://github.com/ashhart/TensorFold)): the engine
  framework, the RoCE/NCCL tensor-parallel transports, the Ergo and TFQ5 kernels the expert kernels start from, its
  own exlr8 codec; and **TFQ** ([github.com/ashhart/TFQ](https://github.com/ashhart/TFQ)): the
  [`Ergo-TFQ-3.00`](https://huggingface.co/TensorFold/Ergo-TFQ-3.00) quantization used as the quality and speed
  reference.
- **Amazon** for Ergo ([`Amazon-FMR/Ergo-bf16`](https://huggingface.co/Amazon-FMR/Ergo-bf16)) and the Ergo DSpark
  draft ([`Amazon-FMR/Ergo-dspark`](https://huggingface.co/Amazon-FMR/Ergo-dspark)), released under the Amazon Ergo
  Open-Weights License, and the DSpark speculative decoding method.
- **vLLM** ([github.com/vllm-project/vllm](https://github.com/vllm-project/vllm), Apache-2.0): the DSpark draft's model
  math and drafting procedure follow its `qwen3_dflash.py`, `qwen3_dspark.py` and DSpark speculator (no vLLM code is
  included or run).
- **NVIDIA**: CUDA, NCCL (BSD-3-Clause, downloaded at install), the DGX Spark.
- The prompt cache follows **TensorFold's prompt cache** and the sliding-window snapshots of the sister Kimi K3.1 Pro
  Mac TP=2 DSpark recipe; the model split and load-time Q8/Q4 packing come from the sister Mac recipe,
  [keys-Mac-M5U-512GB-256GB-TP2-Ergo-Dspark-MXFP4](https://github.com/drowzeys/keys-Mac-M5U-512GB-256GB-TP2-Ergo-Dspark-MXFP4).
- [Zig](https://ziglang.org), Hugging Face [`huggingface_hub`](https://github.com/huggingface/huggingface_hub) and
  [`tokenizers`](https://github.com/huggingface/tokenizers) (Apache-2.0), [Jinja2](https://github.com/pallets/jinja)
  (BSD-3-Clause).

## Changelog

- **v1.0.3** (2026-12-10): K2 defaults to the Q8 draft, 7 rows (16K: prose 25.7 → 26.1, code 35.9 → 37.3 tok/s,
  cross-day; exact; +0.35 GiB a rank); K2.5 640K serve with the Q8 draft measured (API prose 23.72 / 24.80, code
  30.59 / 30.62 tok/s; peaks 101.92–102.57 GiB); note that engine-benchmark and API numbers are different methods.
- **v1.0.2** (2026-12-10): K2.5 defaults to the fastest measured draft settings (Q8 draft, 8 rows, adaptive on,
  conf 0.5): DSpark prose 24.61 → 25.64, code 33.52 → 35.13 tok/s at 16K, exact, +0.35 GiB a rank; Q8 results and
  the Kindling K4 drafter note; `ERGO_SPEC_*` overridable from the environment or `cluster.env`. Same patches.
- **v1.0.1** (2026-12-10): final K2.5 results: 768K does not fit, 640K measured (memory, API speed and TTFT, 100K
  needle), the K2.5 preset is now 655,360; the full TFQ-3.00 / K2 / K2.5 table; corrected the community-number note
  (those figures are from a 4x RTX PRO 6000 workstation, [nates.build/ergo-1t](https://nates.build/ergo-1t)).
- **v1.0** (2026-12-09): K2 (patches 0001–0003 = engine `ergo-exlr8` @ `9fa54788`, code only) with all TFQ-3.00
  levers ported, long-context decode attention and FA2, measured to 1M; K2.5 (patches 0001–0004 = `ergo-exlr8-k25`
  @ `af7fb44b`, code only), measured at 16K. Patch comments differ from those commits only where lab hostnames and
  paths were generalised.

## Licenses

The patches are TensorFold derivatives under the Apache License 2.0: [`LICENSE`](LICENSE), [`NOTICE`](NOTICE),
TensorFold's [`NOTICE-TensorFold`](NOTICE-TensorFold) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). The
scripts are under the same license. No model weights are distributed here: Ergo, its exlr8 quantizations and
Ergo-dspark are under the [Amazon Ergo Open-Weights License](https://huggingface.co/Amazon-FMR/Ergo-bf16/blob/main/LICENSE.md),
including its Acceptable Use Policy (the exlr8 format and manifests: CC BY 4.0, Kindling AI), and are downloaded from
Hugging Face by the scripts.

This repository is an independent recipe, not affiliated with or endorsed by Amazon, Kindling AI, the TensorFold
project, the vLLM project or NVIDIA.
