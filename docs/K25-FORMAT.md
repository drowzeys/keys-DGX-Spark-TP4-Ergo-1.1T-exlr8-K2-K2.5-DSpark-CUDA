# Ergo exlr8 K2.5 (`exlr8-2p5`, codebook `pmul1x-f16`): format notes for the TensorFold engine

> Copied from the engine branch (ergo-exlr8-k25 at af7fb44b, `tools/ergo-exlr8/K25-FORMAT.md`), paths generalised.
> The check logs (`runs/k25/...`) and the Python/shell check tools it names (`k25_*.py`, `k25_tess_check.sh`,
> `dflash_tree_sim.py`) are lab files and are not part of this repository; the engine code is in `patches/0004`.

Source: the `k2.5` branch of kindlingai/amazon-ergo-exlr8-k2-k3-k4 (Kindling AI), downloaded 2026-12-09 to
`/data/amazon-ergo-exlr8-k2.5` (353 GiB). Kindling calls it "the optimized quant". The decode rules
follow Tessera (kindlingai/tessera, MIT): `engine/rules/device/include/tessera/trellis_elem.h` `scalar_elem`
(sha256 7276d815…), `trellis.h` (`pmul1x_sums`, `map_word_pair`, `tile_ptr_k2`; sha256 6bcfd382…), at commit
3da8063b (2026-12-09). The tile and codebook lineage is exllamav3 (turboderp, MIT). The main branch's `mul1` format
is described in `zig/src/families/ergo/exlr8.zig`. Unless marked "est.", everything below was read from the files or
checked by the tools named.

## 1. What differs from the main branch (`mul1`, K2/K3/K4)

| | main branch (`exlr8-v2`, `mul1`) | k2.5 branch (`exlr8-v4`, `pmul1x-f16`) |
|---|---|---|
| index meta `codebook` | `mul1 0x83DCD12D, every value rounded to E4M3…` | `pmul1x-f16` |
| trellis meta `codebook` | mul1 | `pmul1x-f16 (0x13755EC1, 0xF8D9B559, (S-510)*fp16(0x1EEE))` |
| state | 16 bits per **value**, K bits per step | 20 bits per **pair of values**, 2K bits per step |
| widths | K = 2, 3, 4 | K = 2, 2.5, 3, 4 (written as half-bits K2 = 4, 5, 6, 8). Tessera also has 1.5 and 4.5. |
| value | E4M3(fp16((1024+s)·fp16(0x1EEE) + fp16(0xC931))), s = byte sum of state·0x83DCD12D | (S − 510)·1774/2^18, exact in fp32, **no E4M3 rounding** |
| widths in one layer | one K for all routed halves | up and down can each have their own K (per layer, same for all 256 experts) |
| shared expert | in each width's file (`shared.kK.*`) | K4 only, inside the layer's `.k4.safetensors` (`shared.trellis.{up,down}.pmul1x-f16`) |
| intermediate channel order | (reference) | **permuted per expert** relative to main (up's out channels and down's in channels are permuted the same way; the expert's function is unchanged) |
| dense/ | exlr8-v2 dense | see §6 |

### Codebook math (`pmul1x-f16`)
- **State.** A tile has 16×16 = 256 values, stored as 128 pairs. The tile's bits form a circular stream of
  ring = 256·K = 128·K2 bits: 8·K little-endian u32 words, read MSB first. Pair q (0..127) uses the 20 stream bits
  that **end** at bit K2·(q+1). Its window starts at `(K2·(q+1) + ring − 20) mod ring`.
- **Sums.** Take `x1 = state·0x13755EC1` and `x2 = state·0xF8D9B559` (mod 2^32). Then
  - `S_even = x1.b0 + x1.b1 + x2.b2 + x2.b3`
  - `S_odd = x1.b2 + x1.b3 + x2.b0 + x2.b1`

  Each sum lies in 0..1020; the measured range over all 2^20 states is 0..1012, with 988 distinct values and a mean of 510.0.
- **Placement.** Value j = 2q takes `S_even` and j = 2q+1 takes `S_odd`. Value j of the tile sits at the same
  (row, col) as in mul1: lane l = j/8, i = j%8, row = 2(l mod 4) + (i&1) + 8((i>>1)&1), col = l/4 + 8(i>>2). Row is
  the projection's input side.
- **Weight.** `(S − 510) · fp16(0x1EEE)`, where fp16(0x1EEE) = 1774/2^18 = Tessera's `MUL1_SCALE`. `S − 510` fits in
  an fp16 integer (|·| ≤ 510), and the product is exact in fp32 (9 + 11 bits). Tessera decodes it the same way:
  `scalar_elem` returns `float(int(s) − 510) * MUL1_SCALE`, and the GPU path does `dp4a` → fp16 `1024 + S`, subtracts
  `0x65FE` (1534), and multiplies by `book_scale = MUL1_SCALE` after the MMA.
  - **Tessera's sm_120+ path differs.** On sm_120+ (GB10 included), Tessera's MXFP8 prefill path (`blk_mma_mx8`)
    rounds (S − 510)/2 to E4M3. That is lossy: |·| ≤ 255 does not fit E4M3's 3 mantissa bits. Our engine follows the
    exact scalar definition instead.
- **Mul1 comparison.** mul1 at the same state ≈ (s − 510.28)·MUL1_SCALE, then E4M3. So the two codebooks share the
  same scale, but pmul1x keeps all 9+ bits of S.

### Rounding
- **pmul1x-f16:** none. Every weight is an exact fp32 number. The only roundings come from the activations and the
  accumulation.
- **Our kernels:**
  - **Decode GEMV and verify group:** weights in fp32, `fsc · MUL1_SCALE` exact in fp32 (11-bit fp16 scale × 11-bit
    constant).
  - **Tensor-core prompt kernel:** weights as fp16 integers S − 510 (exact), products with the fp16 activations exact,
    sums in fp32.

### Tensor names (index file `exlr8-layer-LLL.index.safetensors`, one per MoE layer L1..L63)
- `signs.in`, `signs.out` (I8 [8192]): the layer's hidden-side signs. They are byte-identical to main for L1 and L2.
- `<tag>.index` (I64 [256, 2, 32, 2]): (absolute file offset, bytes) of each (expert, projection 0=up/1=down, half).
  - `<tag>` is `k2`, `k2p5`, `k3` or `k4`.
  - A tag's table holds zeros for a projection that doesn't use that width. Example from L2: `k2p5.index[e, 1] = 0`
    and `k3.index[e, 0] = 0`.
- `<tag>.checksum` (U64 [256, 2, 32]): xxh64 (seed 0) of the half's trellis bytes, then its 128 intermediate-side fp16
  values, then the projection's 64 hidden-side fp16 block scales (as main).
- Up side vectors, present only under the up width's tag: `<tag>.up.su_block` (F16 [256, 64]), `<tag>.up.svh`
  (F16 [256, 4096]).
- Down side vectors, present only under the down width's tag: `<tag>.down.suh` (F16 [256, 4096]),
  `<tag>.down.sv_block` (F16 [256, 64]).
- Shared expert:
  - `shared.k4.index` (I64 [1, 2, 64, 2], absolute offsets into the `.k4` file)
  - `shared.k4.checksum`
  - `shared.k4.up.su_block`, `shared.k4.up.svh` [1, 8192]
  - `shared.k4.down.suh` [1, 8192], `shared.k4.down.sv_block`
- `__pad.N` (U8): alignment padding. Tessera skips these (#2438).
- Index meta:
  - `widths` (e.g. "2.5,3.0") and `trellis_files`
  - `gate_up_order` grouped, `down_order` item128, `pad_halves` false (all as main)
  - `shared_widths` 4

### Trellis files (`exlr8-layer-LLL.<tag>.safetensors`, 64 KiB header)
- One tensor per file per projection: `trellis.up.pmul1x-f16` or `trellis.down.pmul1x-f16` (U8). The `.k4` file
  holds `shared.trellis.down.pmul1x-f16` then `shared.trellis.up.pmul1x-f16`, plus a routed down at K4 in L1 and L3.
- Meta `k` gives the width (e.g. "2.5").
- A half is 128 intermediate channels against 8192 hidden: 512·8 tiles of 16·K2 bytes. That is 327,680 B at K2.5,
  262,144 at K2, 393,216 at K3 and 524,288 at K4.
- Tile order inside a half (unchanged from main):
  - up halves are out-major: tile (k16, c) at 8·k16 + c, half = (8192 in, 128 out)
  - down halves are in-major: tile (b, r, c) at 64·b + 8·r + c, half = (128 in, 8192 out)

### Side vectors and Hadamard (unchanged from main)
- **Reconstruction.** W[in][out] = su[in] · (Hb T Hb)[in][out] · sv[out] / 128. Hb is the block-diagonal 128-point
  Sylvester transform, unnormalised.
- **Up.** su = signs.in × repeat(su_block, 128) and sv = svh.
- **Down.** su = suh and sv = signs.out × repeat(sv_block, 128).
- **Per-expert permutation.** The intermediate-side vectors (svh, suh) carry their own signs and scales, and the
  channel order differs from main by a per-expert permutation.
- **Checks (k25_xcheck.py).** A k2.5 expert matches main's K3 decode of the same expert as a function,
  y = relu(x·W_up)²·W_down:
  - cos 0.961-0.984 and rel. err 0.18-0.28 on random x, for L1 e3/e4 (up K2/down K4), L2 e7/e8 (K2.5/K3) and
    L6 e100 (K2/K2.5)
  - the controls, against another expert, give cos 0.04-0.14
  - an element-wise comparison of W gives cos ~0.01-0.13: this is the channel permutation

### Per-layer widths (manifest `exlr8-manifest-exlr8-2p5.json`)
- **Format and source.** `exlr8-v4-manifest`, `requires.trellis` = k2/k2p5/k3/k4 pmul1x-f16, `mixing` none, source
  Ergo-bf16@f47e685e.
- **up widths.** 2 bits in 8 layers, 2.5 in 47 and 3 in 8.
- **down widths.** 2 bits in 23 layers, 2.5 in 21, 3 in 17 and 4 in 2 (L1 and L3).
- **Means.** Both up and down average exactly 2.5.
- **Shared.** K4 up and down on every layer.
- **All 63 layers:**

  ```
  L1 2/4 L2 2.5/3 L3 2.5/4 L4 2.5/3 L5 2.5/3 L6 2/2.5 L7 2.5/3 L8 2/3 L9 2/3
  L10 2/2.5 L11 2.5/2.5 L12 2/3 L13 2/3 L14 2/2.5 L15 2.5/3 L16 2.5/3 L17 2.5/3 L18 2.5/3
  L19 3/3 L20 2.5/3 L21 2.5/3 L22 2.5/3 L23 3/3 L24 3/2.5 L25 3/2.5 L26 3/2.5 L27 3/2.5
  L28 3/2.5 L29 3/2.5 L30 2.5/2.5 L31 2.5/2.5 L32 2.5/2.5 L33 2.5/2.5 L34 2.5/2.5 L35 2.5/2.5 L36 2.5/2.5
  L37 2.5/2.5 L38 2.5/2.5 L39 2.5/2.5 L40 2.5/2.5 L41 2.5/2 L42 2.5/2 L43 2.5/2 L44 2.5/2 L45 2.5/2
  L46 2.5/2 L47 2.5/2 L48 2.5/2 L49 2.5/2 L50 2.5/2 L51 2.5/2 L52 2.5/2 L53 2.5/2 L54 2.5/2
  L55 2.5/2 L56 2.5/2 L57 2.5/2 L58 2.5/2 L59 2.5/2 L60 2.5/2 L61 2.5/2 L62 2.5/2 L63 2.5/2
  ```

  (up/down bits.) The slicer (`tf-ergo-cuda x8slice SRC SRC OUT 4 1 63 exlr8-2p5`) takes each layer's widths from
  the manifest and checks every index entry's length and xxh64 against them.

## 1b. The dense tensors are not the main branch's (post-quantisation tuned)
`k25_densecmp.py` compares per-(file, tensor) sha256 of the data, k2.5 `dense/` against main `dense/`: 832 of 897
tensors differ. Sampled differences (rel. L2 of the difference / main):
- norms and scales ~1e-4 (attention_norm, q_norm, post_ffn_residual.scale, expert_output_norm.scale; final norm
  4e-5), but L40 ffn_norm 8.3e-2;
- attention.wo L1 1.1e-3 (71 % of values bit-equal);
- router gate_kernel L1 0.37, L40 0.19 (corr 0.93 / 0.98); router_bias L1 unchanged.

The "optimized quant" retuned the dense side and the router around its own experts. The engine must load the k2.5
release's own `dense/` (31.78 GiB; the engine's Store reads the release layout `dense/exlr8-vocab` +
`dense/exlr8-dense-LLL` directly), not the TFQ-3.00 non-MoE files that K2/K3 used (those equal main's dense only).

## 2. Engine plan (TP4 split experts, 128-row split as K2)
- **Rank split.** A rank's part of an expert is whole 128-row blocks, as K2: up = its 8 of 32 halves, down = its 16 of
  64 128-output blocks from every half. At K2 = 5 a 128×128 block is 64 tiles × 80 B = 5,120 B (8·K2·128 B in
  general), so the split cuts cleanly at any width.
- **Slices.** Slice files are `.x8s` v2. They add a codebook field (3 = pmul1x-f16) and separate half-bit widths for
  up, down and shared; the device layout is unchanged.
- **Kernels.** The kernels are the K2/K3 TFQ5-schedule kernels with a pair-state decode, one template per half-bit
  width (4, 5, 6, 8), picked per projection.

## 2b. Exactness evidence (branch ergo-exlr8-k25, binary k25-a2b81069; logs in runs/k25/)
- **Tile decode vs Tessera.** `k25_tess_check.sh` + `k25_tiles.py`, run on two Sparks, CPU only:
  - The python decoder equals Tessera's own `scalar_elem` on 896 tiles (229,376 values, fp32 bit-equal, 0 tiles
    differ). The tiles cover real routed tiles at K = 2, 2.5, 3, 4 (up and down), shared K4, and random tiles at
    K = 1.5..4.5.
  - The harness's half-bit form agrees with `scalar_elem` itself at every even width (147,456 values).
- **Host (Zig) decode vs the python reference.** L2 e0 h0 up and down: fp32-identical on every element.
- **Layout and side vectors.** `x8test`, CPU, L1/L2/L6/L19, experts 0/137/255:
  - the device-layout fp64 matvec equals the halves-as-stored W: up rel ≤ 3.1e-15, down ≤ 1.4e-15
  - the 2- and 4-rank parts are the whole part's row blocks
  - shared rank 2 of 4 equals the whole shared expert
  - 0 failed
- **Function vs main.** k25_xcheck.py: see §1.
- **GPU single-node check.** `tf-ergo-cuda check`, .2, layers 0-3 (L1 up K2/down K4, L2 2.5/3, L3 2.5/4), 8 rows,
  dense from the k2.5 release, slices fetched from a USB disk on another machine:
  - device tile decode = host's (routed up, routed down, shared)
  - expert kernels at split-K 1/2/4 against the fp64 reference: up+relu² ≤ 2 of 4096 bf16 values differ, down rel
    1.1-1.3e-7
  - each layer alone against the CPU reference: worst rel 7.18e-4, 0 rows pick another expert
  - one row a call (decode and verify kernels) = all rows at once: same bits
  - 2 and 4 in-process ranks (the TP4 128-row split slices) PASS: layer-alone worst 7.17e-4, picks 254/256 end to end
  - SUMMARY 0 failed (runs/k25/chk-a.log)
- **GPU check B: the levers (ERGO_TFQ5_MMA, MMA_LDSM, MMA_PF, VERIFY_GROUP, PDL, PICK_BATCH 1024, split-K 8),
  64 rows.** runs/k25/chk-b.log. Prompt rows run on the pmul1x tensor-core kernel (`tf_ergo_x8p_mma_ldsm_h*`).
  - Each layer alone against the CPU reference: worst rel 1.23e-3, 0 rows pick another expert. PASS.
  - Row-at-a-time (decode kernels): worst 1.08e-3. PASS. It is 3.0e-3 from the prompt rows (fp16 tensor-core inputs,
    as on K2/K3).
  - 2 and 4 in-process ranks: each layer alone against the reference worst 1.38e-3 / 1.12e-3, under the 2e-3 gate.
  - The harness's "layer 0 against one rank ≤ 1e-5" gate fails: 8.4e-5 at 2 ranks, 9.9e-5 at 4. Layer 0 is the
    dense layer, which contains no exlr8 code. The same check with layer 0 only fails identically, with or without
    the levers (runs/k25/chk-l0-{levers,plain}.log: 8.408e-5 / 9.871e-5). So this is the dense prompt path's
    multi-rank sum order at 64 rows; the K2/K3 checks ran only 8 rows. It is not a K2.5 fault.
- **Decode kernel rate.** `tf-ergo-cuda bench`, L1 at rank 0 of 4, split-K 8, same layer shapes and bytes:

  | | mul1 K2 (main) | pmul1x K2 (k2.5) | pmul1x K4 down (k2.5) |
  |---|---|---|---|
  | up 67.1 MB | 0.355 ms (188.8 GB/s) | 0.310 ms (216.8 GB/s) | - |
  | down | 0.369 ms (181.7 GB/s) | - | 0.622 ms, 134 MB (215.7 GB/s) |

  - The pmul1x decode is LUT-free arithmetic: dp4a over byte_perm, with no shared-memory table.
  - The read-only roof is 219-235 GB/s.
  - Est. effect: K2.5's 25 % more expert bytes cost only ~7 % more decode-expert time than K2.

## 2c. Slices (phase 3)
- Source files: sha256 of every file against the HF download metadata (LFS ids): 305 ok, 0 mismatched; the 11
  without an LFS id are small git files (config, tokenizer config, chat template, README, LICENSE, manifest,
  generation_config, drafter config/LICENSE/SHA256SUMS). runs/k25/verify_src.log.
- Every routed half and shared half is also checked against the index's xxh64 as it is read.
- `/data/Ergo-exlr8-k25-split-tp4/r{0..3}/moe_L01..63.x8s` (slice v2, codebook 3), 79.830 GiB a
  rank (K2's: 64.080; delta 15.750 GiB = the file-size estimate). Each part's xxh64 is in the slice and is checked
  at load. runs/k25/x8slice-tp4.log. Check slices (L1-3, worlds 1/2/4): `Ergo-exlr8-k25-check/w{1,2,4}`.

## 3. Memory and maximum context (per rank)
- **Routed trellis bytes.** From the release's files:
  - K2.5: Σ_layers 256 · 4096·8192/8 · (K_up + K_down) = 315.00 GiB (files: k2 62.00 + k2p5 170.00 + k3 75.00 +
    k4 11.94 − shared 3.94 GiB)
  - K2 (main): 252.00 GiB
  - Per-rank delta: **+15.75 GiB**. The same formula gives K3 − K2 = +31.50 GiB, and that matches the measured
    buffers exactly (100.94 − 69.44).
- **Unchanged against K2.** Scales and vectors, the shared K4 expert and the dense/head do not change size.

| context | K2 measured peak drop (GiB, r0..r3) | K2.5 est. (= K2 + 15.75) | fits 105.0? |
|---|---|---|---|
| 16K | 72.4-72.5 (buffers 69.44) | ~88.2 (buffers ~85.2) | yes |
| 128K | 74.7-74.7 (77.7 on r0 under nsys) | ~90.5 | yes |
| 512K | 82.76-82.90 | ~98.7 | yes |
| 1M | 93.36-93.78 (draft 5.54 at 1M) | ~109.1-109.5 | **no** |

**Max context est. ~800K.** The K2 drop rises ~10.9 GiB per 512K tokens between 512K and 1M, so 105.0 − 15.75 =
89.25 is reached at ~810K. Allowing the observed run-to-run spread (~0.5 GiB), a 768K serve is the est. safe setting.
786,432 tokens = 768K. This needs a 768K load with the sampler and kill-guard to confirm.

## 4. DFlash drafter
- **Same network as Amazon-FMR/Ergo-dspark.**
  - The release's `drafter/config.json` is byte-identical to Amazon-FMR/Ergo-dspark's (sha256 38942926…, the same on
    both branches), and so is the tensor set: 5 layers, fc 40960→8192, Markov head rank 256, confidence head.
  - Only the linear weights are stored differently: as exlr8 `pmcgx` trellis, 1.82 GB against 6.48 GB bf16.
  - So the "DFlash drafter" is the DSpark draft this engine already runs (Q4 or Q8 packing). It is not a different or
    better-trained model. Its acceptance is at most the bf16 draft's (see `dflash_tree_sim.py` results).
- **How Tessera runs it.** Read from Tessera (commit 3da8063b) by a research agent; not run.
  - Linear chain verify of up to 9 rows (anchor + 8). The tree crate exists but is not wired into serving.
  - Taps = residuals after layers 1/16/31/46/61, as in our engine.
  - Markov walk over a top-256 shortlist.
  - Adaptive draft length from the confidence head, using a cost model seeded at 43 ms + 5.3 ms/row + 5.7 ms/draft.
- **Offline acceptance (measured, `dflash_tree_sim.py`, one Spark GPU).**
  - Setup: the engine-faithful draft forward (a local draft fine-tuning harness, not included) on the 8 held-out bench prompts (pr1-4,
    prose_chat, cd1, cd2, code_chat; ~300 answer tokens each). Inputs: the teacher-forced TFQ-3.00 target features
    (ERGO_FEATDUMP) and its greedy answers, with the q8 target head.
  - Tokens accepted per round (incl. the bonus token), chain = the engine's greedy Markov chain, tree = best-first
    Markov tree (width 4) of the same node budget:

    | rows verified | 2 | 3 | 4 | 5 | 6 | 8 | 16 |
    |---|---|---|---|---|---|---|---|
    | prose chain, q4 draft | 1.70 | 2.10 | 2.40 | 2.54 | 2.64 | 2.70 | - |
    | prose tree, q4 draft | 1.70 | 2.11 | 2.45 | 2.62 | 2.79 | 2.97 | 3.30 |
    | code chain, q4 draft | 1.84 | 2.50 | 3.04 | 3.44 | 3.72 | 4.07 | - |
    | code tree, q4 draft | 1.84 | 2.51 | 3.08 | 3.54 | 3.89 | 4.37 | 4.96 |
    | prose chain, bf16 draft | 1.71 | 2.14 | 2.43 | 2.58 | 2.70 | 2.78 | - |
    | code chain, bf16 draft | 1.84 | 2.54 | 3.08 | 3.46 | 3.78 | 4.11 | - |

  - The bf16 draft accepts 1-3 % more than q4. That is the ceiling for Kindling's trellis-quantised copy.
- **What 40 / 50 tok/s would take.** The round cost measured on the K2 engine at 16K is draft 8.9 + verify
  34.7 + 13.48 ms per verified row. That is fitted to 21 spec runs in runs/ab16.sum, residual ≤ 2.3 ms.
  - Best estimated chain tok/s with that cost: prose ~25 at 3-4 rows, code ~31 at 4-5 rows. Measured engine:
    prose 25.7, code 35.9. The engine trims rows by confidence, so its code number beats the fixed-row estimate.
  - Trees add ≤ 2 % at this per-row cost: 16 nodes cost 259 ms a round.
  - 50 tok/s at 8 rows needs 4.1 (code) / 2.7 (prose) accepted per ≤ 82 / 54 ms round. That is ≤ 4.8 / ≤ 1.3 ms per
    verified row, below the K2 expert-weight floor of ~6 ms per extra row per rank (est.: ~5.5 new experts × 63
    layers × 4 MiB at 234 GB/s).
  - K2.5 raises that floor by 25 % (est., 2.5 vs 2 bits).

## 5. Credits
Kindling AI wrote the exlr8 format, the K2.5 quant and Tessera (MIT). The Campfire `ergo-mul1` run (keys
contributed compute) produced the main-branch weights. The trellis/codebook lineage is exllamav3 (turboderp, MIT).
The draft is Amazon's Ergo-dspark (Amazon Ergo Open-Weights License).
