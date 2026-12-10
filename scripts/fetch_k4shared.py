#!/usr/bin/env python3
"""fetch_k4shared.py OUT [FIRST LAST]: fetch only the shared-expert K4 tensors of kindlingai/amazon-ergo-exlr8-k2-k3-k4
(main branch, pinned below; REVISION in the environment overrides it) by HTTP range requests (about 4 GiB in all,
instead of the 63 whole K4 layer files).

For each MoE layer L (1..63): read the k4 file's safetensors header (first 64 KiB), find
shared.trellis.{up,down}.mul1, fetch those byte ranges, and write
OUT/exlr8-layer-LLL.k4shared.safetensors holding the two tensors under their original names (header padded to
64 KiB), with the source file, offsets and sha256 of each tensor in the metadata. Existing complete files are kept.
The per-half xxh64 check against the index file's shared.k4.checksum is done by the slicer (tf-ergo-cuda x8slice).
"""
import hashlib, json, os, struct, subprocess, sys, time

REV = os.environ.get("REVISION", "ef196f633e3b3ee43c0053be4b1b2c50d3380c95")
REPO = "https://huggingface.co/kindlingai/amazon-ergo-exlr8-k2-k3-k4/resolve/%s/experts/" % REV
OUT = sys.argv[1]
LAYERS = range(int(sys.argv[2]), int(sys.argv[3]) + 1) if len(sys.argv) > 3 else range(1, 64)
NAMES = ("shared.trellis.up.mul1", "shared.trellis.down.mul1")
os.makedirs(OUT, exist_ok=True)


def curl(url, a, b, path):
    for attempt in range(8):
        r = subprocess.run(["curl", "-sSfL", "--retry", "5", "--retry-delay", "5", "-r", f"{a}-{b - 1}", "-o", path, url])
        if r.returncode == 0 and os.path.getsize(path) == b - a:
            return
        time.sleep(10 * (attempt + 1))
    raise SystemExit(f"fetch failed: {url} [{a}, {b})")


for L in LAYERS:
    name = f"exlr8-layer-{L:03d}.k4.safetensors"
    dst = os.path.join(OUT, f"exlr8-layer-{L:03d}.k4shared.safetensors")
    if os.path.exists(dst) and os.path.getsize(dst) == 65536 + 2 * 33554432:
        print(f"L{L:03d} present", flush=True)
        continue
    hdr_path = dst + ".hdr.part"
    curl(REPO + name, 0, 65536, hdr_path)
    raw = open(hdr_path, "rb").read()
    n = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8:8 + n])
    meta = hdr.get("__metadata__", {})
    if "mul1" not in meta.get("codebook", "") or meta.get("k") != "4":
        raise SystemExit(f"L{L}: unexpected k4 metadata {meta}")
    base = 8 + n
    blobs, ent, at = [], {}, 0
    md = {"source_repo": "kindlingai/amazon-ergo-exlr8-k2-k3-k4", "source_file": "experts/" + name,
          "source_revision": REV, "source_header_len": str(n), "layer": str(L), "k": "4", "codebook": meta["codebook"],
          "note": "shared-expert K4 tensors only, fetched by HTTP range from the source file"}
    for t in NAMES:
        a, b = hdr[t]["data_offsets"]
        part = dst + f".{t}.part"
        if not (os.path.exists(part) and os.path.getsize(part) == b - a):
            curl(REPO + name, base + a, base + b, part)
        data = open(part, "rb").read()
        md[t + ".source_offset"] = str(base + a)
        md[t + ".sha256"] = hashlib.sha256(data).hexdigest()
        ent[t] = {"dtype": "U8", "shape": [b - a], "data_offsets": [at, at + (b - a)]}
        at += b - a
        blobs.append(data)
    ent["__metadata__"] = md
    j = json.dumps(ent).encode()
    if 8 + len(j) > 65536:
        raise SystemExit("header too large")
    j += b" " * (65536 - 8 - len(j))
    tmp = dst + ".tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(j)) + j)
        for d in blobs:
            f.write(d)
    os.replace(tmp, dst)
    for t in NAMES:
        os.remove(dst + f".{t}.part")
    os.remove(hdr_path)
    print(f"L{L:03d} ok up {md[NAMES[0] + '.sha256'][:12]} down {md[NAMES[1] + '.sha256'][:12]}", flush=True)
print("DONE", flush=True)
