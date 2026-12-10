#!/usr/bin/env python3
"""fetch_draft.py DEST [--revision REV]: download Amazon's Ergo DSpark draft (Amazon-FMR/Ergo-dspark, 6.1 GiB) into
DEST, check it against the repository's SHA256SUMS, and write the model.safetensors.index.json tf-ergo-cuda reads
(the release has one model.safetensors and no index). Run it on every Spark (scripts/prepare_all.sh does).
Needs: pip install huggingface_hub"""
import argparse, hashlib, json, os, struct

ap = argparse.ArgumentParser()
ap.add_argument("dest")
ap.add_argument("--repo", default="Amazon-FMR/Ergo-dspark")
ap.add_argument("--revision", default="main")
args = ap.parse_args()
dest = os.path.abspath(os.path.expanduser(args.dest))

from huggingface_hub import snapshot_download

snapshot_download(args.repo, revision=args.revision, local_dir=dest,
                  allow_patterns=["config.json", "model.safetensors", "SHA256SUMS", "LICENSE.md", "README.md"])
sums = os.path.join(dest, "SHA256SUMS")
if os.path.exists(sums):
    for line in open(sums):
        want, name = line.split()
        h = hashlib.sha256()
        with open(os.path.join(dest, name), "rb") as f:
            for b in iter(lambda: f.read(64 << 20), b""):
                h.update(b)
        if h.hexdigest() != want:
            raise SystemExit("%s: sha256 differs from SHA256SUMS" % name)
        print("sha256 ok:", name)
with open(os.path.join(dest, "model.safetensors"), "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    names = [k for k in json.loads(f.read(n)) if k != "__metadata__"]
with open(os.path.join(dest, "model.safetensors.index.json"), "w") as f:
    json.dump({"metadata": {"note": "written for tf-ergo-cuda: the draft's single file"},
               "weight_map": {k: "model.safetensors" for k in sorted(names)}}, f, indent=1)
print("draft ready:", dest, "(%d tensors)" % len(names))
