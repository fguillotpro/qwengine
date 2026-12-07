#!/usr/bin/env python3
"""Swap the local model's MTP weights to the updated official MTP tensors.

Official: Qwen/Qwen4-35B-A3B @ e45bb9529f2e6c3f4c2c91984926a3e1619f296d
("Update MTP weights (1207)" — 31 BF16 mtp.* tensors, shards 31-33).

qwengine loads MTP from EITHER fused BF16 expert tensors (the official
layout; weights.cpp:518+ strict-checks dtype/bytes, then quantizes
BF16->NVFP4 on GPU at load) OR per-expert FP8-E4M3 (the layout inside the
local NVFP4 repo, model-fp8-mtp-ple.safetensors). This script:
  1. range-fetches the official shards' safetensors headers,
  2. downloads the 31 mtp.* tensors, writes mtp-updated.safetensors next
     to the model index (stdlib safetensors writer, verified round-trip
     AND byte-verified against the source),
  3. patches model.safetensors.index.json (timestamped backup first):
     all mtp.* keys -> the new file; stale per-expert FP8 mappings dropped.
The engine's fused branch then takes over at boot.

CRITICAL (fixed 2026-12-07): safetensors data_offsets are relative to
the DATA SECTION (after the 8-byte length prefix + header JSON). Source
range fetches must add base = 8 + header_len — the engine does exactly
this (safetensors.cpp: t.offset = data_offset_ + begin). Fetching the
raw offsets misses the base and delivers byte-shifted garbage.

Modes (run on the box):
  python3 mtp-swap.py --model-dir <dir>            # dry-run: report only
  python3 mtp-swap.py --model-dir <dir> --apply    # download + write + patch
  python3 mtp-swap.py --model-dir <dir> --revert   # restore backup, remove file

Stdlib only. A boot-time throw "mtp gate_up_proj shape/dtype mismatch"
means the official tensors don't match the engine's compiled constants —
revert, and do not retry.
"""
import argparse, hashlib, json, os, shutil, struct, sys, time, urllib.request

OFF_REPO = "Qwen/Qwen4-35B-A3B"
REV = "e45bb9529f2e6c3f4c2c91984926a3e1619f296d"
NEW_FILE = "mtp-updated.safetensors"
INDEX_NAME = "model.safetensors.index.json"
UA = {"User-Agent": "Mozilla/5.0 (mtp-swap)"}

def fetch(url, rng=None, tries=3, timeout=180):
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            if rng:
                req.add_header("Range", f"bytes={rng[0]}-{rng[1]}")
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:
            last = e
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"fetch failed after {tries} tries: {url} ({last})")

def hf(repo, rev, name):
    return f"https://huggingface.co/{repo}/resolve/{rev}/{name}"

def st_header(url):
    """safetensors header -> (header_dict, header_len).

    header_len is the u64-LE length prefix value; source tensor bytes live
    at absolute file offsets (8 + header_len + data_offset).
    """
    data = fetch(url, rng=(0, 8 * 1024 * 1024 - 1))
    n = struct.unpack("<Q", data[:8])[0]
    if n > len(data) - 8:
        raise RuntimeError("header larger than the 8MB range")
    return json.loads(data[8:8 + n]), n

def mtp_keys(weight_map):
    return sorted(k for k in weight_map if k.startswith("mtp."))

def do_revert(model_dir, backup_arg):
    index_path = os.path.join(model_dir, INDEX_NAME)
    new_path = os.path.join(model_dir, NEW_FILE)
    if backup_arg:
        backup = backup_arg
    else:
        baks = sorted(f for f in os.listdir(model_dir)
                      if f.startswith(INDEX_NAME + ".bak-"))
        if not baks:
            sys.exit("error: no index backup found in model dir")
        backup = os.path.join(model_dir, baks[-1])
    if not os.path.isfile(backup):
        sys.exit(f"error: backup not found: {backup}")
    shutil.copy2(backup, index_path)
    print(f"index restored from {os.path.basename(backup)}")
    if os.path.isfile(new_path):
        os.remove(new_path)
        print(f"removed {NEW_FILE}")
    else:
        print(f"({NEW_FILE} not present)")
    print("reverted — restart the engine to restore the old MTP weights")

def main():
    ap = argparse.ArgumentParser(
        description="Swap local MTP weights to the updated official tensors",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True,
                    help="model directory holding model.safetensors.index.json")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--dry-run", action="store_true", help="report only (default)")
    g.add_argument("--apply", action="store_true", help="download + write + patch")
    g.add_argument("--revert", action="store_true", help="restore backup + remove file")
    ap.add_argument("--backup", help="with --revert: explicit backup path")
    args = ap.parse_args()

    model_dir = os.path.expanduser(args.model_dir)
    index_path = os.path.join(model_dir, INDEX_NAME)
    if not os.path.isfile(index_path):
        sys.exit(f"error: no {INDEX_NAME} in {model_dir}")

    with open(index_path) as f:
        index = json.load(f)
    wmap = index["weight_map"]
    local_mtp = mtp_keys(wmap)
    if not local_mtp:
        sys.exit("error: local index has no mtp.* keys — model carries no MTP weights?")

    if args.revert:
        do_revert(model_dir, args.backup)
        return

    new_path = os.path.join(model_dir, NEW_FILE)
    if any(wmap[k] == NEW_FILE for k in local_mtp):
        sys.exit("already applied — run --revert first")

    print(f"fetching official index @ {REV[:7]} ...")
    off_index = json.loads(fetch(hf(OFF_REPO, REV, INDEX_NAME)))
    owmap = off_index["weight_map"]
    off_mtp = mtp_keys(owmap)
    off_files = sorted(set(owmap[k] for k in off_mtp))
    print(f"official: {len(off_mtp)} mtp.* tensors across {len(off_files)} shard(s)")

    need = {"mtp.fc_embedding.weight",
            "mtp.layers.0.mlp.experts.gate_up_proj",
            "mtp.layers.0.mlp.experts.down_proj"}
    missing = need - set(off_mtp)
    if missing:
        sys.exit(f"error: official commit lacks engine-required keys: {sorted(missing)}")

    tensors = {}   # key -> (dtype, shape, url, ABS begin, ABS end)
    total = 0
    for f in off_files:
        hdr, hlen = st_header(hf(OFF_REPO, REV, f))
        base = 8 + hlen   # data-section base: engine does the same (safetensors.cpp)
        for k in off_mtp:
            if owmap[k] != f:
                continue
            t = hdr[k]
            b, e = t["data_offsets"]
            if e > os.path.getsize if False else False:
                pass  # (source size unknown without a HEAD; short-read check below covers it)
            tensors[k] = (t["dtype"], t["shape"], hf(OFF_REPO, REV, f), base + b, base + e)
            total += e - b
    print(f"payload: {len(tensors)} tensors, {total / 2**30:.2f} GiB")
    for k in sorted(tensors):
        dt, sh, _u, b, e = tensors[k]
        print(f"   {k}: {dt} {tuple(sh)}  {(e - b) / 2**20:.1f} MiB")

    common = [k for k in local_mtp if k in tensors]
    stale = [k for k in local_mtp if k not in tensors]
    print(f"local index: {len(local_mtp)} mtp.* keys "
          f"({len(common)} shared with official, {len(stale)} stale per-expert/FP8 to drop)")

    if args.dry_run or not args.apply:
        free = shutil.disk_usage(model_dir).free
        print(f"disk: {free / 2**30:.1f} GiB free in model dir (payload {total / 2**30:.2f} GiB)")
        if free < total * 1.2:
            print("WARNING: tight disk — want payload + 20% margin")
        print("dry-run complete — nothing written. Re-run with --apply.")
        return

    free = shutil.disk_usage(model_dir).free
    if free < total * 1.2:
        sys.exit(f"error: disk too tight: {free / 2**30:.2f} GiB free < "
                 f"{total / 2**30:.2f} GiB payload (+20% margin)")

    stamp = time.strftime("%Y%m%d-%H%M%S")
    backup = index_path + f".bak-{stamp}"
    shutil.copy2(index_path, backup)
    print(f"index backed up -> {os.path.basename(backup)}")

    header, parts, done = {}, [], 0
    t_start = time.time()
    for i, k in enumerate(sorted(tensors), 1):
        dt, sh, url, b, e = tensors[k]
        blob = fetch(url, rng=(b, e - 1), timeout=900)
        if len(blob) != e - b:
            sys.exit(f"error: short read for {k}: {len(blob)} != {e - b}")
        header[k] = {"dtype": dt, "shape": sh, "data_offsets": [done, done + len(blob)]}
        parts.append(blob)
        done += len(blob)
        el = max(time.time() - t_start, 1e-6)
        print(f"   [{i}/{len(tensors)}] {k}: {(e - b) / 2**20:.1f} MiB "
              f"({done / 2**30:.2f}/{total / 2**30:.2f} GiB, {done / el / 2**20:.0f} MiB/s)",
              flush=True)

    hj = json.dumps(header, separators=(",", ":")).encode()
    tmp = new_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        for p in parts:
            f.write(p)
    os.replace(tmp, new_path)
    print(f"wrote {NEW_FILE} ({os.path.getsize(new_path) / 2**30:.2f} GiB)")

    # structural verification: header + offsets round-trip
    with open(new_path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr2 = json.loads(f.read(n))
    if set(hdr2) != set(tensors):
        sys.exit("error: written header key mismatch")
    if sum(e - b for _dt, _sh, _u, b, e in tensors.values()) != os.path.getsize(new_path) - 8 - n:
        sys.exit("error: written file size mismatch")

    # CONTENT verification: re-fetch the largest tensor from source with the
    # corrected base offsets and compare bytes against what we wrote. This is
    # the check that would have caught the 2026-12-07 base-offset bug.
    kmax = max(tensors, key=lambda k: tensors[k][4] - tensors[k][3])
    dt, sh, url, b, e = tensors[kmax]
    src = fetch(url, rng=(b, e - 1), timeout=900)
    ho = hdr2[kmax]["data_offsets"]
    with open(new_path, "rb") as f:
        f.seek(8 + n + ho[0])
        mine = f.read(ho[1] - ho[0])
    if hashlib.sha256(src).digest() != hashlib.sha256(mine).digest():
        sys.exit(f"error: written bytes for {kmax} != source (extraction bug) — "
                 f"do NOT restart the engine; run --revert")
    print(f"content verified: {kmax} ({(e - b) / 2**20:.0f} MiB) matches source byte-for-byte")

    for k in local_mtp:
        del wmap[k]
    for k in tensors:
        wmap[k] = NEW_FILE
    tmp = index_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(index, f, indent=1)
        f.write("\n")
    os.replace(tmp, index_path)
    print(f"index patched: {len(tensors)} mtp.* keys -> {NEW_FILE}; "
          f"{len(stale)} stale mappings dropped")

    print(f"""
DONE. Next steps:
  1. qwengine restart
     - boot log must still show:  mtp 0.42 GiB
     - a throw "mtp gate_up_proj shape/dtype mismatch" = revert, do not retry
  2. measure decode + probe acceptance vs the recorded baseline
  3. rollback:  python3 mtp-swap.py --model-dir {model_dir} --revert
     (restores {os.path.basename(backup)})
""")

if __name__ == "__main__":
    main()