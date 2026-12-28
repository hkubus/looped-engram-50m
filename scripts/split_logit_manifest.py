#!/usr/bin/env python3
"""Split a logit-shard manifest.json into disk-safe waves for 2-wave KD.

Reads a manifest.json (from cp.hkub.us or HuggingFace), sorts shards by
compressed_bytes descending, and greedily packs them into N waves such that
each wave's total compressed size fits within a per-wave byte budget.

Usage:
    python3 scripts/split_logit_manifest.py \
        --manifest /path/to/manifest.json \
        --out-dir /path/to/waves \
        --num-waves 2 \
        --wave-byte-budget 40000000000  # 40 GB per wave

Outputs:
    <out-dir>/wave_0.txt   -- one shard filename per line
    <out-dir>/wave_1.txt
    <out-dir>/wave_meta.json  -- per-wave byte totals + shard counts
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True, help="Path to manifest.json")
    ap.add_argument("--out-dir", required=True, help="Output directory for wave files")
    ap.add_argument("--num-waves", type=int, default=2, help="Number of waves")
    ap.add_argument(
        "--wave-byte-budget",
        type=int,
        default=40_000_000_000,
        help="Max compressed bytes per wave (default 40 GB)",
    )
    args = ap.parse_args()

    manifest_path = Path(args.manifest)
    if not manifest_path.is_file():
        print(f"error: manifest not found: {manifest_path}", file=sys.stderr)
        return 1

    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    shards = data.get("shards", [])
    if not shards:
        print("error: manifest has no shards", file=sys.stderr)
        return 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Sort by size descending for greedy packing
    sorted_shards = sorted(shards, key=lambda s: s.get("compressed_bytes", 0), reverse=True)

    waves: list[list[dict]] = [[] for _ in range(args.num_waves)]
    wave_bytes: list[int] = [0] * args.num_waves

    for shard in sorted_shards:
        size = int(shard.get("compressed_bytes", 0))
        # Place in the wave with the most remaining budget that still fits
        best_wave = -1
        best_remaining = -1
        for w in range(args.num_waves):
            remaining = args.wave_byte_budget - wave_bytes[w]
            if remaining >= size and remaining > best_remaining:
                best_remaining = remaining
                best_wave = w
        if best_wave < 0:
            # Doesn't fit anywhere: put in the emptiest wave anyway (will warn)
            best_wave = min(range(args.num_waves), key=lambda w: wave_bytes[w])
            print(
                f"warning: shard {shard['filename']} ({size} bytes) exceeds "
                f"wave budget; placing in wave {best_wave}",
                file=sys.stderr,
            )
        waves[best_wave].append(shard)
        wave_bytes[best_wave] += size

    meta: dict = {"num_waves": args.num_waves, "waves": []}
    for w in range(args.num_waves):
        wave_file = out_dir / f"wave_{w}.txt"
        names = [s["filename"] for s in waves[w]]
        wave_file.write_text("\n".join(names) + "\n", encoding="utf-8")
        total_bytes = sum(int(s.get("compressed_bytes", 0)) for s in waves[w])
        total_tokens = sum(int(s.get("num_tokens", 0)) for s in waves[w])
        meta["waves"].append(
            {
                "wave": w,
                "file": str(wave_file),
                "num_shards": len(names),
                "total_compressed_bytes": total_bytes,
                "total_tokens": total_tokens,
                "shards": names,
            }
        )
        print(
            f"wave {w}: {len(names)} shards, {total_bytes / 1e9:.2f} GB, "
            f"{total_tokens / 1e6:.1f}M tokens -> {wave_file}"
        )

    meta_path = out_dir / "wave_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"meta -> {meta_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
