#!/usr/bin/env python3
"""Dump first N dequantized float32 values from real Q4_0/Q4_1/Q5_0/Q5_1/Q8_0
tensors in a GGUF file using the official `gguf` Python package (from ggml).

Usage:
    python3 tools/oracle/gguf_dequant_check.py <model.gguf> -o expected_gguf_quant.json [-n 128]
"""
import argparse
import json
import sys


TARGET_TYPES = {
    "Q4_0",
    "Q4_1",
    "Q5_0",
    "Q5_1",
    "Q8_0",
    "Q2_K",
    "Q3_K",
    "Q4_K",
    "Q5_K",
    "Q6_K",
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Dump reference GGUF dequant values to JSON")
    parser.add_argument("gguf_path", help="Path to a .gguf model file")
    parser.add_argument("-o", "--output", required=True, help="Output JSON path")
    parser.add_argument("-n", "--count", type=int, default=128,
                        help="Number of leading elements per tensor (must be multiple of 32)")
    parser.add_argument("--max-tensors", type=int, default=6,
                        help="Maximum number of matching tensors to dump")
    args = parser.parse_args()

    if args.count <= 0 or (args.count % 32) != 0:
        print("ERROR: --count must be a positive multiple of 32", file=sys.stderr)
        return 2

    try:
        import gguf  # type: ignore
    except ImportError as exc:
        print(f"ERROR: `gguf` Python package not installed ({exc}); install from ggml/llama.cpp",
              file=sys.stderr)
        return 1

    reader = gguf.GGUFReader(args.gguf_path, "r")
    dumped = []
    seen_types = set()

    # First pass: take up to 2 tensors of each distinct quant type present, capped by max_tensors.
    per_type_count: dict[str, int] = {}
    for tensor in reader.tensors:
        tname = tensor.tensor_type.name
        if tname not in TARGET_TYPES:
            continue
        cnt = per_type_count.get(tname, 0)
        if cnt >= 2 and len(dumped) >= args.max_tensors:
            continue
        deq = gguf.dequantize(tensor.data, tensor.tensor_type).reshape(-1)
        take = min(args.count, int(deq.shape[0]))
        take = (take // 256) * 256 if tname.endswith("_K") else (take // 32) * 32
        if take == 0:
            continue
        vals = [float(x) for x in deq[:take]]
        dumped.append({
            "name": tensor.name,
            "dtype": tname.lower(),
            "count": take,
            "values": vals,
        })
        per_type_count[tname] = cnt + 1
        seen_types.add(tname)

    if not dumped:
        print(f"ERROR: no tensors with types {sorted(TARGET_TYPES)} found in {args.gguf_path}",
              file=sys.stderr)
        return 1

    payload = {
        "source_gguf": args.gguf_path,
        "tensors": dumped,
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    print(f"Wrote {len(dumped)} tensor reference dumps to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
