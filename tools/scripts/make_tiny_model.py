#!/usr/bin/env python3
"""Deterministic tiny Llama fixture generator and pure-Python reference oracle.

Standard-library only. Generates:
  - config.json (Hugging Face LlamaConfig keys)
  - model.safetensors (HF tensor names, [out_features, in_features], 8-byte padded header)
  - expected.json (3 fixed prompts with last_logits rounded to 6 decimals and 16 greedy_ids)
"""

import argparse
import hashlib
import json
import math
import os
import struct
import sys


class SplitMix64:
    """Deterministic 64-bit PRNG independent of Python version."""

    def __init__(self, seed: int) -> None:
        self.state = seed & 0xFFFFFFFFFFFFFFFF

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF

    def next_unit(self) -> float:
        return (self.next_u64() >> 11) * (1.0 / (1 << 53))

    def next_weight(self, scale: float = 0.08) -> float:
        return (self.next_unit() * 2.0 - 1.0) * scale


def quantize_and_pack(values: list[float], dtype: str) -> tuple[bytes, list[float]]:
    """Pack weights into little-endian bytes and return exact dequantized float64 values."""
    if dtype == "f32":
        raw = struct.pack(f"<{len(values)}f", *values)
        dequant = list(struct.unpack(f"<{len(values)}f", raw))
        return raw, [float(v) for v in dequant]

    if dtype == "f16":
        raw = struct.pack(f"<{len(values)}e", *values)
        dequant = list(struct.unpack(f"<{len(values)}e", raw))
        return raw, [float(v) for v in dequant]

    if dtype == "bf16":
        u16s: list[int] = []
        dequant_f64: list[float] = []
        for v in values:
            u32 = struct.unpack("<I", struct.pack("<f", v))[0]
            if (u32 & 0x7FFFFFFF) > 0x7F800000:
                u16 = ((u32 >> 16) | 0x0040) & 0xFFFF
            else:
                rounding_bias = 0x7FFF + ((u32 >> 16) & 1)
                u16 = ((u32 + rounding_bias) >> 16) & 0xFFFF
            u16s.append(u16)
            f32_val = struct.unpack("<f", struct.pack("<I", u16 << 16))[0]
            dequant_f64.append(float(f32_val))
        raw = struct.pack(f"<{len(u16s)}H", *u16s)
        return raw, dequant_f64

    raise ValueError(f"Unsupported dtype: {dtype}")


def safetensors_dtype_str(dtype: str) -> str:
    return {"f32": "F32", "bf16": "BF16", "f16": "F16"}[dtype]


def hf_torch_dtype_str(dtype: str) -> str:
    return {"f32": "float32", "bf16": "bfloat16", "f16": "float16"}[dtype]


def rmsnorm(x: list[float], weight: list[float], eps: float) -> list[float]:
    n = len(x)
    mean_sq = sum(v * v for v in x) / n
    inv_rms = 1.0 / math.sqrt(mean_sq + eps)
    return [(x[i] * inv_rms) * weight[i] for i in range(n)]


def linear(x: list[float], weight_flat: list[float], out_features: int, in_features: int) -> list[float]:
    out = [0.0] * out_features
    for o in range(out_features):
        row_off = o * in_features
        acc = 0.0
        for i in range(in_features):
            acc += weight_flat[row_off + i] * x[i]
        out[o] = acc
    return out


def apply_rope_rotate_half(vec: list[float], pos: int, head_dim: int, theta: float) -> list[float]:
    """HF Llama rotate_half RoPE over pairs (i, i + head_dim // 2)."""
    half = head_dim // 2
    out = [0.0] * head_dim
    for i in range(half):
        freq = 1.0 / (theta ** ((2.0 * i) / head_dim))
        angle = pos * freq
        c = math.cos(angle)
        s = math.sin(angle)
        x0 = vec[i]
        x1 = vec[i + half]
        out[i] = x0 * c - x1 * s
        out[i + half] = x1 * c + x0 * s
    return out


def silu(x: float) -> float:
    return x / (1.0 + math.exp(-x))


def softmax(scores: list[float]) -> list[float]:
    m = max(scores)
    exps = [math.exp(s - m) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]


def argmax(values: list[float]) -> int:
    best_idx = 0
    best_val = values[0]
    for i in range(1, len(values)):
        if values[i] > best_val:
            best_val = values[i]
            best_idx = i
    return best_idx


def forward_token(
    token_id: int,
    pos: int,
    cfg: dict,
    weights: dict[str, list[float]],
    kv_cache: list[tuple[list[list[list[float]]], list[list[list[float]]]]],
) -> list[float]:
    hidden_size = cfg["hidden_size"]
    intermediate_size = cfg["intermediate_size"]
    num_layers = cfg["num_hidden_layers"]
    num_heads = cfg["num_attention_heads"]
    num_kv_heads = cfg["num_key_value_heads"]
    head_dim = cfg["head_dim"]
    eps = cfg["rms_norm_eps"]
    theta = cfg["rope_theta"]
    vocab_size = cfg["vocab_size"]
    kv_group_size = num_heads // num_kv_heads

    emb = weights["model.embed_tokens.weight"]
    emb_off = token_id * hidden_size
    x = emb[emb_off : emb_off + hidden_size]

    scale = 1.0 / math.sqrt(head_dim)

    for layer_idx in range(num_layers):
        prefix = f"model.layers.{layer_idx}"
        residual = x
        h = rmsnorm(x, weights[f"{prefix}.input_layernorm.weight"], eps)

        q_flat = linear(h, weights[f"{prefix}.self_attn.q_proj.weight"], num_heads * head_dim, hidden_size)
        k_flat = linear(h, weights[f"{prefix}.self_attn.k_proj.weight"], num_kv_heads * head_dim, hidden_size)
        v_flat = linear(h, weights[f"{prefix}.self_attn.v_proj.weight"], num_kv_heads * head_dim, hidden_size)

        if f"{prefix}.self_attn.q_proj.bias" in weights:
            qb = weights[f"{prefix}.self_attn.q_proj.bias"]
            kb = weights[f"{prefix}.self_attn.k_proj.bias"]
            vb = weights[f"{prefix}.self_attn.v_proj.bias"]
            q_flat = [q_flat[i] + qb[i] for i in range(num_heads * head_dim)]
            k_flat = [k_flat[i] + kb[i] for i in range(num_kv_heads * head_dim)]
            v_flat = [v_flat[i] + vb[i] for i in range(num_kv_heads * head_dim)]

        q_heads = [q_flat[hd * head_dim : (hd + 1) * head_dim] for hd in range(num_heads)]
        k_heads = [k_flat[kh * head_dim : (kh + 1) * head_dim] for kh in range(num_kv_heads)]
        if f"{prefix}.self_attn.q_norm.weight" in weights:
            qn_w = weights[f"{prefix}.self_attn.q_norm.weight"]
            kn_w = weights[f"{prefix}.self_attn.k_norm.weight"]
            q_heads = [rmsnorm(vec, qn_w, eps) for vec in q_heads]
            k_heads = [rmsnorm(vec, kn_w, eps) for vec in k_heads]

        q_heads = [apply_rope_rotate_half(vec, pos, head_dim, theta) for vec in q_heads]
        k_heads = [apply_rope_rotate_half(vec, pos, head_dim, theta) for vec in k_heads]
        v_heads = [v_flat[kh * head_dim : (kh + 1) * head_dim] for kh in range(num_kv_heads)]

        k_cache_layer, v_cache_layer = kv_cache[layer_idx]
        k_cache_layer.append(k_heads)
        v_cache_layer.append(v_heads)
        seq_len = len(k_cache_layer)

        attn_concat: list[float] = []
        for hd in range(num_heads):
            kv_h = hd // kv_group_size
            q_vec = q_heads[hd]
            scores = []
            for t in range(seq_len):
                k_vec = k_cache_layer[t][kv_h]
                dot = sum(q_vec[d] * k_vec[d] for d in range(head_dim))
                scores.append(dot * scale)
            probs = softmax(scores)
            out_head = [0.0] * head_dim
            for t in range(seq_len):
                p = probs[t]
                v_vec = v_cache_layer[t][kv_h]
                for d in range(head_dim):
                    out_head[d] += p * v_vec[d]
            attn_concat.extend(out_head)

        attn_out = linear(attn_concat, weights[f"{prefix}.self_attn.o_proj.weight"], hidden_size, num_heads * head_dim)
        x = [residual[i] + attn_out[i] for i in range(hidden_size)]

        residual = x
        h_mlp = rmsnorm(x, weights[f"{prefix}.post_attention_layernorm.weight"], eps)
        gate = linear(h_mlp, weights[f"{prefix}.mlp.gate_proj.weight"], intermediate_size, hidden_size)
        up = linear(h_mlp, weights[f"{prefix}.mlp.up_proj.weight"], intermediate_size, hidden_size)
        swiglu = [silu(gate[i]) * up[i] for i in range(intermediate_size)]
        down = linear(swiglu, weights[f"{prefix}.mlp.down_proj.weight"], hidden_size, intermediate_size)
        x = [residual[i] + down[i] for i in range(hidden_size)]

    x_final = rmsnorm(x, weights["model.norm.weight"], eps)
    lm_head = weights.get("lm_head.weight", weights["model.embed_tokens.weight"])
    return linear(x_final, lm_head, vocab_size, hidden_size)


def build_safetensors_bytes(
    specs: list[tuple[str, list[int], bytes]], st_dtype: str, metadata: dict[str, str]
) -> bytes:
    header_obj: dict[str, object] = {"__metadata__": metadata}
    data_chunks: list[bytes] = []
    offset = 0
    for name, shape, packed in specs:
        end = offset + len(packed)
        header_obj[name] = {
            "dtype": st_dtype,
            "shape": shape,
            "data_offsets": [offset, end],
        }
        data_chunks.append(packed)
        offset = end

    header_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad
    return struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(data_chunks)


def generate_fixture_bytes(
    dtype: str, seed: int, shards: int = 1, arch: str = "llama", tie: bool = False
) -> dict[str, bytes]:
    if shards < 1:
        raise ValueError("--shards must be >= 1")
    hf_class = {
        "llama": "LlamaForCausalLM",
        "qwen2": "Qwen2ForCausalLM",
        "qwen3": "Qwen3ForCausalLM",
    }[arch]
    head_dim = 32 if arch == "qwen3" else 16
    attention_bias = arch == "qwen2"

    cfg = {
        "architectures": [hf_class],
        "attention_bias": attention_bias,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "head_dim": head_dim,
        "hidden_act": "silu",
        "hidden_size": 64,
        "initializer_range": 0.02,
        "intermediate_size": 128,
        "max_position_embeddings": 128,
        "mlp_bias": False,
        "model_type": arch,
        "num_attention_heads": 4,
        "num_hidden_layers": 2,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "tie_word_embeddings": tie,
        "torch_dtype": hf_torch_dtype_str(dtype),
        "vocab_size": 256,
    }

    rng = SplitMix64(seed)
    h = cfg["hidden_size"]
    inter = cfg["intermediate_size"]
    n_heads = cfg["num_attention_heads"]
    n_kv = cfg["num_key_value_heads"]
    hd = cfg["head_dim"]
    vocab = cfg["vocab_size"]

    tensor_specs: list[tuple[str, list[int]]] = [
        ("model.embed_tokens.weight", [vocab, h]),
    ]
    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{i}"
        tensor_specs.extend(
            [
                (f"{p}.input_layernorm.weight", [h]),
                (f"{p}.self_attn.q_proj.weight", [n_heads * hd, h]),
                (f"{p}.self_attn.k_proj.weight", [n_kv * hd, h]),
                (f"{p}.self_attn.v_proj.weight", [n_kv * hd, h]),
                (f"{p}.self_attn.o_proj.weight", [h, n_heads * hd]),
                (f"{p}.post_attention_layernorm.weight", [h]),
                (f"{p}.mlp.gate_proj.weight", [inter, h]),
                (f"{p}.mlp.up_proj.weight", [inter, h]),
                (f"{p}.mlp.down_proj.weight", [h, inter]),
            ]
        )
        if arch == "qwen2":
            tensor_specs.extend(
                [
                    (f"{p}.self_attn.q_proj.bias", [n_heads * hd]),
                    (f"{p}.self_attn.k_proj.bias", [n_kv * hd]),
                    (f"{p}.self_attn.v_proj.bias", [n_kv * hd]),
                ]
            )
        elif arch == "qwen3":
            tensor_specs.extend(
                [
                    (f"{p}.self_attn.q_norm.weight", [hd]),
                    (f"{p}.self_attn.k_norm.weight", [hd]),
                ]
            )
    tensor_specs.append(("model.norm.weight", [h]))
    if not tie:
        tensor_specs.append(("lm_head.weight", [vocab, h]))

    st_dtype = safetensors_dtype_str(dtype)
    meta = {
        "format": "pt",
        "generator": "make_tiny_model.py",
        "seed": str(seed),
    }
    if shards > len(tensor_specs):
        raise ValueError(f"--shards ({shards}) exceeds tensor count ({len(tensor_specs)})")

    packed_tensors: list[tuple[str, list[int], bytes]] = []
    weights_f64: dict[str, list[float]] = {}
    total_size = 0

    for name, shape in tensor_specs:
        numel = 1
        for dim in shape:
            numel *= dim
        raw_vals = [rng.next_weight(0.08) for _ in range(numel)]
        packed, dequant = quantize_and_pack(raw_vals, dtype)
        weights_f64[name] = dequant
        packed_tensors.append((name, shape, packed))
        total_size += len(packed)

    out_files: dict[str, bytes] = {}
    if shards == 1:
        out_files["model.safetensors"] = build_safetensors_bytes(packed_tensors, st_dtype, meta)
    else:
        n_tensors = len(packed_tensors)
        base_chunk = n_tensors // shards
        rem = n_tensors % shards
        weight_map: dict[str, str] = {}
        cursor = 0
        for s_idx in range(shards):
            count = base_chunk + (1 if s_idx < rem else 0)
            chunk = packed_tensors[cursor : cursor + count]
            cursor += count
            shard_name = f"model-{s_idx + 1:05d}-of-{shards:05d}.safetensors"
            out_files[shard_name] = build_safetensors_bytes(chunk, st_dtype, meta)
            for tname, _, _ in chunk:
                weight_map[tname] = shard_name
        index_obj = {
            "metadata": {"total_size": total_size},
            "weight_map": weight_map,
        }
        out_files["model.safetensors.index.json"] = (
            json.dumps(index_obj, indent=2) + "\n"
        ).encode("utf-8")

    fixed_prompts = [
        [1],
        [1, 42, 7, 128, 19],
        [1, 3, 17, 64, 99, 200, 5, 88, 12, 255, 0, 73],
    ]

    prompts_out = []
    for input_ids in fixed_prompts:
        kv_cache = [([], []) for _ in range(cfg["num_hidden_layers"])]
        logits: list[float] = []
        pos = 0
        for tok in input_ids:
            logits = forward_token(tok, pos, cfg, weights_f64, kv_cache)
            pos += 1

        last_logits = [round(v, 6) for v in logits]
        greedy_ids: list[int] = []
        cur_logits = logits
        for step in range(16):
            next_tok = argmax(cur_logits)
            greedy_ids.append(next_tok)
            if step + 1 < 16:
                cur_logits = forward_token(next_tok, pos, cfg, weights_f64, kv_cache)
                pos += 1

        prompts_out.append(
            {
                "input_ids": input_ids,
                "last_logits": last_logits,
                "greedy_ids": greedy_ids,
            }
        )

    expected_obj = {
        "architecture": arch,
        "dtype": dtype,
        "seed": seed,
        "rope_style": "hf_rotate_half",
        "rms_norm_eps_placement": "inside_sqrt",
        "prompts": prompts_out,
    }

    config_bytes = (json.dumps(cfg, indent=2) + "\n").encode("utf-8")
    expected_bytes = (json.dumps(expected_obj, indent=2) + "\n").encode("utf-8")

    out_files["config.json"] = config_bytes
    out_files["expected.json"] = expected_bytes
    return out_files


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate or verify tiny Llama test fixtures.")
    parser.add_argument("--out", required=True, help="Output fixture directory.")
    parser.add_argument("--dtype", choices=["f32", "bf16", "f16"], default="f32", help="Weight dtype.")
    parser.add_argument("--seed", type=int, default=42, help="SplitMix64 PRNG seed.")
    parser.add_argument("--shards", type=int, default=1, help="Number of safetensors shards.")
    parser.add_argument("--arch", choices=["llama", "qwen2", "qwen3"], default="llama", help="Architecture variant.")
    parser.add_argument("--tie", action="store_true", help="Tie word embeddings and omit lm_head.weight.")
    parser.add_argument("--check", action="store_true", help="Compare generated bytes against committed files.")
    args = parser.parse_args()

    files = generate_fixture_bytes(args.dtype, args.seed, args.shards, args.arch, args.tie)

    if args.check:
        ok = True
        for fname, expected in files.items():
            path = os.path.join(args.out, fname)
            if not os.path.exists(path):
                print(f"MISSING: {path}", file=sys.stderr)
                ok = False
                continue
            with open(path, "rb") as f:
                actual = f.read()
            if actual != expected:
                print(
                    f"MISMATCH: {path} (actual sha256={sha256_hex(actual)}, "
                    f"expected sha256={sha256_hex(expected)})",
                    file=sys.stderr,
                )
                ok = False
            else:
                print(f"OK {path} ({len(actual)} bytes, sha256={sha256_hex(actual)})")
        return 0 if ok else 1

    os.makedirs(args.out, exist_ok=True)
    for fname, data in files.items():
        path = os.path.join(args.out, fname)
        with open(path, "wb") as f:
            f.write(data)
        print(f"WROTE {path} ({len(data)} bytes, sha256={sha256_hex(data)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
