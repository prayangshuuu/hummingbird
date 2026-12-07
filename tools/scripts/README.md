# Fixture & Oracle Scripts

Scripts in this directory generate deterministic test fixtures offline using only the Python standard library.

## Tiny Llama fixtures (`make_tiny_model.py`)

`make_tiny_model.py` builds a tiny 2-layer GQA Llama-architecture model (`vocab_size=256`, `hidden_size=64`, `intermediate_size=128`, `num_attention_heads=4`, `num_key_value_heads=2`, `head_dim=16`) with deterministic SplitMix64 weights, writes Hugging Face `config.json` + `model.safetensors`, and runs a pure-Python float64 reference forward pass (on the dequantized weights) to write `expected.json`.

### Regenerate fixtures

```sh
python3 tools/scripts/make_tiny_model.py --out tests/fixtures/tiny_llama --dtype f32
python3 tools/scripts/make_tiny_model.py --out tests/fixtures/tiny_llama_bf16 --dtype bf16
python3 tools/scripts/make_tiny_model.py --out tests/fixtures/tiny_llama_sharded --shards 2
```

### Verify committed fixtures byte-for-byte

```sh
python3 tools/scripts/make_tiny_model.py --out tests/fixtures/tiny_llama --check
python3 tools/scripts/make_tiny_model.py --out tests/fixtures/tiny_llama_bf16 --dtype bf16 --check
python3 tools/scripts/make_tiny_model.py --out tests/fixtures/tiny_llama_sharded --shards 2 --check
```

## Single-matmul fixture (`generate_tiny_model.py`)

`generate_tiny_model.py` generated the minimal 4x4 single-matmul fixture committed at `tests/fixtures/single_matmul/model.safetensors` for `e2e_single_matmul` and `runtime` session tests.
