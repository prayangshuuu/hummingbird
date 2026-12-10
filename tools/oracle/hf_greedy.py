#!/usr/bin/env python3
"""Generate greedy decoding oracle JSON for a dense HF model (CPU float32).

Requires `transformers` and `torch` inside the developer's virtualenv.
Usage:
  .venv/bin/python tools/oracle/hf_greedy.py models/smollm2-135m-instruct \
      --prompts tests/conformance/prompts_dense.json \
      -o tests/conformance/expected_smollm2.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate CPU f32 greedy oracle JSON.")
    parser.add_argument("model_dir", help="Local HF model directory")
    parser.add_argument("--prompts", default="tests/conformance/prompts_dense.json")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("-o", "--output", required=True)
    args = parser.parse_args()

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    except ImportError as exc:
        print(
            "ERROR: 'transformers' and 'torch' are required in your virtualenv.\n"
            f"ImportError: {exc}",
            file=sys.stderr,
        )
        return 2

    with open(args.prompts, "r", encoding="utf-8") as f:
        prompts_doc = json.load(f)

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    tok_json_path = os.path.join(args.model_dir, "tokenizer.json")
    fast_tok = None
    if os.path.isfile(tok_json_path):
        from tokenizers import Tokenizer

        fast_tok = Tokenizer.from_file(tok_json_path)

    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.float32)
    model.eval()
    model.to("cpu")

    gen_cfg = GenerationConfig(
        max_new_tokens=args.steps,
        do_sample=False,
        repetition_penalty=1.0,
        use_cache=True,
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=tok.eos_token_id,
    )

    results: list[dict[str, Any]] = []
    for item in prompts_doc["prompts"]:
        msgs = item["messages"]
        rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        if fast_tok is not None:
            input_ids = torch.tensor(
                [fast_tok.encode(rendered, add_special_tokens=False).ids],
                dtype=torch.long,
            )
        else:
            enc = tok(rendered, return_tensors="pt", add_special_tokens=False)
            input_ids = enc["input_ids"]

        with torch.no_grad():
            out = model(input_ids=input_ids, use_cache=True)
            first_logits = out.logits[0, -1, :].float()
            top5_vals, top5_idx = torch.topk(first_logits, k=5)

            gen_out = model.generate(
                input_ids=input_ids,
                generation_config=gen_cfg,
            )
            greedy_ids = gen_out[0, input_ids.shape[1] :].tolist()
            text = tok.decode(greedy_ids, skip_special_tokens=True)

        results.append(
            {
                "name": item["name"],
                "messages": msgs,
                "rendered_prompt": rendered,
                "input_ids": [int(x) for x in input_ids[0].tolist()],
                "top5_ids": [int(x) for x in top5_idx.tolist()],
                "top5_logits": [round(float(x), 6) for x in top5_vals.tolist()],
                "greedy_ids": [int(x) for x in greedy_ids],
                "text": text,
            }
        )

    payload = {
        "schema_version": 1,
        "model": os.path.basename(os.path.abspath(args.model_dir)),
        "dtype": "float32",
        "steps": args.steps,
        "prompts": results,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"WROTE {args.output} ({len(results)} prompts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
