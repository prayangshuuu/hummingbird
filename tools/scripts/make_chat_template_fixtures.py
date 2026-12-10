#!/usr/bin/env python3
"""Generate deterministic chat-template golden fixtures (stdlib only).

Matches HuggingFace transformers apply_chat_template behavior for:
  - chatml (Qwen2/2.5/3, SmolLM2)
  - llama3 (Llama-3/3.1/3.2)
  - llama2 (Llama-2 / Mistral [INST])
  - zephyr (Zephyr / TinyLlama)
  - gemma (Gemma / Gemma-2 / Gemma-3)
  - raw (no template)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any


def fmt_chatml(msgs: list[dict[str, str]], add_gen: bool) -> str:
    out = []
    for m in msgs:
        out.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
    if add_gen:
        out.append("<|im_start|>assistant\n")
    return "".join(out)


def fmt_llama3(msgs: list[dict[str, str]], add_gen: bool) -> str:
    out = ["<|begin_of_text|>"]
    for m in msgs:
        out.append(
            f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n{m['content'].strip()}<|eot_id|>"
        )
    if add_gen:
        out.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
    return "".join(out)


def fmt_llama2(msgs: list[dict[str, str]], _add_gen: bool) -> str:
    sys_msg = None
    start = 0
    if msgs and msgs[0]["role"] == "system":
        sys_msg = msgs[0]["content"]
        start = 1
    out = []
    for i in range(start, len(msgs)):
        m = msgs[i]
        c = m["content"].strip()
        if m["role"] == "assistant":
            out.append(f" {c} </s>")
        else:
            if i == start and sys_msg is not None:
                c = f"<<SYS>>\n{sys_msg}\n<</SYS>>\n\n{c}"
            out.append(f"<s>[INST] {c} [/INST]")
    return "".join(out)


def fmt_zephyr(msgs: list[dict[str, str]], add_gen: bool) -> str:
    out = []
    for m in msgs:
        out.append(f"<|{m['role']}|>\n{m['content']}</s>\n")
    if add_gen:
        out.append("<|assistant|>\n")
    return "".join(out)


def fmt_gemma(msgs: list[dict[str, str]], add_gen: bool) -> str:
    sys_msg = None
    start = 0
    if msgs and msgs[0]["role"] == "system":
        sys_msg = msgs[0]["content"]
        start = 1
    out = []
    for i in range(start, len(msgs)):
        m = msgs[i]
        role = "model" if m["role"] == "assistant" else m["role"]
        content = m["content"]
        if i == start and sys_msg is not None and role == "user":
            content = f"{sys_msg}\n\n{content}"
        out.append(f"<start_of_turn>{role}\n{content}<end_of_turn>\n")
    if add_gen:
        out.append("<start_of_turn>model\n")
    return "".join(out)


def fmt_raw(msgs: list[dict[str, str]], _add_gen: bool) -> str:
    return "".join(m["content"] for m in msgs)


FORMATTERS = {
    "chatml": fmt_chatml,
    "llama3": fmt_llama3,
    "llama2": fmt_llama2,
    "zephyr": fmt_zephyr,
    "gemma": fmt_gemma,
    "raw": fmt_raw,
}


def build_payload() -> dict[str, Any]:
    conversations: list[dict[str, Any]] = [
        {
            "name": "single_user_gen",
            "add_generation_prompt": True,
            "messages": [{"role": "user", "content": "Hello!"}],
        },
        {
            "name": "multi_turn_sys_gen",
            "add_generation_prompt": True,
            "messages": [
                {"role": "system", "content": "You are concise."},
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello!"},
                {"role": "user", "content": "2+2?"},
            ],
        },
        {
            "name": "multi_turn_no_gen_prompt",
            "add_generation_prompt": False,
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "Ping"},
                {"role": "assistant", "content": "Pong"},
            ],
        },
    ]

    cases: list[dict[str, Any]] = []
    for tpl, fn in FORMATTERS.items():
        for conv in conversations:
            cases.append(
                {
                    "template": tpl,
                    "name": conv["name"],
                    "add_generation_prompt": conv["add_generation_prompt"],
                    "messages": conv["messages"],
                    "expected": fn(conv["messages"], conv["add_generation_prompt"]),
                }
            )
    return {"schema_version": 1, "cases": cases}


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate chat template golden fixtures.")
    parser.add_argument(
        "--out",
        default="tests/fixtures/chat_templates/expected.json",
        help="Output JSON path.",
    )
    parser.add_argument("--check", action="store_true", help="Verify existing file matches.")
    args = parser.parse_args()

    text = json.dumps(build_payload(), indent=2, ensure_ascii=False) + "\n"
    if args.check:
        if not os.path.isfile(args.out):
            print(f"MISSING: {args.out}", file=sys.stderr)
            return 1
        with open(args.out, "r", encoding="utf-8") as f:
            if f.read() != text:
                print(f"MISMATCH: {args.out}", file=sys.stderr)
                return 1
        print(f"OK {args.out}")
        return 0

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"WROTE {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
