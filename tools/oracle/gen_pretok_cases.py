#!/usr/bin/env python3
"""Generate expected pre-tokenizer split cases for gpt2, llama3, and qwen2 patterns.

Uses the third-party `regex` library when installed in the environment, falling back
to an exact Unicode reference implementation using stdlib `unicodedata`.
"""

import argparse
import json
import os
import sys
import unicodedata

PAT_GPT2 = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
PAT_LLAMA3 = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
PAT_QWEN2 = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"

WHITE_SPACE = frozenset(
    list(range(0x0009, 0x000E))
    + [0x0020, 0x0085, 0x00A0, 0x1680]
    + list(range(0x2000, 0x200B))
    + [0x2028, 0x2029, 0x202F, 0x205F, 0x3000]
)


def _is_l(ch: str) -> bool:
    return unicodedata.category(ch)[0] == "L"


def _is_n(ch: str) -> bool:
    return unicodedata.category(ch)[0] == "N"


def _is_s(ch: str) -> bool:
    return ord(ch) in WHITE_SPACE


def _is_other(ch: str) -> bool:
    return not _is_s(ch) and not _is_l(ch) and not _is_n(ch)


def ref_split_gpt2(s: str) -> list[str]:
    out = []
    pos, n = 0, len(s)
    while pos < n:
        hit = next((c for c in ("'s", "'t", "'re", "'ve", "'m", "'ll", "'d") if s.startswith(c, pos)), None)
        if hit:
            out.append(hit)
            pos += len(hit)
            continue
        p = pos + 1 if (s[pos] == " " and pos + 1 < n) else pos
        if _is_l(s[p]):
            e = p + 1
            while e < n and _is_l(s[e]):
                e += 1
            out.append(s[pos:e])
            pos = e
            continue
        if _is_n(s[p]):
            e = p + 1
            while e < n and _is_n(s[e]):
                e += 1
            out.append(s[pos:e])
            pos = e
            continue
        if _is_other(s[p]):
            e = p + 1
            while e < n and _is_other(s[e]):
                e += 1
            out.append(s[pos:e])
            pos = e
            continue
        e = pos
        while e < n and _is_s(s[e]):
            e += 1
        if e < n and (e - pos) >= 2:
            e -= 1
        out.append(s[pos:e])
        pos = e
    return out


def ref_split_cl100k(s: str, max_digits: int) -> list[str]:
    out = []
    pos, n = 0, len(s)
    while pos < n:
        hit = None
        if s[pos] == "'" and pos + 2 <= n:
            if s[pos + 1].lower() in ("s", "t", "m", "d"):
                hit = s[pos : pos + 2]
            elif pos + 3 <= n and s[pos + 1 : pos + 3].lower() in ("re", "ve", "ll"):
                hit = s[pos : pos + 3]
        if hit:
            out.append(hit)
            pos += len(hit)
            continue
        if s[pos] not in ("\r", "\n") and not _is_l(s[pos]) and not _is_n(s[pos]) and pos + 1 < n and _is_l(s[pos + 1]):
            e = pos + 2
            while e < n and _is_l(s[e]):
                e += 1
            out.append(s[pos:e])
            pos = e
            continue
        if _is_l(s[pos]):
            e = pos + 1
            while e < n and _is_l(s[e]):
                e += 1
            out.append(s[pos:e])
            pos = e
            continue
        if _is_n(s[pos]):
            e = pos + 1
            while e < n and (e - pos) < max_digits and _is_n(s[e]):
                e += 1
            out.append(s[pos:e])
            pos = e
            continue
        p = pos + 1 if (s[pos] == " " and pos + 1 < n) else pos
        if _is_other(s[p]):
            e = p + 1
            while e < n and _is_other(s[e]):
                e += 1
            while e < n and s[e] in ("\r", "\n"):
                e += 1
            out.append(s[pos:e])
            pos = e
            continue
        e = pos
        last_nl = pos
        while e < n and _is_s(s[e]):
            e += 1
            if s[e - 1] in ("\r", "\n"):
                last_nl = e
        if last_nl > pos:
            out.append(s[pos:last_nl])
            pos = last_nl
            continue
        if e < n and (e - pos) >= 2:
            e -= 1
        out.append(s[pos:e])
        pos = e
    return out


TEST_INPUTS = [
    "I'm don't you're they've we'll she'd HE'S CAN'T",
    "hello  world",
    "hello   \n\n  world",
    "  \r\n  ",
    "12345",
    "0 12 123 1234 123456",
    "café naïve résumé",
    "Привет мир",
    "你好世界 日本語テスト",
    "مرحبا بالعالم",
    "😀🎉🚀",
    "foo!=bar; x+=1\r\n\r\n---",
    "...??!!",
    "trailing   ",
    " 's",
    "3a _word",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate pretokenizer oracle JSON fixture.")
    parser.add_argument("--out", default="tests/fixtures/pretok_cases.json", help="Output JSON path.")
    parser.add_argument("--check", action="store_true", help="Compare against disk file.")
    args = parser.parse_args()

    try:
        import regex as rx  # type: ignore

        c_gpt2 = rx.compile(PAT_GPT2)
        c_llama3 = rx.compile(PAT_LLAMA3)
        c_qwen2 = rx.compile(PAT_QWEN2)
        split_gpt2 = lambda s: c_gpt2.findall(s)
        split_llama3 = lambda s: c_llama3.findall(s)
        split_qwen2 = lambda s: c_qwen2.findall(s)
        engine = f"regex {rx.__version__}"
    except ImportError:
        split_gpt2 = ref_split_gpt2
        split_llama3 = lambda s: ref_split_cl100k(s, 3)
        split_qwen2 = lambda s: ref_split_cl100k(s, 1)
        engine = "unicodedata fallback"

    cases = []
    for text in TEST_INPUTS:
        cases.append(
            {
                "text": text,
                "gpt2": split_gpt2(text),
                "llama3": split_llama3(text),
                "qwen2": split_qwen2(text),
            }
        )

    payload = (json.dumps({"engine": engine, "cases": cases}, indent=2, ensure_ascii=False) + "\n").encode(
        "utf-8"
    )

    if args.check:
        if not os.path.exists(args.out):
            print(f"MISSING: {args.out}", file=sys.stderr)
            return 1
        with open(args.out, "rb") as f:
            actual = f.read()
        if actual != payload:
            print(f"MISMATCH: {args.out}", file=sys.stderr)
            return 1
        print(f"OK {args.out} ({len(cases)} cases, engine={engine})")
        return 0

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(payload)
    print(f"WROTE {args.out} ({len(cases)} cases, engine={engine})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
