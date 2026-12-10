#!/usr/bin/env python3
"""Generate small deterministic HF tokenizer.json fixtures (stdlib-only).

Creates:
  - tests/fixtures/tok_bytelevel/: GPT-2-style byte-level BPE (~300 tokens, ~50 merges, "a b" format)
  - tests/fixtures/tok_spm/:       Llama-2-style SentencePiece BPE (~310 tokens, ~50 merges, ["a","b"] format)
"""

import argparse
import hashlib
import json
import os
import sys


def gpt2_bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def build_tok_bytelevel() -> dict[str, bytes]:
    b2u = gpt2_bytes_to_unicode()
    vocab: dict[str, int] = {}
    idx = 0
    # 256 byte-level base tokens
    for b in range(256):
        vocab[b2u[b]] = idx
        idx += 1

    # Helper to convert UTF-8 text into byte-level symbols
    def to_bl(s: str) -> str:
        return "".join(b2u[byte] for byte in s.encode("utf-8"))

    # Construct ~50 realistic merges over GPT-2 byte-level symbols
    merge_specs = [
        ("t", "h"),
        ("h", "e"),
        ("th", "e"),
        ("i", "n"),
        ("a", "n"),
        ("e", "r"),
        ("o", "n"),
        ("r", "e"),
        ("e", "d"),
        ("s", "t"),
        (" ", "t"),
        (" t", "h"),
        (" th", "e"),
        (" ", "a"),
        (" ", "i"),
        (" i", "n"),
        (" ", "w"),
        (" w", "o"),
        ("h", "a"),
        ("l", "l"),
        ("h", "el"),  # fallback skip unless defined; let's build cleanly below!
    ]
    # Build clean step-by-step merge pairs where each piece is guaranteed in vocab.
    clean_pairs: list[tuple[str, str]] = [
        ("t", "h"),
        ("th", "e"),
        ("i", "n"),
        ("a", "n"),
        ("e", "r"),
        ("o", "n"),
        ("r", "e"),
        ("e", "d"),
        ("s", "t"),
        ("h", "e"),
        ("l", "l"),
        ("o", "r"),
        ("w", "o"),
        ("wo", "r"),
        ("l", "d"),
        ("he", "ll"),
        ("hell", "o"),
        ("wor", "ld"),
        (" ", "t"),
        (" t", "he"),
        (" ", "a"),
        (" ", "w"),
        (" w", "or"),
        (" ", "h"),
        (" ", "hello"),
        (" ", "i"),
        (" i", "n"),
        ("c", "a"),
        ("t", "s"),
        ("ca", "t"),
        ("cat", "s"),
        ("d", "o"),
        ("do", "g"),
        ("p", "y"),
        ("th", "on"),
        ("py", "thon"),
        ("0", "0"),
        ("1", "2"),
        ("2", "3"),
        ("\x0a", "\x0a"),
        (" ", " "),
        ("  ", "  "),
        (",", " "),
        (".", " "),
        ("=", " "),
        ("!", "!"),
        ("?", "?"),
        ("e", "s"),
        ("in", "g"),
        ("the", " "),
        ("an", "d"),
        ("f", "o"),
        ("fo", "r"),
    ]

    merges: list[str] = []
    for raw_a, raw_b in clean_pairs:
        a = to_bl(raw_a)
        b = to_bl(raw_b)
        ab = a + b
        assert a in vocab and b in vocab, f"missing base piece for {raw_a!r} + {raw_b!r}"
        if ab not in vocab:
            vocab[ab] = idx
            idx += 1
        merges.append(f"{a} {b}")

    eos_id = idx
    bos_id = idx + 1
    unk_id = idx + 2
    added_tokens = [
        {
            "id": eos_id,
            "content": "<|endoftext|>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        },
        {
            "id": bos_id,
            "content": "<|bos|>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        },
        {
            "id": unk_id,
            "content": "<|unk|>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        },
    ]

    gpt2_pattern = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
    tok_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": gpt2_pattern},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": False,
                    "use_regex": False,
                },
            ],
        },
        "post_processor": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        },
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
            "use_regex": False,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": "<|unk|>",
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": merges,
        },
    }

    tok_cfg = {
        "bos_token": "<|bos|>",
        "eos_token": "<|endoftext|>",
        "unk_token": "<|unk|>",
        "add_bos_token": False,
        "add_eos_token": False,
        "chat_template": "{% for m in messages %}{{ m['role'] + ': ' + m['content'] + '\n' }}{% endfor %}",
    }

    # Pure-Python GPT-2 pretokenizer + byte-level BPE (for PROMT 17+)
    import unicodedata

    ws_cps = frozenset(
        list(range(0x0009, 0x000E))
        + [0x0020, 0x0085, 0x00A0, 0x1680]
        + list(range(0x2000, 0x200B))
        + [0x2028, 0x2029, 0x202F, 0x205F, 0x3000]
    )

    def is_let(ch: str) -> bool:
        return unicodedata.category(ch)[0] == "L"

    def is_num(ch: str) -> bool:
        return unicodedata.category(ch)[0] == "N"

    def is_ws(ch: str) -> bool:
        return ord(ch) in ws_cps

    def py_pretok_gpt2(s: str) -> list[str]:
        out: list[str] = []
        pos = 0
        n = len(s)
        while pos < n:
            matched = None
            for c in ("'s", "'t", "'re", "'ve", "'m", "'ll", "'d"):
                if s.startswith(c, pos):
                    matched = c
                    break
            if matched is not None:
                out.append(matched)
                pos += len(matched)
                continue
            p = pos + 1 if (s[pos] == " " and pos + 1 < n) else pos
            if is_let(s[p]):
                end = p + 1
                while end < n and is_let(s[end]):
                    end += 1
                out.append(s[pos:end])
                pos = end
                continue
            if is_num(s[p]):
                end = p + 1
                while end < n and is_num(s[end]):
                    end += 1
                out.append(s[pos:end])
                pos = end
                continue
            if not is_ws(s[p]) and not is_let(s[p]) and not is_num(s[p]):
                end = p + 1
                while end < n and not is_ws(s[end]) and not is_let(s[end]) and not is_num(s[end]):
                    end += 1
                out.append(s[pos:end])
                pos = end
                continue
            end = pos
            while end < n and is_ws(s[end]):
                end += 1
            if end < n and (end - pos) >= 2:
                end -= 1
            out.append(s[pos:end])
            pos = end
        return out

    merge_ranks: dict[tuple[str, str], int] = {}
    for rank, m in enumerate(merges):
        a, b = m.split(" ")
        merge_ranks[(a, b)] = rank

    def py_bpe_encode_chunk(chunk_text: str) -> list[int]:
        raw = chunk_text.encode("utf-8")
        if not raw:
            return []
        syms = [b2u[b] for b in raw]
        while len(syms) >= 2:
            best_rank = None
            best_idx = -1
            for i in range(len(syms) - 1):
                r = merge_ranks.get((syms[i], syms[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_idx = i
            if best_rank is None:
                break
            syms = syms[:best_idx] + [syms[best_idx] + syms[best_idx + 1]] + syms[best_idx + 2 :]
        return [vocab[s] for s in syms]

    def py_encode_text(text: str) -> list[int]:
        ids: list[int] = []
        for ch in py_pretok_gpt2(text):
            ids.extend(py_bpe_encode_chunk(ch))
        return ids

    test_strings = [
        "hello",
        "hello world",
        "the cat and the dog",
        "python 00123?!",
        "café",
        "中文",
        "😀🎉",
        "hello 中文 😀 and the cats!",
        "    \n\n",
    ]
    expected_cases = [{"text": s, "ids": py_encode_text(s)} for s in test_strings]

    return {
        "tokenizer.json": (json.dumps(tok_json, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
        "tokenizer_config.json": (json.dumps(tok_cfg, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
        "expected.json": (json.dumps({"cases": expected_cases}, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
    }


def build_tok_spm() -> dict[str, bytes]:
    vocab: dict[str, int] = {
        "<unk>": 0,
        "<s>": 1,
        "</s>": 2,
    }
    idx = 3
    for b in range(256):
        vocab[f"<0x{b:02X}>"] = idx
        idx += 1

    # Metaspace + printable ASCII + selected non-ASCII letters
    base_chars = ["▁"] + list(
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?;:'\"-_/()[]{}+=* \n"
    )
    # Remove literal space from SPM base chars since spaces become '▁' (keeps byte fallback distinct too)
    for ch in base_chars:
        if ch == " ":
            continue
        if ch not in vocab:
            vocab[ch] = idx
            idx += 1

    spm_pairs: list[tuple[str, str]] = [
        ("t", "h"),
        ("th", "e"),
        ("h", "e"),
        ("▁", "t"),
        ("▁t", "he"),
        ("i", "n"),
        ("a", "n"),
        ("e", "r"),
        ("o", "n"),
        ("r", "e"),
        ("l", "l"),
        ("he", "ll"),
        ("hell", "o"),
        ("▁", "h"),
        ("▁", "hello"),
        ("w", "o"),
        ("r", "l"),
        ("l", "d"),
        ("wo", "rl"),
        ("worl", "d"),
        ("▁", "w"),
        ("▁", "world"),
        ("▁", "a"),
        ("▁a", "n"),
        ("▁", "i"),
        ("▁i", "n"),
        ("e", "d"),
        ("s", "t"),
        ("o", "r"),
        ("▁", "▁"),
        ("c", "a"),
        ("ca", "t"),
        ("d", "o"),
        ("do", "g"),
        ("▁", "c"),
        ("▁", "cat"),
        ("▁", "d"),
        ("▁", "dog"),
        ("1", "2"),
        ("12", "3"),
        ("t", "e"),
        ("te", "st"),
        ("▁", "te"),
        ("in", "g"),
        ("p", "y"),
        ("t", "h"),
        ("py", "th"),
        ("o", "n"),
        ("pyth", "on"),
        ("▁", "p"),
        ("▁", "py"),
        ("a", "r"),
        ("▁", "s"),
    ]

    merges: list[list[str]] = []
    for a, b in spm_pairs:
        ab = a + b
        assert a in vocab and b in vocab, f"missing SPM base piece {a!r} + {b!r}"
        if ab not in vocab:
            vocab[ab] = idx
            idx += 1
        merges.append([a, b])

    added_tokens = [
        {
            "id": 0,
            "content": "<unk>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        },
        {
            "id": 1,
            "content": "<s>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        },
        {
            "id": 2,
            "content": "</s>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        },
    ]

    tok_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": {
            "type": "Sequence",
            "normalizers": [
                {"type": "Prepend", "prepend": "▁"},
                {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
            ],
        },
        "pre_tokenizer": None,
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "<s>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
            ],
            "pair": [
                {"SpecialToken": {"id": "<s>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "<s>", "type_id": 1}},
                {"Sequence": {"id": "B", "type_id": 1}},
            ],
            "special_tokens": {
                "<s>": {"id": "<s>", "ids": [1], "tokens": ["<s>"]},
                "</s>": {"id": "</s>", "ids": [2], "tokens": ["</s>"]},
            },
        },
        "decoder": {
            "type": "Sequence",
            "decoders": [
                {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
                {"type": "ByteFallback"},
                {"type": "Fuse"},
                {"type": "Strip", "content": " ", "start": 1, "stop": 0},
            ],
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": "<unk>",
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": True,
            "byte_fallback": True,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": merges,
        },
    }

    tok_cfg = {
        "bos_token": "<s>",
        "eos_token": "</s>",
        "unk_token": "<unk>",
        "add_bos_token": True,
        "add_eos_token": False,
        "chat_template": "llama2_tiny",
    }

    # Pure-Python SentencePiece-style BPE reference encoder (for PROMT 18)
    spm_ranks: dict[tuple[str, str], int] = {}
    for rank, (a, b) in enumerate(merges):
        if (a, b) not in spm_ranks:
            spm_ranks[(a, b)] = rank

    def py_spm_encode_chunk(chunk: str) -> list[int]:
        if not chunk:
            return []
        syms = list(chunk)
        while len(syms) >= 2:
            best_rank = None
            best_idx = -1
            for i in range(len(syms) - 1):
                r = spm_ranks.get((syms[i], syms[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_idx = i
            if best_idx < 0:
                break
            syms = syms[:best_idx] + [syms[best_idx] + syms[best_idx + 1]] + syms[best_idx + 2 :]
        ids: list[int] = []
        for s in syms:
            if s in vocab:
                ids.append(vocab[s])
            else:
                for b in s.encode("utf-8"):
                    ids.append(vocab[f"<0x{b:02X}>"])
        return ids

    def py_spm_encode_text(text: str, add_bos: bool = True) -> list[int]:
        out: list[int] = []
        if add_bos:
            out.append(vocab["<s>"])
        if not text:
            return out
        norm = "▁" + text.replace(" ", "▁")
        out.extend(py_spm_encode_chunk(norm))
        return out

    spm_test_strings = [
        "",
        "hello",
        "hello world",
        " leading space",
        "multiple   spaces",
        "line1\nline2\n",
        "café",
        "中文",
        "😀",
        "the cat and dog test python 123",
    ]
    spm_expected_cases = [{"text": s, "ids": py_spm_encode_text(s)} for s in spm_test_strings]

    return {
        "tokenizer.json": (json.dumps(tok_json, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
        "tokenizer_config.json": (json.dumps(tok_cfg, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
        "expected.json": (json.dumps({"cases": spm_expected_cases}, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
    }


def build_tiny_llama_tok() -> dict[str, bytes]:
    b2u = gpt2_bytes_to_unicode()
    vocab = {b2u[b]: b for b in range(256)}
    tok_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [],
        "normalizer": None,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
            "use_regex": False,
        },
        "post_processor": None,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
            "use_regex": False,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "vocab": vocab,
            "merges": [],
        },
    }
    return {
        "tokenizer.json": (json.dumps(tok_json, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
    }


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate or verify tiny HF tokenizer fixtures.")
    parser.add_argument("--base-dir", default="tests/fixtures", help="Base fixtures directory.")
    parser.add_argument("--check", action="store_true", help="Check generated bytes against disk.")
    args = parser.parse_args()

    suites = {
        "tok_bytelevel": build_tok_bytelevel(),
        "tok_spm": build_tok_spm(),
        "tiny_llama": build_tiny_llama_tok(),
    }

    ok = True
    for name, files in suites.items():
        subdir = os.path.join(args.base_dir, name)
        if not args.check:
            os.makedirs(subdir, exist_ok=True)
        for fname, data in files.items():
            path = os.path.join(subdir, fname)
            if args.check:
                if not os.path.exists(path):
                    print(f"MISSING: {path}", file=sys.stderr)
                    ok = False
                    continue
                with open(path, "rb") as f:
                    actual = f.read()
                if actual != data:
                    print(f"MISMATCH: {path}", file=sys.stderr)
                    ok = False
                else:
                    print(f"OK {path} ({len(actual)} bytes, sha256={sha256_hex(actual)})")
            else:
                with open(path, "wb") as f:
                    f.write(data)
                print(f"WROTE {path} ({len(data)} bytes, sha256={sha256_hex(data)})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
