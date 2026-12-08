#!/usr/bin/env python3
"""Generate HuggingFace tokenizer conformance cases JSON (~200 strings) using HF tokenizers.

Usage:
  python3 tools/oracle/gen_tokenizer_cases.py <tokenizer_json_or_dir> -o <cases_out.json>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any


def build_base_corpus() -> list[str]:
    strings: list[str] = [
        "",
        " ",
        "  ",
        "   ",
        "\t",
        "\n",
        "\r\n",
        "\n\n\n",
        "   \n\n\t  ",
        "a",
        "Z",
        "0",
        "!",
        "hello",
        " hello",
        "hello ",
        "  hello  world  ",
        "hello\tworld",
        "hello\nworld\n",
        "hello\r\nworld",
        "Hello, world!",
        "The quick brown fox jumps over the lazy dog.",
        "I'm sure you'll find it's what we've always wanted, isn't it?",
        "She'd said they're going; you'd better hurry.",
        "In 2025, 1,234,567 tokens cost $0.0042 per 1k units (approx. 99.9%).",
        "Wait... what?! Really?! No way — impossible!",
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{\"ok\":true}",
        "   leading spaces and trailing spaces   ",
        "multiple     internal     spaces",
        "\t\tindented\twith\ttabs\n  and  spaces",
        "hyphenated-well-known-state-of-the-art-compound",
        "camelCaseIdentifier snake_case_identifier SCREAMING_SNAKE_CASE",
        "123 1234 12345 123456 1234567 12345678 1234567890",
        "0 1 2 3 4 5 6 7 8 9 10 42 99 100 999 1000 65535 4294967296",
        "3.14159265358979323846 2.718281828459045 1e-9 -0.000123",
    ]

    # Prose & dialogue samples
    prose = [
        "Language models process sequences of discrete subword identifiers efficiently.",
        "Subword tokenization bridges the gap between character streams and fixed vocabularies.",
        "Byte-level BPE guarantees zero unknown tokens for arbitrary UTF-8 byte sequences.",
        "SentencePiece preserves whitespace reversibility via explicit metaspace markers.",
        "Streaming decoders must buffer incomplete multi-byte UTF-8 prefixes across chunks.",
        "Do not split right before a newline or inside a contraction like don't or we'll.",
        "Quote: \"To be, or not to be—that is the question.\" — Hamlet",
        "Parentheses (nested [square {curly <angle>} brackets] inside) work cleanly.",
        "Paths: /usr/local/bin/hb-cli, C:\\Users\\Admin\\models\\weights.safetensors",
        "URLs: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct?tab=files#readme",
        "Emails: user.name+tag@example-domain.org, support@hummingbird.dev",
        "Dates: 2026-12-08T17:00:00Z, Jan 1st 1970, Q4 FY2026",
        "Abbreviations: e.g., i.e., etc., U.S.A., Ph.D., vs., Prof. Smith",
        "Markdown **bold**, *italic*, `inline code`, and [link](https://example.com).",
        "JSON payload: {\"id\": 42, \"items\": [\"alpha\", \"beta\", null, false, 3.5]}",
        "CSV row: \"Doe, Jane\",34,\"New York, NY\",true",
        "YAML block:\nname: hummingbird\nversion: 0.1.0\ntags:\n  - moe\n  - c17\n",
        "SQL: SELECT id, name FROM models WHERE params_b >= 70.0 ORDER BY id DESC LIMIT 10;",
        "Shell: HB_MODELS_DIR=$PWD/models ctest --preset dev-make -L conformance",
        "Regex test: ^[A-Za-z0-9_]+(?:-[A-Za-z0-9_]+)*$",
    ]
    strings.extend(prose)

    # Code samples
    code = [
        "int main(void) {\n    printf(\"hello\\n\");\n    return 0;\n}",
        "for (size_t i = 0; i < n; ++i) { sum += a[i] * b[i]; }",
        "#include <stdint.h>\ntypedef uint32_t hbi_token_id;",
        "static inline float dot_f32(const float *x, const float *y, size_t n);",
        "def fib(n: int) -> int:\n    return n if n < 2 else fib(n - 1) + fib(n - 2)",
        "async def stream(items): return [x async for x in items if x is not None]",
        "class MoERouter:\n    def __init__(self, k: int = 2): self.top_k = k",
        "lambda x, y=1: (x ** 2 + y ** 2) ** 0.5",
        "fn main() { let v: Vec<i32> = (0..10).filter(|x| x % 2 == 0).collect(); }",
        "match res { Ok(val) => println!(\"{val:?}\"), Err(e) => eprintln!(\"{e}\") }",
        "const fetchJSON = async (url) => (await fetch(url)).json();",
        "switch (kind) { case A: break; default: return HBI_ERR_UNSUPPORTED; }",
        "/* Multi-line\n * C comment */\n// single line comment\n",
        "array[idx + 1] <<= (shift & 0x1F) | flag;",
        "template<typename T> concept Numeric = std::is_arithmetic_v<T>;",
    ]
    strings.extend(code)

    # Math & technical symbols
    math = [
        "f(x) = ∑_{i=1}^{n} w_i · x_i + b",
        "∀ε > 0, ∃δ > 0 : |x - x₀| < δ ⇒ |f(x) - L| < ε",
        "∫_{-∞}^{∞} e^{-x²} dx = √π",
        "∇ × E = -∂B/∂t,   ∇ · B = 0",
        "softmax(x)_i = exp(x_i) / Σ_j exp(x_j)",
        "O(n log n) vs Θ(n²) vs Ω(1)",
        "≈ ≠ ≤ ≥ ± × ÷ ∞ ∂ √ ∈ ∉ ⊂ ⊆ ∪ ∩ → ↔ ⇒ ⇔",
        "α β γ δ ε θ λ μ π ρ σ φ ψ ω Γ Δ Θ Λ Σ Φ Ψ Ω",
        "10² + 20³ ≠ 30⁴, ½ + ⅓ + ⅙ = 1",
        "Temperature: 23.5°C / 74.3°F / 296.65 K",
    ]
    strings.extend(math)

    # Multilingual UTF-8 & diacritics
    multilingual = [
        "café naïve résumé fiancé crème brûlée jalapeño piñata",
        "Übergrößenträger Straße Weißbier München Köln Düsseldorf",
        "¡Hola, señorita! ¿Cómo estás hoy?",
        "São Paulo, coração, ação, programação em português",
        "Zażółć gęślą jaźń — Polish pangram",
        "Příliš žluťoučký kůň úpěl ďábelské ódy",
        "中文测试：人工智能与大语言模型推理引擎。",
        "繁體中文測試：高效能跨平台計算框架。",
        "日本語のテスト：東京の桜はとても綺麗です。カタカナ・ひらがな・漢字。",
        "한국어 테스트: 다람쥐 헌 쳇바퀴에 타고파.",
        "العربية: مرحبا بكم في اختبار المحلل اللغوي.",
        "עברית: בדיקת קידוד ופענוח טקסט.",
        "Русский текст: Съешь же ещё этих мягких французских булок, да выпей чаю.",
        "Ελληνικά: Ταχίστη αλώπηξ βαφής ψημένη γη, δρασκελίζει υπέρ νωθρού κυνός.",
        "हिन्दी: नमस्ते दुनिया, यह एक परीक्षण वाक्य है।",
        "ไทย: สวัสดีครับ ทดสอบการตัดคำภาษาไทย",
        "Tiếng Việt: Chào mừng bạn đến với bài kiểm tra bộ tách từ.",
        "Mixed: English + 中文 + 日本語 + 한국어 + café + 😀!",
        "Mixed code comment: // 計算 attention weights για layer 0",
        "NFC composed vs NFD: café vs cafe\u0301",
    ]
    strings.extend(multilingual)

    # Emoji & complex grapheme clusters
    emoji = [
        "😀",
        "🚀🔥✨🎉💡🦀⚙️🧠",
        "hello 😀 world 🚀!",
        "👍🏻 👍🏼 👍🏽 👍🏾 👍🏿",
        "👨‍👩‍👧‍👦 family ZWJ sequence",
        "👩‍🔬🧑‍💻🏳️‍🌈 flags and professions",
        "🇺🇸 🇯🇵 🇫🇷 🇩🇪 🇮🇳",
        "1️⃣ 2️⃣ 3️⃣ #️⃣ *️⃣",
        "❤️❤️❤️💯✅❌⚠️",
        "e\u0301\U0001F92F\U0001F47E\U00002764\uFE0F",
    ]
    strings.extend(emoji)

    # Edge / stress patterns
    edges = [
        "a" * 32,
        " " * 20,
        "▁hello▁world",
        "ĠhelloĠworld",
        "<0x00><0x0A><0xFF>",
        "word1\n\n\nword2\n\n\nword3",
        "    a    b    c    ",
        "...,,,;;;:::!!!???",
        "\"\"\"triple quoted string\"\"\"",
        "'''single triple quoted'''",
        "<|fake_token|> not in vocab usually",
        "line1\n  line2\n    line3\n      line4",
        "0xDEADBEEF 0x00000001 0b10101010",
        "a+b-c*d/e%f=g<h>i&j|k^l~m",
        "a'b'c'd'e'f'g",
        "'s 't 're 've 'm 'll 'd",
        "don't won't can't shouldn't couldn't would've they've",
        "I'M THEY'RE WE'LL YOU'D",
        "  's   't   12345abc  abc12345  ",
        "\u00a0nonbreaking\u2003emspace\u200bzwsp",
    ]
    strings.extend(edges)

    # Generate additional deterministic structured variations to comfortably reach ~200 cases
    templates = [
        "Prompt #{i}: Summarize section {j} cleanly.",
        "def fn_{i}(x): return x + {j}",
        "Layer {i:02d}: attention_heads={j}, hidden_dim=4096",
        "Item {i}: café #{j} — テスト {i} 😀",
        "  chunk_{i}  ->  value_{j}\n",
    ]
    i = 0
    while len(strings) < 190:
        t = templates[i % len(templates)]
        strings.append(t.format(i=i, j=(i * 7 + 3)))
        i += 1

    # Deduplicate while preserving order
    seen: set[str] = set()
    uniq: list[str] = []
    for s in strings:
        if s not in seen:
            seen.add(s)
            uniq.append(s)
    return uniq


def resolve_tokenizer_json(path_or_dir: str) -> str:
    if os.path.isdir(path_or_dir):
        cand = os.path.join(path_or_dir, "tokenizer.json")
        if os.path.isfile(cand):
            return cand
        raise FileNotFoundError(f"No tokenizer.json in directory: {path_or_dir}")
    if not os.path.isfile(path_or_dir):
        raise FileNotFoundError(f"Missing tokenizer file: {path_or_dir}")
    return path_or_dir


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate HuggingFace tokenizer conformance oracle JSON (~200 strings)."
    )
    parser.add_argument("tokenizer_path", help="Path to tokenizer.json or directory containing it")
    parser.add_argument("-o", "--output", required=True, help="Output cases JSON path")
    args = parser.parse_args()

    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        print(
            "ERROR: HuggingFace 'tokenizers' package is required.\n"
            "Install inside a virtualenv: python3 -m pip install tokenizers",
            file=sys.stderr,
        )
        print(f"ImportError: {exc}", file=sys.stderr)
        return 2

    tok_json_path = resolve_tokenizer_json(args.tokenizer_path)
    tok = Tokenizer.from_file(tok_json_path)

    with open(tok_json_path, "r", encoding="utf-8") as f:
        raw_meta = json.load(f)

    special_contents = [
        t["content"]
        for t in raw_meta.get("added_tokens", [])
        if isinstance(t, dict) and t.get("content")
    ][:12]

    corpus = build_base_corpus()
    if special_contents:
        corpus.append(" ".join(special_contents[:4]))
        for sp in special_contents[:6]:
            corpus.append(f"{sp}Hello world!{sp}")
            corpus.append(f"prefix {sp} suffix")

    cases: list[dict[str, Any]] = []
    for s in corpus:
        enc_sp = tok.encode(s, add_special_tokens=True)
        enc_no = tok.encode(s, add_special_tokens=False)
        cases.append(
            {
                "text": s,
                "ids_with_special": enc_sp.ids,
                "ids_no_special": enc_no.ids,
                "decoded_skip_special": tok.decode(enc_sp.ids, skip_special_tokens=True),
                "decoded_keep_special": tok.decode(enc_sp.ids, skip_special_tokens=False),
            }
        )

    payload = {
        "schema_version": 1,
        "tokenizer_source": os.path.basename(os.path.dirname(os.path.abspath(tok_json_path)))
        or os.path.basename(tok_json_path),
        "case_count": len(cases),
        "cases": cases,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(f"WROTE {args.output} ({len(cases)} cases from {tok_json_path})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
