#!/usr/bin/env python3
"""Train and apply a SentencePiece-compatible byte-fallback BPE tokenizer (vocab_size=2048)."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import List, Dict, Tuple

SPACE_PREFIX = "\u2581"  # ▁ used by llama.cpp SentencePiece tokenizer

CLEAN_NEXORA_CORPUS = """User: Who are you?
Nexora: I am NexoraAI-V15-Nano, a lightweight open-weight Llama-style transformer trained in pure NumPy and exported to GGUF.

User: What is your architecture?
Nexora: I use 4 transformer layers, 128 embedding dimension, 4 attention heads, interleaved RoPE, RMSNorm, SwiGLU FFN, and tied embeddings.

User: Write hello world in Python.
Nexora: print("Hello, world!")

User: How do I define a function in Python?
Nexora: Use def name(args): followed by indented code and a return statement.

User: What is Nexora?
Nexora: NexoraAI is a fully open-source, offline local AI pipeline with zero PyTorch dependency and direct GGUF v3 export.

User: Why GGUF?
Nexora: GGUF is a compact, portable binary format that runs fast on CPU in llama.cpp and right inside the browser.

User: How big is the model?
Nexora: NexoraAI-V15-Nano is 5.1 MB in FP32 with 1.31 million parameters across 38 tensors.

User: What license is NexoraAI?
Nexora: NexoraAI is MIT licensed for both source code and open model weights.

User: How does RoPE work?
Nexora: Rotary Position Embedding rotates query and key pairs by position-dependent angles so attention captures token order.

User: What is RMSNorm?
Nexora: Root Mean Square Normalization scales each hidden vector by its root mean square for fast and stable training.

User: What is SwiGLU?
Nexora: SwiGLU multiplies SiLU(gate(x)) with up(x) before projecting back down, improving transformer expressiveness.

User: Write a Python loop from 0 to 4.
Nexora: for i in range(5): print(i)

User: Write a Python function to add two numbers.
Nexora: def add(a, b): return a + b

User: Hello!
Nexora: Hello! I am NexoraAI-V15-Nano running locally from a GGUF file. Ask me about my architecture or Python basics.

User: Hi Nexora!
Nexora: Hi! I am ready to answer offline using NexoraAI-V15-Nano.gguf.

User: What is your context length?
Nexora: My context length is 256 tokens with a 2048-token byte-fallback BPE vocabulary.

User: Do you need a GPU?
Nexora: No. I train on a regular laptop CPU in pure NumPy and run fast in llama.cpp or a web browser.
"""


class NexoraTokenizer:
    """Minimal byte-fallback BPE tokenizer compatible with GGUF tokenizer.ggml.model='llama'."""

    UNK_ID = 0
    BOS_ID = 1
    EOS_ID = 2
    BYTE_OFFSET = 3  # IDs 3..258 are <0x00>..<0xFF>

    def __init__(
        self,
        tokens: List[str],
        scores: List[float],
        token_types: List[int],
        merges: List[Tuple[int, int]] | None = None,
    ):
        self.tokens = tokens
        self.scores = scores
        self.token_types = token_types
        self.merges = merges or []
        self.tok2id: Dict[str, int] = {t: i for i, t in enumerate(tokens)}
        self.merge_ranks: Dict[Tuple[int, int], int] = {p: i for i, p in enumerate(self.merges)}
        self.vocab_size = len(tokens)

    @staticmethod
    def _pretokenize_bytes(text: str) -> List[int]:
        normalized = text.replace(" ", SPACE_PREFIX)
        if normalized and not normalized.startswith(SPACE_PREFIX):
            normalized = SPACE_PREFIX + normalized
        raw = normalized.encode("utf-8")
        return [NexoraTokenizer.BYTE_OFFSET + b for b in raw]

    @classmethod
    def train(cls, corpus: str, vocab_size: int = 2048) -> "NexoraTokenizer":
        tokens: List[str] = ["<unk>", "<s>", "</s>"]
        scores: List[float] = [0.0, 0.0, 0.0]
        token_types: List[int] = [2, 3, 3]

        for b in range(256):
            tokens.append(f"<0x{b:02X}>")
            scores.append(0.0)
            token_types.append(6)

        ids = cls._pretokenize_bytes(corpus)
        id_to_bytes: Dict[int, bytes] = {cls.BYTE_OFFSET + b: bytes([b]) for b in range(256)}
        merges: List[Tuple[int, int]] = []
        tok_set = set(tokens)

        while len(tokens) < vocab_size:
            pair_counts: Counter[Tuple[int, int]] = Counter()
            for i in range(len(ids) - 1):
                pair_counts[(ids[i], ids[i + 1])] += 1
            if not pair_counts:
                break
            (a, b), freq = pair_counts.most_common(1)[0]
            if freq < 2:
                break

            new_bytes = id_to_bytes[a] + id_to_bytes[b]
            try:
                piece = new_bytes.decode("utf-8")
            except UnicodeDecodeError:
                piece = f"<b:{new_bytes.hex()}>"

            if piece in tok_set:
                piece = f"{piece}_{len(tokens)}"

            new_id = len(tokens)
            tokens.append(piece)
            scores.append(float(-new_id))
            token_types.append(1)
            tok_set.add(piece)
            id_to_bytes[new_id] = new_bytes
            merges.append((a, b))

            new_ids: List[int] = []
            i = 0
            n = len(ids)
            while i < n:
                if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                    new_ids.append(new_id)
                    i += 2
                else:
                    new_ids.append(ids[i])
                    i += 1
            ids = new_ids

        while len(tokens) < vocab_size:
            idx = len(tokens)
            tokens.append(f"<tok_{idx}>")
            scores.append(float(-idx - 1000))
            token_types.append(1)

        return cls(tokens=tokens, scores=scores, token_types=token_types, merges=merges)

    def encode(self, text: str, add_bos: bool = False) -> List[int]:
        if not text:
            return [self.BOS_ID] if add_bos else []
        ids = self._pretokenize_bytes(text)
        for (a, b), rank in self.merge_ranks.items():
            new_id = 259 + rank
            if len(ids) < 2:
                break
            out: List[int] = []
            i = 0
            n = len(ids)
            while i < n:
                if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        if add_bos:
            return [self.BOS_ID] + ids
        return ids

    def decode(self, ids: List[int]) -> str:
        chunks: List[bytes] = []
        for tid in ids:
            if tid in (self.UNK_ID, self.BOS_ID, self.EOS_ID):
                continue
            tok = self.tokens[tid] if 0 <= tid < len(self.tokens) else ""
            if tok.startswith("<0x") and tok.endswith(">") and len(tok) == 6:
                chunks.append(bytes([int(tok[3:5], 16)]))
            elif tok.startswith("<b:") and tok.endswith(">"):
                try:
                    chunks.append(bytes.fromhex(tok[3:-1]))
                except ValueError:
                    pass
            elif tok.startswith("<tok_") and tok.endswith(">"):
                continue
            else:
                chunks.append(tok.encode("utf-8"))
        return b"".join(chunks).decode("utf-8", errors="replace").replace(SPACE_PREFIX, " ")

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": "llama",
            "vocab_size": self.vocab_size,
            "bos_token_id": self.BOS_ID,
            "eos_token_id": self.EOS_ID,
            "unk_token_id": self.UNK_ID,
            "tokens": self.tokens,
            "scores": self.scores,
            "token_types": self.token_types,
            "merges": [[a, b] for a, b in self.merges],
        }
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "NexoraTokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            tokens=payload["tokens"],
            scores=payload["scores"],
            token_types=payload["token_types"],
            merges=[(int(a), int(b)) for a, b in payload.get("merges", [])],
        )


def load_nexora_corpus(root: Path) -> str:
    """Return the clean, curated Nexora QA & coding corpus (no noisy logs or personal data)."""
    custom_file = root / "nexora_gguf" / "corpus.txt"
    if custom_file.exists():
        text = custom_file.read_text(encoding="utf-8").strip()
        if text:
            return text
    return CLEAN_NEXORA_CORPUS.strip()
