#!/usr/bin/env python3
"""Train and apply a SentencePiece-compatible byte-fallback BPE tokenizer (vocab_size=2048)."""
from __future__ import annotations

import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import List, Dict, Tuple

SPACE_PREFIX = "\u2581"  # ▁ used by llama.cpp SentencePiece tokenizer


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
        # SentencePiece-style leading space marker converted to UTF-8 bytes
        normalized = text.replace(" ", SPACE_PREFIX)
        if normalized and not normalized.startswith(SPACE_PREFIX):
            normalized = SPACE_PREFIX + normalized
        raw = normalized.encode("utf-8")
        return [NexoraTokenizer.BYTE_OFFSET + b for b in raw]

    @classmethod
    def train(cls, corpus: str, vocab_size: int = 2048) -> "NexoraTokenizer":
        tokens: List[str] = ["<unk>", "<s>", "</s>"]
        scores: List[float] = [0.0, 0.0, 0.0]
        token_types: List[int] = [2, 3, 3]  # UNKNOWN=2, CONTROL=3

        for b in range(256):
            tokens.append(f"<0x{b:02X}>")
            scores.append(0.0)
            token_types.append(6)  # BYTE=6

        # Work on byte-ID sequences
        ids = cls._pretokenize_bytes(corpus)
        # Keep a byte-string representation for every token ID so we can save clean UTF-8 strings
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
                # Represent partial UTF-8 bytes uniquely if needed
                piece = f"<b:{new_bytes.hex()}>"

            if piece in tok_set:
                # Prevent duplicate strings in GGUF vocab
                piece = f"{piece}_{len(tokens)}"

            new_id = len(tokens)
            tokens.append(piece)
            scores.append(float(-new_id))  # Higher score = earlier merge priority
            token_types.append(1)  # NORMAL=1
            tok_set.add(piece)
            id_to_bytes[new_id] = new_bytes
            merges.append((a, b))

            # Apply merge to ids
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

        # Pad remaining slots up to exact vocab_size so shapes match NexoraAI-V15-Nano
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
        # Apply learned merges in order (fast enough for nano corpus/prompts)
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
    """Gather all available Nexora knowledge text + concise QA examples."""
    parts: List[str] = []

    prompt_file = root / "UNIVERSAL_SYSTEM_PROMPT.md"
    if prompt_file.exists():
        parts.append(prompt_file.read_text(encoding="utf-8", errors="ignore"))

    for mem_dir in ("demo_project_memory", "demo_universal_memory"):
        d = root / mem_dir
        if not d.exists():
            continue
        for jf in sorted(d.glob("*.json")):
            parts.append(jf.read_text(encoding="utf-8", errors="ignore"))
        ep = d / "episodes.jsonl"
        if ep.exists():
            for line in ep.read_text(encoding="utf-8", errors="ignore").splitlines():
                try:
                    obj = json.loads(line)
                    u = obj.get("user") or obj.get("user_message") or ""
                    a = obj.get("assistant") or obj.get("ai_response") or ""
                    if u or a:
                        parts.append(f"User: {u}\nNexora: {a}\n")
                except json.JSONDecodeError:
                    pass

    db_path = root / "memory" / "nexora_memory.db"
    if db_path.exists():
        try:
            con = sqlite3.connect(str(db_path))
            for (tbl,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'"):
                cols = [r[1] for r in con.execute(f'PRAGMA table_info("{tbl}")')]
                text_cols = [c for c in cols if any(k in c.lower() for k in ("content", "text", "user", "assistant", "response", "message", "summary", "key", "value"))]
                if not text_cols:
                    continue
                q = f'SELECT {", ".join(f"{chr(34)}{c}{chr(34)}" for c in text_cols)} FROM "{tbl}"'
                for row in con.execute(q):
                    line = " ".join(str(x) for x in row if x)
                    if line.strip():
                        parts.append(line.strip())
            con.close()
        except Exception:
            pass

    # Core Nexora identity & coding QA examples so nano model learns clear structure
    parts.append(
        """User: Who are you?
Nexora: I am NexoraAI-V15-Nano, a local offline neural language model built for fast reasoning and coding.
User: What is your architecture?
Nexora: I am a 4-layer Llama-style transformer with 128 embedding dimension, 4 attention heads, RoPE, RMSNorm, and SwiGLU.
User: How do I write a Python function?
Nexora: Use def name(args): followed by indented code and a return statement.
User: Write hello world in Python.
Nexora: print("Hello, world!")
User: What is Nexora?
Nexora: Nexora is a local AI system running completely offline without external APIs.
"""
    )

    return "\n\n".join(p.strip() for p in parts if p.strip())
