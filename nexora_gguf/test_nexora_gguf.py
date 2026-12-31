#!/usr/bin/env python3
"""Verify NexoraAI-V15-Nano.gguf loads in llama.cpp, matches NumPy logits, and generates text."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
from llama_cpp import Llama

from tokenizer import NexoraTokenizer
from train_nexora import build_rope, forward_logits


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    gguf_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/home/pratik/Downloads/NexoraAI-V15-Nano.gguf")
    ckpt_path = root / "learning" / "checkpoints" / "active_model.npz"
    tok_path = root / "nexora_gguf" / "tokenizer.json"

    tok = NexoraTokenizer.load(tok_path)
    raw = np.load(str(ckpt_path), allow_pickle=True)
    cfg = raw["config"].item()
    params = {k: raw[k].astype(np.float32) for k in raw.files if k != "config"}
    cos, sin = build_rope(int(cfg["max_seq_len"]), int(cfg["head_dim"]), float(cfg.get("rope_base", 10000.0)))

    # Parity check on fixed token sequence [BOS, 3+ord('N'), 3+ord('e'), 3+ord('x')]
    test_ids = [1, 3 + ord("N"), 3 + ord("e"), 3 + ord("x")]
    np_logits = forward_logits(params, cfg, cos, sin, test_ids)[-1]

    llm = Llama(model_path=str(gguf_path), n_ctx=256, logits_all=True, verbose=False)
    llm.reset()
    llm.eval(test_ids)
    gguf_logits = np.array(llm._scores[len(test_ids) - 1], dtype=np.float32)

    max_diff = float(np.max(np.abs(np_logits - gguf_logits)))
    corr = float(np.corrcoef(np_logits, gguf_logits)[0, 1])
    top_np = int(np.argmax(np_logits))
    top_gguf = int(np.argmax(gguf_logits))
    print(f"Parity check: corr={corr:.6f}, max_abs_diff={max_diff:.6f}, top1_np={top_np}, top1_gguf={top_gguf}")

    # Test generation using our exact tokenizer IDs
    prompt = "User: Who are you?\nNexora:"
    p_ids = tok.encode(prompt, add_bos=True)
    gen_ids: list[int] = []
    cur = list(p_ids)
    for _ in range(32):
        llm.reset()
        llm.eval(cur)
        logits = np.array(llm._scores[len(cur) - 1], dtype=np.float32)
        next_id = int(np.argmax(logits))
        if next_id == tok.EOS_ID:
            break
        gen_ids.append(next_id)
        cur.append(next_id)

    print(f"Prompt: {prompt!r}")
    print(f"Generated: {tok.decode(gen_ids)!r}")


if __name__ == "__main__":
    main()
