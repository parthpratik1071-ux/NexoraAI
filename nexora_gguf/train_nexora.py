#!/usr/bin/env python3
"""
Full-backpropagation pure-NumPy trainer for NexoraAI-V15-Nano (Llama-compatible arch).
Updates ALL 38 tensors: wte (tied LM head), ln_f_w, and all 4 transformer blocks
(norm1_w, q_proj, k_proj, v_proj, out_proj, norm2_w, gate_proj, up_proj, down_proj).
"""
from __future__ import annotations

import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

from tokenizer import NexoraTokenizer, load_nexora_corpus

RMS_EPS = 1e-6


def build_rope(max_seq_len: int, head_dim: int, base: float = 10000.0) -> Tuple[np.ndarray, np.ndarray]:
    inv_freq = 1.0 / (base ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    t = np.arange(max_seq_len, dtype=np.float32)
    freqs = np.outer(t, inv_freq)
    return np.cos(freqs), np.sin(freqs)


def apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Interleaved (NORM) RoPE matching llama.cpp general.architecture='llama'."""
    # x: [H, T, D], cos/sin: [T, D//2]
    T = x.shape[1]
    c = cos[:T][None, :, :]
    s = sin[:T][None, :, :]
    x0 = x[:, :, 0::2]
    x1 = x[:, :, 1::2]
    out = np.empty_like(x)
    out[:, :, 0::2] = x0 * c - x1 * s
    out[:, :, 1::2] = x0 * s + x1 * c
    return out


def apply_rope_backward(dout: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    T = dout.shape[1]
    c = cos[:T][None, :, :]
    s = sin[:T][None, :, :]
    d0 = dout[:, :, 0::2]
    d1 = dout[:, :, 1::2]
    dx = np.empty_like(dout)
    dx[:, :, 0::2] = d0 * c + d1 * s
    dx[:, :, 1::2] = -d0 * s + d1 * c
    return dx


def rmsnorm_fwd(x: np.ndarray, w: np.ndarray) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + RMS_EPS)
    x_hat = x / rms
    return x_hat * w, (x_hat, rms)


def rmsnorm_bwd(dout: np.ndarray, cache: Tuple[np.ndarray, np.ndarray], w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    x_hat, rms = cache
    dw = np.sum(dout * x_hat, axis=0)
    dx_hat = dout * w
    mean_term = np.mean(dx_hat * x_hat, axis=-1, keepdims=True)
    dx = (dx_hat - x_hat * mean_term) / rms
    return dx, dw


def silu_fwd(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    sig = 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))
    return x * sig, sig


def silu_bwd(dout: np.ndarray, x: np.ndarray, sig: np.ndarray) -> np.ndarray:
    return dout * (sig + x * sig * (1.0 - sig))


def forward_backward(
    params: Dict[str, np.ndarray],
    cfg: Dict,
    cos: np.ndarray,
    sin: np.ndarray,
    x_ids: np.ndarray,
    y_ids: np.ndarray,
) -> Tuple[float, Dict[str, np.ndarray]]:
    T = len(x_ids)
    L = int(cfg["num_layers"])
    H = int(cfg["num_heads"])
    D = int(cfg["head_dim"])
    E = int(cfg["embed_dim"])
    scale = 1.0 / math.sqrt(D)

    # Embedding lookup
    x = params["wte"][x_ids].astype(np.float32, copy=True)  # [T, E]

    caches = []
    mask = np.triu(np.ones((T, T), dtype=bool), k=1)

    for i in range(L):
        x_in = x
        h1, n1_cache = rmsnorm_fwd(x_in, params[f"layer_{i}_norm1_w"])
        q = h1 @ params[f"layer_{i}_q_proj"]
        k = h1 @ params[f"layer_{i}_k_proj"]
        v = h1 @ params[f"layer_{i}_v_proj"]

        qh = apply_rope(q.reshape(T, H, D).swapaxes(0, 1), cos, sin)
        kh = apply_rope(k.reshape(T, H, D).swapaxes(0, 1), cos, sin)
        vh = v.reshape(T, H, D).swapaxes(0, 1)

        scores = (qh @ kh.swapaxes(-1, -2)) * scale
        scores = np.where(mask[None, :, :], -1e9, scores)
        scores_shift = scores - np.max(scores, axis=-1, keepdims=True)
        exp_s = np.exp(scores_shift)
        attn = exp_s / (np.sum(exp_s, axis=-1, keepdims=True) + 1e-12)

        ao_h = attn @ vh  # [H, T, D]
        ao = ao_h.swapaxes(0, 1).reshape(T, E)
        attn_out = ao @ params[f"layer_{i}_out_proj"]
        x_mid = x_in + attn_out

        h2, n2_cache = rmsnorm_fwd(x_mid, params[f"layer_{i}_norm2_w"])
        gate_pre = h2 @ params[f"layer_{i}_gate_proj"]
        gate_act, gate_sig = silu_fwd(gate_pre)
        up = h2 @ params[f"layer_{i}_up_proj"]
        ffn_hid = gate_act * up
        ffn_out = ffn_hid @ params[f"layer_{i}_down_proj"]
        x = x_mid + ffn_out

        caches.append((h1, n1_cache, qh, kh, vh, attn, ao, h2, n2_cache, gate_pre, gate_act, gate_sig, up, ffn_hid))

    h_f, nf_cache = rmsnorm_fwd(x, params["ln_f_w"])
    logits = h_f @ params["wte"].T  # [T, V], tied embeddings

    # Cross-entropy loss
    logits_s = logits - np.max(logits, axis=-1, keepdims=True)
    exp_l = np.exp(logits_s)
    probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)
    loss = float(-np.mean(np.log(probs[np.arange(T), y_ids] + 1e-12)))

    # Backward
    grads: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in params.items()}

    dlogits = probs
    dlogits[np.arange(T), y_ids] -= 1.0
    dlogits /= float(T)

    dh_f = dlogits @ params["wte"]
    grads["wte"] += dlogits.T @ h_f

    dx, dln_f = rmsnorm_bwd(dh_f, nf_cache, params["ln_f_w"])
    grads["ln_f_w"] += dln_f

    for i in range(L - 1, -1, -1):
        h1, n1_cache, qh, kh, vh, attn, ao, h2, n2_cache, gate_pre, gate_act, gate_sig, up, ffn_hid = caches[i]

        # FFN backward
        dffn_out = dx
        grads[f"layer_{i}_down_proj"] += ffn_hid.T @ dffn_out
        dffn_hid = dffn_out @ params[f"layer_{i}_down_proj"].T

        dgate_act = dffn_hid * up
        dup = dffn_hid * gate_act
        dgate_pre = silu_bwd(dgate_act, gate_pre, gate_sig)

        grads[f"layer_{i}_gate_proj"] += h2.T @ dgate_pre
        grads[f"layer_{i}_up_proj"] += h2.T @ dup
        dh2 = dgate_pre @ params[f"layer_{i}_gate_proj"].T + dup @ params[f"layer_{i}_up_proj"].T

        dx_n2, dnorm2 = rmsnorm_bwd(dh2, n2_cache, params[f"layer_{i}_norm2_w"])
        grads[f"layer_{i}_norm2_w"] += dnorm2
        dx_mid = dx + dx_n2

        # Attention backward
        dattn_out = dx_mid
        grads[f"layer_{i}_out_proj"] += ao.T @ dattn_out
        dao = dattn_out @ params[f"layer_{i}_out_proj"].T
        dao_h = dao.reshape(T, H, D).swapaxes(0, 1)

        dattn = dao_h @ vh.swapaxes(-1, -2)
        dvh = attn.swapaxes(-1, -2) @ dao_h

        # Softmax backward
        sum_da = np.sum(dattn * attn, axis=-1, keepdims=True)
        dscores = attn * (dattn - sum_da) * scale
        dscores = np.where(mask[None, :, :], 0.0, dscores)

        dqh = dscores @ kh
        dkh = dscores.swapaxes(-1, -2) @ qh

        dq = apply_rope_backward(dqh, cos, sin).swapaxes(0, 1).reshape(T, E)
        dk = apply_rope_backward(dkh, cos, sin).swapaxes(0, 1).reshape(T, E)
        dv = dvh.swapaxes(0, 1).reshape(T, E)

        grads[f"layer_{i}_q_proj"] += h1.T @ dq
        grads[f"layer_{i}_k_proj"] += h1.T @ dk
        grads[f"layer_{i}_v_proj"] += h1.T @ dv
        dh1 = dq @ params[f"layer_{i}_q_proj"].T + dk @ params[f"layer_{i}_k_proj"].T + dv @ params[f"layer_{i}_v_proj"].T

        dx_n1, dnorm1 = rmsnorm_bwd(dh1, n1_cache, params[f"layer_{i}_norm1_w"])
        grads[f"layer_{i}_norm1_w"] += dnorm1
        dx = dx_mid + dx_n1

    np.add.at(grads["wte"], x_ids, dx)
    return loss, grads


def forward_logits(params: Dict[str, np.ndarray], cfg: Dict, cos: np.ndarray, sin: np.ndarray, token_ids: List[int]) -> np.ndarray:
    """Reference forward pass returning logits for the last token (used for llama.cpp parity check)."""
    x_ids = np.array(token_ids, dtype=np.int64)
    T = len(x_ids)
    L = int(cfg["num_layers"])
    H = int(cfg["num_heads"])
    D = int(cfg["head_dim"])
    E = int(cfg["embed_dim"])
    scale = 1.0 / math.sqrt(D)

    x = params["wte"][x_ids].astype(np.float32, copy=True)
    mask = np.triu(np.ones((T, T), dtype=bool), k=1)

    for i in range(L):
        h1, _ = rmsnorm_fwd(x, params[f"layer_{i}_norm1_w"])
        qh = apply_rope((h1 @ params[f"layer_{i}_q_proj"]).reshape(T, H, D).swapaxes(0, 1), cos, sin)
        kh = apply_rope((h1 @ params[f"layer_{i}_k_proj"]).reshape(T, H, D).swapaxes(0, 1), cos, sin)
        vh = (h1 @ params[f"layer_{i}_v_proj"]).reshape(T, H, D).swapaxes(0, 1)

        scores = np.where(mask[None, :, :], -1e9, (qh @ kh.swapaxes(-1, -2)) * scale)
        scores -= np.max(scores, axis=-1, keepdims=True)
        exp_s = np.exp(scores)
        attn = exp_s / (np.sum(exp_s, axis=-1, keepdims=True) + 1e-12)
        ao = (attn @ vh).swapaxes(0, 1).reshape(T, E)
        x = x + (ao @ params[f"layer_{i}_out_proj"])

        h2, _ = rmsnorm_fwd(x, params[f"layer_{i}_norm2_w"])
        gate_act, _ = silu_fwd(h2 @ params[f"layer_{i}_gate_proj"])
        up = h2 @ params[f"layer_{i}_up_proj"]
        x = x + ((gate_act * up) @ params[f"layer_{i}_down_proj"])

    h_f, _ = rmsnorm_fwd(x, params["ln_f_w"])
    return h_f @ params["wte"].T


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    ckpt_dir = root / "learning" / "checkpoints"
    active_ckpt = ckpt_dir / "active_model.npz"
    backup_ckpt = ckpt_dir / "backup_before_full_train.npz"
    tok_path = root / "nexora_gguf" / "tokenizer.json"
    report_path = root / "nexora_gguf" / "training_report.json"

    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 250
    seq_len = 64

    t0 = time.perf_counter()
    corpus = load_nexora_corpus(root)
    print(f"Loaded Nexora corpus: {len(corpus):,} chars")

    tokenizer = NexoraTokenizer.train(corpus, vocab_size=2048)
    tokenizer.save(tok_path)
    print(f"Trained & saved tokenizer: {tok_path} (vocab_size={tokenizer.vocab_size}, merges={len(tokenizer.merges)})")

    token_ids = np.array(tokenizer.encode(corpus, add_bos=True), dtype=np.int64)
    print(f"Encoded corpus: {len(token_ids):,} tokens")

    if not backup_ckpt.exists() and active_ckpt.exists():
        shutil.copy2(active_ckpt, backup_ckpt)

    raw = np.load(str(active_ckpt), allow_pickle=True)
    cfg = raw["config"].item()
    cfg["rms_eps"] = RMS_EPS

    params: Dict[str, np.ndarray] = {k: raw[k].astype(np.float32, copy=True) for k in raw.files if k != "config"}
    init_snapshot = {k: v.copy() for k, v in params.items()}

    cos, sin = build_rope(int(cfg["max_seq_len"]), int(cfg["head_dim"]), float(cfg.get("rope_base", 10000.0)))

    # AdamW state
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    beta1, beta2, eps = 0.9, 0.95, 1e-8
    lr_max, lr_min, wd = 3e-3, 3e-4, 0.01

    rng = np.random.RandomState(42)
    eff_seq = min(seq_len, max(8, len(token_ids) - 2))
    loss_history: List[float] = []

    for step in range(1, steps + 1):
        max_start = len(token_ids) - eff_seq - 1
        start = int(rng.randint(0, max_start + 1)) if max_start > 0 else 0
        x_batch = token_ids[start : start + eff_seq]
        y_batch = token_ids[start + 1 : start + eff_seq + 1]

        loss, grads = forward_backward(params, cfg, cos, sin, x_batch, y_batch)
        loss_history.append(loss)

        # Global gradient norm clip
        sq_norm = sum(float(np.sum(g * g)) for g in grads.values())
        gnorm = math.sqrt(sq_norm + 1e-12)
        if gnorm > 1.0:
            scale = 1.0 / gnorm
            for g in grads.values():
                g *= scale

        # Cosine LR schedule
        progress = (step - 1) / max(1, steps - 1)
        lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * progress))

        bc1 = 1.0 - beta1 ** step
        bc2 = 1.0 - beta2 ** step
        for k, p in params.items():
            g = grads[k]
            m[k] = beta1 * m[k] + (1.0 - beta1) * g
            v[k] = beta2 * v[k] + (1.0 - beta2) * (g * g)
            m_hat = m[k] / bc1
            v_hat = v[k] / bc2
            if p.ndim >= 2:
                p *= (1.0 - lr * wd)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)

        if step == 1 or step % 25 == 0 or step == steps:
            print(f"step {step:4d}/{steps} | loss={loss:.4f} | lr={lr:.5f} | gnorm={gnorm:.3f}")

    # Measure how many tensors actually changed
    changed = [k for k in params if float(np.max(np.abs(params[k] - init_snapshot[k]))) > 1e-6]

    save_dict = {"config": np.array(cfg, dtype=object)}
    save_dict.update(params)
    np.savez(str(active_ckpt), **save_dict)

    elapsed = time.perf_counter() - t0
    report = {
        "model_name": cfg.get("name", "NexoraAI-V15-Nano"),
        "steps": steps,
        "corpus_chars": len(corpus),
        "corpus_tokens": int(len(token_ids)),
        "vocab_size": tokenizer.vocab_size,
        "bpe_merges": len(tokenizer.merges),
        "loss_initial": round(loss_history[0], 4),
        "loss_final": round(loss_history[-1], 4),
        "tensors_updated": len(changed),
        "tensors_total": len(params),
        "elapsed_sec": round(elapsed, 2),
        "checkpoint": str(active_ckpt),
        "tokenizer": str(tok_path),
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"DONE in {elapsed:.1f}s | loss {report['loss_initial']} -> {report['loss_final']} | updated {len(changed)}/{len(params)} tensors")


if __name__ == "__main__":
    main()
