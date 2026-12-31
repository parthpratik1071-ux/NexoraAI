#!/usr/bin/env python3
"""Export trained NexoraAI-V15-Nano (.npz) + tokenizer.json to a valid GGUF v3 file."""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path
import numpy as np

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

GGML_TYPE_F32 = 0
ALIGNMENT = 32


def pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def kv_str(k: str, v: str) -> bytes:
    return pack_str(k) + struct.pack("<I", GGUF_TYPE_STRING) + pack_str(v)


def kv_u32(k: str, v: int) -> bytes:
    return pack_str(k) + struct.pack("<II", GGUF_TYPE_UINT32, v)


def kv_f32(k: str, v: float) -> bytes:
    return pack_str(k) + struct.pack("<If", GGUF_TYPE_FLOAT32, v)


def kv_bool(k: str, v: bool) -> bytes:
    return pack_str(k) + struct.pack("<I?", GGUF_TYPE_BOOL, v)


def kv_arr_str(k: str, items: list[str]) -> bytes:
    out = [pack_str(k), struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_STRING, len(items))]
    for s in items:
        out.append(pack_str(s))
    return b"".join(out)


def kv_arr_f32(k: str, items: list[float]) -> bytes:
    return (
        pack_str(k)
        + struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_FLOAT32, len(items))
        + struct.pack(f"<{len(items)}f", *items)
    )


def kv_arr_i32(k: str, items: list[int]) -> bytes:
    return (
        pack_str(k)
        + struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_INT32, len(items))
        + struct.pack(f"<{len(items)}i", *items)
    )


def export_nexora_to_gguf(npz_path: str | Path, tokenizer_path: str | Path, out_path: str | Path) -> None:
    data = np.load(str(npz_path), allow_pickle=True)
    cfg = data["config"].item()
    tok = json.loads(Path(tokenizer_path).read_text(encoding="utf-8"))

    vocab_size = int(cfg["vocab_size"])
    max_seq_len = int(cfg["max_seq_len"])
    embed_dim = int(cfg["embed_dim"])
    num_layers = int(cfg["num_layers"])
    num_heads = int(cfg["num_heads"])
    head_dim = int(cfg["head_dim"])
    intermediate_dim = int(cfg["intermediate_dim"])
    rope_base = float(cfg.get("rope_base", 10000.0))
    rms_eps = float(cfg.get("rms_eps", 1e-6))
    name = str(cfg.get("name", "NexoraAI-V15-Nano"))

    tokens = tok["tokens"]
    scores = [float(x) for x in tok["scores"]]
    token_types = [int(x) for x in tok["token_types"]]
    assert len(tokens) == vocab_size, f"Tokenizer size {len(tokens)} != model vocab_size {vocab_size}"

    kvs = [
        kv_str("general.architecture", "llama"),
        kv_str("general.name", name),
        kv_u32("general.file_type", 0),  # ALL_F32
        kv_u32("llama.block_count", num_layers),
        kv_u32("llama.context_length", max_seq_len),
        kv_u32("llama.embedding_length", embed_dim),
        kv_u32("llama.feed_forward_length", intermediate_dim),
        kv_u32("llama.attention.head_count", num_heads),
        kv_u32("llama.attention.head_count_kv", num_heads),
        kv_f32("llama.attention.layer_norm_rms_epsilon", rms_eps),
        kv_u32("llama.rope.dimension_count", head_dim),
        kv_f32("llama.rope.freq_base", rope_base),
        kv_u32("llama.vocab_size", vocab_size),
        kv_str("tokenizer.ggml.model", "llama"),
        kv_arr_str("tokenizer.ggml.tokens", tokens),
        kv_arr_f32("tokenizer.ggml.scores", scores),
        kv_arr_i32("tokenizer.ggml.token_type", token_types),
        kv_u32("tokenizer.ggml.bos_token_id", int(tok.get("bos_token_id", 1))),
        kv_u32("tokenizer.ggml.eos_token_id", int(tok.get("eos_token_id", 2))),
        kv_u32("tokenizer.ggml.unknown_token_id", int(tok.get("unk_token_id", 0))),
        kv_bool("tokenizer.ggml.add_bos_token", True),
        kv_bool("tokenizer.ggml.add_eos_token", False),
    ]

    # Nexora linear weights are [in, out] (x @ W); GGUF llama expects [out, in].
    tensors: list[tuple[str, np.ndarray]] = [
        ("token_embd.weight", np.ascontiguousarray(data["wte"], dtype="<f4")),
        ("output_norm.weight", np.ascontiguousarray(data["ln_f_w"], dtype="<f4")),
    ]
    for i in range(num_layers):
        tensors.append((f"blk.{i}.attn_norm.weight", np.ascontiguousarray(data[f"layer_{i}_norm1_w"], dtype="<f4")))
        tensors.append((f"blk.{i}.attn_q.weight", np.ascontiguousarray(data[f"layer_{i}_q_proj"].T, dtype="<f4")))
        tensors.append((f"blk.{i}.attn_k.weight", np.ascontiguousarray(data[f"layer_{i}_k_proj"].T, dtype="<f4")))
        tensors.append((f"blk.{i}.attn_v.weight", np.ascontiguousarray(data[f"layer_{i}_v_proj"].T, dtype="<f4")))
        tensors.append((f"blk.{i}.attn_output.weight", np.ascontiguousarray(data[f"layer_{i}_out_proj"].T, dtype="<f4")))
        tensors.append((f"blk.{i}.ffn_norm.weight", np.ascontiguousarray(data[f"layer_{i}_norm2_w"], dtype="<f4")))
        tensors.append((f"blk.{i}.ffn_gate.weight", np.ascontiguousarray(data[f"layer_{i}_gate_proj"].T, dtype="<f4")))
        tensors.append((f"blk.{i}.ffn_up.weight", np.ascontiguousarray(data[f"layer_{i}_up_proj"].T, dtype="<f4")))
        tensors.append((f"blk.{i}.ffn_down.weight", np.ascontiguousarray(data[f"layer_{i}_down_proj"].T, dtype="<f4")))

    header = bytearray(b"GGUF")
    header += struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for kv in kvs:
        header += kv

    offset = 0
    tensor_infos = bytearray()
    tensor_blobs: list[bytes] = []
    for tname, arr in tensors:
        dims = list(reversed(arr.shape))
        tensor_infos += pack_str(tname)
        tensor_infos += struct.pack("<I", len(dims))
        for d in dims:
            tensor_infos += struct.pack("<Q", d)
        tensor_infos += struct.pack("<IQ", GGML_TYPE_F32, offset)
        raw = arr.tobytes(order="C")
        pad = (ALIGNMENT - (len(raw) % ALIGNMENT)) % ALIGNMENT
        tensor_blobs.append(raw + b"\x00" * pad)
        offset += len(raw) + pad

    header_and_info = header + tensor_infos
    pre_pad = (ALIGNMENT - (len(header_and_info) % ALIGNMENT)) % ALIGNMENT

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "wb") as f:
        f.write(header_and_info)
        if pre_pad:
            f.write(b"\x00" * pre_pad)
        for blob in tensor_blobs:
            f.write(blob)

    print(f"Exported {out_p} ({len(tensors)} tensors, {len(kvs)} metadata keys, {out_p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    npz = sys.argv[1] if len(sys.argv) > 1 else root / "learning" / "checkpoints" / "active_model.npz"
    tok = sys.argv[2] if len(sys.argv) > 2 else root / "nexora_gguf" / "tokenizer.json"
    out = sys.argv[3] if len(sys.argv) > 3 else Path("/home/pratik/Downloads/NexoraAI-V15-Nano.gguf")
    export_nexora_to_gguf(npz, tok, out)
