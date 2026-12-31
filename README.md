# NexoraAI (Open Source & Open Weights)

NexoraAI-V15-Nano is a local, offline, Llama-compatible neural language model with full source code, tokenizer, pure-NumPy full-backpropagation trainer, GGUF v3 exporter, and open weights included under the [MIT License](LICENSE).

## Included Components

- **`nexora_gguf/NexoraAI-V15-Nano.gguf`** — Ready-to-run GGUF v3 model (`5.1 MB`, FP32, `llama` architecture)
- **`nexora_gguf/tokenizer.py` & `tokenizer.json`** — SentencePiece-compatible byte-fallback BPE tokenizer (`vocab_size=2048`, `1,789` merges)
- **`nexora_gguf/train_nexora.py`** — Pure-NumPy full-backprop trainer (AdamW + cosine LR decay) updating all 38 tensors
- **`nexora_gguf/export_gguf.py`** — GGUF v3 exporter (`active_model.npz` + `tokenizer.json` -> `.gguf`)
- **`nexora_gguf/test_nexora_gguf.py`** — NumPy vs `llama.cpp` parity & generation verification (`corr=1.000000`)
- **`nexora_gguf/Modelfile.nexora`** — Ollama Modelfile template
- **`learning/checkpoints/active_model.npz`** — Trained NumPy checkpoint (`38/38` tensors updated)
- **`nexora_omega/` & `nexora_sdk/`** — Engine, reasoners, memory, and SDK

## Architecture (`NexoraAI-V15-Nano`)

| Parameter | Value |
| --- | --- |
| Architecture | Llama-style causal transformer (RoPE, RMSNorm, SwiGLU) |
| Layers | 4 |
| Embedding dim | 128 |
| Attention heads | 4 (`head_dim=32`) |
| FFN intermediate dim | 512 |
| Context length | 256 |
| Vocab size | 2,048 (byte-fallback BPE) |
| Tied embeddings | Yes |
| Format | GGUF v3 (FP32, 38 tensors) |

## Quick Start

### Run with `llama_cpp`
```bash
python3 -m llama_cpp.server --model nexora_gguf/NexoraAI-V15-Nano.gguf --host 127.0.0.1 --port 8082 --n_ctx 256
```

### Re-train & Re-export GGUF
```bash
cd nexora_gguf
python3 train_nexora.py 1500
python3 export_gguf.py
python3 test_nexora_gguf.py
```

## License

MIT License covering both **source code and model weights** — see [LICENSE](LICENSE).
