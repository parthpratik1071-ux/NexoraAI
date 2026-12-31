<div align="center">

# NexoraAI

**Train a Llama-compatible transformer from scratch in pure NumPy (zero PyTorch), verify exact logit parity (`corr = 1.000000`) with `llama.cpp`, and export straight to a 5.1 MB `.gguf` that runs live in your browser.**

[![Live GGUF Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages%20(.gguf)-00f0ff.svg)](https://parthpratik1071-ux.github.io/NexoraAI/)
[![License: MIT](https://img.shields.io/badge/License-MIT%20(Code%20%26%20Weights)-3fb950.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Format](https://img.shields.io/badge/Format-GGUF%20v3%20(llama)-orange.svg)](nexora_gguf/NexoraAI-V15-Nano.gguf)

</div>

![NexoraAI-V15-Nano Training Loss Curve](nexora_gguf/loss_curve.png)

---

## Why NexoraAI?

Most LLM toolchains bury the math behind gigabytes of frameworks and GPU drivers. **NexoraAI** strips it down to readable, hackable Python so you can inspect every single tensor update and run the exact same model inside `llama.cpp`:

- **Zero PyTorch / TensorFlow required to train** — full backpropagation + AdamW + cosine LR decay in pure NumPy (`nexora_gguf/train_nexora.py`)
- **All 38/38 tensors updated** — embeddings (tied LM head), RMSNorm weights, Q/K/V/O attention projections with interleaved RoPE, and SwiGLU FFN layers
- **Custom byte-fallback BPE tokenizer** (`vocab_size=2048`, `1,789` merges) compatible with `llama.cpp`'s SentencePiece loader
- **Verified `llama.cpp` parity** — `corr = 1.000000`, `max_abs_diff = 0.002391`, exact top-1 token match
- **100% open source & open weights** under the MIT License

---

## Verified Benchmarks (CPU Only)

| Metric | Value |
| --- | --- |
| Hardware | Intel i5-12450H CPU (no GPU) |
| Model size (`GGUF v3`, FP32) | **5.1 MB** (`5,331,648` bytes) |
| Training time (1,500 steps) | **78.7 seconds** |
| Loss (cold start → 250 → 1,500 steps) | `8.8314` → `6.0074` → **`2.4668`** (min **`1.4230`**) |
| Tensors updated | **38 / 38** |
| NumPy ↔ `llama.cpp` logit correlation | **`1.000000`** |
| Max absolute logit difference | `0.002391` |
| Top-1 predicted token match | **Exact (`734 == 734`)** |

---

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

---

## Quick Start

```bash
git clone https://github.com/parthpratik1071-ux/NexoraAI.git
cd NexoraAI
pip install numpy llama-cpp-python
```

### 1. Launch the Interactive Live Studio (Browser UI)
```bash
python3 nexora_gguf/live_demo.py
# Open http://127.0.0.1:8090
```
Includes live GGUF token generation, prompt tokenization chips, real-time `NumPy ↔ llama.cpp` parity verification, training loss curve, and a 38-tensor weight inspector — zero web-framework dependencies.

### 2. Run the included open-weight `.gguf` API server
```bash
python3 -m llama_cpp.server --model nexora_gguf/NexoraAI-V15-Nano.gguf --host 127.0.0.1 --port 8082 --n_ctx 256
```

### 3. Verify NumPy ↔ `llama.cpp` parity
```bash
cd nexora_gguf
python3 test_nexora_gguf.py NexoraAI-V15-Nano.gguf
```

### 4. Re-train from scratch & export your own `.gguf`
```bash
cd nexora_gguf
python3 train_nexora.py 1500
python3 export_gguf.py
```

---

## Project Layout

- `nexora_gguf/NexoraAI-V15-Nano.gguf` — Open-weight GGUF v3 model (`5.1 MB`)
- `nexora_gguf/tokenizer.py` & `tokenizer.json` — Byte-fallback BPE tokenizer (`vocab_size=2048`)
- `nexora_gguf/train_nexora.py` — Pure-NumPy full-backprop trainer
- `nexora_gguf/export_gguf.py` — Pure-Python GGUF v3 binary exporter
- `nexora_gguf/test_nexora_gguf.py` — Logit parity & generation test
- `nexora_gguf/Modelfile.nexora` — Ollama Modelfile template
- `learning/checkpoints/active_model.npz` — Trained NumPy checkpoint
- `nexora_omega/` & `nexora_sdk/` — Offline engine, reasoners, memory, and SDK

---

## Honest Scope & Roadmap

`NexoraAI-V15-Nano` is a **4-layer nano transformer** trained on a small local corpus (~23 KB), not a replacement for 7B+ instruction-tuned models. It is designed for transparency, learning, and rapid CPU experimentation.

**Planned next:**
- [ ] Q8_0 / Q4_0 GGUF quantization exporter
- [ ] Larger clean public dataset preset (e.g., TinyStories / Python snippets)
- [ ] Streaming CLI chat with KV cache
- [ ] Hugging Face mirror & one-line Colab demo

---

## License

MIT License covering **both source code and model weights** — see [LICENSE](LICENSE).
