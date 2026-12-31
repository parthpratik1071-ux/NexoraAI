# NexoraAI — Ready-to-Post Launch Copy

Copy and paste these after pushing the updated `README.md` and `nexora_gguf/loss_curve.png` to GitHub.

---

## 1. Hacker News (`Show HN`)

**Title:**
```
Show HN: NexoraAI – Pure-NumPy Llama transformer trainer with exact GGUF export (no PyTorch)
```

**Link:** `https://github.com/parthpratik1071-ux/NexoraAI`

**First comment:**
```
Hi HN — I built NexoraAI to strip away the black box around training and running Llama-style models locally.

Everything in the training/export pipeline is pure NumPy + Python stdlib (zero PyTorch/TensorFlow):
- Trains all 38/38 tensors of a 4-layer Llama-compatible transformer (RMSNorm, interleaved RoPE, SwiGLU, tied embeddings) using full backprop + AdamW + cosine LR decay.
- Includes a byte-fallback BPE tokenizer (vocab_size=2048) compatible with llama.cpp.
- Exports straight to a 5.1 MB GGUF v3 file with a ~170-line pure-Python writer.
- Verifies logit parity against llama.cpp: corr = 1.000000, max_abs_diff = 0.002391, exact top-1 match.
- Runs on a regular laptop CPU in ~79 seconds (1,500 steps, loss 8.83 → 2.47, min 1.42).

Honest caveat: this is a 4-layer nano model trained on a tiny local corpus (~23 KB), so it's meant for transparency, education, and fast CPU experimentation — not competing with 7B+ models.

MIT licensed for both code and weights. Happy to answer questions or take feedback!
```

---

## 2. Reddit (`r/LocalLLaMA` / `r/Python` / `r/MachineLearning`)

**Title:**
```
[Project] I built a pure-NumPy Llama-style transformer trainer (zero PyTorch) that exports to a 5.1 MB GGUF with exact llama.cpp parity (corr = 1.000000)
```

**Body:**
```
I wanted to see the full LLM pipeline — tokenizer, backprop, AdamW, RoPE, SwiGLU, GGUF binary packing, and llama.cpp loading — with zero heavy frameworks.

So I open-sourced **NexoraAI** (MIT license for both code and weights):
https://github.com/parthpratik1071-ux/NexoraAI

What's inside:
- `train_nexora.py` — Full backpropagation in pure NumPy updating all 38/38 tensors on CPU in ~79s (loss 8.83 → 2.47, min 1.42)
- `tokenizer.py` — Byte-fallback BPE tokenizer (vocab_size=2048) compatible with llama.cpp
- `export_gguf.py` — Pure-Python GGUF v3 exporter (no llama.cpp convert scripts needed)
- `test_nexora_gguf.py` — Checks NumPy vs llama.cpp logit parity (`corr = 1.000000`, `max_abs_diff = 0.002391`, exact top-1 match)
- `NexoraAI-V15-Nano.gguf` — Ready-to-run 5.1 MB FP32 model included

Note: it's a tiny 4-layer nano model trained on a ~23 KB corpus, meant for learning and experimentation rather than beating 7B+ models. Next up: Q8/Q4 quantization export and a clean TinyStories/code dataset preset.

Would love feedback on the GGUF writer or backprop implementation!
```

---

## 3. X / Twitter Thread

**Tweet 1:**
```
I trained a Llama-compatible transformer in pure NumPy (zero PyTorch), verified exact logit parity with llama.cpp (corr = 1.000000), and exported straight to a 5.1 MB .gguf on a laptop CPU in 79 seconds.

100% open source & open weights (MIT).

Thread + repo 👇
https://github.com/parthpratik1071-ux/NexoraAI
```

**Tweet 2 (attach `nexora_gguf/loss_curve.png`):**
```
All 38/38 tensors updated using full backprop + AdamW + cosine LR decay:
• RMSNorm
• Interleaved RoPE
• Multi-head causal attention
• SwiGLU FFN
• Tied embeddings

Loss: 8.83 → 2.47 (min 1.42) in 78.7s on an Intel i5 laptop CPU. No GPU.
```

**Tweet 3:**
```
It writes GGUF v3 directly in ~170 lines of pure Python and checks parity against llama_cpp:
• corr = 1.000000
• max_abs_diff = 0.002391
• exact top-1 token match

Clone it, swap in your own text, train, and export your own .gguf in under 2 minutes.
```

---

## 4. LinkedIn Post

```
I just open-sourced NexoraAI — a pure-NumPy, Llama-compatible transformer pipeline that trains on a regular laptop CPU and exports straight to GGUF v3 (zero PyTorch, zero GPU).

Key numbers from a live run on an Intel i5 CPU:
✅ All 38/38 tensors updated in 78.7 seconds (1,500 steps)
✅ Loss dropped from 8.83 → 2.47 (lowest 1.42)
✅ Exact NumPy ↔ llama.cpp parity: corr = 1.000000, max diff = 0.002391
✅ Final GGUF model size: 5.1 MB
✅ Full MIT license covering both code and model weights

It's a small 4-layer nano model built for transparency, learning, and local-first AI experimentation. If you've ever wanted to read every line of math between raw text and a working .gguf file, give it a look:

https://github.com/parthpratik1071-ux/NexoraAI

#OpenSource #AI #LLM #Python #MachineLearning #LocalAI #GGUF
```
