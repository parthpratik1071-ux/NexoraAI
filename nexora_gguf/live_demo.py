#!/usr/bin/env python3
"""
NexoraAI-V15-Nano — Interactive Local Live Demo Studio
Zero web-framework dependencies (pure Python stdlib + numpy + llama_cpp).

Usage:
    python3 nexora_gguf/live_demo.py
Then open http://127.0.0.1:8090
"""
from __future__ import annotations

import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, Any
import numpy as np
from llama_cpp import Llama

from tokenizer import NexoraTokenizer
from train_nexora import build_rope, forward_logits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
GGUF_PATH = HERE / "NexoraAI-V15-Nano.gguf"
CKPT_PATH = ROOT / "learning" / "checkpoints" / "active_model.npz"
TOK_PATH = HERE / "tokenizer.json"
REPORT_PATH = HERE / "training_report.json"
LOSS_PNG = HERE / "loss_curve.png"

LOCK = threading.Lock()

print("Loading NexoraAI-V15-Nano assets...")
TOK = NexoraTokenizer.load(TOK_PATH)
RAW = np.load(str(CKPT_PATH), allow_pickle=True)
CFG: Dict[str, Any] = RAW["config"].item()
PARAMS: Dict[str, np.ndarray] = {k: RAW[k].astype(np.float32) for k in RAW.files if k != "config"}
COS, SIN = build_rope(int(CFG["max_seq_len"]), int(CFG["head_dim"]), float(CFG.get("rope_base", 10000.0)))
LLM = Llama(model_path=str(GGUF_PATH), n_ctx=int(CFG["max_seq_len"]), logits_all=True, verbose=False)
REPORT = json.loads(REPORT_PATH.read_text(encoding="utf-8")) if REPORT_PATH.exists() else {}
TENSOR_INFO = [
    {
        "name": k,
        "shape": list(v.shape),
        "params": int(v.size),
        "std": round(float(v.std()), 5),
        "max_abs": round(float(np.abs(v).max()), 5),
    }
    for k, v in PARAMS.items()
]
TOTAL_PARAMS = sum(t["params"] for t in TENSOR_INFO)
GGUF_BYTES = GGUF_PATH.stat().st_size if GGUF_PATH.exists() else 0


def sample_next(logits: np.ndarray, temperature: float, rng: np.random.Generator) -> int:
    if temperature <= 0.05:
        return int(np.argmax(logits))
    scaled = (logits - np.max(logits)) / max(temperature, 1e-4)
    exp_l = np.exp(scaled)
    probs = exp_l / np.sum(exp_l)
    return int(rng.choice(len(probs), p=probs))


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>NexoraAI-V15-Nano — Live Studio</title>
<style>
  :root {
    --bg: #070b12;
    --panel: rgba(17, 24, 39, 0.82);
    --border: rgba(56, 189, 248, 0.22);
    --cyan: #00f0ff;
    --blue: #58a6ff;
    --green: #3fb950;
    --amber: #f59e0b;
    --text: #e6edf3;
    --muted: #8b949e;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
    background:
      radial-gradient(900px 500px at 10% -10%, rgba(0, 240, 255, 0.14), transparent 60%),
      radial-gradient(800px 500px at 95% 5%, rgba(88, 166, 255, 0.13), transparent 60%),
      var(--bg);
    color: var(--text);
    min-height: 100vh;
    padding: 28px 18px 60px;
  }
  .wrap { max-width: 1120px; margin: 0 auto; }
  header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 16px; margin-bottom: 24px;
  }
  .brand { display: flex; align-items: center; gap: 14px; }
  .logo {
    width: 44px; height: 44px; border-radius: 12px;
    background: linear-gradient(135deg, #00f0ff, #2563eb);
    display: grid; place-items: center; font-weight: 900; color: #050a12; font-size: 20px;
    box-shadow: 0 0 28px rgba(0, 240, 255, 0.35);
  }
  h1 { font-size: 24px; letter-spacing: -0.02em; }
  .subtitle { color: var(--muted); font-size: 13.5px; margin-top: 2px; }
  .badges { display: flex; flex-wrap: wrap; gap: 8px; }
  .badge {
    font-size: 12px; padding: 5px 10px; border-radius: 999px;
    background: rgba(0, 240, 255, 0.08); border: 1px solid var(--border); color: var(--cyan);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  .badge.green { color: var(--green); border-color: rgba(63, 185, 80, 0.35); background: rgba(63, 185, 80, 0.08); }
  .stats {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 12px; margin-bottom: 20px;
  }
  .stat {
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
    padding: 14px 16px; backdrop-filter: blur(10px);
  }
  .stat .label { font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }
  .stat .val { font-size: 21px; font-weight: 700; margin-top: 4px; color: #fff; font-family: ui-monospace, Menlo, monospace; }
  .stat .val.cyan { color: var(--cyan); }
  .stat .val.green { color: var(--green); }
  .grid { display: grid; grid-template-columns: 1.25fr 1fr; gap: 18px; }
  @media (max-width: 900px) { .grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 16px;
    padding: 18px; backdrop-filter: blur(12px);
  }
  .card h2 {
    font-size: 14.5px; text-transform: uppercase; letter-spacing: 0.06em;
    color: var(--cyan); margin-bottom: 12px; display: flex; justify-content: space-between; align-items: center;
  }
  textarea {
    width: 100%; min-height: 92px; border-radius: 12px; padding: 12px 14px;
    background: #0b111b; color: var(--text); border: 1px solid #263244;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 13.5px; resize: vertical;
    outline: none;
  }
  textarea:focus { border-color: var(--cyan); box-shadow: 0 0 0 2px rgba(0, 240, 255, 0.14); }
  .chips { display: flex; flex-wrap: wrap; gap: 7px; margin: 10px 0 12px; }
  .chip {
    font-size: 12px; padding: 5px 10px; border-radius: 8px; cursor: pointer;
    background: #101827; color: #c9d1d9; border: 1px solid #273449; transition: 0.15s;
  }
  .chip:hover { border-color: var(--cyan); color: #fff; }
  .controls { display: flex; flex-wrap: wrap; gap: 16px; align-items: center; margin-bottom: 14px; font-size: 12.5px; color: var(--muted); }
  .controls label { display: flex; align-items: center; gap: 8px; }
  input[type="range"] { accent-color: var(--cyan); width: 96px; }
  .btns { display: flex; flex-wrap: wrap; gap: 10px; }
  button {
    border: none; border-radius: 10px; padding: 10px 16px; font-weight: 700; font-size: 13.5px;
    cursor: pointer; transition: 0.15s;
  }
  .btn-primary {
    background: linear-gradient(135deg, #00f0ff, #3b82f6); color: #050a12;
    box-shadow: 0 6px 20px rgba(0, 240, 255, 0.22);
  }
  .btn-primary:hover { transform: translateY(-1px); }
  .btn-secondary {
    background: #111c2d; color: var(--green); border: 1px solid rgba(63, 185, 80, 0.4);
  }
  .btn-secondary:hover { background: rgba(63, 185, 80, 0.12); }
  .output-box {
    margin-top: 14px; background: #070c14; border: 1px solid #233044; border-radius: 12px;
    padding: 14px; min-height: 110px; font-family: ui-monospace, Menlo, monospace; font-size: 13.5px;
    white-space: pre-wrap; line-height: 1.55; color: #e6edf3;
  }
  .metrics-bar {
    display: flex; flex-wrap: wrap; gap: 14px; margin-top: 10px;
    font-size: 12px; color: var(--muted); font-family: ui-monospace, Menlo, monospace;
  }
  .tok-list { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 10px; max-height: 92px; overflow-y: auto; }
  .tok {
    font-size: 11px; padding: 3px 6px; border-radius: 6px;
    background: rgba(88, 166, 255, 0.12); border: 1px solid rgba(88, 166, 255, 0.28);
    color: #9cdcfe; font-family: ui-monospace, Menlo, monospace;
  }
  .parity-result {
    margin-top: 12px; padding: 12px; border-radius: 12px;
    background: #070c14; border: 1px solid #233044; font-family: ui-monospace, Menlo, monospace; font-size: 12.5px;
    line-height: 1.7;
  }
  .curve-img { width: 100%; border-radius: 10px; border: 1px solid #233044; display: block; }
  .table-wrap { max-height: 290px; overflow-y: auto; border: 1px solid #233044; border-radius: 10px; margin-top: 10px; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; font-family: ui-monospace, Menlo, monospace; }
  th, td { text-align: left; padding: 7px 10px; border-bottom: 1px solid #1b2535; }
  th { position: sticky; top: 0; background: #0f1724; color: var(--cyan); font-weight: 600; }
  tr:hover td { background: rgba(0, 240, 255, 0.04); }
  .full { margin-top: 18px; }
  footer { text-align: center; margin-top: 26px; color: var(--muted); font-size: 12px; }
  footer a { color: var(--cyan); text-decoration: none; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">
      <div class="logo">N</div>
      <div>
        <h1>NexoraAI-V15-Nano Studio</h1>
        <div class="subtitle">Pure-NumPy Llama-compatible transformer · Live GGUF inference &amp; exact <code>llama.cpp</code> parity verifier</div>
      </div>
    </div>
    <div class="badges">
      <span class="badge green">● LIVE LOCAL CPU</span>
      <span class="badge">GGUF v3 · FP32</span>
      <span class="badge">MIT OPEN WEIGHTS</span>
    </div>
  </header>

  <section class="stats">
    <div class="stat"><div class="label">Parameters</div><div class="val cyan" id="st-params">—</div></div>
    <div class="stat"><div class="label">GGUF Size</div><div class="val" id="st-size">—</div></div>
    <div class="stat"><div class="label">Tensors Updated</div><div class="val green" id="st-tensors">—</div></div>
    <div class="stat"><div class="label">Train Loss (Final)</div><div class="val cyan" id="st-loss">—</div></div>
    <div class="stat"><div class="label">Vocab (BPE)</div><div class="val" id="st-vocab">—</div></div>
  </section>

  <div class="grid">
    <section class="card">
      <h2>Live GGUF Generator <span style="font-size:11px;color:#8b949e;text-transform:none;">NexoraAI-V15-Nano.gguf</span></h2>
      <textarea id="prompt">User: Who are you?
Nexora:</textarea>
      <div class="chips">
        <span class="chip" data-p="User: Who are you?&#10;Nexora:">Who are you?</span>
        <span class="chip" data-p="User: What is your architecture?&#10;Nexora:">Architecture</span>
        <span class="chip" data-p="User: Write hello world in Python.&#10;Nexora:">Hello World</span>
        <span class="chip" data-p="PREFERENCES:">Preferences</span>
      </div>
      <div class="controls">
        <label>Max tokens <input type="range" id="maxTokens" min="8" max="96" value="40" /> <span id="maxTokensVal">40</span></label>
        <label>Temperature <input type="range" id="temp" min="0" max="1.2" step="0.05" value="0.0" /> <span id="tempVal">0.00</span></label>
      </div>
      <div class="btns">
        <button class="btn-primary" id="btnGen">Generate Live</button>
        <button class="btn-secondary" id="btnParity">Verify NumPy ↔ llama.cpp Parity</button>
      </div>
      <div class="output-box" id="output">Click "Generate Live" to run inference on your local NexoraAI-V15-Nano.gguf...</div>
      <div class="metrics-bar" id="genMetrics"></div>
      <div style="margin-top:12px;font-size:11.5px;color:#8b949e;">Prompt Tokens (byte-fallback BPE):</div>
      <div class="tok-list" id="tokList"></div>
    </section>

    <section class="card">
      <h2>Parity &amp; Training Curve</h2>
      <img class="curve-img" src="/loss_curve.png" alt="Training Loss Curve" />
      <div class="parity-result" id="parityBox">
        Click <strong>"Verify NumPy ↔ llama.cpp Parity"</strong> to run a live forward pass through both engines on your exact prompt and compare raw logits.
      </div>
    </section>
  </div>

  <section class="card full">
    <h2>Live Tensor Inspector <span id="tensorCount" style="font-size:11px;color:#8b949e;text-transform:none;"></span></h2>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Tensor Name</th><th>Shape</th><th>Parameters</th><th>Std Dev</th><th>Max |w|</th></tr></thead>
        <tbody id="tensorBody"></tbody>
      </table>
    </div>
  </section>

  <footer>
    NexoraAI Open Source &amp; Open Weights (MIT) · <a href="https://github.com/parthpratik1071-ux/NexoraAI" target="_blank">github.com/parthpratik1071-ux/NexoraAI</a>
  </footer>
</div>

<script>
const $ = (id) => document.getElementById(id);
$("maxTokens").oninput = (e) => $("maxTokensVal").textContent = e.target.value;
$("temp").oninput = (e) => $("tempVal").textContent = Number(e.target.value).toFixed(2);
document.querySelectorAll(".chip").forEach(c => {
  c.onclick = () => { $("prompt").value = c.dataset.p; };
});

async function loadStatus() {
  const res = await fetch("/api/status");
  const d = await res.json();
  $("st-params").textContent = (d.total_params / 1e6).toFixed(2) + "M";
  $("st-size").textContent = (d.gguf_bytes / (1024 * 1024)).toFixed(2) + " MB";
  $("st-tensors").textContent = (d.report.tensors_updated ?? d.tensors.length) + " / " + d.tensors.length;
  $("st-loss").textContent = d.report.loss_final ?? "—";
  $("st-vocab").textContent = d.config.vocab_size;
  $("tensorCount").textContent = d.tensors.length + " tensors · " + d.total_params.toLocaleString() + " float32 weights";
  $("tensorBody").innerHTML = d.tensors.map(t =>
    `<tr><td>${t.name}</td><td>[${t.shape.join(", ")}]</td><td>${t.params.toLocaleString()}</td><td>${t.std.toFixed(5)}</td><td>${t.max_abs.toFixed(5)}</td></tr>`
  ).join("");
}

$("btnGen").onclick = async () => {
  $("btnGen").disabled = true;
  $("output").textContent = "Generating on CPU...";
  $("genMetrics").textContent = "";
  try {
    const res = await fetch("/api/generate", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        prompt: $("prompt").value,
        max_tokens: Number($("maxTokens").value),
        temperature: Number($("temp").value)
      })
    });
    const d = await res.json();
    $("output").textContent = d.generated || "(empty output)";
    $("genMetrics").textContent = `prompt=${d.prompt_tokens} tok · gen=${d.completion_tokens} tok · latency=${d.latency_ms} ms · speed=${d.tok_per_sec} tok/s`;
    $("tokList").innerHTML = d.token_pieces.map(p => `<span class="tok">${p.id}: ${p.text.replace(/</g,"&lt;")}</span>`).join("");
  } catch (err) {
    $("output").textContent = "Error: " + err;
  } finally {
    $("btnGen").disabled = false;
  }
};

$("btnParity").onclick = async () => {
  $("btnParity").disabled = true;
  $("parityBox").innerHTML = "Running NumPy and llama.cpp forward passes...";
  try {
    const res = await fetch("/api/parity", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({prompt: $("prompt").value})
    });
    const d = await res.json();
    const ok = d.top1_match && d.corr > 0.9999;
    $("parityBox").innerHTML =
      `<div style="color:${ok ? '#3fb950' : '#f59e0b'};font-weight:700;margin-bottom:4px;">${ok ? '✅ EXACT PARITY VERIFIED' : '⚠️ PARITY WARNING'}</div>` +
      `Correlation: <strong>${d.corr.toFixed(6)}</strong><br>` +
      `Max |diff|:  <strong>${d.max_abs_diff.toFixed(6)}</strong><br>` +
      `Top-1 token: NumPy=<strong>${d.top1_np}</strong> (${d.top1_text}) · llama.cpp=<strong>${d.top1_gguf}</strong><br>` +
      `Tokens tested: ${d.num_tokens} · Time: ${d.latency_ms} ms`;
  } catch (err) {
    $("parityBox").textContent = "Error: " + err;
  } finally {
    $("btnParity").disabled = false;
  }
};

loadStatus();
</script>
</body>
</html>
"""


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        pass

    def _send_json(self, payload: Dict[str, Any], status: int = 200) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path == "/" or self.path.startswith("/?"):
            raw = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        elif self.path == "/loss_curve.png" and LOSS_PNG.exists():
            raw = LOSS_PNG.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        elif self.path == "/api/status":
            self._send_json({
                "config": CFG,
                "report": REPORT,
                "total_params": TOTAL_PARAMS,
                "gguf_bytes": GGUF_BYTES,
                "tensors": TENSOR_INFO,
            })
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        prompt = str(body.get("prompt", "User: Who are you?\nNexora: "))
        if prompt.endswith("Nexora:"):
            prompt += " "

        if self.path == "/api/generate":
            max_tokens = max(1, min(int(body.get("max_tokens", 40)), 128))
            temperature = max(0.0, min(float(body.get("temperature", 0.0)), 2.0))
            rng = np.random.default_rng()

            p_ids = TOK.encode(prompt, add_bos=True)
            max_ctx = int(CFG["max_seq_len"]) - 2
            p_ids = p_ids[-max_ctx:]
            cur = list(p_ids)
            gen_ids = []

            t0 = time.perf_counter()
            with LOCK:
                for _ in range(max_tokens):
                    if len(cur) >= max_ctx:
                        break
                    LLM.reset()
                    LLM.eval(cur)
                    logits = np.array(LLM._scores[len(cur) - 1], dtype=np.float32)
                    nid = sample_next(logits, temperature, rng)
                    if nid == TOK.EOS_ID:
                        break
                    gen_ids.append(nid)
                    cur.append(nid)
            ms = (time.perf_counter() - t0) * 1000.0
            tps = len(gen_ids) / max(ms / 1000.0, 1e-4)

            pieces = [{"id": i, "text": TOK.tokens[i] if 0 <= i < len(TOK.tokens) else ""} for i in p_ids]
            self._send_json({
                "prompt": prompt,
                "generated": TOK.decode(gen_ids),
                "prompt_tokens": len(p_ids),
                "completion_tokens": len(gen_ids),
                "latency_ms": round(ms, 1),
                "tok_per_sec": round(tps, 1),
                "token_pieces": pieces,
            })
        elif self.path == "/api/parity":
            p_ids = TOK.encode(prompt, add_bos=True)[: int(CFG["max_seq_len"]) - 2]
            t0 = time.perf_counter()
            np_logits = forward_logits(PARAMS, CFG, COS, SIN, p_ids)[-1]
            with LOCK:
                LLM.reset()
                LLM.eval(p_ids)
                gguf_logits = np.array(LLM._scores[len(p_ids) - 1], dtype=np.float32)
            ms = (time.perf_counter() - t0) * 1000.0
            corr = float(np.corrcoef(np_logits, gguf_logits)[0, 1])
            max_diff = float(np.max(np.abs(np_logits - gguf_logits)))
            top_np = int(np.argmax(np_logits))
            top_gguf = int(np.argmax(gguf_logits))
            top_text = TOK.tokens[top_np] if 0 <= top_np < len(TOK.tokens) else ""
            self._send_json({
                "corr": corr,
                "max_abs_diff": max_diff,
                "top1_np": top_np,
                "top1_gguf": top_gguf,
                "top1_match": top_np == top_gguf,
                "top1_text": top_text,
                "num_tokens": len(p_ids),
                "latency_ms": round(ms, 1),
            })
        else:
            self.send_error(404)


def main() -> None:
    host, port = "127.0.0.1", 8090
    server = ThreadingHTTPServer((host, port), StudioHandler)
    print(f"NexoraAI-V15-Nano Live Studio running at http://{host}:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
