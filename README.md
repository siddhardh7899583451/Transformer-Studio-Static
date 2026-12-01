---
title: Transformer Studio
emoji: 🧬
colorFrom: indigo
colorTo: purple
sdk: static
pinned: false
license: mit
short_description: Interactive Transformer block tracer & attention lab
---

# Transformer Studio

Interactive **educational simulation** for exploring **Transformer internal data-flow**, **multi-head attention masks** (Bidirectional, Causal, and Cross-Attention), **the Three Model Families** (Encoder-Only, Decoder-Only, Encoder-Decoder), **architecture selection**, and **parameter / KV-cache scaling** — running 100% client-side in your browser.

No Python backend, no PyTorch runtime, and no weight downloads required. Works offline after CDN assets are cached.

## Features

| Module | Capabilities |
|--------|--------------|
| **Block Data-Flow Tracer** | Trace a sentence step-by-step from Token Embedding → Sinusoidal Positional Encoding → LayerNorm → Q/K/V → Scaled Dot-Product Attention → Residual Add & Norm → FFN (GELU) → Output with live tensor shapes, equations, stats, and animated reveal |
| **Multi-Head Attention** | Interactive attention heatmaps with hover cell inspection; toggle **Bidirectional (BERT)**, **Causal (GPT)**, and **Cross-Attention (T5)** across individual heads or all 4 heads side-by-side |
| **Model Families Arena** | Side-by-side comparison of **Encoder-Only**, **Decoder-Only**, and **Encoder-Decoder** architectures with attention mask diagrams, training objectives, and canonical models |
| **Architecture Advisor** | Describe any NLP/AI task (or pick an enterprise preset) to get a recommended Transformer family, rationale, open-weights models, and inference profile |
| **Scaling & KV-Cache Lab** | Interactive parameter, weight RAM, FLOPs/token, and KV-cache memory calculator with presets (BERT-Base, GPT-2, T5-Base, LLaMA-3 8B) and Chart.js visualizations |
| **Learning Center** | Concise conceptual notes and an interactive self-test quiz |

## Tech Stack

- **HTML5** + **CSS3** — dark indigo/purple studio UI, responsive sidebar & mobile drawer
- **Vanilla JavaScript** — deterministic simulated tensor projections, sinusoidal PE, softmax, LayerNorm, and parameter/KV-cache math
- **Chart.js** & **HTML5 Canvas** — parameter breakdown charts, KV-cache scaling curves, and interactive attention heatmaps

## Local Preview

Open `index.html` directly in any modern browser, or serve locally:

```bash
python -m http.server 7860
```

## Honesty / Educational Note

This is a **simulated educational demo**. Tensor projections and attention weights are deterministically synthesized in JavaScript using simplified dimensions (`d_model = 64`, `n_heads = 4`) to demonstrate Transformer math and architecture mechanics transparently without pretrained weights.

## License

MIT
