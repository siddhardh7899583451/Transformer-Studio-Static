/* Transformer Studio — 100% Static Browser Simulation */
(function () {
  "use strict";

  const D_MODEL = 64;
  const N_HEADS = 4;
  const D_K = D_MODEL / N_HEADS; // 16
  const D_FF = 256;

  // ==================== DETERMINISTIC MATH HELPERS ====================
  function hashStr(str) {
    let h = 2166136261;
    for (let i = 0; i < str.length; i++) {
      h ^= str.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    return h >>> 0;
  }

  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function makeMatrix(rows, cols, seed, scale = 0.25) {
    const rng = mulberry32(seed);
    const mat = [];
    for (let r = 0; r < rows; r++) {
      const row = new Float32Array(cols);
      for (let c = 0; c < cols; c++) {
        row[c] = (rng() - 0.5) * 2 * scale;
      }
      mat.push(row);
    }
    return mat;
  }

  const W_Q = makeMatrix(D_MODEL, D_MODEL, 101, 0.22);
  const W_K = makeMatrix(D_MODEL, D_MODEL, 202, 0.22);
  const W_V = makeMatrix(D_MODEL, D_MODEL, 303, 0.22);
  const W_O = makeMatrix(D_MODEL, D_MODEL, 404, 0.22);
  const W_FF1 = makeMatrix(D_MODEL, D_FF, 505, 0.18);
  const W_FF2 = makeMatrix(D_FF, D_MODEL, 606, 0.18);

  function tokenize(text) {
    const m = text.trim().match(/\w+|[^\w\s]/g);
    return (m && m.length ? m : ["<empty>"]).slice(0, 12);
  }

  function matMulVec(vec, mat) {
    const cols = mat[0].length;
    const out = new Float32Array(cols);
    for (let c = 0; c < cols; c++) {
      let s = 0;
      for (let r = 0; r < vec.length; r++) s += vec[r] * mat[r][c];
      out[c] = s;
    }
    return out;
  }

  function layerNorm(seq) {
    return seq.map((vec) => {
      let mean = 0;
      for (let i = 0; i < vec.length; i++) mean += vec[i];
      mean /= vec.length;
      let varSum = 0;
      for (let i = 0; i < vec.length; i++) varSum += (vec[i] - mean) ** 2;
      const std = Math.sqrt(varSum / vec.length + 1e-5);
      const out = new Float32Array(vec.length);
      for (let i = 0; i < vec.length; i++) out[i] = (vec[i] - mean) / std;
      return out;
    });
  }

  function gelu(x) {
    return 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x)));
  }

  function softmaxRow(arr) {
    let maxVal = -Infinity;
    for (let i = 0; i < arr.length; i++) if (arr[i] > maxVal) maxVal = arr[i];
    const exps = arr.map((v) => (v <= -1e8 ? 0 : Math.exp(v - maxVal)));
    const sum = exps.reduce((a, b) => a + b, 0) || 1e-9;
    return exps.map((e) => e / sum);
  }

  function tensorStats(seq) {
    let min = Infinity, max = -Infinity, sum = 0, sq = 0, count = 0;
    for (const v of seq) {
      for (let i = 0; i < v.length; i++) {
        const val = v[i];
        if (val < min) min = val;
        if (val > max) max = val;
        sum += val;
        sq += val * val;
        count++;
      }
    }
    const mean = sum / Math.max(1, count);
    const std = Math.sqrt(Math.max(0, sq / Math.max(1, count) - mean * mean));
    return { min, max, mean, std };
  }

  function formatPreview(arr, count = 5) {
    return "[" + Array.from(arr.slice(0, count)).map((v) => v.toFixed(3)).join(", ") + ", …]";
  }

  function embedTokens(tokens) {
    return tokens.map((tok) => {
      const rng = mulberry32(hashStr(tok.toLowerCase()));
      const v = new Float32Array(D_MODEL);
      for (let d = 0; d < D_MODEL; d++) v[d] = (rng() - 0.5) * 0.7;
      return v;
    });
  }

  function addSinusoidalPE(seq) {
    return seq.map((vec, pos) => {
      const out = new Float32Array(D_MODEL);
      for (let i = 0; i < D_MODEL; i++) {
        const div = Math.pow(10000, (2 * Math.floor(i / 2)) / D_MODEL);
        const pe = i % 2 === 0 ? Math.sin(pos / div) : Math.cos(pos / div);
        out[i] = vec[i] + pe;
      }
      return out;
    });
  }

  function computeMultiHeadAttention(queryTokens, keyTokens, mode) {
    const qEmb = addSinusoidalPE(embedTokens(queryTokens));
    const kEmb = mode === "cross" ? addSinusoidalPE(embedTokens(keyTokens)) : qEmb;

    const qNorm = layerNorm(qEmb);
    const kNorm = layerNorm(kEmb);

    const Q = qNorm.map((v) => matMulVec(v, W_Q));
    const K = kNorm.map((v) => matMulVec(v, W_K));
    const V = kNorm.map((v) => matMulVec(v, W_V));

    const heads = [];
    const concatOut = queryTokens.map(() => new Float32Array(D_MODEL));

    for (let h = 0; h < N_HEADS; h++) {
      const offset = h * D_K;
      const weights = [];
      for (let qi = 0; qi < queryTokens.length; qi++) {
        const rawScores = [];
        for (let ki = 0; ki < keyTokens.length; ki++) {
          if (mode === "causal" && ki > qi) {
            rawScores.push(-1e9);
            continue;
          }
          let dot = 0;
          for (let d = 0; d < D_K; d++) {
            dot += Q[qi][offset + d] * K[ki][offset + d];
          }
          // Slight positional inductive bias per head so patterns look crisp and distinct
          const relBoost = h === 0 && qi === ki ? 0.45 : h === 1 && Math.abs(qi - ki) === 1 ? 0.4 : 0;
          rawScores.push(dot / Math.sqrt(D_K) + relBoost);
        }
        const probs = softmaxRow(rawScores);
        weights.push(probs);

        for (let d = 0; d < D_K; d++) {
          let acc = 0;
          for (let ki = 0; ki < keyTokens.length; ki++) {
            acc += probs[ki] * V[ki][offset + d];
          }
          concatOut[qi][offset + d] = acc;
        }
      }
      heads.push(weights);
    }

    const projected = concatOut.map((v) => matMulVec(v, W_O));
    return { qEmb, qNorm, Q, K, V, heads, projected };
  }

  // ==================== NAVIGATION ====================
  const MODULE_META = {
    tracer: {
      title: "Interactive Transformer Block Data-Flow Tracer",
      subtitle: "Trace token representations, tensor shapes, and residual updates step-by-step"
    },
    attention: {
      title: "Multi-Head Attention Visualizer",
      subtitle: "Explore Bidirectional (BERT), Causal (GPT), and Cross-Attention (T5) matrices"
    },
    families: {
      title: "The Three Model Families Arena",
      subtitle: "Compare Encoder-Only, Decoder-Only, and Encoder-Decoder architectures side-by-side"
    },
    advisor: {
      title: "Task → Architecture Decision Advisor",
      subtitle: "Match enterprise NLP/AI workloads to the optimal Transformer family"
    },
    scaling: {
      title: "Parametric Scaling & KV-Cache Calculator",
      subtitle: "Estimate parameters, weight RAM, FLOPs/token, and KV-cache context memory"
    },
    learn: {
      title: "Learning Center & Self-Test",
      subtitle: "Core Transformer equations, design intuitions, and interactive quiz"
    }
  };

  function setupNavigation() {
    const sidebar = document.getElementById("sidebar");
    const backdrop = document.getElementById("sidebarBackdrop");
    const menuBtn = document.getElementById("menuToggle");

    function closeMenu() {
      sidebar.classList.remove("open");
      backdrop.classList.remove("show");
    }

    menuBtn.addEventListener("click", () => {
      sidebar.classList.toggle("open");
      backdrop.classList.toggle("show");
    });
    backdrop.addEventListener("click", closeMenu);

    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.addEventListener("click", () => {
        const mod = btn.dataset.module;
        document.querySelectorAll(".nav-item").forEach((b) => {
          b.classList.remove("active");
          b.setAttribute("aria-selected", "false");
        });
        btn.classList.add("active");
        btn.setAttribute("aria-selected", "true");

        document.querySelectorAll(".module").forEach((m) => m.classList.remove("active"));
        document.getElementById(`module-${mod}`).classList.add("active");

        document.getElementById("moduleTitle").textContent = MODULE_META[mod].title;
        document.getElementById("moduleSubtitle").textContent = MODULE_META[mod].subtitle;
        closeMenu();

        if (mod === "attention") updateAttentionView();
        if (mod === "scaling") updateScalingCalculator();
      });
    });
  }

  // ==================== 1. BLOCK TRACER ====================
  let traceTimer = null;
  let revealedCount = 7;

  function buildTraceSteps(sentence, maskMode) {
    const tokens = tokenize(sentence);
    const L = tokens.length;

    const emb = embedTokens(tokens);
    const withPE = addSinusoidalPE(emb);
    const norm1 = layerNorm(withPE);
    const attnRes = computeMultiHeadAttention(tokens, tokens, maskMode);
    const addNorm1 = layerNorm(withPE.map((v, i) => v.map((x, d) => x + attnRes.projected[i][d])));

    const ffnOut = addNorm1.map((v) => {
      const hidden = matMulVec(v, W_FF1).map(gelu);
      return matMulVec(hidden, W_FF2);
    });
    const finalOut = layerNorm(addNorm1.map((v, i) => v.map((x, d) => x + ffnOut[i][d])));

    const steps = [
      {
        step: 1,
        name: "Token Embedding Lookup",
        shape: `[1, ${L}, ${D_MODEL}]`,
        eq: "X_emb = EmbeddingTable[Token_IDs]",
        desc: "Discrete tokens map to continuous 64-D vectors before sequence order is added.",
        preview: formatPreview(emb[0]),
        stats: tensorStats(emb)
      },
      {
        step: 2,
        name: "Sinusoidal Positional Encoding",
        shape: `[1, ${L}, ${D_MODEL}]`,
        eq: "X_0 = X_emb + PE(pos, 2i / 2i+1)",
        desc: "Multi-frequency sine/cosine waves inject position order so attention sees token distance.",
        preview: formatPreview(withPE[0]),
        stats: tensorStats(withPE)
      },
      {
        step: 3,
        name: "Pre-LayerNorm + Q/K/V Projections",
        shape: `[1, ${N_HEADS}, ${L}, ${D_K}]`,
        eq: "Q, K, V = LN(X_0) · [W_Q, W_K, W_V]",
        desc: `Splits d_model=${D_MODEL} across ${N_HEADS} parallel attention heads of d_k=${D_K}.`,
        preview: formatPreview(attnRes.Q[0]),
        stats: tensorStats(attnRes.Q)
      },
      {
        step: 4,
        name: `Multi-Head Attention (${maskMode === "causal" ? "Causal" : "Bidirectional"})`,
        shape: `[1, ${N_HEADS}, ${L}, ${L}]`,
        eq: `Attn = softmax(QKᵀ / √${D_K}${maskMode === "causal" ? " + Mask" : ""}) V`,
        desc: maskMode === "causal"
          ? "Lower-triangular mask blocks future tokens with -∞ so decoding stays autoregressive."
          : "Full unmasked matrix allows every token to attend left and right simultaneously.",
        preview: `Head 1 Row 0: [${attnRes.heads[0][0].map((p) => p.toFixed(2)).join(", ")}]`,
        stats: tensorStats(attnRes.projected)
      },
      {
        step: 5,
        name: "Residual Add & LayerNorm (Post-Attn)",
        shape: `[1, ${L}, ${D_MODEL}]`,
        eq: "H_1 = LayerNorm(X_0 + MultiHeadAttn(X_0))",
        desc: "Skip connection preserves input signal and creates clean gradient highways.",
        preview: formatPreview(addNorm1[0]),
        stats: tensorStats(addNorm1)
      },
      {
        step: 6,
        name: "Position-Wise Feed-Forward (FFN)",
        shape: `[1, ${L}, ${D_FF} → ${D_MODEL}]`,
        eq: "FFN(H_1) = GELU(H_1 W_1 + b_1) W_2 + b_2",
        desc: `Expands each token independently to d_ff=${D_FF} (4× expansion) and projects back to ${D_MODEL}.`,
        preview: formatPreview(ffnOut[0]),
        stats: tensorStats(ffnOut)
      },
      {
        step: 7,
        name: "Final Residual Add & Norm",
        shape: `[1, ${L}, ${D_MODEL}]`,
        eq: "Y = LayerNorm(H_1 + FFN(H_1))",
        desc: "Output tensor preserves exact shape [1, SeqLen, d_model] ready for the next Transformer block.",
        preview: formatPreview(finalOut[0]),
        stats: tensorStats(finalOut)
      }
    ];

    return { tokens, steps };
  }

  function renderTrace(animateStepByStep = false) {
    if (traceTimer) {
      clearInterval(traceTimer);
      traceTimer = null;
    }

    const sentence = document.getElementById("traceInput").value;
    const maskMode = document.getElementById("traceMaskSelect").value;
    const { tokens, steps } = buildTraceSteps(sentence, maskMode);

    document.getElementById("traceTokenStrip").innerHTML = tokens
      .map((t, i) => `<span class="tok-pill"><span>#${i}</span>${escapeHtml(t)}</span>`)
      .join("");

    document.getElementById("pipelineProgress").innerHTML = steps
      .map((s) => `<span class="pipe-node" id="pipe-node-${s.step}">${s.step}. ${escapeHtml(s.name.split(" ")[0])}</span>`)
      .join("");

    document.getElementById("traceStepsGrid").innerHTML = steps.map((s) => `
      <article class="trace-step-card" id="trace-card-${s.step}">
        <div class="step-top">
          <span class="step-num">STEP ${s.step}</span>
          <span class="shape-badge">${escapeHtml(s.shape)}</span>
        </div>
        <h4>${escapeHtml(s.name)}</h4>
        <div class="eq-box">${escapeHtml(s.eq)}</div>
        <p>${escapeHtml(s.desc)}</p>
        <div class="tensor-preview">
          <div>${escapeHtml(s.preview)}</div>
          <div style="color:#64789c;margin-top:3px;">μ=${s.stats.mean.toFixed(3)} · σ=${s.stats.std.toFixed(3)} · [${s.stats.min.toFixed(2)}, ${s.stats.max.toFixed(2)}]</div>
        </div>
      </article>
    `).join("");

    if (!animateStepByStep) {
      steps.forEach((s) => showTraceStep(s.step));
      return;
    }

    revealedCount = 1;
    showTraceStep(1);
    traceTimer = setInterval(() => {
      revealedCount++;
      if (revealedCount > steps.length) {
        clearInterval(traceTimer);
        traceTimer = null;
        return;
      }
      showTraceStep(revealedCount);
    }, 420);
  }

  function showTraceStep(stepNum) {
    const card = document.getElementById(`trace-card-${stepNum}`);
    const pill = document.getElementById(`pipe-node-${stepNum}`);
    if (card) card.classList.add("visible");
    if (pill) pill.classList.add("revealed");
  }

  // ==================== 2. MULTI-HEAD ATTENTION ====================
  let attnMode = "bidirectional";
  let selectedHead = "0";
  let currentAttnData = null;
  let attnCanvasMeta = null;
  let attnRowChart = null;

  function drawAttentionMatrix(canvas, matrix, qTokens, kTokens) {
    const ctx = canvas.getContext("2d");
    const w = canvas.width, h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const rows = qTokens.length;
    const cols = kTokens.length;
    const padL = 78, padT = 56, padR = 16, padB = 16;
    const cellW = Math.min(46, (w - padL - padR) / Math.max(1, cols));
    const cellH = Math.min(46, (h - padT - padB) / Math.max(1, rows));

    ctx.font = "600 11px JetBrains Mono, monospace";
    for (let c = 0; c < cols; c++) {
      ctx.save();
      ctx.translate(padL + c * cellW + cellW / 2, padT - 10);
      ctx.rotate(-Math.PI / 5);
      ctx.fillStyle = "#cbd5e1";
      ctx.textAlign = "left";
      ctx.fillText(kTokens[c].slice(0, 9), 0, 0);
      ctx.restore();
    }

    for (let r = 0; r < rows; r++) {
      ctx.fillStyle = "#cbd5e1";
      ctx.textAlign = "right";
      ctx.font = "600 11px JetBrains Mono, monospace";
      ctx.fillText(qTokens[r].slice(0, 9), padL - 10, padT + r * cellH + cellH / 2 + 4);

      for (let c = 0; c < cols; c++) {
        const val = matrix[r][c];
        const x = padL + c * cellW;
        const y = padT + r * cellH;

        if (attnMode === "causal" && c > r) {
          ctx.fillStyle = "#0f172a";
          ctx.fillRect(x + 1, y + 1, cellW - 2, cellH - 2);
          ctx.fillStyle = "#475569";
          ctx.textAlign = "center";
          ctx.font = "500 10px JetBrains Mono, monospace";
          ctx.fillText("×", x + cellW / 2, y + cellH / 2 + 3);
        } else {
          const intensity = Math.min(1, val * 1.8);
          const red = Math.round(32 + intensity * 145);
          const green = Math.round(28 + intensity * 72);
          const blue = Math.round(78 + intensity * 170);
          ctx.fillStyle = `rgb(${red},${green},${blue})`;
          ctx.fillRect(x + 1, y + 1, cellW - 2, cellH - 2);

          if (cellW >= 28) {
            ctx.fillStyle = intensity > 0.55 ? "#ffffff" : "#cbd5e1";
            ctx.textAlign = "center";
            ctx.font = "600 10px JetBrains Mono, monospace";
            ctx.fillText(val.toFixed(2), x + cellW / 2, y + cellH / 2 + 3);
          }
        }
      }
    }

    return { padL, padT, cellW, cellH, rows, cols };
  }

  function updateAttentionView() {
    const qTokens = tokenize(document.getElementById("attnQueryText").value);
    const kTokens = attnMode === "cross" ? tokenize(document.getElementById("attnKeyText").value) : qTokens;

    document.getElementById("attnKeyBox").classList.toggle("hidden-box", attnMode !== "cross");

    const res = computeMultiHeadAttention(qTokens, kTokens, attnMode);
    currentAttnData = { qTokens, kTokens, heads: res.heads };

    const badgeMap = {
      bidirectional: "Full Unmasked Matrix (BERT)",
      causal: "Lower-Triangular Causal Mask (GPT)",
      cross: "Decoder Q × Encoder K/V (T5)"
    };
    document.getElementById("attnMaskBadge").textContent = badgeMap[attnMode];

    const explainMap = {
      bidirectional: "In Encoder-Only models (BERT), every token attends freely to all tokens left and right, yielding rich bidirectional context.",
      causal: "In Decoder-Only models (GPT/LLaMA), future keys (j > i) are masked to -∞ before softmax so token i cannot peek ahead.",
      cross: "In Encoder-Decoder models (T5/BART), decoder queries attend across the entire encoded source sequence (e.g., translation alignment)."
    };
    document.getElementById("attnModeExplanation").textContent = explainMap[attnMode];

    const singleView = document.getElementById("attnSingleView");
    const allView = document.getElementById("attnAllHeadsView");

    if (selectedHead === "all") {
      singleView.classList.add("hidden-box");
      allView.classList.remove("hidden-box");
      const grid = document.getElementById("allHeadsGrid");
      grid.innerHTML = res.heads.map((_, idx) => `
        <div class="head-mini">
          <h4>Head ${idx + 1} (d_k = ${D_K})</h4>
          <canvas id="mini-head-${idx}" width="360" height="300"></canvas>
        </div>
      `).join("");
      res.heads.forEach((mat, idx) => {
        drawAttentionMatrix(document.getElementById(`mini-head-${idx}`), mat, qTokens, kTokens);
      });
      return;
    }

    allView.classList.add("hidden-box");
    singleView.classList.remove("hidden-box");
    const hIdx = parseInt(selectedHead, 10) || 0;
    document.getElementById("attnHeatmapTitle").innerHTML = `<i class="fa-solid fa-fire"></i> Attention Weight Matrix (Head ${hIdx + 1})`;

    const mat = res.heads[hIdx];
    attnCanvasMeta = drawAttentionMatrix(document.getElementById("attnHeatmapCanvas"), mat, qTokens, kTokens);

    // Row entropy & focus chart for last query token
    const lastRow = mat[mat.length - 1];
    const topIdx = lastRow.reduce((best, val, i) => (val > lastRow[best] ? i : best), 0);
    document.getElementById("attnInsightBox").innerHTML =
      `<strong>Last Query Token ("${escapeHtml(qTokens[qTokens.length - 1])}"):</strong> Attends most strongly to key <strong>"${escapeHtml(kTokens[topIdx])}"</strong> (${(lastRow[topIdx] * 100).toFixed(1)}% weight).`;

    const chartCtx = document.getElementById("attnRowBarChart").getContext("2d");
    if (attnRowChart) attnRowChart.destroy();
    if (typeof Chart !== "undefined") {
      attnRowChart = new Chart(chartCtx, {
        type: "bar",
        data: {
          labels: kTokens,
          datasets: [{
            label: `Attention from "${qTokens[qTokens.length - 1]}"`,
            data: lastRow.map((v) => +v.toFixed(3)),
            backgroundColor: "rgba(168, 85, 247, 0.72)",
            borderRadius: 6
          }]
        },
        options: {
          responsive: true,
          plugins: { legend: { labels: { color: "#cbd5e1" } } },
          scales: {
            x: { ticks: { color: "#98a4c7" }, grid: { color: "rgba(148,163,184,0.08)" } },
            y: { min: 0, max: 1, ticks: { color: "#98a4c7" }, grid: { color: "rgba(148,163,184,0.08)" } }
          }
        }
      });
    }
  }

  // ==================== 3. THREE MODEL FAMILIES ARENA ====================
  const FAMILIES = [
    {
      name: "Encoder-Only (Autoencoding)",
      archetype: "BERT · RoBERTa · DeBERTa",
      maskType: "full",
      objective: "Masked Language Modeling (MLM): reconstruct [MASK] tokens using bidirectional context.",
      strengths: [
        "Full left-and-right context on every token.",
        "Fast single-pass embeddings & classification.",
        "Ideal for RAG retrieval and cross-encoder reranking."
      ],
      bestFor: "Sentiment analysis, NER, embeddings, semantic search",
      models: [
        { name: "DeBERTa-v3-large", params: "435M" },
        { name: "BGE-large-en-v1.5", params: "335M" },
        { name: "RoBERTa-base", params: "125M" }
      ]
    },
    {
      name: "Decoder-Only (Autoregressive)",
      archetype: "GPT · LLaMA · Mistral · Gemma",
      maskType: "causal",
      objective: "Causal Language Modeling (CLM): predict next token t+1 given prefix 1..t.",
      strengths: [
        "Natural next-token generation & streaming.",
        "KV-Caching cuts decoding compute from O(T²) to O(T).",
        "Emergent in-context learning, coding & CoT reasoning."
      ],
      bestFor: "Chatbots, coding copilots, reasoning, agents",
      models: [
        { name: "LLaMA-3-8B-Instruct", params: "8B" },
        { name: "Mistral-7B-v0.3", params: "7B" },
        { name: "Gemma-2-9B-it", params: "9B" }
      ]
    },
    {
      name: "Encoder-Decoder (Seq2Seq)",
      archetype: "T5 · Flan-T5 · BART",
      maskType: "cross",
      objective: "Span Infilling / Denoising: encode full source, decode target via cross-attention.",
      strengths: [
        "Decouples bidirectional input reading from target generation.",
        "High parameter efficiency on structured transforms.",
        "Handles mismatched source/target lengths & languages."
      ],
      bestFor: "Translation, summarization, text-to-SQL",
      models: [
        { name: "Flan-T5-large", params: "780M" },
        { name: "BART-large-cnn", params: "400M" },
        { name: "MarianMT", params: "70M" }
      ]
    }
  ];

  function renderFamiliesArena() {
    document.getElementById("familiesArenaGrid").innerHTML = FAMILIES.map((f) => {
      const cells = [];
      for (let r = 0; r < 4; r++) {
        for (let c = 0; c < 4; c++) {
          let on = true;
          if (f.maskType === "causal") on = c <= r;
          if (f.maskType === "cross") on = (r + c) % 2 === 0 || c <= r;
          cells.push(`<span class="mask-cell ${on ? "on" : "off"}"></span>`);
        }
      }
      return `
        <article class="card family-card">
          <span class="family-tag">${escapeHtml(f.archetype)}</span>
          <h3>${escapeHtml(f.name)}</h3>
          <div>
            <div class="field-label">Attention Connectivity Pattern</div>
            <div class="mask-mini-grid" aria-hidden="true">${cells.join("")}</div>
          </div>
          <div>
            <div class="field-label">Pretraining Objective</div>
            <p class="muted" style="margin-bottom:0">${escapeHtml(f.objective)}</p>
          </div>
          <div>
            <div class="field-label">Key Strengths</div>
            <ul class="family-list">${f.strengths.map((s) => `<li>${escapeHtml(s)}</li>`).join("")}</ul>
          </div>
          <div>
            <div class="field-label">Best For</div>
            <div class="eq-box" style="margin-bottom:0">${escapeHtml(f.bestFor)}</div>
          </div>
          <div>
            <div class="field-label">Canonical Open Models</div>
            <div class="model-chip-list">
              ${f.models.map((m) => `<div class="model-row"><strong>${escapeHtml(m.name)}</strong> · <span style="color:#38bdf8">${escapeHtml(m.params)}</span></div>`).join("")}
            </div>
          </div>
        </article>
      `;
    }).join("");
  }

  // ==================== 4. TASK DECISION ADVISOR ====================
  const ADVISOR_PRESETS = [
    { label: "Sentiment & NER", text: "Analyze customer support tickets for sentiment classification and named entity extraction" },
    { label: "Coding Copilot", text: "Build an interactive Python code autocomplete and debugging copilot" },
    { label: "Translation / Summary", text: "Translate legal contracts between English and French and generate concise summaries" },
    { label: "RAG Embeddings", text: "Encode enterprise knowledge base chunks into dense vectors for semantic search" }
  ];

  function evaluateTask(desc) {
    const t = desc.toLowerCase();
    if (/classif|sentiment|ner|entity|extract|embed|search|rerank|toxic|tag|intent|vector/.test(t)) {
      return {
        family: "Encoder-Only (Autoencoding)",
        archetype: "BERT / RoBERTa / DeBERTa / BGE",
        confidence: "97%",
        mask: "Bidirectional (Unmasked)",
        rationale: "Your task centers on sequence understanding, tagging, or fixed-vector representation. Bidirectional attention captures full context in one forward pass without slow token-by-token decoding.",
        models: [
          { name: "microsoft/deberta-v3-large", params: "435M", note: "Top accuracy on classification & NLI" },
          { name: "BAAI/bge-large-en-v1.5", params: "335M", note: "Dense vector embeddings for RAG" },
          { name: "roberta-base", params: "125M", note: "Sub-15ms production inference" }
        ],
        profile: { latency: "< 15 ms (p95)", throughput: "High (> 1,000 req/s batched)", vram: "~1.2 GB VRAM (FP16)" }
      };
    }
    if (/translat|summar|rewrite|sql|paraphrase|seq2seq|grammar/.test(t)) {
      return {
        family: "Encoder-Decoder (Sequence-to-Sequence)",
        archetype: "T5 / Flan-T5 / BART / MarianMT",
        confidence: "94%",
        mask: "Encoder Unmasked + Decoder Causal & Cross-Attention",
        rationale: "Input-to-output transformation tasks benefit from encoding the entire source bidirectionally first, then generating the target via cross-attention alignment.",
        models: [
          { name: "google/flan-t5-large", params: "780M", note: "Strong instruction-tuned seq2seq" },
          { name: "facebook/bart-large-cnn", params: "400M", note: "Abstractive summarization benchmark" },
          { name: "Helsinki-NLP/opus-mt", params: "77M", note: "Fast dedicated neural translation" }
        ],
        profile: { latency: "50–200 ms", throughput: "Moderate (50–200 req/s)", vram: "~2–4 GB VRAM (FP16)" }
      };
    }
    return {
      family: "Decoder-Only (Autoregressive)",
      archetype: "GPT / LLaMA-3 / Mistral / Gemma-2",
      confidence: "96%",
      mask: "Causal Lower-Triangular + KV-Cache",
      rationale: "Open-ended generation, coding, reasoning, and multi-turn agents align naturally with causal next-token prediction and efficient KV-cache reuse.",
      models: [
        { name: "meta-llama/Meta-Llama-3-8B-Instruct", params: "8B", note: "Grouped-Query Attention, strong reasoning" },
        { name: "mistralai/Mistral-7B-Instruct-v0.3", params: "7B", note: "32k context, tool calling" },
        { name: "google/gemma-2-9b-it", params: "9B", note: "High efficiency & instruction adherence" }
      ],
      profile: { latency: "20–45 ms TTFT", throughput: "Streaming token emission", vram: "~6–16 GB VRAM (INT4/FP16)" }
    };
  }

  function runAdvisor() {
    const task = document.getElementById("advisorTaskInput").value.trim();
    if (!task) return;
    const rec = evaluateTask(task);
    document.getElementById("advisorResultArea").innerHTML = `
      <div class="advisor-grid">
        <div class="card">
          <div class="card-header">
            <h3><i class="fa-solid fa-trophy"></i> Recommended: ${escapeHtml(rec.family)}</h3>
            <span class="mono-badge">Confidence: ${rec.confidence}</span>
          </div>
          <p class="muted"><strong style="color:#fff">Archetype:</strong> ${escapeHtml(rec.archetype)} · <strong style="color:#fff">Mask:</strong> ${escapeHtml(rec.mask)}</p>
          <div class="insight-box">${escapeHtml(rec.rationale)}</div>
          <div class="field-label mt-16">Recommended Open-Weights Models</div>
          <div class="model-chip-list">
            ${rec.models.map((m) => `<div class="model-row"><strong>${escapeHtml(m.name)}</strong> (${m.params}) — ${escapeHtml(m.note)}</div>`).join("")}
          </div>
        </div>
        <div class="card">
          <div class="card-header"><h3><i class="fa-solid fa-gauge"></i> Estimated Inference Profile</h3></div>
          <div class="model-chip-list">
            <div class="metric-box"><div class="label">Typical Latency</div><div class="value" style="font-size:1.05rem">${escapeHtml(rec.profile.latency)}</div></div>
            <div class="metric-box"><div class="label">Throughput Pattern</div><div class="value" style="font-size:1.05rem">${escapeHtml(rec.profile.throughput)}</div></div>
            <div class="metric-box"><div class="label">Memory Footprint</div><div class="value" style="font-size:1.05rem">${escapeHtml(rec.profile.vram)}</div></div>
          </div>
        </div>
      </div>
    `;
  }

  // ==================== 5. SCALING & KV-CACHE CALCULATOR ====================
  const SCALING_PRESETS = {
    bert_base: { dModel: 768, nHeads: 12, nLayers: 12, dFf: 3072, vocab: 30522, ctx: 512, prec: "2" },
    gpt2_small: { dModel: 768, nHeads: 12, nLayers: 12, dFf: 3072, vocab: 50257, ctx: 1024, prec: "2" },
    t5_base: { dModel: 768, nHeads: 12, nLayers: 24, dFf: 3072, vocab: 32128, ctx: 512, prec: "2" },
    llama3_8b: { dModel: 4096, nHeads: 32, nLayers: 32, dFf: 14336, vocab: 128256, ctx: 8192, prec: "2" }
  };

  let scalingChart = null;
  let kvGrowthChart = null;

  function updateScalingCalculator() {
    const dModel = parseInt(document.getElementById("scDModel").value, 10);
    const nHeads = parseInt(document.getElementById("scNHeads").value, 10);
    const nLayers = parseInt(document.getElementById("scNLayers").value, 10);
    const dFf = parseInt(document.getElementById("scDFf").value, 10);
    const vocab = parseInt(document.getElementById("scVocab").value, 10);
    const ctxLen = parseInt(document.getElementById("scCtx").value, 10);
    const bytesPerParam = parseFloat(document.getElementById("scPrecision").value);

    document.getElementById("scDModelVal").textContent = dModel;
    document.getElementById("scNHeadsVal").textContent = nHeads;
    document.getElementById("scNLayersVal").textContent = nLayers;
    document.getElementById("scDFfVal").textContent = dFf;
    document.getElementById("scVocabVal").textContent = vocab.toLocaleString();
    document.getElementById("scCtxVal").textContent = ctxLen.toLocaleString();
    document.getElementById("scHeadDimBadge").textContent = `d_k = ${Math.max(1, Math.round(dModel / nHeads))}`;

    const embParams = vocab * dModel;
    const attnPerLayer = 4 * dModel * dModel;
    const ffnPerLayer = 2 * dModel * dFf;
    const normPerLayer = 4 * dModel;
    const totalAttn = nLayers * attnPerLayer;
    const totalFfn = nLayers * (ffnPerLayer + normPerLayer);
    const totalParams = embParams + totalAttn + totalFfn;

    const weightGB = (totalParams * bytesPerParam) / (1024 ** 3);
    const kvBytesPerTok = 2 * nLayers * dModel * bytesPerParam;
    const kvTotalMB = (kvBytesPerTok * ctxLen) / (1024 ** 2);
    const flopsPerTokG = (2 * totalParams) / 1e9;

    const paramLabel = totalParams >= 1e9 ? `${(totalParams / 1e9).toFixed(2)}B` : `${(totalParams / 1e6).toFixed(1)}M`;
    const kvLabel = kvTotalMB >= 1024 ? `${(kvTotalMB / 1024).toFixed(2)} GB` : `${kvTotalMB.toFixed(1)} MB`;

    document.getElementById("scalingMetricsGrid").innerHTML = `
      <div class="metric-box"><div class="label">Total Parameters</div><div class="value">${paramLabel}</div><div class="sub">${totalParams.toLocaleString()} weights</div></div>
      <div class="metric-box"><div class="label">Weight Memory</div><div class="value">${weightGB.toFixed(2)} GB</div><div class="sub">At ${bytesPerParam} bytes/param</div></div>
      <div class="metric-box"><div class="label">KV-Cache @ ${ctxLen.toLocaleString()}</div><div class="value">${kvLabel}</div><div class="sub">${(kvBytesPerTok / 1024).toFixed(1)} KB / token</div></div>
      <div class="metric-box"><div class="label">Compute / Token</div><div class="value">${flopsPerTokG.toFixed(2)} GFLOPs</div><div class="sub">Forward pass (~2N)</div></div>
    `;

    const bCtx = document.getElementById("scalingBreakdownChart").getContext("2d");
    if (scalingChart) scalingChart.destroy();
    if (typeof Chart !== "undefined") {
      scalingChart = new Chart(bCtx, {
        type: "doughnut",
        data: {
          labels: ["Embeddings (M)", "Attention Weights (M)", "FFN + Norms (M)"],
          datasets: [{
            data: [+(embParams / 1e6).toFixed(1), +(totalAttn / 1e6).toFixed(1), +(totalFfn / 1e6).toFixed(1)],
            backgroundColor: ["#38bdf8", "#6366f1", "#a855f7"],
            borderWidth: 0
          }]
        },
        options: {
          responsive: true,
          plugins: { legend: { position: "right", labels: { color: "#cbd5e1" } } }
        }
      });
    }

    const ctxSteps = [512, 1024, 2048, 4096, 8192, 16384, 32768];
    const kvSeries = ctxSteps.map((c) => +((kvBytesPerTok * c) / (1024 ** 2)).toFixed(1));
    const kCtx = document.getElementById("kvCacheGrowthChart").getContext("2d");
    if (kvGrowthChart) kvGrowthChart.destroy();
    if (typeof Chart !== "undefined") {
      kvGrowthChart = new Chart(kCtx, {
        type: "line",
        data: {
          labels: ctxSteps.map((c) => c >= 1024 ? `${c / 1024}k` : `${c}`),
          datasets: [{
            label: "KV-Cache Memory (MB) across Context Lengths",
            data: kvSeries,
            borderColor: "#c084fc",
            backgroundColor: "rgba(192, 132, 252, 0.16)",
            fill: true,
            tension: 0.25
          }]
        },
        options: {
          responsive: true,
          plugins: { legend: { labels: { color: "#cbd5e1" } } },
          scales: {
            x: { ticks: { color: "#98a4c7" }, grid: { color: "rgba(148,163,184,0.08)" } },
            y: { ticks: { color: "#98a4c7" }, grid: { color: "rgba(148,163,184,0.08)" } }
          }
        }
      });
    }
  }

  // ==================== 6. LEARNING QUIZ ====================
  const QUIZ_QUESTIONS = [
    {
      q: "1. Why do we divide QKᵀ by √d_k in Scaled Dot-Product Attention?",
      opts: [
        "To keep dot-product variance near 1 and prevent tiny softmax gradients for large d_k",
        "To double the sequence length before LayerNorm",
        "To replace the Feed-Forward Network"
      ],
      ans: 0,
      why: "Without dividing by √d_k, dot products grow in magnitude with d_k, pushing softmax into saturated regions with near-zero gradients."
    },
    {
      q: "2. What prevents a GPT-style Decoder-Only model from seeing future tokens during training?",
      opts: [
        "Sinusoidal positional encoding",
        "A lower-triangular causal mask (-∞ above the diagonal) before softmax",
        "Removing residual connections"
      ],
      ans: 1,
      why: "Setting future positions to -∞ forces exp(-∞) = 0 in softmax, ensuring token t only attends to ≤ t."
    },
    {
      q: "3. Which Transformer family is best suited for fast dense vector embeddings in RAG?",
      opts: [
        "Encoder-Only (BERT / BGE / DeBERTa)",
        "Decoder-Only with 405B parameters only",
        "Unmasked RNN without attention"
      ],
      ans: 0,
      why: "Encoder-Only models read the full passage bidirectionally in a single pass, producing compact high-quality sentence representations."
    },
    {
      q: "4. What does KV-Caching save during autoregressive LLM inference?",
      opts: [
        "It eliminates the need for an embedding table",
        "It stores past Key & Value tensors so each new token avoids recomputing prior K/V projections",
        "It compresses FP32 weights into JPEG images"
      ],
      ans: 1,
      why: "Caching K and V reduces per-step decoding complexity from O(T²) recomputation to O(T) attention over cached history."
    },
    {
      q: "5. In a standard Transformer block, what is the typical FFN inner dimension d_ff relative to d_model?",
      opts: ["0.25 × d_model", "4 × d_model (or ~3.5× with SwiGLU)", "Always equal to vocab_size"],
      ans: 1,
      why: "Standard Transformers expand d_model → 4·d_model inside the FFN (e.g., 768 → 3072 in BERT/GPT-2) before projecting back."
    }
  ];

  function renderQuiz() {
    document.getElementById("quizContainer").innerHTML = QUIZ_QUESTIONS.map((item, idx) => `
      <div class="quiz-q">
        <p>${escapeHtml(item.q)}</p>
        <div class="quiz-opts">
          ${item.opts.map((o, oi) => `
            <label class="quiz-opt">
              <input type="radio" name="tq${idx}" value="${oi}" />
              <span>${escapeHtml(o)}</span>
            </label>
          `).join("")}
        </div>
        <div class="quiz-feedback" id="tq-fb-${idx}"></div>
      </div>
    `).join("");
  }

  function gradeQuiz() {
    let score = 0;
    QUIZ_QUESTIONS.forEach((item, idx) => {
      const checked = document.querySelector(`input[name="tq${idx}"]:checked`);
      const fb = document.getElementById(`tq-fb-${idx}`);
      if (!checked) {
        fb.className = "quiz-feedback bad";
        fb.textContent = "Please choose an answer.";
        return;
      }
      if (parseInt(checked.value, 10) === item.ans) {
        score++;
        fb.className = "quiz-feedback ok";
        fb.textContent = `Correct! ${item.why}`;
      } else {
        fb.className = "quiz-feedback bad";
        fb.textContent = `Not quite. ${item.why}`;
      }
    });
    document.getElementById("quizScoreBadge").textContent = `Score: ${score} / ${QUIZ_QUESTIONS.length}`;
  }

  function escapeHtml(str) {
    return String(str).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  function init() {
    setupNavigation();
    renderFamiliesArena();
    renderQuiz();

    // Tracer wiring
    document.querySelectorAll("[data-trace-sample]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.getElementById("traceInput").value = btn.dataset.traceSample;
        renderTrace(false);
      });
    });
    document.getElementById("btnRunTrace").addEventListener("click", () => renderTrace(false));
    document.getElementById("btnAnimateTrace").addEventListener("click", () => renderTrace(true));
    document.getElementById("traceMaskSelect").addEventListener("change", () => renderTrace(false));

    // Attention wiring
    document.querySelectorAll("[data-attn-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-attn-mode]").forEach((b) => b.classList.remove("active-chip"));
        btn.classList.add("active-chip");
        attnMode = btn.dataset.attnMode;
        updateAttentionView();
      });
    });
    document.querySelectorAll("[data-head]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-head]").forEach((b) => b.classList.remove("active-chip"));
        btn.classList.add("active-chip");
        selectedHead = btn.dataset.head;
        updateAttentionView();
      });
    });
    document.getElementById("btnUpdateAttn").addEventListener("click", updateAttentionView);

    document.getElementById("attnHeatmapCanvas").addEventListener("mousemove", (e) => {
      if (!attnCanvasMeta || !currentAttnData || selectedHead === "all") return;
      const rect = e.target.getBoundingClientRect();
      const x = (e.clientX - rect.left) * (e.target.width / rect.width);
      const y = (e.clientY - rect.top) * (e.target.height / rect.height);
      const col = Math.floor((x - attnCanvasMeta.padL) / attnCanvasMeta.cellW);
      const row = Math.floor((y - attnCanvasMeta.padT) / attnCanvasMeta.cellH);
      if (row >= 0 && row < attnCanvasMeta.rows && col >= 0 && col < attnCanvasMeta.cols) {
        const hIdx = parseInt(selectedHead, 10) || 0;
        const wVal = currentAttnData.heads[hIdx][row][col];
        const qTok = currentAttnData.qTokens[row];
        const kTok = currentAttnData.kTokens[col];
        const maskedNote = attnMode === "causal" && col > row ? " [MASKED -∞ → 0.000]" : "";
        document.getElementById("attnTooltip").textContent =
          `Head ${hIdx + 1}: Query "${qTok}" → Key "${kTok}" = ${(wVal * 100).toFixed(2)}%${maskedNote}`;
      }
    });

    // Advisor wiring
    document.getElementById("advisorPresetChips").innerHTML = ADVISOR_PRESETS
      .map((p, idx) => `<button class="chip" data-adv-idx="${idx}" type="button">${escapeHtml(p.label)}</button>`)
      .join("");
    document.querySelectorAll("[data-adv-idx]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.getElementById("advisorTaskInput").value = ADVISOR_PRESETS[btn.dataset.advIdx].text;
        runAdvisor();
      });
    });
    document.getElementById("btnRunAdvisor").addEventListener("click", runAdvisor);
    document.getElementById("advisorTaskInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter") runAdvisor();
    });

    // Scaling wiring
    document.querySelectorAll("[data-scale-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const p = SCALING_PRESETS[btn.dataset.scalePreset];
        document.getElementById("scDModel").value = p.dModel;
        document.getElementById("scNHeads").value = p.nHeads;
        document.getElementById("scNLayers").value = p.nLayers;
        document.getElementById("scDFf").value = p.dFf;
        document.getElementById("scVocab").value = p.vocab;
        document.getElementById("scCtx").value = p.ctx;
        document.getElementById("scPrecision").value = p.prec;
        updateScalingCalculator();
      });
    });
    ["scDModel", "scNHeads", "scNLayers", "scDFf", "scVocab", "scCtx", "scPrecision"].forEach((id) => {
      document.getElementById(id).addEventListener("input", updateScalingCalculator);
      document.getElementById(id).addEventListener("change", updateScalingCalculator);
    });

    // Quiz wiring
    document.getElementById("btnCheckQuiz").addEventListener("click", gradeQuiz);
    document.getElementById("btnResetQuiz").addEventListener("click", () => {
      renderQuiz();
      document.getElementById("quizScoreBadge").textContent = `Score: 0 / ${QUIZ_QUESTIONS.length}`;
    });

    // Initial renders
    renderTrace(false);
    updateAttentionView();
    runAdvisor();
    updateScalingCalculator();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
