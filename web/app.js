/* In-browser chest X-ray classifier: ONNX Runtime Web (WASM) + class activation maps. */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const state = { config: null, modelId: null, sessions: new Map(), image: null, last: null, runId: 0, override: false };

  // ---------- setup ----------
  async function init() {
    if (typeof ort === "undefined") return showStatus("Could not load ONNX Runtime Web (check your connection or ad blocker).", "error");
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

    state.config = await (await fetch("models.json")).json();
    renderModels();
    renderExamples();
    selectModel(state.config.default, false);
    bindInput();
  }

  function renderModels() {
    const box = $("models");
    for (const m of state.config.models) {
      const b = document.createElement("button");
      b.type = "button";
      b.setAttribute("role", "radio");
      b.dataset.id = m.id;
      b.setAttribute("aria-label", m.label);
      b.innerHTML = `<strong>${m.label}</strong><span>${(m.test_accuracy * 100).toFixed(1)}% test acc · ${m.size_mb} MB</span>`;
      b.addEventListener("click", () => selectModel(m.id, true));
      box.appendChild(b);
    }
  }

  function renderExamples() {
    const box = $("examples");
    state.config.examples.forEach((ex, i) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "example";
      b.title = `Example ${i + 1} (ground truth: ${ex.label})`;
      b.setAttribute("aria-label", `Example ${i + 1}, ground truth ${ex.label}`);
      b.innerHTML = `<img src="${ex.file}" alt="Example chest X-ray, ground truth ${ex.label}" loading="lazy"><span>${ex.label}</span>`;
      b.addEventListener("click", async () => {
        document.querySelectorAll(".example").forEach((e) => e.classList.remove("active"));
        b.classList.add("active");
        loadImage(await (await fetch(ex.file)).blob());
      });
      box.appendChild(b);
    });
  }

  function selectModel(id, rerun) {
    state.modelId = id;
    const m = currentModel();
    document.querySelectorAll("#models button").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.id === id)));
    $("model-desc").textContent = m.description;
    if (rerun && state.image) run();
  }

  const currentModel = () => state.config.models.find((m) => m.id === state.modelId);

  function bindInput() {
    const dz = $("dropzone"), input = $("file-input");
    input.addEventListener("change", () => input.files[0] && loadImage(input.files[0]));
    dz.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
    ["dragenter", "dragover"].forEach((t) => dz.addEventListener(t, (e) => { e.preventDefault(); dz.classList.add("drag"); }));
    ["dragleave", "drop"].forEach((t) => dz.addEventListener(t, (e) => { e.preventDefault(); dz.classList.remove("drag"); }));
    dz.addEventListener("drop", (e) => { const f = e.dataTransfer.files[0]; if (f) loadImage(f); });
    window.addEventListener("paste", (e) => {
      const item = [...(e.clipboardData?.items || [])].find((it) => it.type.startsWith("image/"));
      if (item) loadImage(item.getAsFile());
    });
    $("alpha").addEventListener("input", () => state.last && drawCam(state.last));
    $("ood-override").addEventListener("click", () => { state.override = true; if (state.last) render(state.last); });
  }

  // ---------- image + model loading ----------
  function loadImage(blob) {
    if (!blob.type.startsWith("image/")) return showStatus("Please choose an image file.", "error");
    const url = URL.createObjectURL(blob);
    const img = new Image();
    img.onload = () => {
      state.image = img;
      state.override = false;
      const prev = $("preview");
      prev.src = url;
      prev.hidden = false;
      $("drop-hint").hidden = true;
      run();
    };
    img.onerror = () => showStatus("This file could not be decoded as an image.", "error");
    img.src = url;
  }

  async function getSession(model) {
    if (state.sessions.has(model.id)) return state.sessions.get(model.id);
    const res = await fetch(model.file);
    if (!res.ok) throw new Error(`Model download failed (HTTP ${res.status})`);
    const total = Number(res.headers.get("Content-Length")) || model.size_mb * 1e6;
    const reader = res.body.getReader();
    const chunks = [];
    let loaded = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      loaded += value.length;
      showStatus(`Downloading ${model.label}: ${(loaded / 1e6).toFixed(1)} / ${(total / 1e6).toFixed(1)} MB (one-time)`, "loading", loaded / total);
    }
    const bytes = new Uint8Array(loaded);
    let offset = 0;
    for (const c of chunks) { bytes.set(c, offset); offset += c.length; }
    showStatus("Initialising the model…", "loading");
    const session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
    state.sessions.set(model.id, session);
    return session;
  }

  // ---------- inference ----------
  function preprocess(img, size, mean, std) {
    const c = document.createElement("canvas");
    c.width = c.height = size;
    const ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(img, 0, 0, size, size);                       // same as Resize((size, size))
    const { data } = ctx.getImageData(0, 0, size, size);
    const plane = size * size;
    const out = new Float32Array(3 * plane);
    for (let i = 0; i < plane; i++) {
      for (let ch = 0; ch < 3; ch++) {
        out[ch * plane + i] = (data[i * 4 + ch] / 255 - mean[ch]) / std[ch];
      }
    }
    return new ort.Tensor("float32", out, [1, 3, size, size]);
  }

  const softmax = (x) => { const m = Math.max(...x); const e = x.map((v) => Math.exp(v - m)); const s = e.reduce((a, b) => a + b, 0); return e.map((v) => v / s); };

  async function run() {
    const cfg = state.config, model = currentModel(), runId = ++state.runId;
    try {
      const session = await getSession(model);
      showStatus("Running inference…", "loading");
      const input = preprocess(state.image, cfg.image_size, cfg.mean, cfg.std);
      await session.run({ image: input });                       // warm-up (first call compiles kernels)
      const t0 = performance.now();
      const out = await session.run({ image: input });
      const ms = performance.now() - t0;
      if (runId !== state.runId) return;                         // a newer request superseded this one

      const probs = softmax(Array.from(out.logits.data));
      const idx = probs.indexOf(Math.max(...probs));
      const [, C, h, w] = out.cam.dims;
      const cam = out.cam.data.slice(idx * h * w, (idx + 1) * h * w);
      const ood = out.ood_score ? out.ood_score.data[0] : -1;
      state.last = { probs, idx, cam, h, w, ms, model, ood };
      render(state.last);
      void C;
    } catch (err) {
      console.error(err);
      showStatus(`Something went wrong: ${err.message || err}`, "error");
    }
  }

  // ---------- rendering ----------
  function render(r) {
    const cfg = state.config, name = cfg.class_names[r.idx], p = r.probs[r.idx];
    const positive = name === cfg.positive_class;
    $("status").hidden = true;

    // Out-of-distribution gate: withhold the diagnosis unless the user explicitly overrides it.
    const isOod = r.ood >= 0 && r.model.ood_threshold && r.ood > r.model.ood_threshold;
    $("ood").hidden = !isOod;
    $("stat-ood").textContent = r.ood >= 0 ? `${r.ood.toFixed(0)} / ${r.model.ood_threshold.toFixed(0)}${isOod ? " ✗" : " ✓"}` : "n/a";
    if (isOod) {
      $("ood-score").textContent = r.ood.toFixed(0);
      $("ood-thr").textContent = r.model.ood_threshold.toFixed(0);
      $("ood-override").hidden = state.override;
      if (!state.override) {
        ["verdict", "bars", "cam-block"].forEach((id) => ($(id).hidden = true));
        $("stats").hidden = false;
        $("stat-time").textContent = `${r.ms.toFixed(0)} ms`;
        $("stat-size").textContent = `${r.model.size_mb} MB`;
        $("stat-input").textContent = `${cfg.image_size}×${cfg.image_size}`;
        $("stat-acc").textContent = `${(r.model.test_accuracy * 100).toFixed(1)}%`;
        return;
      }
    }

    const v = $("verdict");
    v.hidden = false;
    v.className = `verdict ${positive ? "pos" : "neg"}${isOod ? " dimmed" : ""}`;
    $("verdict-label").textContent = name;
    $("verdict-text").innerHTML = `${positive ? "Signs of pneumonia detected" : "No signs of pneumonia detected"} · confidence <b>${p > 0.999 ? "&gt;99.9%" : (p * 100).toFixed(1) + "%"}</b>`;

    const bars = $("bars");
    bars.hidden = false;
    bars.innerHTML = cfg.class_names
      .map((c, i) => ({ c, p: r.probs[i], top: i === r.idx }))
      .sort((a, b) => b.p - a.p)
      .map(({ c, p, top }) => `<div class="bar-row${top ? " top" : ""}"><span>${c}</span><div class="track"><div class="fill" style="width:${(p * 100).toFixed(1)}%"></div></div><span class="pct">${(p * 100).toFixed(1)}%</span></div>`)
      .join("");

    $("cam-block").hidden = false;
    drawCam(r);

    $("stats").hidden = false;
    $("stat-time").textContent = `${r.ms.toFixed(0)} ms`;
    $("stat-size").textContent = `${r.model.size_mb} MB`;
    $("stat-input").textContent = `${cfg.image_size}×${cfg.image_size}`;
    $("stat-acc").textContent = `${(r.model.test_accuracy * 100).toFixed(1)}%`;
  }

  // Matplotlib-like "jet" colormap.
  const jet = (t) => {
    const c = (x) => Math.max(0, Math.min(1, x));
    return [c(1.5 - Math.abs(4 * t - 3)), c(1.5 - Math.abs(4 * t - 2)), c(1.5 - Math.abs(4 * t - 1))];
  };

  function drawCam(r) {
    const canvas = $("cam-canvas"), S = canvas.width, ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(state.image, 0, 0, S, S);
    const base = ctx.getImageData(0, 0, S, S);

    // min-max normalise the low-resolution CAM, then upsample it bilinearly via a canvas
    let lo = Infinity, hi = -Infinity;
    for (const v of r.cam) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    const small = document.createElement("canvas");
    small.width = r.w; small.height = r.h;
    const sctx = small.getContext("2d");
    const sImg = sctx.createImageData(r.w, r.h);
    for (let i = 0; i < r.cam.length; i++) {
      const g = Math.round(((r.cam[i] - lo) / (hi - lo + 1e-8)) * 255);
      sImg.data.set([g, g, g, 255], i * 4);
    }
    sctx.putImageData(sImg, 0, 0);
    const big = document.createElement("canvas");
    big.width = big.height = S;
    const bctx = big.getContext("2d", { willReadFrequently: true });
    bctx.imageSmoothingEnabled = true;
    bctx.imageSmoothingQuality = "high";
    bctx.drawImage(small, 0, 0, S, S);
    const heat = bctx.getImageData(0, 0, S, S).data;

    const alpha = Number($("alpha").value) / 100;
    const px = base.data;
    for (let i = 0; i < px.length; i += 4) {
      const [cr, cg, cb] = jet(heat[i] / 255);
      px[i] = (1 - alpha) * px[i] + alpha * cr * 255;
      px[i + 1] = (1 - alpha) * px[i + 1] + alpha * cg * 255;
      px[i + 2] = (1 - alpha) * px[i + 2] + alpha * cb * 255;
    }
    ctx.putImageData(base, 0, 0);
  }

  function showStatus(text, kind = "", progress = null) {
    const s = $("status");
    s.hidden = false;
    s.className = `status ${kind}`;
    s.textContent = text;
    if (progress !== null) {
      const bar = document.createElement("div");
      bar.className = "progress";
      bar.innerHTML = `<i style="width:${Math.min(100, progress * 100).toFixed(0)}%"></i>`;
      s.appendChild(bar);
    }
    if (kind === "loading" || kind === "error") {
      ["ood", "verdict", "bars", "cam-block", "stats"].forEach((id) => ($(id).hidden = true));
    }
  }

  init().catch((e) => showStatus(`Failed to start: ${e.message || e}`, "error"));
})();
