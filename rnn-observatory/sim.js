(() => {
  const N = 160;
  const HISTORY = 180;
  const ALPHA_MIN = 0.01;
  const ALPHA_MAX = 1.0;

  function logSliderToAlpha(t) {
    return ALPHA_MIN * Math.pow(ALPHA_MAX / ALPHA_MIN, Math.max(0, Math.min(1, t)));
  }

  function alphaToLogSlider(a) {
    const c = Math.max(ALPHA_MIN, Math.min(ALPHA_MAX, a));
    return Math.log(c / ALPHA_MIN) / Math.log(ALPHA_MAX / ALPHA_MIN);
  }

  // Deterministic PRNG (Mulberry32) + Box-Muller Gaussian
  function mulberry32(seed) {
    let a = seed >>> 0;
    return () => {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function gaussian(rng) {
    const u1 = Math.max(1e-7, rng());
    const u2 = rng();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  }

  // Exact linear Green (-1) <-> Black (0) <-> Purple (+1) colormap matching theme.ts
  function lerpColor(a, b, t) {
    const c = Math.max(0, Math.min(1, t));
    return [
      Math.round(a[0] + (b[0] - a[0]) * c),
      Math.round(a[1] + (b[1] - a[1]) * c),
      Math.round(a[2] + (b[2] - a[2]) * c),
    ];
  }

  const C_NEG_HI = [32, 212, 96];
  const C_NEG_MID = [16, 106, 48];
  const C_NEUTRAL = [0, 0, 0];
  const C_POS_MID = [103, 46, 128];
  const C_POS_HI = [206, 92, 255];

  function sampleColormap(v) {
    const x = Math.max(-1, Math.min(1, v));
    if (x < -0.5) return lerpColor(C_NEG_HI, C_NEG_MID, (x + 1) * 2);
    if (x < 0) return lerpColor(C_NEG_MID, C_NEUTRAL, (x + 0.5) * 2);
    if (x < 0.5) return lerpColor(C_NEUTRAL, C_POS_MID, x * 2);
    return lerpColor(C_POS_MID, C_POS_HI, (x - 0.5) * 2);
  }

  // Vogel golden-angle disk layout
  const ga = Math.PI * (3 - Math.sqrt(5));
  const locs = Array.from({ length: N }, (_, i) => {
    const r = 0.92 * Math.sqrt((i + 0.5) / N);
    const th = i * ga;
    return { x: r * Math.cos(th), y: r * Math.sin(th) };
  });

  // Unit-scale random weight matrix W0_{ij} ~ N(0, 1/(N-1)), W0_{ii} = 0
  // Effective weight matrix is W = G * W0, so Var(W_{ij}) = G^2 / (N-1) and rho(W) ≈ G.
  const rng = mulberry32(2026);
  const wStd = 1 / Math.sqrt(N - 1);
  const W0 = new Float32Array(N * N);
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      W0[i * N + j] = i === j ? 0 : gaussian(rng) * wStd;
    }
  }

  const h = new Float32Array(N);
  const nextH = new Float32Array(N);

  function initState() {
    for (let i = 0; i < N; i++) {
      h[i] = Math.tanh(gaussian(rng) * 0.65);
    }
  }
  initState();

  // Simulation parameters
  let g = 1.8;
  let alpha = 0.05;
  let sigma = 0.0;
  let paused = false;
  let selectedIdx = 12;
  const trace = new Float32Array(HISTORY);
  let traceHead = 0;
  let traceLen = 0;
  const ripples = [];

  function step() {
    const keep = 1 - alpha;
    for (let i = 0; i < N; i++) {
      let sum = 0;
      const row = i * N;
      for (let j = 0; j < N; j++) sum += W0[row + j] * h[j];
      const kick = sigma > 0 ? gaussian(rng) * sigma : 0;
      const u = g * sum + kick;
      const act = Math.tanh(u);
      nextH[i] = Math.max(-1, Math.min(1, keep * h[i] + alpha * act));
    }
    h.set(nextH);

    trace[traceHead] = h[selectedIdx];
    traceHead = (traceHead + 1) % HISTORY;
    if (traceLen < HISTORY) traceLen++;
  }

  // Warm up for 45 steps so initial render is already alive
  for (let s = 0; s < 45; s++) step();

  // DOM bindings
  const canvas = document.getElementById("rnn-canvas");
  const traceCanvas = document.getElementById("trace-canvas");
  if (!canvas || !traceCanvas) return;
  const ctx = canvas.getContext("2d");
  const tctx = traceCanvas.getContext("2d");

  const gSlider = document.getElementById("slider-g");
  const alphaSlider = document.getElementById("slider-alpha");
  const sigmaSlider = document.getElementById("slider-sigma");
  const gVal = document.getElementById("val-g");
  const alphaVal = document.getElementById("val-alpha");
  const sigmaVal = document.getElementById("val-sigma");
  const regimeEl = document.getElementById("sim-regime");
  const neuronTag = document.getElementById("trace-neuron-tag");
  const neuronReadout = document.getElementById("trace-readout");
  const pauseBtn = document.getElementById("btn-pause");
  const perturbBtn = document.getElementById("btn-perturb");

  if (alphaSlider) {
    alphaSlider.value = String(alphaToLogSlider(alpha));
  }
  if (alphaVal) {
    alphaVal.textContent = alpha.toFixed(3);
  }

  function updateRegimeLabel() {
    if (!regimeEl) return;
    if (g < 0.95) {
      regimeEl.textContent = "subcritical · decay";
      regimeEl.style.color = "#44d4d0";
    } else if (g <= 1.12) {
      regimeEl.textContent = "critical · edge of chaos";
      regimeEl.style.color = "#52d09a";
    } else {
      regimeEl.textContent = "supercritical · chaotic";
      regimeEl.style.color = "#eea244";
    }
  }
  updateRegimeLabel();

  gSlider.addEventListener("input", () => {
    g = parseFloat(gSlider.value);
    gVal.textContent = g.toFixed(2);
    updateRegimeLabel();
  });
  alphaSlider.addEventListener("input", () => {
    alpha = logSliderToAlpha(parseFloat(alphaSlider.value));
    alphaVal.textContent = alpha.toFixed(3);
  });
  sigmaSlider.addEventListener("input", () => {
    sigma = parseFloat(sigmaSlider.value);
    sigmaVal.textContent = sigma.toFixed(2);
  });

  pauseBtn.addEventListener("click", () => {
    paused = !paused;
    pauseBtn.textContent = paused ? "Resume" : "Pause";
  });

  perturbBtn.addEventListener("click", () => {
    for (let i = 0; i < N; i++) {
      h[i] = Math.max(-1, Math.min(1, h[i] + gaussian(rng) * 0.45));
    }
  });

  function pokeRegion(nx, ny, sign = 1) {
    const rad = 0.22;
    const inv2 = 1 / (2 * rad * rad);
    for (let i = 0; i < N; i++) {
      const dx = locs[i].x - nx;
      const dy = locs[i].y - ny;
      const d2 = dx * dx + dy * dy;
      if (d2 < rad * rad * 9) {
        h[i] = Math.max(-1, Math.min(1, h[i] + sign * 1.4 * Math.exp(-d2 * inv2)));
      }
    }
    ripples.push({ nx, ny, t0: performance.now(), positive: sign > 0 });
  }

  function pointerToNorm(ev) {
    const rect = canvas.getBoundingClientRect();
    const cx = rect.width * 0.5;
    const cy = rect.height * 0.5;
    const diskR = Math.min(rect.width, rect.height) * 0.45;
    return {
      nx: (ev.clientX - rect.left - cx) / diskR,
      ny: (ev.clientY - rect.top - cy) / diskR,
    };
  }

  canvas.addEventListener("click", (ev) => {
    const { nx, ny } = pointerToNorm(ev);
    if (nx * nx + ny * ny > 1.05) return;
    let best = -1;
    let bestD2 = 0.04;
    for (let i = 0; i < N; i++) {
      const d2 = (locs[i].x - nx) ** 2 + (locs[i].y - ny) ** 2;
      if (d2 < bestD2) {
        bestD2 = d2;
        best = i;
      }
    }
    if (best >= 0) {
      selectedIdx = best;
      traceLen = 0;
      traceHead = 0;
      neuronTag.textContent = `Neuron #${selectedIdx}`;
    } else {
      pokeRegion(nx, ny, 1);
    }
  });

  canvas.addEventListener("contextmenu", (ev) => {
    ev.preventDefault();
    const { nx, ny } = pointerToNorm(ev);
    if (nx * nx + ny * ny <= 1.05) {
      pokeRegion(nx, ny, ev.shiftKey ? -1 : 1);
    }
  });

  function resizeCanvases() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    canvas.width = Math.max(1, Math.round(rect.width * dpr));
    canvas.height = Math.max(1, Math.round(rect.height * dpr));
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const trect = traceCanvas.getBoundingClientRect();
    traceCanvas.width = Math.max(1, Math.round(trect.width * dpr));
    traceCanvas.height = Math.max(1, Math.round(trect.height * dpr));
    tctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  resizeCanvases();
  window.addEventListener("resize", resizeCanvases);

  function render(now) {
    if (!paused) {
      step();
    }

    const rect = canvas.getBoundingClientRect();
    const cw = rect.width;
    const ch = rect.height;
    const cx = cw * 0.5;
    const cy = ch * 0.5;
    const diskR = Math.min(cw, ch) * 0.45;
    const nodeR = Math.max(2.6, Math.min(8.5, (0.56 * diskR) / Math.sqrt(N)));

    ctx.clearRect(0, 0, cw, ch);

    // Disk background + subtle ticks
    ctx.beginPath();
    ctx.arc(cx, cy, diskR, 0, Math.PI * 2);
    ctx.fillStyle = "#000000";
    ctx.fill();
    ctx.lineWidth = 1.2;
    ctx.strokeStyle = "#334258";
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(cx, cy, diskR * 0.5, 0, Math.PI * 2);
    ctx.lineWidth = 1;
    ctx.strokeStyle = "rgba(56, 72, 96, 0.25)";
    ctx.stroke();

    for (let k = 0; k < 12; k++) {
      const a = (k * Math.PI * 2) / 12;
      const len = k % 3 === 0 ? 8 : 5;
      ctx.beginPath();
      ctx.moveTo(cx + Math.cos(a) * (diskR + 2), cy + Math.sin(a) * (diskR + 2));
      ctx.lineTo(cx + Math.cos(a) * (diskR + len), cy + Math.sin(a) * (diskR + len));
      ctx.strokeStyle = "rgba(88, 108, 138, 0.45)";
      ctx.lineWidth = 1;
      ctx.stroke();
    }

    // Neurons
    for (let i = 0; i < N; i++) {
      const px = cx + locs[i].x * diskR;
      const py = cy + locs[i].y * diskR;
      const v = h[i];
      const [r, gC, b] = sampleColormap(v);
      const mag = Math.abs(v);
      if (mag > 0.45) {
        ctx.beginPath();
        ctx.arc(px, py, nodeR * 1.55, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(${r},${gC},${b},${((mag - 0.45) * 0.35).toFixed(3)})`;
        ctx.fill();
      }
      ctx.beginPath();
      ctx.arc(px, py, nodeR, 0, Math.PI * 2);
      ctx.fillStyle = `rgb(${r},${gC},${b})`;
      ctx.fill();
    }

    // Selected neuron ring
    const sl = locs[selectedIdx];
    ctx.beginPath();
    ctx.arc(cx + sl.x * diskR, cy + sl.y * diskR, nodeR + 3.2, 0, Math.PI * 2);
    ctx.strokeStyle = "#f5c262";
    ctx.lineWidth = 2;
    ctx.stroke();

    // Poke ripples
    for (let i = ripples.length - 1; i >= 0; i--) {
      const rp = ripples[i];
      const age = (now - rp.t0) / 550;
      if (age >= 1) {
        ripples.splice(i, 1);
        continue;
      }
      const rx = cx + rp.nx * diskR;
      const ry = cy + rp.ny * diskR;
      const rr = 10 + age * diskR * 0.25;
      ctx.beginPath();
      ctx.arc(rx, ry, rr, 0, Math.PI * 2);
      ctx.strokeStyle = rp.positive
        ? `rgba(238, 162, 68, ${(1 - age) * 0.85})`
        : `rgba(68, 212, 208, ${(1 - age) * 0.85})`;
      ctx.lineWidth = 1.6;
      ctx.stroke();
    }

    // Oscilloscope trace
    const tw = traceCanvas.getBoundingClientRect().width;
    const th = traceCanvas.getBoundingClientRect().height;
    tctx.clearRect(0, 0, tw, th);

    tctx.beginPath();
    tctx.moveTo(0, th * 0.5);
    tctx.lineTo(tw, th * 0.5);
    tctx.strokeStyle = "rgba(88, 108, 138, 0.3)";
    tctx.lineWidth = 1;
    tctx.stroke();

    if (traceLen > 1) {
      tctx.beginPath();
      const start = (traceHead - traceLen + HISTORY) % HISTORY;
      for (let i = 0; i < traceLen; i++) {
        const v = trace[(start + i) % HISTORY];
        const tx = ((HISTORY - traceLen + i) / (HISTORY - 1)) * tw;
        const ty = th * 0.5 - v * (th * 0.42);
        if (i === 0) tctx.moveTo(tx, ty);
        else tctx.lineTo(tx, ty);
      }
      tctx.strokeStyle = "#f5c262";
      tctx.lineWidth = 1.75;
      tctx.stroke();
    }

    neuronReadout.textContent = `h = ${h[selectedIdx] >= 0 ? "+" : ""}${h[selectedIdx].toFixed(3)}`;

    requestAnimationFrame(render);
  }
  requestAnimationFrame(render);

  // Copy command button
  const copyBtn = document.getElementById("copy-cmd");
  if (copyBtn) {
    copyBtn.addEventListener("click", () => {
      navigator.clipboard?.writeText("cargo run --release");
      const tag = copyBtn.querySelector(".copied-tag");
      if (tag) {
        tag.textContent = "copied";
        setTimeout(() => {
          tag.textContent = "";
        }, 1600);
      }
    });
  }

  // Click-to-zoom lightbox for schematic figures
  const lightbox = document.getElementById("lightbox");
  const lightboxImg = document.getElementById("lightbox-img");
  document.querySelectorAll(".figure-frame img").forEach((img) => {
    img.addEventListener("click", () => {
      lightboxImg.src = img.src;
      lightboxImg.alt = img.alt;
      lightbox.classList.add("open");
    });
  });
  lightbox?.addEventListener("click", () => lightbox.classList.remove("open"));
  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") lightbox?.classList.remove("open");
  });
})();
