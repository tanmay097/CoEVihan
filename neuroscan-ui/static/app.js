// NeuroScan frontend — talks to server.py (/api/health, /api/samples, /api/predict).

const SEVERITY = {
  "No Impairment": { rank: 0, short: "None" },
  "Very Mild Impairment": { rank: 1, short: "Very mild" },
  "Mild Impairment": { rank: 2, short: "Mild" },
  "Moderate Impairment": { rank: 3, short: "Moderate" },
};
const sevColor = (name) => `var(--sev-${SEVERITY[name]?.rank ?? 0})`;
const byRank = (names) => [...names].sort((a, b) => SEVERITY[a].rank - SEVERITY[b].rank);

const $ = (id) => document.getElementById(id);
const el = (tag, { dataset, ...props } = {}, ...kids) => {
  const n = Object.assign(document.createElement(tag), props);
  if (dataset) Object.assign(n.dataset, dataset);
  kids.flat().forEach((k) => n.append(k));
  return n;
};

const state = {
  classNames: [],
  mode: "overlay",
  history: [],
  samples: [],
  filter: "all",
  busy: false,
  currentSample: null,
  current: null, // { d, fileName }
};

// ── Status ────────────────────────────────────────────────────
async function checkHealth() {
  const s = $("status");
  s.dataset.state = "loading";
  try {
    const r = await fetch("/api/health");
    const h = await r.json();
    state.classNames = h.class_names;
    s.dataset.state = h.ready ? "ready" : "loading";
    s.querySelector(".status-text").textContent = h.ready
      ? `${h.seeds.length}-model ensemble ready`
      : "Loading models…";
    return h;
  } catch {
    s.dataset.state = "error";
    s.querySelector(".status-text").textContent = "Server offline: start run.sh";
    return null;
  }
}

// ── View states ───────────────────────────────────────────────
function show(which) {
  for (const id of ["result-empty", "result-loading", "result-error", "result-body"]) {
    $(id).hidden = id !== which;
  }
  $("result").setAttribute("aria-busy", which === "result-loading");
}

function setViewerVisible(on) {
  $("drop").hidden = on;
  $("viewer").hidden = !on;
  $("modes").hidden = !on;
  $("tools").hidden = !on;
}

function setMode(mode) {
  state.mode = mode;
  $("frame").dataset.mode = mode;
  for (const b of $("modes").querySelectorAll("button")) {
    b.setAttribute("aria-selected", b.dataset.mode === mode);
  }
  $("tag-l").textContent = mode === "overlay" ? "Grad-CAM" : "Input";
}

// ── Analysis ──────────────────────────────────────────────────
async function analyse(blob, { previewUrl, truth = null, sampleKey = null, fileName = null } = {}) {
  if (state.busy) return;
  state.busy = true;
  state.currentSample = sampleKey;
  markCurrentSample();

  setViewerVisible(true);
  $("img-input").src = previewUrl || URL.createObjectURL(blob);
  $("img-overlay").removeAttribute("src");
  $("frame").classList.add("is-scanning");
  $("elapsed").textContent = "";
  show("result-loading");

  try {
    const r = await fetch("/api/predict", {
      method: "POST",
      headers: {
        "Content-Type": "application/octet-stream",
        ...(fileName && { "X-File-Name": encodeURIComponent(fileName) }),
        ...(truth && { "X-Ground-Truth": encodeURIComponent(truth) }),
      },
      body: blob,
    });
    const data = await r.json().catch(() => ({ error: `Server returned ${r.status}.` }));
    if (!r.ok) throw new Error(data.error || `Server returned ${r.status}.`);
    render(data, truth);
    pushHistory(data, truth, sampleKey);
  } catch (err) {
    $("error-text").textContent =
      err instanceof TypeError ? "Can't reach the server. Is run.sh still running?" : err.message;
    show("result-error");
  } finally {
    $("frame").classList.remove("is-scanning");
    state.busy = false;
  }
}

function render(d, truth) {
  const names = state.classNames;
  state.current = d;
  $("report-id").textContent = d.id ? `ID ${d.id}` : "";
  $("report-error").hidden = true;
  $("img-input").src = d.images.input;
  $("img-overlay").src = d.images.overlay;

  // focus box
  const rect = $("focus-rect");
  // A box covering most of the frame says nothing; hide it.
  if (d.focus_box && d.focus_box[2] * d.focus_box[3] > 0.8) d.focus_box = null;
  rect.removeAttribute("width");
  if (d.focus_box) {
    const [x, y, w, h] = d.focus_box;
    Object.entries({ x, y, width: w, height: h }).forEach(([k, v]) => rect.setAttribute(k, v));
  }
  $("frame").dataset.box = d.focus_box && $("show-box").checked ? "on" : "off";

  // verdict
  const vc = $("verdict-class");
  vc.textContent = d.class_name;
  vc.style.setProperty("--sev", sevColor(d.class_name));
  countUp($("conf-num"), d.confidence);
  $("elapsed").textContent = `${d.elapsed_ms} ms`;

  const t = $("truth");
  if (truth) {
    const ok = truth === d.class_name;
    t.hidden = false;
    t.dataset.match = ok;
    t.textContent = ok ? `✓ Matches label: ${SEVERITY[truth].short}` : `✕ Labelled ${truth}`;
  } else t.hidden = true;

  // scale (clinical order)
  $("scale").replaceChildren(
    ...byRank(names).map((n) =>
      el("li", {
        className: n === d.class_name ? "is-active" : "",
        textContent: SEVERITY[n].short,
        style: `--c:${sevColor(n)}`,
        ariaCurrent: n === d.class_name ? "step" : null,
      })
    )
  );

  // probabilities (clinical order)
  $("probs").replaceChildren(
    ...byRank(names).map((n) => {
      const p = d.class_probs[names.indexOf(n)];
      const bar = el("i");
      requestAnimationFrame(() => requestAnimationFrame(() => (bar.style.width = `${(p * 100).toFixed(1)}%`)));
      return el(
        "li",
        { className: n === d.class_name ? "is-top" : "", style: `--c:${sevColor(n)}` },
        el("span", { textContent: n }),
        el("div", { className: "bar", role: "img", ariaLabel: `${n}: ${(p * 100).toFixed(1)} percent` }, bar),
        el("span", { className: "val", textContent: `${(p * 100).toFixed(1)}%` })
      );
    })
  );

  // agreement
  $("agree").replaceChildren(
    ...d.models.map((m) => {
      const n = names[m.label];
      return el(
        "li",
        { className: m.label === d.label ? "" : "is-diff", style: `--c:${sevColor(n)}` },
        el("span", { className: "seed", textContent: `seed ${m.seed}` }),
        el("span", { className: "cls", textContent: SEVERITY[n].short, title: n })
      );
    })
  );

  // ordinal internals
  $("ordinal").replaceChildren(
    ...d.ordinal.map((v, i) => {
      const th = d.thresholds[i];
      const fill = el("i", { style: `width:${(v * 100).toFixed(1)}%` });
      const tick = el("b", { style: `left:calc(${th * 100}% - 1px)`, title: `threshold ${th}` });
      return el(
        "li",
        { className: v > th ? "is-on" : "" },
        el("span", { textContent: `bin ${i + 1}` }),
        el("div", { className: "track" }, fill, tick),
        el("span", { className: "num", textContent: `${v.toFixed(3)} ${v > th ? ">" : "≤"} ${th.toFixed(2)}` })
      );
    })
  );

  show("result-body");
}

function countUp(node, target) {
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (reduce) return (node.textContent = target.toFixed(1));
  const start = performance.now(), dur = 650;
  const step = (now) => {
    const k = Math.min(1, (now - start) / dur);
    node.textContent = (target * (1 - Math.pow(1 - k, 3))).toFixed(1);
    if (k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

// ── History ───────────────────────────────────────────────────
function pushHistory(d, truth, sampleKey) {
  state.history.unshift({ d, truth, sampleKey });
  state.history = state.history.slice(0, 12);
  renderHistory();
}
function renderHistory() {
  $("history-panel").hidden = state.history.length === 0;
  $("history").replaceChildren(
    ...state.history.map((h) =>
      el(
        "li",
        {},
        el(
          "button",
          {
            type: "button",
            style: `--c:${sevColor(h.d.class_name)}`,
            onclick: () => {
              setViewerVisible(true);
              state.currentSample = h.sampleKey;
              markCurrentSample();
              render(h.d, h.truth);
            },
          },
          el("img", { src: h.d.images.input, alt: "" }),
          el(
            "span",
            {},
            el("span", { className: "h-cls", textContent: h.d.class_name }),
            el("span", { className: "h-conf", textContent: `${h.d.confidence.toFixed(1)}% confidence` })
          )
        )
      )
    )
  );
}

// ── Samples ───────────────────────────────────────────────────
async function loadSamples() {
  try {
    const { samples } = await (await fetch("/api/samples")).json();
    state.samples = samples;
    const classes = byRank([...new Set(samples.map((s) => s.class_name))]);
    $("sample-filter").replaceChildren(
      ...["all", ...classes].map((c) =>
        el("button", {
          role: "tab",
          textContent: c === "all" ? "All" : SEVERITY[c].short,
          ariaSelected: c === state.filter,
          onclick: (e) => {
            state.filter = c;
            for (const b of $("sample-filter").children) b.setAttribute("aria-selected", b === e.currentTarget);
            renderSamples();
          },
        })
      )
    );
    renderSamples();
  } catch {
    $("samples").replaceChildren(el("li", { className: "meta", textContent: "Samples unavailable." }));
  }
}
function renderSamples() {
  const list = state.samples
    .filter((s) => state.filter === "all" || s.class_name === state.filter)
    .sort((a, b) => SEVERITY[a.class_name].rank - SEVERITY[b.class_name].rank);
  $("samples").replaceChildren(
    ...list.map((s) =>
      el(
        "li",
        {},
        el(
          "button",
          {
            type: "button",
            className: "sample",
            style: `--c:${sevColor(s.class_name)}`,
            dataset: { key: s.url },
            ariaLabel: `Analyse sample labelled ${s.class_name}`,
            onclick: async () => {
              const blob = await (await fetch(s.url)).blob();
              analyse(blob, { previewUrl: s.url, truth: s.class_name, sampleKey: s.url, fileName: `${s.class_name}/${s.file}` });
              if (matchMedia("(max-width: 960px)").matches) $("main").scrollIntoView({ behavior: "smooth" });
            },
          },
          el("img", { src: s.url, alt: "", loading: "lazy" }),
          el("span", { textContent: s.class_name })
        )
      )
    )
  );
  markCurrentSample();
}
function markCurrentSample() {
  for (const b of document.querySelectorAll(".sample")) {
    b.setAttribute("aria-current", b.dataset.key === state.currentSample);
  }
}

// ── Inputs ────────────────────────────────────────────────────
function acceptFile(file) {
  if (!file) return;
  if (!/^image\/(png|jpe?g)$/.test(file.type)) {
    setViewerVisible(false);
    $("error-text").textContent = "Please choose a JPG or PNG image.";
    return show("result-error");
  }
  analyse(file, { fileName: file.name || "Pasted image" });
}

async function getReport() {
  const btn = $("get-report");
  const d = state.current;
  if (!d?.id || btn.getAttribute("aria-busy") === "true") return;
  btn.setAttribute("aria-busy", "true");
  btn.querySelector(".btn-label").textContent = "Generating…";
  $("report-error").hidden = true;
  try {
    const r = await fetch(`/api/report/${encodeURIComponent(d.id)}`);
    if (!r.ok) {
      const e = await r.json().catch(() => ({}));
      throw new Error(e.error || `Server returned ${r.status}.`);
    }
    const url = URL.createObjectURL(await r.blob());
    const a = el("a", { href: url, download: `NeuroScan-${d.id}.pdf` });
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
  } catch (err) {
    $("report-error").textContent =
      err instanceof TypeError ? "Can't reach the server. Is run.sh still running?" : err.message;
    $("report-error").hidden = false;
  } finally {
    btn.setAttribute("aria-busy", "false");
    btn.querySelector(".btn-label").textContent = "Get Report";
  }
}

function wire() {
  $("file").addEventListener("change", (e) => {
    acceptFile(e.target.files[0]);
    e.target.value = "";
  });

  const drop = $("drop");
  ["dragenter", "dragover"].forEach((t) =>
    document.addEventListener(t, (e) => {
      e.preventDefault();
      if ($("viewer").hidden) drop.classList.add("is-over");
    })
  );
  ["dragleave", "drop"].forEach((t) =>
    document.addEventListener(t, (e) => {
      e.preventDefault();
      if (t === "dragleave" && e.relatedTarget) return;
      drop.classList.remove("is-over");
    })
  );
  document.addEventListener("drop", (e) => acceptFile(e.dataTransfer?.files?.[0]));
  document.addEventListener("paste", (e) => {
    const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
    if (item) acceptFile(item.getAsFile());
  });

  $("modes").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-mode]");
    if (b) setMode(b.dataset.mode);
  });
  $("modes").addEventListener("keydown", (e) => {
    if (!["ArrowLeft", "ArrowRight"].includes(e.key)) return;
    const btns = [...$("modes").querySelectorAll("button")];
    const i = btns.findIndex((b) => b.dataset.mode === state.mode);
    const next = btns[(i + (e.key === "ArrowRight" ? 1 : btns.length - 1)) % btns.length];
    setMode(next.dataset.mode);
    next.focus();
  });

  const opacity = $("opacity");
  opacity.addEventListener("input", () => {
    $("overlay-clip").style.opacity = opacity.value / 100;
    $("opacity-out").textContent = `${opacity.value}%`;
    opacity.style.setProperty("--fill", `${opacity.value}%`);
  });

  const range = $("compare-range");
  range.addEventListener("input", () => $("frame").style.setProperty("--pos", `${range.value}%`));

  $("show-box").addEventListener("change", (e) => {
    $("frame").dataset.box = e.target.checked && $("focus-rect").hasAttribute("width") ? "on" : "off";
  });

  $("new-scan").addEventListener("click", () => {
    setViewerVisible(false);
    state.currentSample = null;
    markCurrentSample();
    show("result-empty");
    $("elapsed").textContent = "";
    $("file").click();
  });

  $("get-report").addEventListener("click", getReport);

  $("clear-history").addEventListener("click", () => {
    state.history = [];
    renderHistory();
  });
}

// ── Boot ──────────────────────────────────────────────────────
wire();
setMode("overlay");
const health = await checkHealth();
if (!health?.ready) {
  const t = setInterval(async () => {
    const h = await checkHealth();
    if (h?.ready) clearInterval(t);
  }, 3000);
}
loadSamples();
