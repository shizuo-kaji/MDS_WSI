/**
 * MDS_WSI Interactive Method Overview — main ES2022 application controller.
 * All data are 100% synthetic and generated locally in the browser.
 */

import { MESSAGES } from "./i18n.js";
import {
  computeClassificationMetrics,
  computeRocCurve,
  computeStratifiedTable,
  delongRocTest,
  fitLogisticRegression,
  generateSyntheticCohort,
  scoreCohort,
} from "./math.js";
import {
  buildAggregationExample,
  buildSyntheticFieldScene,
  drawMaskDisentanglement,
  drawPatientAggregation,
} from "./pipeline_viz.js";
import { drawFeatureSpace, drawRocPlot } from "./plots.js";

const DEFAULTS = {
  lang: "en",
  preset: "AI_RBC+anemia",
  fieldIsCmds: true,
  outlierIdx: 2,
  separation: 1.8,
  wRbc: 1.0,
  wNuc: 0.45,
  sampleCount: 120,
  noise: 1.0,
  threshold: 0.5,
  useAnemia: true,
  seed: 42,
};

const state = { ...DEFAULTS };

const BIBTEX = `@article{kaji2025deep,
  title   = {Deep learning-based morphological assessment of myelodysplastic syndrome on bone marrow smears},
  author  = {Kaji, Shizuo and Kawai, Hiroki and Shimbo, Kei and Maeda, Tomoya and Matsuda, Akira and Mori, Jinichi},
  journal = {Leukemia Research},
  volume  = {157},
  pages   = {107923},
  year    = {2025},
  doi     = {10.1016/j.leukres.2025.107923}
}`;

let cachedSceneKey = "";
let cachedScene = null;
let cachedAggKey = -1;
let cachedAgg = null;
let cachedCohortKey = "";
let cachedTrainCohort = null;
let cachedTestCohort = null;
let cachedModelKey = "";
let cachedModel = null;
let cachedBaseModel = null;
let cachedTestEval = null;
let cachedBaseEval = null;
let cachedRocFull = null;
let cachedRocBase = null;
let cachedDelong = null;

function el(id) {
  return document.getElementById(id);
}

function fmt(val, digits = 3) {
  return Number.isFinite(val) ? val.toFixed(digits) : "—";
}

function getStrings() {
  return MESSAGES[state.lang] || MESSAGES.en;
}

function applyTranslations() {
  const s = getStrings();
  document.documentElement.lang = state.lang;

  document.querySelectorAll("[data-i18n]").forEach((node) => {
    const key = node.getAttribute("data-i18n");
    if (key && typeof s[key] === "string") {
      node.textContent = s[key];
    }
  });

  document.querySelectorAll("[data-i18n-aria]").forEach((node) => {
    const key = node.getAttribute("data-i18n-aria");
    if (key && typeof s[key] === "string") {
      node.setAttribute("aria-label", s[key]);
    }
  });

  document.querySelectorAll(".lang-btn").forEach((btn) => {
    btn.setAttribute("aria-pressed", btn.dataset.lang === state.lang ? "true" : "false");
  });

  // Update dynamic preset detail text
  updatePresetDetail();
  updateScatterLegend();
  renderAll();
}

function updatePresetDetail() {
  const s = getStrings();
  const hasAnemia = state.preset.endsWith("+anemia");
  const desc = s.presetDesc[state.preset] || "";
  el("preset-title").textContent = state.preset;
  el("preset-desc").textContent = ` — ${desc}`;
  el("preset-anemia").textContent = hasAnemia ? s.presetAnemiaYes : s.presetAnemiaNo;
  el("preset-anemia").style.color = hasAnemia ? "#92400e" : "#475569";

  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.setAttribute("aria-pressed", btn.dataset.preset === state.preset ? "true" : "false");
  });
  document.querySelectorAll(".field-toggle-btn").forEach((btn) => {
    const isCmdsBtn = btn.dataset.field === "cmds";
    btn.setAttribute("aria-pressed", isCmdsBtn === state.fieldIsCmds ? "true" : "false");
  });
}

function updateScatterLegend() {
  const s = getStrings();
  const wrap = el("boundary-legend");
  wrap.replaceChildren();
  const addItem = (color, text, dashed = false) => {
    const span = document.createElement("span");
    span.className = "legend-item";
    const line = document.createElement("span");
    line.style.display = "inline-block";
    line.style.width = "18px";
    line.style.height = "0";
    line.style.borderTop = dashed ? `2px dashed ${color}` : `2px solid ${color}`;
    span.appendChild(line);
    span.appendChild(document.createTextNode(text));
    wrap.appendChild(span);
  };
  if (state.useAnemia) {
    addItem("#b45309", s.legBoundaryAnemia, false);
    addItem("#1e293b", s.legBoundaryNoAnemia, true);
  } else {
    addItem("#0f172a", s.legBoundary, false);
  }
}

function syncControlReadouts() {
  el("val-separation").textContent = state.separation.toFixed(2);
  el("val-wrbc").textContent = state.wRbc.toFixed(2);
  el("val-wnuc").textContent = state.wNuc.toFixed(2);
  el("val-samples").textContent = String(state.sampleCount);
  el("val-noise").textContent = state.noise.toFixed(2);
  el("val-threshold").textContent = state.threshold.toFixed(2);

  el("sl-separation").value = String(state.separation);
  el("sl-wrbc").value = String(state.wRbc);
  el("sl-wnuc").value = String(state.wNuc);
  el("sl-samples").value = String(state.sampleCount);
  el("sl-noise").value = String(state.noise);
  el("sl-threshold").value = String(state.threshold);
  el("chk-anemia").checked = state.useAnemia;
}

function ensureModels() {
  const cohortKey = `${state.sampleCount}|${state.separation}|${state.wRbc}|${state.wNuc}|${state.noise}|${state.seed}`;
  if (cohortKey !== cachedCohortKey) {
    cachedTrainCohort = generateSyntheticCohort({
      sampleCount: state.sampleCount,
      separation: state.separation,
      wRbc: state.wRbc,
      wNuc: state.wNuc,
      noise: state.noise,
      seed: state.seed,
    });
    cachedTestCohort = generateSyntheticCohort({
      sampleCount: state.sampleCount,
      separation: state.separation,
      wRbc: state.wRbc,
      wNuc: state.wNuc,
      noise: state.noise,
      seed: state.seed + 10007,
    });
    cachedCohortKey = cohortKey;
    cachedModelKey = "";
  }

  const modelKey = `${cohortKey}|${state.useAnemia}`;
  if (modelKey !== cachedModelKey) {
    cachedBaseModel = fitLogisticRegression(cachedTrainCohort, { useAnemia: false, lambda: 0.05 });
    cachedBaseEval = scoreCohort(cachedBaseModel, cachedTestCohort);
    cachedRocBase = computeRocCurve(cachedTestCohort.y, cachedBaseEval.probs);

    if (state.useAnemia) {
      cachedModel = fitLogisticRegression(cachedTrainCohort, { useAnemia: true, lambda: 0.05 });
      cachedTestEval = scoreCohort(cachedModel, cachedTestCohort);
      cachedRocFull = computeRocCurve(cachedTestCohort.y, cachedTestEval.probs);
      cachedDelong = delongRocTest(cachedTestCohort.y, cachedTestEval.probs, cachedBaseEval.probs);
    } else {
      cachedModel = cachedBaseModel;
      cachedTestEval = cachedBaseEval;
      cachedRocFull = cachedRocBase;
      cachedDelong = null;
    }
    cachedModelKey = modelKey;
  }
}

function renderStage1() {
  const s = getStrings();
  const sceneKey = `${state.fieldIsCmds}|101`;
  if (sceneKey !== cachedSceneKey) {
    cachedScene = buildSyntheticFieldScene(state.fieldIsCmds, 101);
    cachedSceneKey = sceneKey;
  }
  drawMaskDisentanglement(el("canvas-mask"), cachedScene, state.preset, s);

  if (state.outlierIdx !== cachedAggKey) {
    cachedAgg = buildAggregationExample(state.outlierIdx);
    cachedAggKey = state.outlierIdx;
  }
  drawPatientAggregation(el("canvas-agg"), cachedAgg, s);
}

function renderStage2() {
  const s = getStrings();
  ensureModels();

  const metrics = computeClassificationMetrics(cachedTestCohort.y, cachedTestEval.probs, state.threshold);
  const strat = computeStratifiedTable(cachedTestCohort.y, cachedTestEval.probs, cachedTestCohort.anemia, state.threshold);

  // Plots (plotted points & metrics both come from the independent held-out synthetic test cohort)
  drawFeatureSpace(el("canvas-scatter"), cachedTestCohort, cachedModel, state.threshold, s);
  drawRocPlot(el("canvas-roc"), cachedRocFull, cachedRocBase, state.useAnemia, metrics, s);

  // Headline metrics (held-out synthetic test set; unpenalized log-loss)
  el("metric-auc").textContent = fmt(cachedRocFull.auc, 3);
  el("metric-acc").textContent = fmt(metrics.accuracy, 3);
  el("metric-sens").textContent = fmt(metrics.sensitivity, 3);
  el("metric-spec").textContent = fmt(metrics.specificity, 3);
  el("metric-f1").textContent = fmt(metrics.f1, 3);
  el("metric-loss").textContent = fmt(cachedTestEval.logLoss, 3);

  // Confusion matrix
  el("cm-tn").textContent = String(metrics.tn);
  el("cm-fp").textContent = String(metrics.fp);
  el("cm-fn").textContent = String(metrics.fn);
  el("cm-tp").textContent = String(metrics.tp);

  // Stratified table
  const rows = [
    ["all", s.stratAll, strat.all],
    ["wa", s.stratWithAnemia, strat.withAnemia],
    ["wo", s.stratWithoutAnemia, strat.withoutAnemia],
  ];
  for (const [id, label, m] of rows) {
    el(`st-${id}-lbl`).textContent = label;
    el(`st-${id}-n`).textContent = String(m.total);
    el(`st-${id}-prec`).textContent = fmt(m.precision, 3);
    el(`st-${id}-rec`).textContent = fmt(m.sensitivity, 3);
    el(`st-${id}-f1`).textContent = fmt(m.f1, 3);
    el(`st-${id}-acc`).textContent = fmt(m.accuracy, 3);
  }

  // Solver & coefficient readout
  const th = cachedModel.theta;
  const coefText = cachedModel.useAnemia
    ? `θ = [${th[0].toFixed(2)}, ${th[1].toFixed(2)}, ${th[2].toFixed(2)}, ${th[3].toFixed(2)}]`
    : `θ = [${th[0].toFixed(2)}, ${th[1].toFixed(2)}, ${th[2].toFixed(2)}]`;
  el("solver-note").textContent =
    `IRLS (train N=${cachedTrainCohort.n}): ${cachedModel.iterations} iter · ‖∇J‖₂ = ${cachedModel.gradNorm.toExponential(1)} · ${coefText}`;

  // DeLong comparison bar
  const dl = el("delong-bar");
  if (cachedDelong) {
    const sign = cachedDelong.diff >= 0 ? "+" : "";
    dl.hidden = false;
    dl.textContent =
      `${s.delongPrefix}: ΔAUC = ${sign}${cachedDelong.diff.toFixed(3)} · SE = ${cachedDelong.se.toFixed(3)} · z = ${cachedDelong.zStat.toFixed(2)} · p = ${cachedDelong.pValue.toFixed(4)}`;
  } else {
    dl.hidden = true;
  }
}

function renderAll() {
  renderStage1();
  renderStage2();
}

function renderStaticFormula() {
  const box = el("eq-logistic");
  const tex = state.useAnemia
    ? "p(y=1\\mid x,a) = \\sigma(\\theta_0 + \\theta_1 x_1 + \\theta_2 x_2 + \\theta_3 a)"
    : "p(y=1\\mid x) = \\sigma(\\theta_0 + \\theta_1 x_1 + \\theta_2 x_2)";
  const plain = state.useAnemia
    ? "p(y=1 | x, a) = σ(θ₀ + θ₁x₁ + θ₂x₂ + θ₃a)"
    : "p(y=1 | x) = σ(θ₀ + θ₁x₁ + θ₂x₂)";
  if (box && window.katex && typeof window.katex.render === "function") {
    try {
      window.katex.render(tex, box, { throwOnError: false, displayMode: false });
      return;
    } catch {
      // Fall back to plain text below
    }
  }
  if (box) {
    box.textContent = plain;
  }
}

function wireEvents() {
  // Language switcher
  document.querySelectorAll(".lang-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.lang = btn.dataset.lang === "ja" ? "ja" : "en";
      applyTranslations();
    });
  });

  // Table 1 preset switcher
  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.preset = btn.dataset.preset;
      updatePresetDetail();
      renderStage1();
    });
  });

  // Field toggle (Synthetic cMDS vs Normal)
  document.querySelectorAll(".field-toggle-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.fieldIsCmds = btn.dataset.field === "cmds";
      updatePresetDetail();
      renderStage1();
    });
  });

  // Outlier shift button
  el("btn-shift-outlier").addEventListener("click", () => {
    state.outlierIdx = (state.outlierIdx + 1) % 5;
    renderStage1();
  });

  // Sliders
  const bindSlider = (id, key, parseFn = parseFloat) => {
    el(id).addEventListener("input", (evt) => {
      state[key] = parseFn(evt.target.value);
      syncControlReadouts();
      renderStage2();
    });
  };
  bindSlider("sl-separation", "separation", parseFloat);
  bindSlider("sl-wrbc", "wRbc", parseFloat);
  bindSlider("sl-wnuc", "wNuc", parseFloat);
  bindSlider("sl-samples", "sampleCount", (v) => parseInt(v, 10));
  bindSlider("sl-noise", "noise", parseFloat);
  bindSlider("sl-threshold", "threshold", parseFloat);

  el("chk-anemia").addEventListener("change", (evt) => {
    state.useAnemia = Boolean(evt.target.checked);
    updateScatterLegend();
    renderStaticFormula();
    renderStage2();
  });

  el("btn-resample").addEventListener("click", () => {
    state.seed = (state.seed * 1664525 + 1013904223) >>> 0;
    state.seed = (state.seed % 9000) + 1;
    renderStage2();
  });

  el("btn-reset").addEventListener("click", () => {
    const currentLang = state.lang;
    Object.assign(state, DEFAULTS, { lang: currentLang });
    syncControlReadouts();
    updatePresetDetail();
    updateScatterLegend();
    renderStaticFormula();
    renderAll();
  });

  // Copy BibTeX
  el("btn-copy-bib").addEventListener("click", async () => {
    const status = el("copy-status");
    const s = getStrings();
    try {
      await navigator.clipboard.writeText(BIBTEX);
      status.textContent = s.copied;
    } catch {
      status.textContent = s.copyFailed;
    }
    setTimeout(() => {
      status.textContent = "";
    }, 2400);
  });

  // Responsive redraw
  if (typeof ResizeObserver !== "undefined") {
    let rafId = 0;
    const ro = new ResizeObserver(() => {
      cancelAnimationFrame(rafId);
      rafId = requestAnimationFrame(() => renderAll());
    });
    for (const id of ["canvas-mask", "canvas-agg", "canvas-scatter", "canvas-roc"]) {
      const parent = el(id)?.parentElement;
      if (parent) ro.observe(parent);
    }
  } else {
    window.addEventListener("resize", () => renderAll());
  }
}

function activateKatexCss() {
  const link = el("katex-css");
  if (link) link.media = "all";
}

function init() {
  activateKatexCss();
  el("bibtex-pre").textContent = BIBTEX;
  syncControlReadouts();
  wireEvents();
  renderStaticFormula();
  applyTranslations();
  // Retry KaTeX render once async script loads
  const katexScript = el("katex-js");
  if (katexScript) {
    katexScript.addEventListener("load", () => {
      activateKatexCss();
      renderStaticFormula();
    }, { once: true });
  }
  window.addEventListener("load", renderStaticFormula, { once: true });
}

document.addEventListener("DOMContentLoaded", init);
