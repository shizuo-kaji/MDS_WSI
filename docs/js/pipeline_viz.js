/**
 * Stage 1 interactive synthetic visualizations:
 *   1. Synthetic 40x bone marrow field & disentangled 3-channel mask preview
 *      (adapted from `src/mds_wsi/synthetic.py` geometry: RBC, NC, Nucleus, fat droplet;
 *       RBC count held fixed across classes so density does not confound cMDS rouleaux)
 *   2. 5-field hierarchical patient voting plot (`image_mean_patient_median`)
 */

import { createRng, generateSyntheticPatientFields } from "./math.js";

function setupCanvasDpr(canvas, logicalWidth, logicalHeight) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
  canvas.width = Math.round(logicalWidth * dpr);
  canvas.height = Math.round(logicalHeight * dpr);
  canvas.style.aspectRatio = `${logicalWidth} / ${logicalHeight}`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return ctx;
}

function traceRoundedRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  if (typeof ctx.roundRect === "function") {
    ctx.roundRect(x, y, w, h, r);
  } else {
    ctx.rect(x, y, w, h);
  }
}

/** Generate synthetic field primitive descriptors adapted from synthetic.py. */
export function buildSyntheticFieldScene(isCmds = true, seed = 101, width = 520, height = 270) {
  const rng = createRng(seed);
  const rbcs = [];
  // Keep RBC count identical across Normal and cMDS so density (anemia) is not confounded with rouleaux
  const nRbc = 98;
  for (let i = 0; i < nRbc; i++) {
    const cx = 14 + rng() * (width - 28);
    const cy = 14 + rng() * (height - 28);
    const rx = 6 + rng() * 3.5;
    const ry = isCmds ? 4.8 + rng() * 2.4 : rx;
    const chain = isCmds && rng() < 0.36 ? 2 + Math.floor(rng() * 2) : 1;
    const dx = (rng() - 0.5) * 9.5;
    const dy = (rng() - 0.5) * 9.5;
    for (let s = 0; s < chain; s++) {
      rbcs.push({ x: cx + s * dx, y: cy + s * dy, rx, ry });
    }
  }

  const ncs = [];
  const nNc = 14;
  for (let i = 0; i < nNc; i++) {
    const cx = 24 + rng() * (width - 48);
    const cy = 24 + rng() * (height - 48);
    const rc = 11 + rng() * 5.5;
    const rn = rc * (0.55 + rng() * 0.2);
    ncs.push({ x: cx, y: cy, rc, rn });
  }

  const fats = [];
  const nFat = 2;
  for (let i = 0; i < nFat; i++) {
    const fx = 55 + rng() * (width - 110);
    const fy = 45 + rng() * (height - 90);
    const fr = 19 + rng() * 14;
    fats.push({ x: fx, y: fy, r: fr });
  }

  return { width, height, rbcs, ncs, fats };
}

/**
 * Render side-by-side synthetic RGB field (left) and active model mask view (right).
 */
export function drawMaskDisentanglement(canvas, scene, preset, strings) {
  const rect = canvas.parentElement.getBoundingClientRect();
  const logicalW = Math.max(320, Math.round(rect.width || 560));
  const logicalH = Math.round(logicalW * 0.46);
  const ctx = setupCanvasDpr(canvas, logicalW, logicalH);

  ctx.clearRect(0, 0, logicalW, logicalH);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, logicalW, logicalH);

  const gap = 12;
  const pad = 10;
  const panelW = (logicalW - pad * 2 - gap) / 2;
  const panelH = logicalH - pad * 2 - 22;

  const isRgb = preset.startsWith("AI_RGB");
  const isRbc = preset.startsWith("AI_RBC");
  const isNc = preset.startsWith("AI_NC");

  const drawPanel = (ox, oy, modeLabel, renderFn) => {
    ctx.save();
    traceRoundedRect(ctx, ox, oy, panelW, panelH, 6);
    ctx.clip();
    ctx.translate(ox, oy);
    const sx = panelW / scene.width;
    const sy = panelH / scene.height;
    ctx.scale(sx, sy);
    renderFn();
    ctx.restore();

    ctx.strokeStyle = "#cbd5e1";
    ctx.lineWidth = 1;
    traceRoundedRect(ctx, ox, oy, panelW, panelH, 6);
    ctx.stroke();

    ctx.fillStyle = "#334155";
    ctx.font = '600 11px "Inter", "Segoe UI", sans-serif';
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText(modeLabel, ox + panelW / 2, oy + panelH + 6, Math.max(60, panelW - 4));
  };

  // Left: Synthetic RGB field
  drawPanel(pad, pad, strings.panelRgbField, () => {
    ctx.fillStyle = "#ebe5eb";
    ctx.fillRect(0, 0, scene.width, scene.height);

    for (const c of scene.rbcs) {
      ctx.beginPath();
      ctx.ellipse(c.x, c.y, c.rx, c.ry, 0, 0, Math.PI * 2);
      ctx.fillStyle = "#d898a2";
      ctx.fill();
      ctx.strokeStyle = "#c6808e";
      ctx.lineWidth = 1;
      ctx.stroke();
    }
    for (const n of scene.ncs) {
      ctx.beginPath();
      ctx.arc(n.x, n.y, n.rc, 0, Math.PI * 2);
      ctx.fillStyle = "#c3afd7";
      ctx.fill();
      ctx.beginPath();
      ctx.arc(n.x, n.y, n.rn, 0, Math.PI * 2);
      ctx.fillStyle = "#542a80";
      ctx.fill();
    }
    for (const f of scene.fats) {
      ctx.beginPath();
      ctx.arc(f.x, f.y, f.r, 0, Math.PI * 2);
      ctx.fillStyle = "#f4f2f5";
      ctx.fill();
      ctx.strokeStyle = "#dcd6de";
      ctx.lineWidth = 1;
      ctx.stroke();
    }
  });

  // Right: Selected model input representation
  const rightTitle = isRgb
    ? strings.panelRgbInput
    : isRbc
      ? strings.panelRbcMask
      : strings.panelNcMask;

  drawPanel(pad + panelW + gap, pad, rightTitle, () => {
    if (isRgb) {
      ctx.fillStyle = "#ebe5eb";
      ctx.fillRect(0, 0, scene.width, scene.height);
      for (const c of scene.rbcs) {
        ctx.beginPath();
        ctx.ellipse(c.x, c.y, c.rx, c.ry, 0, 0, Math.PI * 2);
        ctx.fillStyle = "#d898a2";
        ctx.fill();
        ctx.strokeStyle = "#c6808e";
        ctx.lineWidth = 1;
        ctx.stroke();
      }
      for (const n of scene.ncs) {
        ctx.beginPath();
        ctx.arc(n.x, n.y, n.rc, 0, Math.PI * 2);
        ctx.fillStyle = "#c3afd7";
        ctx.fill();
        ctx.beginPath();
        ctx.arc(n.x, n.y, n.rn, 0, Math.PI * 2);
        ctx.fillStyle = "#542a80";
        ctx.fill();
      }
      for (const f of scene.fats) {
        ctx.beginPath();
        ctx.arc(f.x, f.y, f.r, 0, Math.PI * 2);
        ctx.fillStyle = "#f4f2f5";
        ctx.fill();
      }
      // Subtle 224x224 sliding-window grid preview
      ctx.strokeStyle = "rgba(29, 78, 216, 0.35)";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([5, 4]);
      ctx.strokeRect(20, 18, 180, 180);
      ctx.strokeRect(110, 52, 180, 180);
      ctx.setLineDash([]);
      return;
    }

    // Dark binary mask canvas
    ctx.fillStyle = "#0b1120";
    ctx.fillRect(0, 0, scene.width, scene.height);

    if (isRbc) {
      ctx.fillStyle = "#60a5fa";
      for (const c of scene.rbcs) {
        ctx.beginPath();
        ctx.ellipse(c.x, c.y, c.rx, c.ry, 0, 0, Math.PI * 2);
        ctx.fill();
      }
      // RBC mask excludes nucleated cells & fat droplets (matches synthetic.py)
      ctx.fillStyle = "#0b1120";
      for (const n of scene.ncs) {
        ctx.beginPath();
        ctx.arc(n.x, n.y, n.rc, 0, Math.PI * 2);
        ctx.fill();
      }
      for (const f of scene.fats) {
        ctx.beginPath();
        ctx.arc(f.x, f.y, f.r, 0, Math.PI * 2);
        ctx.fill();
      }
    } else if (isNc) {
      for (const n of scene.ncs) {
        ctx.beginPath();
        ctx.arc(n.x, n.y, n.rc, 0, Math.PI * 2);
        ctx.fillStyle = "#ef4444"; // R channel: nucleated cell
        ctx.fill();
        ctx.beginPath();
        ctx.arc(n.x, n.y, n.rn, 0, Math.PI * 2);
        ctx.fillStyle = "#facc15"; // R + G overlap: nucleus
        ctx.fill();
      }
      ctx.fillStyle = "#0b1120";
      for (const f of scene.fats) {
        ctx.beginPath();
        ctx.arc(f.x, f.y, f.r, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  });
}

/**
 * Render the 5-field patient voting schematic (`image_mean_patient_median`).
 */
export function drawPatientAggregation(canvas, aggData, strings) {
  const rect = canvas.parentElement.getBoundingClientRect();
  const logicalW = Math.max(280, Math.round(rect.width || 400));
  const logicalH = Math.round(Math.min(250, Math.max(200, logicalW * 0.56)));
  const ctx = setupCanvasDpr(canvas, logicalW, logicalH);

  ctx.clearRect(0, 0, logicalW, logicalH);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, logicalW, logicalH);

  const ml = 42;
  const mr = 16;
  const mt = 18;
  const mb = 36;
  const pw = logicalW - ml - mr;
  const ph = logicalH - mt - mb;

  const yOf = (val) => mt + ph * (1 - val);

  // Horizontal grid ticks
  ctx.font = '500 10.5px ui-monospace, SFMono-Regular, monospace';
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let t = 0; t <= 4; t++) {
    const val = t * 0.25;
    const y = yOf(val);
    ctx.strokeStyle = val === 0.5 ? "#94a3b8" : "#e2e8f0";
    ctx.lineWidth = val === 0.5 ? 1.2 : 1;
    ctx.setLineDash(val === 0.5 ? [4, 3] : []);
    ctx.beginPath();
    ctx.moveTo(ml, y);
    ctx.lineTo(ml + pw, y);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "#64748b";
    ctx.fillText(val.toFixed(2), ml - 6, y);
  }

  // Median & naive mean reference lines
  const yMed = yOf(aggData.medianScore);
  const yMean = yOf(aggData.naiveMean);

  ctx.strokeStyle = "#b45309";
  ctx.lineWidth = 1.4;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(ml, yMean);
  ctx.lineTo(ml + pw, yMean);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.strokeStyle = "#047857";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(ml, yMed);
  ctx.lineTo(ml + pw, yMed);
  ctx.stroke();

  // Bars / patch dots for 5 fields
  const colW = pw / 5;
  for (let f = 0; f < 5; f++) {
    const cx = ml + colW * (f + 0.5);
    const isOutlier = f === aggData.outlierFieldIndex;
    const meanVal = aggData.fieldMeans[f];
    const barW = Math.min(28, colW * 0.44);
    const by = yOf(meanVal);

    ctx.fillStyle = isOutlier ? "rgba(185, 28, 28, 0.16)" : "rgba(29, 78, 216, 0.14)";
    ctx.strokeStyle = isOutlier ? "#b91c1c" : "#1d4ed8";
    ctx.lineWidth = 1.4;
    ctx.fillRect(cx - barW / 2, by, barW, yOf(0) - by);
    ctx.strokeRect(cx - barW / 2, by, barW, yOf(0) - by);

    // Individual synthetic patch scores as dots
    const patches = aggData.fieldPatchScores[f];
    for (let p = 0; p < patches.length; p++) {
      const ox = ((p % 3) - 1) * 5;
      ctx.beginPath();
      ctx.arc(cx + ox, yOf(patches[p]), 2.6, 0, Math.PI * 2);
      ctx.fillStyle = isOutlier ? "#b91c1c" : "#1d4ed8";
      ctx.fill();
    }

    // X label
    ctx.fillStyle = isOutlier ? "#991b1b" : "#334155";
    ctx.font = isOutlier ? '700 10.5px "Inter", sans-serif' : '500 10.5px "Inter", sans-serif';
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText(`F${f + 1}`, cx, yOf(0) + 8);
  }

  // Inline legend top right
  ctx.textAlign = "right";
  ctx.textBaseline = "top";
  ctx.font = '600 10.5px ui-monospace, SFMono-Regular, monospace';
  ctx.fillStyle = "#047857";
  ctx.fillText(`${strings.aggMedianLabel}: ${aggData.medianScore.toFixed(2)}`, ml + pw, 2);
  ctx.fillStyle = "#b45309";
  ctx.textAlign = "left";
  ctx.fillText(`${strings.aggMeanLabel}: ${aggData.naiveMean.toFixed(2)}`, ml, 2);

  // Axis frame
  ctx.strokeStyle = "#94a3b8";
  ctx.lineWidth = 1;
  ctx.strokeRect(ml, mt, pw, ph);
}

/** Export helper for deterministic outlier shift demo. */
export function buildAggregationExample(outlierIdx = 2) {
  return generateSyntheticPatientFields(7, true, outlierIdx % 5);
}
