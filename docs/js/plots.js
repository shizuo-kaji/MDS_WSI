/**
 * High-DPI Canvas 2D plots for Stage 2:
 *   1. 2D synthetic feature space with exact logistic regression probability shading,
 *      decision boundary (split for anemia=0/1 when covariate is active), and scatter points.
 *   2. Empirical ROC curve with operating point at threshold tau and optional baseline curve.
 */

import { predictPoint } from "./math.js";

function prepareCanvas(canvas, width, height) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  canvas.style.aspectRatio = `${width} / ${height}`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return ctx;
}

/** Compute clean rounded symmetric range covering cohort points with padding. */
function computeBounds(cohort) {
  let maxAbs = 2.5;
  for (let i = 0; i < cohort.n; i++) {
    const ax = Math.abs(cohort.x1[i]);
    const ay = Math.abs(cohort.x2[i]);
    if (ax > maxAbs) maxAbs = ax;
    if (ay > maxAbs) maxAbs = ay;
  }
  const bound = Math.ceil((maxAbs * 1.15) * 2) / 2;
  return Math.max(2.5, bound);
}

/** Build non-colliding integer/half tick positions. */
function makeTicks(minVal, maxVal, maxTicks = 5) {
  const span = maxVal - minVal;
  const rawStep = span / Math.max(1, maxTicks - 1);
  const step = rawStep <= 0.6 ? 0.5 : rawStep <= 1.2 ? 1.0 : rawStep <= 2.4 ? 2.0 : Math.ceil(rawStep);
  const start = Math.ceil(minVal / step) * step;
  const ticks = [];
  for (let v = start; v <= maxVal + 1e-9; v += step) {
    ticks.push(Math.abs(v) < 1e-9 ? 0 : Number(v.toFixed(2)));
  }
  return ticks;
}

/**
 * Draw decision boundary line: w0 + w1*x1 + w2*x2 + w3*a = logit(tau).
 */
function drawBoundaryLine(ctx, model, threshold, anemiaFlag, bounds, toPxX, toPxY, color, dashed = false) {
  const tClamped = Math.min(0.999, Math.max(0.001, threshold));
  const logitTau = Math.log(tClamped / (1.0 - tClamped));
  const b0 = model.theta[0] + (model.useAnemia ? model.theta[3] * anemiaFlag : 0.0) - logitTau;
  const w1 = model.theta[1];
  const w2 = model.theta[2];

  const pts = [];
  const xMin = -bounds;
  const xMax = bounds;
  const yMin = -bounds;
  const yMax = bounds;

  if (Math.abs(w2) > 1e-8) {
    for (const x of [xMin, xMax]) {
      const y = -(b0 + w1 * x) / w2;
      if (y >= yMin && y <= yMax) pts.push([x, y]);
    }
  }
  if (Math.abs(w1) > 1e-8) {
    for (const y of [yMin, yMax]) {
      const x = -(b0 + w2 * y) / w1;
      if (x > xMin && x < xMax) pts.push([x, y]);
    }
  }

  if (pts.length < 2) return;
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  ctx.setLineDash(dashed ? [6, 4] : []);
  ctx.beginPath();
  ctx.moveTo(toPxX(pts[0][0]), toPxY(pts[0][1]));
  ctx.lineTo(toPxX(pts[1][0]), toPxY(pts[1][1]));
  ctx.stroke();
  ctx.restore();
}

/**
 * Render 2D morphological feature scatter + exact logistic probability field + decision boundary.
 */
export function drawFeatureSpace(canvas, cohort, model, threshold, strings) {
  const rect = canvas.parentElement.getBoundingClientRect();
  const logicalW = Math.max(300, Math.round(rect.width || 480));
  const logicalH = Math.round(Math.min(410, Math.max(290, logicalW * 0.8)));
  const ctx = prepareCanvas(canvas, logicalW, logicalH);

  ctx.clearRect(0, 0, logicalW, logicalH);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, logicalW, logicalH);

  const ml = 50;
  const mr = 18;
  const mt = 16;
  const mb = 44;
  const pw = logicalW - ml - mr;
  const ph = logicalH - mt - mb;

  const bounds = computeBounds(cohort);
  const toPxX = (x) => ml + ((x + bounds) / (2 * bounds)) * pw;
  const toPxY = (y) => mt + ((bounds - y) / (2 * bounds)) * ph;

  // Probability field shading using an offscreen grid
  const gridN = 64;
  const off = document.createElement("canvas");
  off.width = gridN;
  off.height = gridN;
  const octx = off.getContext("2d");
  const imgData = octx.createImageData(gridN, gridN);
  const buf = imgData.data;

  // Average over anemia=0/1 slightly or evaluate at a=0.5 when covariate enabled
  const aPlot = model.useAnemia ? 0.5 : 0.0;
  for (let gy = 0; gy < gridN; gy++) {
    const yVal = bounds - ((gy + 0.5) / gridN) * 2 * bounds;
    for (let gx = 0; gx < gridN; gx++) {
      const xVal = -bounds + ((gx + 0.5) / gridN) * 2 * bounds;
      const p = predictPoint(model, xVal, yVal, aPlot);
      const idx = (gy * gridN + gx) * 4;
      // Diverging muted steel-blue (Normal) -> neutral white -> muted crimson (cMDS)
      const shift = Math.abs(p - threshold);
      const alpha = Math.min(1, shift * 1.45) * 0.2;
      if (p > threshold) {
        buf[idx] = 185;
        buf[idx + 1] = 28;
        buf[idx + 2] = 28;
      } else {
        buf[idx] = 29;
        buf[idx + 1] = 78;
        buf[idx + 2] = 216;
      }
      buf[idx + 3] = Math.round(alpha * 255);
    }
  }
  octx.putImageData(imgData, 0, 0);

  ctx.save();
  ctx.beginPath();
  ctx.rect(ml, mt, pw, ph);
  ctx.clip();
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(off, ml, mt, pw, ph);

  // Grid lines
  const ticks = makeTicks(-bounds, bounds, 5);
  ctx.strokeStyle = "rgba(148, 163, 184, 0.28)";
  ctx.lineWidth = 1;
  for (const t of ticks) {
    const px = toPxX(t);
    const py = toPxY(t);
    ctx.beginPath();
    ctx.moveTo(px, mt);
    ctx.lineTo(px, mt + ph);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(ml, py);
    ctx.lineTo(ml + pw, py);
    ctx.stroke();
  }

  // Origin axes
  ctx.strokeStyle = "rgba(100, 116, 139, 0.45)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(toPxX(0), mt);
  ctx.lineTo(toPxX(0), mt + ph);
  ctx.moveTo(ml, toPxY(0));
  ctx.lineTo(ml + pw, toPxY(0));
  ctx.stroke();

  // Decision boundary line(s)
  if (model.useAnemia) {
    drawBoundaryLine(ctx, model, threshold, 0, bounds, toPxX, toPxY, "#1e293b", true);
    drawBoundaryLine(ctx, model, threshold, 1, bounds, toPxX, toPxY, "#b45309", false);
  } else {
    drawBoundaryLine(ctx, model, threshold, 0, bounds, toPxX, toPxY, "#0f172a", false);
  }

  // Data points (filled = anemia 1, hollow = anemia 0; crimson = cMDS, blue = Normal)
  const r = cohort.n > 200 ? 3.3 : 4.2;
  for (let i = 0; i < cohort.n; i++) {
    const px = toPxX(cohort.x1[i]);
    const py = toPxY(cohort.x2[i]);
    const isCmds = cohort.y[i] === 1;
    const hasAnemia = cohort.anemia[i] === 1;
    const color = isCmds ? "#b91c1c" : "#1d4ed8";

    ctx.beginPath();
    ctx.arc(px, py, r, 0, Math.PI * 2);
    if (hasAnemia) {
      ctx.fillStyle = color;
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 0.8;
      ctx.stroke();
    } else {
      ctx.fillStyle = "#ffffff";
      ctx.fill();
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.6;
      ctx.stroke();
    }
  }
  ctx.restore();

  // Frame
  ctx.strokeStyle = "#64748b";
  ctx.lineWidth = 1;
  ctx.strokeRect(ml, mt, pw, ph);

  // Ticks & Labels
  ctx.fillStyle = "#475569";
  ctx.font = '500 10.5px ui-monospace, SFMono-Regular, monospace';
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const t of ticks) {
    ctx.fillText(String(Math.round(t * 10) / 10), toPxX(t), mt + ph + 6);
  }

  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const t of ticks) {
    ctx.fillText(String(Math.round(t * 10) / 10), ml - 7, toPxY(t));
  }

  // Axis titles
  ctx.fillStyle = "#1e293b";
  ctx.font = '600 11.5px "Inter", "Segoe UI", sans-serif';
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText(strings.axisX, ml + pw / 2, logicalH - 6);

  ctx.save();
  ctx.translate(14, mt + ph / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  ctx.fillText(strings.axisY, 0, 0);
  ctx.restore();
}

/**
 * Render empirical ROC curve, optional morphology-only baseline, and current operating point.
 */
export function drawRocPlot(canvas, rocFull, rocBase, useAnemia, opMetrics, strings) {
  const rect = canvas.parentElement.getBoundingClientRect();
  const logicalW = Math.max(260, Math.round(rect.width || 360));
  const logicalH = Math.round(Math.min(410, Math.max(270, logicalW * 0.92)));
  const ctx = prepareCanvas(canvas, logicalW, logicalH);

  ctx.clearRect(0, 0, logicalW, logicalH);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, logicalW, logicalH);

  const ml = 48;
  const mr = 16;
  const mt = 16;
  const mb = 44;
  const pw = logicalW - ml - mr;
  const ph = logicalH - mt - mb;

  const toX = (f) => ml + f * pw;
  const toY = (t) => mt + (1 - t) * ph;

  // Grid
  const ticks = [0, 0.25, 0.5, 0.75, 1];
  ctx.strokeStyle = "#e2e8f0";
  ctx.lineWidth = 1;
  for (const t of ticks) {
    ctx.beginPath();
    ctx.moveTo(toX(t), mt);
    ctx.lineTo(toX(t), mt + ph);
    ctx.moveTo(ml, toY(t));
    ctx.lineTo(ml + pw, toY(t));
    ctx.stroke();
  }

  // Diagonal chance line
  ctx.strokeStyle = "#94a3b8";
  ctx.lineWidth = 1.2;
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(toX(0), toY(0));
  ctx.lineTo(toX(1), toY(1));
  ctx.stroke();
  ctx.setLineDash([]);

  // Shaded AUC region for current model
  ctx.fillStyle = useAnemia ? "rgba(180, 83, 9, 0.1)" : "rgba(185, 28, 28, 0.09)";
  ctx.beginPath();
  ctx.moveTo(toX(0), toY(0));
  for (let i = 0; i < rocFull.fpr.length; i++) {
    ctx.lineTo(toX(rocFull.fpr[i]), toY(rocFull.tpr[i]));
  }
  ctx.lineTo(toX(1), toY(0));
  ctx.closePath();
  ctx.fill();

  // Optional morphology-only baseline curve when +anemia is active
  if (useAnemia && rocBase) {
    ctx.strokeStyle = "#475569";
    ctx.lineWidth = 1.7;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    for (let i = 0; i < rocBase.fpr.length; i++) {
      const px = toX(rocBase.fpr[i]);
      const py = toY(rocBase.tpr[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // Primary ROC curve
  ctx.strokeStyle = useAnemia ? "#b45309" : "#b91c1c";
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  for (let i = 0; i < rocFull.fpr.length; i++) {
    const px = toX(rocFull.fpr[i]);
    const py = toY(rocFull.tpr[i]);
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.stroke();

  // Operating point at current threshold tau
  const opFpr = 1.0 - opMetrics.specificity;
  const opTpr = opMetrics.sensitivity;
  if (Number.isFinite(opFpr) && Number.isFinite(opTpr)) {
    ctx.beginPath();
    ctx.arc(toX(opFpr), toY(opTpr), 5.5, 0, Math.PI * 2);
    ctx.fillStyle = "#0f172a";
    ctx.fill();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.6;
    ctx.stroke();
  }

  // Frame
  ctx.strokeStyle = "#64748b";
  ctx.lineWidth = 1;
  ctx.strokeRect(ml, mt, pw, ph);

  // Ticks
  ctx.fillStyle = "#475569";
  ctx.font = '500 10.5px ui-monospace, SFMono-Regular, monospace';
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const t of ticks) {
    ctx.fillText(t.toFixed(2), toX(t), mt + ph + 6);
  }
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const t of ticks) {
    ctx.fillText(t.toFixed(2), ml - 7, toY(t));
  }

  // Axis labels
  ctx.fillStyle = "#1e293b";
  ctx.font = '600 11px "Inter", "Segoe UI", sans-serif';
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText(strings.rocAxisX, ml + pw / 2, logicalH - 6);

  ctx.save();
  ctx.translate(14, mt + ph / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  ctx.fillText(strings.rocAxisY, 0, 0);
  ctx.restore();

  // In-plot legend box (bottom right)
  const bx = ml + pw - 8;
  const by = mt + ph - 8;
  const lineH = 16;
  const rows = useAnemia && rocBase ? 2 : 1;
  const boxH = rows * lineH + 10;
  const boxW = 166;
  ctx.fillStyle = "rgba(255, 255, 255, 0.9)";
  ctx.strokeStyle = "#cbd5e1";
  ctx.lineWidth = 1;
  ctx.fillRect(bx - boxW, by - boxH, boxW, boxH);
  ctx.strokeRect(bx - boxW, by - boxH, boxW, boxH);

  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.font = '600 10.2px ui-monospace, SFMono-Regular, monospace';
  const r0y = by - boxH + 12;
  ctx.strokeStyle = useAnemia ? "#b45309" : "#b91c1c";
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  ctx.moveTo(bx - boxW + 8, r0y);
  ctx.lineTo(bx - boxW + 24, r0y);
  ctx.stroke();
  ctx.fillStyle = "#0f172a";
  ctx.fillText(`${strings.rocFullLabel}: ${rocFull.auc.toFixed(3)}`, bx - boxW + 30, r0y);

  if (useAnemia && rocBase) {
    const r1y = r0y + lineH;
    ctx.strokeStyle = "#475569";
    ctx.lineWidth = 1.6;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(bx - boxW + 8, r1y);
    ctx.lineTo(bx - boxW + 24, r1y);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "#334155";
    ctx.fillText(`${strings.rocBaseLabel}: ${rocBase.auc.toFixed(3)}`, bx - boxW + 30, r1y);
  }
}
