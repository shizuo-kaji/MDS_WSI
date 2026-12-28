/**
 * Pure ES2022 mathematical kernel for synthetic MDS_WSI feature modeling.
 * Zero DOM dependencies so it can be verified directly with Node.js.
 *
 * All generated cohorts are 100% synthetic (no patient data).
 */

/** Deterministic PRNG (Mulberry32). */
export function createRng(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Standard normal draw via Box-Muller transform. */
export function randNormal(rng) {
  let u1 = rng();
  if (u1 < 1e-12) u1 = 1e-12;
  const u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

/** Numerically stable sigmoid. */
export function sigmoid(z) {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1.0 / (1.0 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1.0 + ez);
}

/** Numerically stable log(1 + exp(z)). */
function log1pExp(z) {
  if (z > 0) return z + Math.log1p(Math.exp(-z));
  return Math.log1p(Math.exp(z));
}

/**
 * Complementary error function approximation (Abramowitz & Stegun 7.1.26, max err ~1.5e-7).
 */
export function erfc(x) {
  const ax = Math.abs(x);
  const t = 1.0 / (1.0 + 0.3275911 * ax);
  const poly =
    t *
    (0.254829592 +
      t *
        (-0.284496736 +
          t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  const res = poly * Math.exp(-ax * ax);
  return x >= 0 ? res : 2.0 - res;
}

/**
 * Generate a 100% synthetic patient-level morphological cohort.
 * Features:
 *   x1: synthetic RBC connected-component / rouleaux index
 *   x2: synthetic nuclear / contour irregularity index
 *   anemia: binary covariate (0/1), intended synthetic prevalence 75% (cMDS) vs 25% (Normal)
 */
export function generateSyntheticCohort({
  sampleCount = 120,
  separation = 1.8,
  wRbc = 1.0,
  wNuc = 0.45,
  noise = 1.0,
  seed = 42,
} = {}) {
  const n = Math.max(12, Math.round(sampleCount));
  const rng = createRng(seed);

  const norm = Math.hypot(wRbc, wNuc);
  const ux = norm > 1e-8 ? wRbc / norm : 0.0;
  const uy = norm > 1e-8 ? wNuc / norm : 0.0;

  const x1 = new Float64Array(n);
  const x2 = new Float64Array(n);
  const y = new Uint8Array(n);
  const anemia = new Uint8Array(n);

  for (let i = 0; i < n; i++) {
    const label = i % 2; // balanced synthetic classes
    y[i] = label;

    const sign = label === 1 ? 0.5 : -0.5;
    // Mild synthetic cross-feature correlation (0.2) for realistic elliptical clouds
    const z1 = randNormal(rng);
    const z2 = randNormal(rng);
    const e1 = noise * z1;
    const e2 = noise * (0.2 * z1 + Math.sqrt(1 - 0.04) * z2);

    x1[i] = sign * separation * ux + e1;
    x2[i] = sign * separation * uy + e2;

    // Higher anemia prevalence in synthetic cMDS (75% vs 25%)
    const pAnemia = label === 1 ? 0.75 : 0.25;
    anemia[i] = rng() < pAnemia ? 1 : 0;
  }

  return { n, x1, x2, y, anemia, ux, uy };
}

/**
 * Solve small dense linear system A x = b via Gaussian elimination with partial pivoting.
 * A is stored row-major in a Float64Array of length dim*dim.
 */
function solveLinearSystem(A, b, dim) {
  const mat = new Float64Array(A);
  const rhs = new Float64Array(b);

  for (let k = 0; k < dim; k++) {
    let pivotRow = k;
    let maxAbs = Math.abs(mat[k * dim + k]);
    for (let i = k + 1; i < dim; i++) {
      const val = Math.abs(mat[i * dim + k]);
      if (val > maxAbs) {
        maxAbs = val;
        pivotRow = i;
      }
    }
    if (maxAbs < 1e-14) {
      return null;
    }
    if (pivotRow !== k) {
      for (let j = k; j < dim; j++) {
        const tmp = mat[k * dim + j];
        mat[k * dim + j] = mat[pivotRow * dim + j];
        mat[pivotRow * dim + j] = tmp;
      }
      const tmpRhs = rhs[k];
      rhs[k] = rhs[pivotRow];
      rhs[pivotRow] = tmpRhs;
    }

    const pivot = mat[k * dim + k];
    for (let i = k + 1; i < dim; i++) {
      const factor = mat[i * dim + k] / pivot;
      mat[i * dim + k] = 0;
      for (let j = k + 1; j < dim; j++) {
        mat[i * dim + j] -= factor * mat[k * dim + j];
      }
      rhs[i] -= factor * rhs[k];
    }
  }

  const x = new Float64Array(dim);
  for (let i = dim - 1; i >= 0; i--) {
    let sum = rhs[i];
    for (let j = i + 1; j < dim; j++) {
      sum -= mat[i * dim + j] * x[j];
    }
    x[i] = sum / mat[i * dim + i];
  }
  return x;
}

/**
 * Compute regularized logistic regression objective and gradient.
 * Design matrix X has shape (n, dim) row-major, with column 0 = intercept (1.0).
 * Regularization lambda applies only to indices j >= 1 (unpenalized intercept).
 */
export function logisticObjectiveAndGrad(X, y, theta, n, dim, lambda = 0.05) {
  let loss = 0.0;
  const grad = new Float64Array(dim);

  for (let i = 0; i < n; i++) {
    const base = i * dim;
    let z = 0.0;
    for (let j = 0; j < dim; j++) z += X[base + j] * theta[j];
    const yi = y[i];
    loss += log1pExp(z) - yi * z;
    const diff = sigmoid(z) - yi;
    for (let j = 0; j < dim; j++) grad[j] += diff * X[base + j];
  }

  const invN = 1.0 / n;
  loss *= invN;
  for (let j = 0; j < dim; j++) grad[j] *= invN;

  if (lambda > 0) {
    for (let j = 1; j < dim; j++) {
      loss += 0.5 * lambda * invN * theta[j] * theta[j];
      grad[j] += lambda * invN * theta[j];
    }
  }

  return { loss, grad };
}

/**
 * Fit L2-regularized logistic regression via exact Newton-Raphson (IRLS)
 * with Armijo backtracking line search.
 *
 * Returns { theta, probs, loss, gradNorm, iterations, converged, dim, useAnemia }.
 */
export function fitLogisticRegression(cohort, { useAnemia = false, lambda = 0.05, maxIter = 50, tol = 1e-8 } = {}) {
  const { n, x1, x2, y, anemia } = cohort;
  const dim = useAnemia ? 4 : 3; // [1, x1, x2] (+ [anemia])
  const X = new Float64Array(n * dim);
  for (let i = 0; i < n; i++) {
    const base = i * dim;
    X[base] = 1.0;
    X[base + 1] = x1[i];
    X[base + 2] = x2[i];
    if (useAnemia) X[base + 3] = anemia[i];
  }

  const theta = new Float64Array(dim);
  const hess = new Float64Array(dim * dim);
  const negGrad = new Float64Array(dim);
  const cand = new Float64Array(dim);

  let iterations = 0;
  let converged = false;
  let loss = 0.0;
  let gradNorm = 0.0;
  const invN = 1.0 / n;

  for (let iter = 1; iter <= maxIter; iter++) {
    iterations = iter;
    hess.fill(0);
    negGrad.fill(0);
    loss = 0.0;

    for (let i = 0; i < n; i++) {
      const base = i * dim;
      let z = 0.0;
      for (let j = 0; j < dim; j++) z += X[base + j] * theta[j];
      const p = sigmoid(z);
      const w = Math.max(p * (1.0 - p), 1e-12);
      const yi = y[i];
      loss += log1pExp(z) - yi * z;

      const diff = p - yi;
      for (let j = 0; j < dim; j++) {
        const xij = X[base + j];
        negGrad[j] -= diff * xij;
        for (let k = j; k < dim; k++) {
          hess[j * dim + k] += w * xij * X[base + k];
        }
      }
    }

    loss *= invN;
    for (let j = 0; j < dim; j++) {
      negGrad[j] *= invN;
      for (let k = j; k < dim; k++) {
        hess[j * dim + k] *= invN;
      }
    }
    if (lambda > 0) {
      for (let j = 1; j < dim; j++) {
        loss += 0.5 * lambda * invN * theta[j] * theta[j];
        negGrad[j] -= lambda * invN * theta[j];
        hess[j * dim + j] += lambda * invN;
      }
    }
    // Mirror upper triangle to lower + tiny ridge safeguard for exact linear solve
    for (let j = 0; j < dim; j++) {
      hess[j * dim + j] += 1e-10;
      for (let k = j + 1; k < dim; k++) {
        hess[k * dim + j] = hess[j * dim + k];
      }
    }

    let gSq = 0.0;
    for (let j = 0; j < dim; j++) gSq += negGrad[j] * negGrad[j];
    gradNorm = Math.sqrt(gSq);
    if (gradNorm < tol) {
      converged = true;
      break;
    }

    const step = solveLinearSystem(hess, negGrad, dim);
    if (!step) break;

    let directionalDeriv = 0.0;
    for (let j = 0; j < dim; j++) directionalDeriv -= negGrad[j] * step[j]; // g^T step

    // Armijo backtracking line search
    let alpha = 1.0;
    let accepted = false;
    for (let ls = 0; ls < 25; ls++) {
      for (let j = 0; j < dim; j++) cand[j] = theta[j] + alpha * step[j];
      const { loss: candLoss } = logisticObjectiveAndGrad(X, y, cand, n, dim, lambda);
      if (Number.isFinite(candLoss) && candLoss <= loss + 1e-4 * alpha * directionalDeriv) {
        for (let j = 0; j < dim; j++) theta[j] = cand[j];
        loss = candLoss;
        accepted = true;
        break;
      }
      alpha *= 0.5;
    }
    if (!accepted) break;
  }

  // Final gradient norm, penalized objective, unpenalized log-loss, and probabilities
  const finalState = logisticObjectiveAndGrad(X, y, theta, n, dim, lambda);
  const unpenalized = logisticObjectiveAndGrad(X, y, theta, n, dim, 0.0);
  let fgSq = 0.0;
  for (let j = 0; j < dim; j++) fgSq += finalState.grad[j] * finalState.grad[j];
  gradNorm = Math.sqrt(fgSq);
  if (gradNorm < tol) converged = true;

  const probs = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const base = i * dim;
    let z = 0.0;
    for (let j = 0; j < dim; j++) z += X[base + j] * theta[j];
    probs[i] = sigmoid(z);
  }

  return {
    theta,
    probs,
    loss: unpenalized.loss,
    penalizedLoss: finalState.loss,
    gradNorm,
    iterations,
    converged,
    dim,
    useAnemia,
    lambda,
  };
}

/**
 * Predict probability for a single point (x1, x2, anemiaFlag).
 */
export function predictPoint(model, x1Val, x2Val, anemiaFlag = 0) {
  let z = model.theta[0] + model.theta[1] * x1Val + model.theta[2] * x2Val;
  if (model.useAnemia) z += model.theta[3] * anemiaFlag;
  return sigmoid(z);
}

/**
 * Score a cohort (e.g., an independent held-out synthetic test set) with a fitted model.
 * Returns { probs, logLoss }.
 */
export function scoreCohort(model, cohort) {
  const { n, x1, x2, y, anemia } = cohort;
  const probs = new Float64Array(n);
  let lossSum = 0.0;
  for (let i = 0; i < n; i++) {
    let z = model.theta[0] + model.theta[1] * x1[i] + model.theta[2] * x2[i];
    if (model.useAnemia) z += model.theta[3] * anemia[i];
    probs[i] = sigmoid(z);
    lossSum += log1pExp(z) - y[i] * z;
  }
  return { probs, logLoss: n > 0 ? lossSum / n : NaN };
}

/**
 * Compute confusion matrix and binary classification metrics at threshold tau.
 * Convention: predicted positive iff score > tau (matching `score > 0.5` in `src/mds_wsi/train.py`).
 */
export function computeClassificationMetrics(y, scores, threshold = 0.5, mask = null) {
  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;

  for (let i = 0; i < y.length; i++) {
    if (mask !== null && !mask[i]) continue;
    const pred = scores[i] > threshold ? 1 : 0;
    const truth = y[i];
    if (truth === 1 && pred === 1) tp++;
    else if (truth === 0 && pred === 1) fp++;
    else if (truth === 0 && pred === 0) tn++;
    else fn++;
  }

  const total = tp + fp + tn + fn;
  const pos = tp + fn;
  const neg = tn + fp;
  const accuracy = total > 0 ? (tp + tn) / total : NaN;
  const sensitivity = pos > 0 ? tp / pos : NaN;
  const specificity = neg > 0 ? tn / neg : NaN;
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0.0;
  const f1 = precision + sensitivity > 0 ? (2.0 * precision * sensitivity) / (precision + sensitivity) : 0.0;

  return { total, tp, fp, tn, fn, accuracy, sensitivity, specificity, precision, f1 };
}

/**
 * Compute anemia-stratified performance rows matching Table 3 of Kaji et al. (2025).
 */
export function computeStratifiedTable(y, scores, anemia, threshold = 0.5) {
  const n = y.length;
  const maskAll = null;
  const maskAnemia = new Uint8Array(n);
  const maskNoAnemia = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    if (anemia[i] === 1) maskAnemia[i] = 1;
    else maskNoAnemia[i] = 1;
  }
  return {
    all: computeClassificationMetrics(y, scores, threshold, maskAll),
    withAnemia: computeClassificationMetrics(y, scores, threshold, maskAnemia),
    withoutAnemia: computeClassificationMetrics(y, scores, threshold, maskNoAnemia),
  };
}

/**
 * Compute exact empirical ROC curve (with proper tie handling) and trapezoidal AUC.
 * Matches exact Mann-Whitney / Wilcoxon rank statistic AUC.
 */
export function computeRocCurve(y, scores) {
  const n = y.length;
  let posCount = 0;
  let negCount = 0;
  for (let i = 0; i < n; i++) {
    if (y[i] === 1) posCount++;
    else negCount++;
  }
  if (posCount === 0 || negCount === 0) {
    return {
      fpr: new Float64Array([0, 1]),
      tpr: new Float64Array([0, 1]),
      thresholds: new Float64Array([Infinity, -Infinity]),
      auc: NaN,
    };
  }

  // Sort indices by score descending
  const idx = Array.from({ length: n }, (_, i) => i);
  idx.sort((a, b) => scores[b] - scores[a]);

  const fprList = [0.0];
  const tprList = [0.0];
  const thrList = [Infinity];

  let tp = 0;
  let fp = 0;
  let i = 0;
  while (i < n) {
    const thr = scores[idx[i]];
    // Consume all ties at this exact threshold together
    while (i < n && scores[idx[i]] === thr) {
      if (y[idx[i]] === 1) tp++;
      else fp++;
      i++;
    }
    fprList.push(fp / negCount);
    tprList.push(tp / posCount);
    thrList.push(thr);
  }

  // Exact trapezoidal area (= Mann-Whitney kernel AUC with 0.5 tie weight)
  let auc = 0.0;
  for (let k = 1; k < fprList.length; k++) {
    auc += (fprList[k] - fprList[k - 1]) * 0.5 * (tprList[k] + tprList[k - 1]);
  }

  return {
    fpr: Float64Array.from(fprList),
    tpr: Float64Array.from(tprList),
    thresholds: Float64Array.from(thrList),
    auc,
  };
}

/** Sample covariance of two length-m vectors with ddof=1. */
function sampleCov(a, b) {
  const m = a.length;
  if (m <= 1) return 0.0;
  let meanA = 0.0;
  let meanB = 0.0;
  for (let i = 0; i < m; i++) {
    meanA += a[i];
    meanB += b[i];
  }
  meanA /= m;
  meanB /= m;
  let s = 0.0;
  for (let i = 0; i < m; i++) {
    s += (a[i] - meanA) * (b[i] - meanB);
  }
  return s / (m - 1);
}

/** DeLong structural components V10 (positives) and V01 (negatives), matching src/mds_wsi/stats.py. */
function delongStructuralComponents(y, scores) {
  const pos = [];
  const neg = [];
  for (let i = 0; i < y.length; i++) {
    if (y[i] === 1) pos.push(scores[i]);
    else neg.push(scores[i]);
  }
  const n1 = pos.length;
  const n0 = neg.length;
  const v10 = new Float64Array(n1);
  const v01 = new Float64Array(n0);
  let total = 0.0;

  for (let i = 0; i < n1; i++) {
    const sp = pos[i];
    for (let j = 0; j < n0; j++) {
      const sn = neg[j];
      const k = sp > sn ? 1.0 : sp === sn ? 0.5 : 0.0;
      v10[i] += k;
      v01[j] += k;
      total += k;
    }
    v10[i] /= n0;
  }
  for (let j = 0; j < n0; j++) {
    v01[j] /= n1;
  }
  return { auc: total / (n1 * n0), v10, v01 };
}

/**
 * Exact DeLong's test for two correlated ROC curves (DeLong et al., Biometrics 1988).
 * Mirrors `delong_roc_test` in `src/mds_wsi/stats.py`.
 */
export function delongRocTest(y, scoresA, scoresB) {
  const a = delongStructuralComponents(y, scoresA);
  const b = delongStructuralComponents(y, scoresB);
  const n1 = a.v10.length;
  const n0 = a.v01.length;

  const s10_00 = sampleCov(a.v10, a.v10);
  const s10_11 = sampleCov(b.v10, b.v10);
  const s10_01 = sampleCov(a.v10, b.v10);

  const s01_00 = sampleCov(a.v01, a.v01);
  const s01_11 = sampleCov(b.v01, b.v01);
  const s01_01 = sampleCov(a.v01, b.v01);

  const varA = s10_00 / n1 + s01_00 / n0;
  const varB = s10_11 / n1 + s01_11 / n0;
  const covAB = s10_01 / n1 + s01_01 / n0;

  const diff = a.auc - b.auc;
  const varDiff = Math.max(0.0, varA + varB - 2.0 * covAB);
  const se = Math.sqrt(varDiff);

  let zStat = 0.0;
  let pValue = 1.0;
  if (se > 0.0) {
    zStat = diff / se;
    pValue = erfc(Math.abs(zStat) / Math.SQRT2);
  }
  return { aucA: a.auc, aucB: b.auc, diff, se, zStat, pValue };
}

/**
 * Generate a 100% synthetic 5-field patient scoring example demonstrating
 * hierarchical voting (`image_mean_patient_median` in `src/mds_wsi/train.py`).
 */
export function generateSyntheticPatientFields(seed = 7, isCmds = true, outlierFieldIndex = 2) {
  const rng = createRng(seed);
  const fieldPatchScores = [];
  const fieldMeans = new Float64Array(5);

  for (let f = 0; f < 5; f++) {
    const patches = new Float64Array(6);
    let sum = 0.0;
    const isOutlier = f === outlierFieldIndex;
    const base = isOutlier ? (isCmds ? 0.22 : 0.78) : isCmds ? 0.72 : 0.26;
    for (let p = 0; p < 6; p++) {
      const val = Math.min(0.99, Math.max(0.01, base + 0.09 * randNormal(rng)));
      patches[p] = val;
      sum += val;
    }
    fieldPatchScores.push(patches);
    fieldMeans[f] = sum / 6.0;
  }

  const sorted = Float64Array.from(fieldMeans).sort();
  const medianScore = sorted[2];
  let meanSum = 0.0;
  for (let f = 0; f < 5; f++) meanSum += fieldMeans[f];
  const naiveMean = meanSum / 5.0;

  return { isCmds, outlierFieldIndex, fieldPatchScores, fieldMeans, medianScore, naiveMean };
}
