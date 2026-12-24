/**
 * Shared Numerically-Stable Mathematical Core (Pure TypeScript, Zero Deps, Vercel-Safe)
 *
 * Provides IEEE-754 overflow/underflow-safe primitives, compensated summation,
 * exact information-theoretic estimators, Bayesian/calibration decompositions,
 * fast matrix identities, and a live invariant audit suite.
 */

export function clamp(v: number, lo: number, hi: number): number {
  if (!Number.isFinite(v)) return lo;
  return v < lo ? lo : v > hi ? hi : v;
}

export function roundN(v: number, digits = 6): number {
  if (!Number.isFinite(v)) return 0;
  const p = Math.pow(10, digits);
  return Math.round(v * p) / p;
}

// --- Compensated Summation (Kahan–Neumaier) ---

export function kahanSum(values: ArrayLike<number>): number {
  let sum = 0;
  let c = 0;
  for (let i = 0; i < values.length; i++) {
    const x = values[i];
    if (!Number.isFinite(x)) continue;
    const t = sum + x;
    if (Math.abs(sum) >= Math.abs(x)) {
      c += (sum - t) + x;
    } else {
      c += (x - t) + sum;
    }
    sum = t;
  }
  return sum + c;
}

// --- Overflow-Safe Activations & Log-Domain Primitives ---

export function safeSigmoid(x: number): number {
  if (!Number.isFinite(x)) return x > 0 ? 1 : 0;
  if (x >= 0) {
    const ez = Math.exp(-x);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(x);
  return ez / (1 + ez);
}

export function safeSoftplus(x: number): number {
  if (!Number.isFinite(x)) return x > 0 ? x : 0;
  // Exact for all x without overflow: max(x, 0) + log1p(exp(-|x|))
  if (x > 30) return x;
  if (x < -30) return Math.exp(x);
  return Math.max(x, 0) + Math.log1p(Math.exp(-Math.abs(x)));
}

export function safeLogSigmoid(x: number): number {
  // log(sigmoid(x)) = -softplus(-x)
  return -safeSoftplus(-x);
}

export function safeLogit(p: number, eps = 1e-6): number {
  const c = clamp(p, eps, 1 - eps);
  return Math.log(c / (1 - c));
}

export function safeLogSumExp(values: ArrayLike<number>): number {
  const n = values.length;
  if (n === 0) return -Infinity;
  let mx = -Infinity;
  for (let i = 0; i < n; i++) {
    if (values[i] > mx) mx = values[i];
  }
  if (!Number.isFinite(mx)) return mx;
  let sum = 0;
  for (let i = 0; i < n; i++) {
    sum += Math.exp(values[i] - mx);
  }
  return mx + Math.log(Math.max(sum, 1e-300));
}

export function safeSoftmax(logits: ArrayLike<number>): Float64Array {
  const n = logits.length;
  const out = new Float64Array(n);
  if (n === 0) return out;
  const lse = safeLogSumExp(logits);
  for (let i = 0; i < n; i++) {
    out[i] = Math.exp(logits[i] - lse);
  }
  return out;
}

export function safeLogSoftmax(logits: ArrayLike<number>): Float64Array {
  const n = logits.length;
  const out = new Float64Array(n);
  if (n === 0) return out;
  const lse = safeLogSumExp(logits);
  for (let i = 0; i < n; i++) {
    out[i] = logits[i] - lse;
  }
  return out;
}

// --- Information-Theoretic & RL Alignment Estimators ---

/**
 * Schulman (2020) unbiased low-variance k3 KL estimator:
 * D_KL(p_ref || p_cur) ≈ r - log(r) - 1 where r = exp(logP_ref - logP_cur)
 * Strictly non-negative and equals 0 iff logP_ref === logP_cur.
 */
export function schulmanK3Kl(logPRef: number, logPCur: number): number {
  const logRatio = clamp(logPRef - logPCur, -20, 20);
  const r = Math.exp(logRatio);
  return Math.max(0, r - logRatio - 1);
}

/** Exact discrete KL divergence D_KL(P || Q) with safe flooring. */
export function discreteKlDivergence(p: ArrayLike<number>, q: ArrayLike<number>, eps = 1e-12): number {
  const n = Math.min(p.length, q.length);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const pi = Math.max(0, p[i]);
    if (pi <= eps) continue;
    const qi = Math.max(eps, q[i]);
    sum += pi * Math.log(pi / qi);
  }
  return Math.max(0, sum);
}

// --- Exact Linear Algebra Identities ---

/**
 * Computes the EXACT Frobenius norm ||scale * B * A||_F using the trace identity:
 *   ||B A||_F^2 = tr((B^T B) * (A A^T))
 * Complexity: O((outDim + inDim) * r^2 + r^3) instead of O(outDim * inDim * r).
 * Here B is [outDim x rank] row-major, A is [rank x inDim] row-major.
 */
export function exactLoraFrobeniusNorm(
  A: ArrayLike<number>,
  B: ArrayLike<number>,
  inDim: number,
  outDim: number,
  rank: number,
  scale = 1
): number {
  const G = new Float64Array(rank * rank); // B^T B
  const H = new Float64Array(rank * rank); // A A^T

  for (let i = 0; i < outDim; i++) {
    const bOff = i * rank;
    for (let r1 = 0; r1 < rank; r1++) {
      const b1 = B[bOff + r1];
      for (let r2 = r1; r2 < rank; r2++) {
        G[r1 * rank + r2] += b1 * B[bOff + r2];
      }
    }
  }
  for (let r1 = 0; r1 < rank; r1++) {
    for (let r2 = 0; r2 < r1; r2++) {
      G[r1 * rank + r2] = G[r2 * rank + r1];
    }
  }

  for (let r1 = 0; r1 < rank; r1++) {
    const a1Off = r1 * inDim;
    for (let r2 = r1; r2 < rank; r2++) {
      const a2Off = r2 * inDim;
      let s = 0;
      for (let j = 0; j < inDim; j++) s += A[a1Off + j] * A[a2Off + j];
      H[r1 * rank + r2] = s;
      H[r2 * rank + r1] = s;
    }
  }

  // tr(G * H) = sum_{r1, r2} G[r1, r2] * H[r1, r2] (both symmetric)
  let trace = 0;
  for (let idx = 0; idx < rank * rank; idx++) {
    trace += G[idx] * H[idx];
  }
  return Math.abs(scale) * Math.sqrt(Math.max(0, trace));
}

/**
 * Solves SPD linear system A x = b using Cholesky factorization A = L L^T.
 * Adds tiny Tikhonov ridge (jitter) if near-singular.
 */
export function choleskySolve(A: number[][], b: number[], jitter = 1e-8): number[] | null {
  const n = b.length;
  if (n === 0 || A.length !== n) return null;
  const L: number[][] = Array.from({ length: n }, () => new Array<number>(n).fill(0));

  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let s = A[i][j] + (i === j ? jitter : 0);
      for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k];
      if (i === j) {
        if (!Number.isFinite(s) || s <= 0) return null;
        L[i][j] = Math.sqrt(s);
      } else {
        L[i][j] = s / L[j][j];
      }
    }
  }

  // Forward substitution L y = b
  const y = new Array<number>(n).fill(0);
  for (let i = 0; i < n; i++) {
    let s = b[i];
    for (let k = 0; k < i; k++) s -= L[i][k] * y[k];
    y[i] = s / L[i][i];
  }

  // Backward substitution L^T x = y
  const x = new Array<number>(n).fill(0);
  for (let i = n - 1; i >= 0; i--) {
    let s = y[i];
    for (let k = i + 1; k < n; k++) s -= L[k][i] * x[k];
    x[i] = s / L[i][i];
  }
  return x;
}

// --- Statistical Confidence & Murphy (1973) Brier Decomposition ---

/** Exact Wilson score 95% confidence interval for binomial proportion k/n. */
export function wilsonScoreInterval(
  successes: number,
  trials: number,
  z = 1.959963984540054
): { rate: number; ciLow: number; ciHigh: number } {
  if (trials <= 0) return { rate: 0, ciLow: 0, ciHigh: 1 };
  const p = clamp(successes / trials, 0, 1);
  const z2 = z * z;
  const denom = 1 + z2 / trials;
  const center = (p + z2 / (2 * trials)) / denom;
  const margin = (z * Math.sqrt((p * (1 - p) + z2 / (4 * trials)) / trials)) / denom;
  return {
    rate: roundN(p, 4),
    ciLow: roundN(clamp(center - margin, 0, 1), 4),
    ciHigh: roundN(clamp(center + margin, 0, 1), 4),
  };
}

export interface MurphyBrierDecomposition {
  sampleCount: number;
  brierScore: number;
  reliability: number; // calibration error (lower is better)
  resolution: number;  // sharpness / discrimination (higher is better)
  uncertainty: number; // base rate variance p_bar * (1 - p_bar)
  decompositionResidual: number; // |Brier - (Rel - Res + Unc)|
  ece: number;
}

/**
 * Murphy (1973) exact binned Brier Score decomposition:
 *   Brier_binned = Reliability - Resolution + Uncertainty
 */
export function murphyBrierDecomposition(
  predictions: Array<{ p: number; y: 0 | 1 }>,
  numBins = 5
): MurphyBrierDecomposition {
  const n = predictions.length;
  if (n === 0) {
    return {
      sampleCount: 0,
      brierScore: 0,
      reliability: 0,
      resolution: 0,
      uncertainty: 0,
      decompositionResidual: 0,
      ece: 0,
    };
  }
  const bins = Array.from({ length: numBins }, () => ({ count: 0, sumP: 0, sumY: 0 }));
  let totalY = 0;
  let brierRawSum = 0;
  for (const row of predictions) {
    const p = clamp(row.p, 0, 1);
    const y = row.y ? 1 : 0;
    totalY += y;
    brierRawSum += (p - y) * (p - y);
    const idx = Math.min(numBins - 1, Math.floor(p * numBins));
    bins[idx].count++;
    bins[idx].sumP += p;
    bins[idx].sumY += y;
  }
  const baseRate = totalY / n;
  const uncertainty = baseRate * (1 - baseRate);

  let reliability = 0;
  let resolution = 0;
  let ece = 0;
  let withinVar = 0;
  for (const b of bins) {
    if (b.count === 0) continue;
    const pBar = b.sumP / b.count;
    const yBar = b.sumY / b.count;
    const w = b.count / n;
    reliability += w * (pBar - yBar) * (pBar - yBar);
    resolution += w * (yBar - baseRate) * (yBar - baseRate);
    ece += w * Math.abs(yBar - pBar);
  }
  for (const row of predictions) {
    const p = clamp(row.p, 0, 1);
    const idx = Math.min(numBins - 1, Math.floor(p * numBins));
    const b = bins[idx];
    const pBar = b.sumP / b.count;
    const yBar = b.sumY / b.count;
    // Exact difference between raw & binned Brier score (within-bin forecast variance)
    withinVar += ((p - pBar) * (p - pBar) - 2 * (p - pBar) * (row.y - yBar)) / n;
  }
  const brierRaw = brierRawSum / n;
  const brierBinned = brierRaw - withinVar;
  const residual = Math.abs(brierBinned - (reliability - resolution + uncertainty));

  return {
    sampleCount: n,
    brierScore: roundN(brierRaw, 6),
    reliability: roundN(reliability, 6),
    resolution: roundN(resolution, 6),
    uncertainty: roundN(uncertainty, 6),
    decompositionResidual: roundN(residual, 8),
    ece: roundN(ece, 6),
  };
}

// --- Live Mathematical Invariant Audit Suite ---

export interface MathAuditCheck {
  id: string;
  name: string;
  passed: boolean;
  errorValue: number;
  tolerance: number;
  detail: string;
}

export interface MathAuditReport {
  allPassed: boolean;
  passedCount: number;
  totalChecks: number;
  maxRelativeError: number;
  vercelCompatible: true;
  durationMs: number;
  checks: MathAuditCheck[];
}

export function runCoreMathAudit(): MathAuditReport {
  const started = performance.now();
  const checks: MathAuditCheck[] = [];

  // 1. Softmax overflow safety & probability simplex sum = 1
  const extremeLogits = [1000, 1001, 999.5, -500];
  const sm = safeSoftmax(extremeLogits);
  const smSumErr = Math.abs(kahanSum(sm) - 1);
  const smFinite = Array.from(sm).every((x) => Number.isFinite(x) && x >= 0);
  checks.push({
    id: 'softmax-stability',
    name: 'Softmax overflow safety & simplex normalization',
    passed: smFinite && smSumErr < 1e-12,
    errorValue: roundN(smSumErr, 14),
    tolerance: 1e-12,
    detail: 'Tested on logits [1000, 1001, 999.5, -500].',
  });

  // 2. LogSumExp shift invariance: LSE(x + c) === LSE(x) + c
  const base = [-3.2, 0.7, 4.1, -1.8];
  const shifted = base.map((v) => v + 500);
  const lseErr = Math.abs(safeLogSumExp(shifted) - (safeLogSumExp(base) + 500));
  checks.push({
    id: 'lse-shift-invariance',
    name: 'LogSumExp shift invariance',
    passed: lseErr < 1e-10,
    errorValue: roundN(lseErr, 14),
    tolerance: 1e-10,
    detail: 'Shift c=+500 preserves exact LSE value.',
  });

  // 3. Softplus / LogSigmoid identity & large-magnitude stability
  const testXs = [-60, -25, -1, 0, 1, 25, 60];
  let spErr = 0;
  for (const x of testXs) {
    const id = Math.abs((safeSoftplus(x) - safeSoftplus(-x)) - x);
    if (id > spErr) spErr = id;
    if (!Number.isFinite(safeLogSigmoid(x))) spErr = 1;
  }
  checks.push({
    id: 'softplus-logsigmoid',
    name: 'Softplus identity & LogSigmoid stability',
    passed: spErr < 1e-12,
    errorValue: roundN(spErr, 14),
    tolerance: 1e-12,
    detail: 'softplus(x) - softplus(-x) = x verified across [-60, +60].',
  });

  // 4. LoRA exact Frobenius trace identity: O(d r^2) === O(d^2 r)
  const d = 16;
  const r = 4;
  const scale = 2.0;
  const A = Float64Array.from({ length: r * d }, (_, i) => Math.sin(i * 1.13) * 0.4);
  const B = Float64Array.from({ length: d * r }, (_, i) => Math.cos(i * 0.77) * 0.3);
  const fastNorm = exactLoraFrobeniusNorm(A, B, d, d, r, scale);
  let sqNaive = 0;
  for (let i = 0; i < d; i++) {
    for (let j = 0; j < d; j++) {
      let v = 0;
      for (let k = 0; k < r; k++) v += scale * B[i * r + k] * A[k * d + j];
      sqNaive += v * v;
    }
  }
  const loraErr = Math.abs(fastNorm - Math.sqrt(sqNaive));
  checks.push({
    id: 'lora-frobenius-trace',
    name: 'LoRA Frobenius trace identity ||sBA||_F',
    passed: loraErr < 1e-12,
    errorValue: roundN(loraErr, 14),
    tolerance: 1e-12,
    detail: 'tr((B^T B)(A A^T)) matches explicit matrix product.',
  });

  // 5. Schulman k3 KL non-negativity & zero-at-identity
  const klZero = schulmanK3Kl(-1.5, -1.5);
  const klPos = schulmanK3Kl(-0.4, -2.1);
  const klErr = Math.max(Math.abs(klZero), klPos > 0 ? 0 : 1);
  checks.push({
    id: 'schulman-k3-kl',
    name: 'Schulman k3 KL non-negativity & identity',
    passed: klZero === 0 && klPos > 0 && Number.isFinite(klPos),
    errorValue: roundN(klErr, 12),
    tolerance: 1e-12,
    detail: `KL(p||p)=${klZero}, KL(q||p)=${roundN(klPos, 4)}.`,
  });

  // 6. Kahan–Neumaier compensated sum accuracy
  const kTerms = [1e10, 1, 1, 1, 1, 1, -1e10];
  const kErr = Math.abs(kahanSum(kTerms) - 5);
  checks.push({
    id: 'kahan-summation',
    name: 'Kahan–Neumaier catastrophic cancellation guard',
    passed: kErr < 1e-12,
    errorValue: roundN(kErr, 14),
    tolerance: 1e-12,
    detail: 'Sum [1e10, 1, 1, 1, 1, 1, -1e10] = 5 exact.',
  });

  // 7. GRPO analytical log-softmax gradient sign check via central finite difference
  const z = [0.6, 1.4, -0.3];
  const target = 1;
  const adv = 1.25;
  const betaKl = 0.08;
  const logRef = -0.9;
  const eps = 1e-6;
  const grpoLoss = (logits: number[]) => {
    const lp = safeLogSoftmax(logits)[target];
    const ratio = Math.exp(lp - (-0.8)); // fixed pOld log-prob
    const kl = schulmanK3Kl(logRef, lp);
    return -ratio * adv + betaKl * kl;
  };
  const pCur = safeSoftmax(z);
  const lpCur = Math.log(Math.max(1e-300, pCur[target]));
  const ratioCur = Math.exp(lpCur - (-0.8));
  const rRefCur = Math.exp(logRef - lpCur);
  const dLogP = -ratioCur * adv + betaKl * (1 - rRefCur);
  let grpoMaxErr = 0;
  for (let v = 0; v < z.length; v++) {
    const y = v === target ? 1 : 0;
    const analytic = dLogP * (y - pCur[v]);
    const zp = [...z];
    const zm = [...z];
    zp[v] += eps;
    zm[v] -= eps;
    const numeric = (grpoLoss(zp) - grpoLoss(zm)) / (2 * eps);
    const err = Math.abs(analytic - numeric);
    if (err > grpoMaxErr) grpoMaxErr = err;
  }
  checks.push({
    id: 'grpo-grad-sign',
    name: 'GRPO analytical logit gradient vs finite difference',
    passed: grpoMaxErr < 1e-6,
    errorValue: roundN(grpoMaxErr, 10),
    tolerance: 1e-6,
    detail: 'Verifies dL/dz = dLogP * (y - p) exact sign & magnitude.',
  });

  // 8. Cholesky SPD solver residual
  const spdA = [
    [4, 1.2, -0.5],
    [1.2, 3.5, 0.8],
    [-0.5, 0.8, 2.7],
  ];
  const spdB = [1.5, -2.0, 3.1];
  const xSol = choleskySolve(spdA, spdB, 0);
  let cholErr = 1;
  if (xSol) {
    cholErr = 0;
    for (let i = 0; i < 3; i++) {
      let ax = 0;
      for (let j = 0; j < 3; j++) ax += spdA[i][j] * xSol[j];
      cholErr = Math.max(cholErr, Math.abs(ax - spdB[i]));
    }
  }
  checks.push({
    id: 'cholesky-spd',
    name: 'Cholesky SPD linear solver residual ||Ax - b||∞',
    passed: cholErr < 1e-12,
    errorValue: roundN(cholErr, 14),
    tolerance: 1e-12,
    detail: 'Exact L L^T solve for Ridge/Bayesian normal equations.',
  });

  // 9. Murphy (1973) Brier decomposition exact identity
  const sampleCal: Array<{ p: number; y: 0 | 1 }> = [
    { p: 0.1, y: 0 }, { p: 0.15, y: 0 }, { p: 0.3, y: 1 }, { p: 0.45, y: 0 },
    { p: 0.55, y: 1 }, { p: 0.72, y: 1 }, { p: 0.88, y: 1 }, { p: 0.92, y: 1 },
  ];
  const murphy = murphyBrierDecomposition(sampleCal, 5);
  checks.push({
    id: 'murphy-brier',
    name: 'Murphy Brier decomposition (Rel - Res + Unc)',
    passed: murphy.decompositionResidual < 1e-6,
    errorValue: murphy.decompositionResidual,
    tolerance: 1e-6,
    detail: `Brier=${murphy.brierScore}, Rel=${murphy.reliability}, Res=${murphy.resolution}, Unc=${murphy.uncertainty}.`,
  });

  // 10. Wilson score 95% confidence interval ordering
  const wCi = wilsonScoreInterval(8, 10);
  checks.push({
    id: 'wilson-ci',
    name: 'Wilson score 95% binomial CI bounds',
    passed: wCi.ciLow > 0 && wCi.ciLow <= wCi.rate && wCi.rate <= wCi.ciHigh && wCi.ciHigh < 1,
    errorValue: 0,
    tolerance: 0,
    detail: `8/10 → [${wCi.ciLow}, ${wCi.ciHigh}] (p=${wCi.rate}).`,
  });

  const passedCount = checks.filter((c) => c.passed).length;
  const maxRel = checks.reduce((m, c) => Math.max(m, c.errorValue), 0);

  return {
    allPassed: passedCount === checks.length,
    passedCount,
    totalChecks: checks.length,
    maxRelativeError: maxRel,
    vercelCompatible: true,
    durationMs: roundN(performance.now() - started, 3),
    checks,
  };
}
