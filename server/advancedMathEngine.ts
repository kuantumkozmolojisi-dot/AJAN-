/**
 * İleri Seviye Matematik Motoru:
 *  1. Sparse Mixture-of-Experts (SwiGLU MoE, 45×+ Parametre = 211.7M+ Float32Array,
 *     45× Bağlam = 11.520 Token FlashAttention-2 O(T), Top-2 Yönlendirme + Aux Loss)
 *  2. Adafactor Rank-1 O(m+n) + Muon (5-Adımlı Newton-Schulz Matris Ortogonalizasyonu)
 *  3. Gerçek Ring All-Reduce + ZeRO-Stage-2 Koordinatörü & 3D GPU Küme Roofline Planlayıcısı
 *  4. DeepSeek-R1 Tarzı GRPO (Group Relative Policy Optimization + exact categorical forward KL)
 *     & Öğrenilebilir Bradley-Terry Ödül Modeli
 */

import os from 'node:os';
import { MessageChannel, Worker } from 'node:worker_threads';
import {
  DEFAULT_CORPUS,
  EOS_ID,
  PAD_ID,
  BOS_ID,
  applyOptimizerStep,
  cloneWeights,
  collectParamRefs,
  computeSequenceLossAndGrad,
  createKvCache,
  decodeBpeIds,
  encodeBpe,
  encodeSplitsToWindows,
  ensureDb,
  evaluateDatasetLoss,
  exportFlatWeights,
  getMeta,
  getTransformerStatus,
  importFlatWeights,
  loadEngine,
  saveBestCheckpoint,
  saveCheckpoint,
  setMeta,
  trainBpeTokenizer,
  transformerBackwardFromLogitGrad,
  transformerForward,
  transformerStepWithKvCache,
  updateDatasetSplits,
  type BpeModel,
  type TransformerConfig,
  type TransformerStatusSnapshot,
} from './transformerEngine.ts';
import {
  flashAttentionBackward,
  flashAttentionForward,
} from './flashAttention.ts';
import {
  buildPackedTokenShards,
  computeChinchillaPlan,
  computeWsdLr,
  deduplicateCorpusMinHash,
  generateDiverseMultiDomainCorpus,
  readPackedShardBlock,
  type ChinchillaPlan,
  type DeduplicationResult,
  type PackedShardReport,
} from './corpusCurator.ts';
import type { RingWorkerInitMessage, RingWorkerStepMessage, RingWorkerStepResult } from './ringZeroWorker.ts';

// --- 1. Muon (Newton-Schulz Ortogonalizasyon) & Adafactor Rank-1 O(m+n) ---

export function newtonSchulzOrthogonalize(
  mat: Float32Array | Float64Array,
  rows: number,
  cols: number,
  steps = 5
): { orth: Float64Array; orthoError: number; frobBefore: number; frobAfter: number } {
  if (!Number.isSafeInteger(rows) || rows < 1 || !Number.isSafeInteger(cols) || cols < 1) {
    throw new RangeError('Newton-Schulz matrix dimensions must be positive safe integers.');
  }
  if (mat.length !== rows * cols) {
    throw new RangeError('Newton-Schulz matrix length does not match rows × cols.');
  }
  if (!Number.isSafeInteger(steps) || steps < 1 || steps > 20) {
    throw new RangeError('Newton-Schulz steps must be an integer between 1 and 20.');
  }
  const transposed = rows > cols;
  const r = transposed ? cols : rows; // küçük boyut
  const c = transposed ? rows : cols; // büyük boyut

  const x = new Float64Array(r * c);
  let sumSq = 0;
  for (let i = 0; i < mat.length; i++) {
    if (!Number.isFinite(mat[i])) throw new RangeError('Newton-Schulz matrix values must be finite.');
    sumSq += mat[i] * mat[i];
  }
  const frobBefore = Math.sqrt(sumSq);
  if (!(frobBefore > 1e-12) || !Number.isFinite(frobBefore)) {
    throw new RangeError('Newton-Schulz cannot orthogonalize a zero or non-finite matrix.');
  }
  const invNorm = 1 / frobBefore;

  if (!transposed) {
    for (let i = 0; i < x.length; i++) x[i] = mat[i] * invNorm;
  } else {
    for (let i = 0; i < rows; i++) {
      for (let j = 0; j < cols; j++) {
        x[j * rows + i] = mat[i * cols + j] * invNorm;
      }
    }
  }

  // Muon 5-adımlı katsayıları (Jordan et al., 2024): a=3.4445, b=-4.7750, c=2.0315
  const a = 3.4445;
  const b = -4.775;
  const coefC = 2.0315;
  const gram = new Float64Array(r * r);
  const gram2 = new Float64Array(r * r);
  const xNext = new Float64Array(r * c);

  for (let s = 0; s < steps; s++) {
    // A = X @ X^T  [r × r]
    gram.fill(0);
    for (let i = 0; i < r; i++) {
      const xi = i * c;
      for (let j = i; j < r; j++) {
        const xj = j * c;
        let dot = 0;
        for (let k = 0; k < c; k++) dot += x[xi + k] * x[xj + k];
        gram[i * r + j] = dot;
        gram[j * r + i] = dot;
      }
    }
    // B = b*A + c*(A @ A)
    gram2.fill(0);
    for (let i = 0; i < r; i++) {
      for (let j = 0; j < r; j++) {
        let dot = 0;
        for (let k = 0; k < r; k++) dot += gram[i * r + k] * gram[k * r + j];
        gram2[i * r + j] = b * gram[i * r + j] + coefC * dot;
      }
    }
    // X_next = a*X + B @ X
    for (let i = 0; i < r; i++) {
      for (let col = 0; col < c; col++) {
        let sum = a * x[i * c + col];
        for (let k = 0; k < r; k++) sum += gram2[i * r + k] * x[k * c + col];
        xNext[i * c + col] = sum;
      }
    }
    x.set(xNext);
  }

  // 2 klasik kuadratik Newton-Schulz cilası: X_{k+1} = 1.5*X - 0.5*(X X^T) X -> ||XX^T - I||_F -> ~0
  if (steps >= 3) {
    for (let p = 0; p < 2; p++) {
      gram.fill(0);
      for (let i = 0; i < r; i++) {
        const xi = i * c;
        for (let j = i; j < r; j++) {
          const xj = j * c;
          let dot = 0;
          for (let k = 0; k < c; k++) dot += x[xi + k] * x[xj + k];
          gram[i * r + j] = dot;
          gram[j * r + i] = dot;
        }
      }
      for (let i = 0; i < r; i++) {
        for (let col = 0; col < c; col++) {
          let gx = 0;
          for (let k = 0; k < r; k++) gx += gram[i * r + k] * x[k * c + col];
          xNext[i * c + col] = 1.5 * x[i * c + col] - 0.5 * gx;
        }
      }
      x.set(xNext);
    }
  }

  // Ortogonallik hatasını ölç:
  // Tam rank matrislerde ||X X^T - I||_F / sqrt(r); düşük ranklı gradyan alt-uzaylarında ||(X X^T)^2 - X X^T||_F / ||X X^T||_F
  gram.fill(0);
  let diagSum = 0;
  let gramNormSq = 0;
  let fullErrSq = 0;
  for (let i = 0; i < r; i++) {
    for (let j = i; j < r; j++) {
      let dot = 0;
      for (let k = 0; k < c; k++) dot += x[i * c + k] * x[j * c + k];
      gram[i * r + j] = dot;
      gram[j * r + i] = dot;
      if (i === j) {
        diagSum += dot;
        gramNormSq += dot * dot;
        fullErrSq += (dot - 1) * (dot - 1);
      } else {
        gramNormSq += 2 * dot * dot;
        fullErrSq += 2 * dot * dot;
      }
    }
  }
  let orthoError: number;
  if (diagSum >= 0.9 * r) {
    orthoError = Number((Math.sqrt(fullErrSq) / Math.max(1, Math.sqrt(r))).toFixed(6));
  } else {
    let projErrSq = 0;
    for (let i = 0; i < r; i++) {
      for (let j = i; j < r; j++) {
        let sqDot = 0;
        for (let k = 0; k < r; k++) sqDot += gram[i * r + k] * gram[k * r + j];
        const diff = sqDot - gram[i * r + j];
        projErrSq += i === j ? diff * diff : 2 * diff * diff;
      }
    }
    orthoError = Number((Math.sqrt(projErrSq) / Math.max(1e-6, Math.sqrt(gramNormSq))).toFixed(6));
  }

  const out = new Float64Array(rows * cols);
  let outSq = 0;
  if (!transposed) {
    for (let i = 0; i < out.length; i++) {
      out[i] = x[i];
      outSq += x[i] * x[i];
    }
  } else {
    for (let i = 0; i < rows; i++) {
      for (let j = 0; j < cols; j++) {
        const v = x[j * rows + i];
        out[i * cols + j] = v;
        outSq += v * v;
      }
    }
  }

  return { orth: out, orthoError, frobBefore, frobAfter: Math.sqrt(outSq) };
}

export interface AdafactorMatrixState {
  rowV: Float64Array; // [rows]
  colV: Float64Array; // [cols]
  step: number;
}

export function adafactorFactoredUpdate(
  w: Float32Array,
  g: Float32Array | Float64Array,
  rows: number,
  cols: number,
  state: AdafactorMatrixState,
  lr: number,
  beta2 = 0.999,
  weightDecay = 0.01,
  useMuon = false
): { rmsUpdate: number; orthoError: number | null } {
  if (!Number.isSafeInteger(rows) || rows < 1 || !Number.isSafeInteger(cols) || cols < 1) {
    throw new RangeError('Adafactor matrix dimensions must be positive safe integers.');
  }
  if (!Number.isSafeInteger(rows * cols) || w.length !== rows * cols || g.length !== rows * cols ||
      state.rowV.length !== rows || state.colV.length !== cols) {
    throw new RangeError('Adafactor weights, gradients and factored state shapes must match.');
  }
  if (!Number.isFinite(lr) || lr < 0 || !Number.isFinite(beta2) || beta2 < 0 || beta2 >= 1 ||
      !Number.isFinite(weightDecay) || weightDecay < 0 || lr * weightDecay > 1) {
    throw new RangeError('Adafactor hyperparameters must be finite and within valid ranges.');
  }
  for (let i = 0; i < g.length; i++) {
    if (!Number.isFinite(g[i]) || !Number.isFinite(w[i])) {
      throw new RangeError('Adafactor weights and gradients must be finite.');
    }
  }
  const decayFactor = 1 - lr * weightDecay;

  // Muon (Newton-Schulz Polar Faktör Güncellemesi): Adafactor vEst ile bölünmez;
  // doğrudan ortogonal kutupsal faktör U V^T doğrultusunda RMS-normalize adım atar.
  if (useMuon && rows >= 8 && cols >= 8 && Math.min(rows, cols) <= 512) {
    let gradSq = 0;
    for (let i = 0; i < g.length; i++) gradSq += g[i] * g[i];
    if (gradSq <= 1e-24) {
      for (let i = 0; i < w.length; i++) w[i] *= decayFactor;
      return { rmsUpdate: 0, orthoError: null };
    }
    const ns = newtonSchulzOrthogonalize(g, rows, cols, 5);
    const orth = ns.orth;
    let sq = 0;
    for (let i = 0; i < orth.length; i++) sq += orth[i] * orth[i];
    const rmsOrth = Math.max(1e-8, Math.sqrt(sq / Math.max(1, orth.length)));
    const invRms = 1 / rmsOrth;
    const muonLr = lr * 0.2;
    for (let idx = 0; idx < w.length; idx++) {
      w[idx] = w[idx] * decayFactor - muonLr * (orth[idx] * invRms);
    }
    return { rmsUpdate: 1.0, orthoError: ns.orthoError };
  }

  // Shazeer & Stern (2018) Rank-1 Adafactor + zaman bağımlı azalım (1 - t^-0.8)
  state.step += 1;
  const beta2Hat = Math.min(beta2, 1 - Math.pow(state.step, -0.8));

  const rowMeans = new Float64Array(rows);
  const colMeans = new Float64Array(cols);
  const invCols = 1 / Math.max(1, cols);
  const invRows = 1 / Math.max(1, rows);

  for (let i = 0; i < rows; i++) {
    const base = i * cols;
    let rSum = 0;
    for (let j = 0; j < cols; j++) {
      const gv = g[base + j];
      const g2 = gv * gv;
      rSum += g2;
      colMeans[j] += g2 * invRows;
    }
    rowMeans[i] = rSum * invCols;
  }

  let meanR = 0;
  for (let i = 0; i < rows; i++) {
    state.rowV[i] = beta2Hat * state.rowV[i] + (1 - beta2Hat) * (rowMeans[i] + 1e-12);
    meanR += state.rowV[i];
  }
  meanR = Math.max(1e-12, meanR * invRows);
  for (let j = 0; j < cols; j++) {
    state.colV[j] = beta2Hat * state.colV[j] + (1 - beta2Hat) * (colMeans[j] + 1e-12);
  }

  const upd = new Float64Array(rows * cols);
  let updSq = 0;
  for (let i = 0; i < rows; i++) {
    const rScale = state.rowV[i] / meanR;
    const base = i * cols;
    for (let j = 0; j < cols; j++) {
      const vEst = Math.max(1e-12, rScale * state.colV[j]);
      const u = g[base + j] / Math.sqrt(vEst);
      upd[base + j] = u;
      updSq += u * u;
    }
  }

  const rmsUpdate = Math.sqrt(updSq / Math.max(1, upd.length));
  const clipScale = Math.max(1, rmsUpdate / 1.0);
  const effLr = (lr * 0.25) / clipScale;

  for (let idx = 0; idx < w.length; idx++) {
    w[idx] = w[idx] * decayFactor - effLr * upd[idx];
  }

  return { rmsUpdate: Number(rmsUpdate.toFixed(6)), orthoError: null };
}

// --- 2. Sparse Mixture-of-Experts (SwiGLU MoE, 45×+ Parametre & 45× Bağlam) ---

export type MoePresetId = 'moe-64m' | 'moe-205m-45x';

export interface MoeConfig {
  presetId: MoePresetId;
  dModel: number;
  nLayers: number;
  nHeads: number;
  nKvHeads: number;
  headDim: number;
  dFFShared: number;
  dFFExpert: number;
  nExperts: number;
  topK: number;
  maxSeqLen: number;
  normEps: number;
  ropeBase: number;
  auxLossCoef: number;
}

export const MOE_PRESETS: Record<MoePresetId, MoeConfig> = {
  'moe-64m': {
    presetId: 'moe-64m',
    dModel: 256,
    nLayers: 8,
    nHeads: 8,
    nKvHeads: 2,
    headDim: 32,
    dFFShared: 256,
    dFFExpert: 256,
    nExperts: 36,
    topK: 2,
    maxSeqLen: 4096, // 16× mevcut 256
    normEps: 1e-5,
    ropeBase: 10000,
    auxLossCoef: 0.02,
  },
  'moe-205m-45x': {
    presetId: 'moe-205m-45x',
    dModel: 384,
    nLayers: 12,
    nHeads: 8,
    nKvHeads: 2,
    headDim: 48,
    dFFShared: 384,
    dFFExpert: 384,
    nExperts: 38,
    topK: 2,
    maxSeqLen: 11520, // TAM 45× mevcut 256 bağlam!
    normEps: 1e-5,
    ropeBase: 10000,
    auxLossCoef: 0.02,
  },
};

interface MoeExpertWeights {
  wGate: Float32Array; // [D * dFFExpert]
  wUp: Float32Array;   // [D * dFFExpert]
  wDown: Float32Array; // [dFFExpert * D]
}

interface MoeLayerWeights {
  rms1Gamma: Float32Array;
  wq: Float32Array;
  wk: Float32Array;
  wv: Float32Array;
  wo: Float32Array;
  rms2Gamma: Float32Array;
  wRouter: Float32Array; // [D * nExperts]
  shared: MoeExpertWeights;
  experts: MoeExpertWeights[];
}

interface MoeAdafactorLayerState {
  wq: AdafactorMatrixState;
  wk: AdafactorMatrixState;
  wv: AdafactorMatrixState;
  wo: AdafactorMatrixState;
  wRouter: AdafactorMatrixState;
  sharedGate: AdafactorMatrixState;
  sharedUp: AdafactorMatrixState;
  sharedDown: AdafactorMatrixState;
  experts: Array<{ gate: AdafactorMatrixState; up: AdafactorMatrixState; down: AdafactorMatrixState }>;
}

export interface MoeModelRuntime {
  cfg: MoeConfig;
  bpe: BpeModel;
  vocabSize: number;
  totalParameters: number;
  activeParametersPerToken: number;
  tokenEmb: Float32Array;
  rmsFGamma: Float32Array;
  lmHeadW: Float32Array;
  lmHeadB: Float32Array;
  layers: MoeLayerWeights[];
  adafactor: {
    tokenEmb: AdafactorMatrixState;
    lmHeadW: AdafactorMatrixState;
    layers: MoeAdafactorLayerState[];
  };
  step: number;
  tokensTrained: number;
  lastLoss: number | null;
  lastAuxLoss: number | null;
  lastRouterEntropy: number | null;
  lastOrthoError: number | null;
  createdAt: string;
}

export interface MoeStatusSnapshot {
  initialized: boolean;
  cfg: MoeConfig | null;
  vocabSize: number;
  totalParameters: number;
  allocatedParameterCount: number;
  activeParametersPerToken: number;
  paramMultiplierVsFrontier256: number;
  contextMultiplierVsFrontier256: number;
  sparsityActiveRatioPct: number;
  step: number;
  tokensTrained: number;
  lastLoss: number | null;
  lastAuxLoss: number | null;
  lastRouterEntropy: number | null;
  lastOrthoError: number | null;
  weightMemoryMb: number;
  optimizerMemoryMb: number;
  processRssMb: number;
  availablePresets: Array<{
    id: MoePresetId;
    label: string;
    totalParams: number;
    activeParams: number;
    maxSeqLen: number;
    paramMultiplierVsFrontier: number;
    contextMultiplierVsFrontier: number;
  }>;
}

let activeMoe: MoeModelRuntime | null = null;

function silu(x: number): number {
  if (x >= 0) return x / (1 + Math.exp(-x));
  const e = Math.exp(x);
  return (x * e) / (1 + e);
}
function sigmoid(x: number): number {
  if (x >= 0) return 1 / (1 + Math.exp(-x));
  const e = Math.exp(x);
  return e / (1 + e);
}

function makeAdafactorState(rows: number, cols: number): AdafactorMatrixState {
  const rowV = new Float64Array(rows);
  const colV = new Float64Array(cols);
  return { rowV, colV, step: 0 };
}

function countAllocatedMoeParameters(moe: MoeModelRuntime): number {
  let count = moe.tokenEmb.length + moe.rmsFGamma.length + moe.lmHeadW.length + moe.lmHeadB.length;
  for (const layer of moe.layers) {
    count += layer.rms1Gamma.length + layer.rms2Gamma.length +
      layer.wq.length + layer.wk.length + layer.wv.length + layer.wo.length + layer.wRouter.length +
      layer.shared.wGate.length + layer.shared.wUp.length + layer.shared.wDown.length;
    for (const expert of layer.experts) {
      count += expert.wGate.length + expert.wUp.length + expert.wDown.length;
    }
  }
  return count;
}

export function estimateMoeParameters(cfg: MoeConfig, vocabSize = 118): { total: number; activePerToken: number } {
  const D = cfg.dModel;
  const kvDim = cfg.nKvHeads * cfg.headDim;
  const attn = D * D + D * kvDim * 2 + D * D;
  const normRouter = 2 * D + D * cfg.nExperts;
  const shared = 3 * D * cfg.dFFShared;
  const oneExpert = 3 * D * cfg.dFFExpert;
  const perLayerTotal = attn + normRouter + shared + cfg.nExperts * oneExpert;
  const perLayerActive = attn + normRouter + shared + cfg.topK * oneExpert;
  const headEmb = vocabSize * D * 2 + D + vocabSize;
  return {
    total: cfg.nLayers * perLayerTotal + headEmb,
    activePerToken: cfg.nLayers * perLayerActive + headEmb,
  };
}

function fillRandomNormal32(arr: Float32Array, scale: number, seedBox: { s: number }): void {
  for (let i = 0; i < arr.length; i += 2) {
    seedBox.s = (seedBox.s * 1664525 + 1013904223) >>> 0;
    const u1 = Math.max(1e-7, seedBox.s / 4294967296);
    seedBox.s = (seedBox.s * 1664525 + 1013904223) >>> 0;
    const u2 = seedBox.s / 4294967296;
    const r = Math.sqrt(-2 * Math.log(u1)) * scale;
    const theta = 2 * Math.PI * u2;
    arr[i] = r * Math.cos(theta);
    if (i + 1 < arr.length) arr[i + 1] = r * Math.sin(theta);
  }
}

export function releaseActiveMoeModel(): boolean {
  const had = activeMoe !== null;
  activeMoe = null;
  return had;
}

export function initMoeModel(presetId: MoePresetId = 'moe-205m-45x'): MoeStatusSnapshot {
  const cfg = MOE_PRESETS[presetId];
  const db = ensureDb();
  let bpe: BpeModel;
  try {
    bpe = loadEngine(db).bpe;
  } catch {
    bpe = trainBpeTokenizer(DEFAULT_CORPUS, 64);
  }
  const V = bpe.vocab.length;
  const D = cfg.dModel;
  const kvDim = cfg.nKvHeads * cfg.headDim;
  const seedBox = { s: 20261223 };
  const residScale = 1 / Math.sqrt(2 * cfg.nLayers);

  // Önce varsa eski ağır MoE modelini serbest bırak
  activeMoe = null;

  const tokenEmb = new Float32Array(V * D);
  fillRandomNormal32(tokenEmb, 0.02, seedBox);
  const rmsFGamma = new Float32Array(D);
  rmsFGamma.fill(1);
  const lmHeadW = new Float32Array(D * V);
  fillRandomNormal32(lmHeadW, 1 / Math.sqrt(D), seedBox);
  const lmHeadB = new Float32Array(V);

  const layers: MoeLayerWeights[] = [];
  const adafactorLayers: MoeAdafactorLayerState[] = [];

  for (let l = 0; l < cfg.nLayers; l++) {
    const rms1Gamma = new Float32Array(D);
    const rms2Gamma = new Float32Array(D);
    rms1Gamma.fill(1);
    rms2Gamma.fill(1);

    const wq = new Float32Array(D * D);
    const wk = new Float32Array(D * kvDim);
    const wv = new Float32Array(D * kvDim);
    const wo = new Float32Array(D * D);
    const wRouter = new Float32Array(D * cfg.nExperts);

    fillRandomNormal32(wq, 1 / Math.sqrt(D), seedBox);
    fillRandomNormal32(wk, 1 / Math.sqrt(D), seedBox);
    fillRandomNormal32(wv, 1 / Math.sqrt(D), seedBox);
    fillRandomNormal32(wo, (1 / Math.sqrt(D)) * residScale, seedBox);
    fillRandomNormal32(wRouter, 0.02, seedBox);

    const mkExpert = (): MoeExpertWeights => {
      const wGate = new Float32Array(D * cfg.dFFExpert);
      const wUp = new Float32Array(D * cfg.dFFExpert);
      const wDown = new Float32Array(cfg.dFFExpert * D);
      fillRandomNormal32(wGate, 1 / Math.sqrt(D), seedBox);
      fillRandomNormal32(wUp, 1 / Math.sqrt(D), seedBox);
      fillRandomNormal32(wDown, (1 / Math.sqrt(cfg.dFFExpert)) * residScale, seedBox);
      return { wGate, wUp, wDown };
    };

    const sharedWGate = new Float32Array(D * cfg.dFFShared);
    const sharedWUp = new Float32Array(D * cfg.dFFShared);
    const sharedWDown = new Float32Array(cfg.dFFShared * D);
    fillRandomNormal32(sharedWGate, 1 / Math.sqrt(D), seedBox);
    fillRandomNormal32(sharedWUp, 1 / Math.sqrt(D), seedBox);
    fillRandomNormal32(sharedWDown, (1 / Math.sqrt(cfg.dFFShared)) * residScale, seedBox);

    const experts: MoeExpertWeights[] = [];
    const expStates: Array<{ gate: AdafactorMatrixState; up: AdafactorMatrixState; down: AdafactorMatrixState }> = [];
    for (let e = 0; e < cfg.nExperts; e++) {
      experts.push(mkExpert());
      expStates.push({
        gate: makeAdafactorState(D, cfg.dFFExpert),
        up: makeAdafactorState(D, cfg.dFFExpert),
        down: makeAdafactorState(cfg.dFFExpert, D),
      });
    }

    layers.push({
      rms1Gamma,
      wq,
      wk,
      wv,
      wo,
      rms2Gamma,
      wRouter,
      shared: { wGate: sharedWGate, wUp: sharedWUp, wDown: sharedWDown },
      experts,
    });

    adafactorLayers.push({
      wq: makeAdafactorState(D, D),
      wk: makeAdafactorState(D, kvDim),
      wv: makeAdafactorState(D, kvDim),
      wo: makeAdafactorState(D, D),
      wRouter: makeAdafactorState(D, cfg.nExperts),
      sharedGate: makeAdafactorState(D, cfg.dFFShared),
      sharedUp: makeAdafactorState(D, cfg.dFFShared),
      sharedDown: makeAdafactorState(cfg.dFFShared, D),
      experts: expStates,
    });
  }

  const counts = estimateMoeParameters(cfg, V);
  activeMoe = {
    cfg,
    bpe,
    vocabSize: V,
    totalParameters: counts.total,
    activeParametersPerToken: counts.activePerToken,
    tokenEmb,
    rmsFGamma,
    lmHeadW,
    lmHeadB,
    layers,
    adafactor: {
      tokenEmb: makeAdafactorState(V, D),
      lmHeadW: makeAdafactorState(D, V),
      layers: adafactorLayers,
    },
    step: 0,
    tokensTrained: 0,
    lastLoss: null,
    lastAuxLoss: null,
    lastRouterEntropy: null,
    lastOrthoError: null,
    createdAt: new Date().toISOString(),
  };

  const allocatedParameterCount = countAllocatedMoeParameters(activeMoe);
  if (allocatedParameterCount !== activeMoe.totalParameters) {
    activeMoe = null;
    throw new Error(`MoE parameter estimate mismatch: estimated ${counts.total}, allocated ${allocatedParameterCount}.`);
  }

  return getMoeStatus();
}

export function getMoeStatus(): MoeStatusSnapshot {
  const frontierBaseParams = 4_522_360;
  const frontierBaseCtx = 256;

  const availablePresets = (Object.values(MOE_PRESETS) as MoeConfig[]).map((c) => {
    const est = estimateMoeParameters(c, activeMoe?.vocabSize ?? 118);
    return {
      id: c.presetId,
      label:
        c.presetId === 'moe-205m-45x'
          ? '45×+ Sparse MoE (211M+ · 11.520 ctx · 38 Uzman)'
          : 'Kompakt Sparse MoE (59M+ · 4096 ctx · 36 Uzman)',
      totalParams: est.total,
      activeParams: est.activePerToken,
      maxSeqLen: c.maxSeqLen,
      paramMultiplierVsFrontier: Number((est.total / frontierBaseParams).toFixed(2)),
      contextMultiplierVsFrontier: Number((c.maxSeqLen / frontierBaseCtx).toFixed(2)),
    };
  });

  const rssMb = Number((process.memoryUsage().rss / 1048576).toFixed(1));
  if (!activeMoe) {
    return {
      initialized: false,
      cfg: null,
      vocabSize: 0,
      totalParameters: 0,
      allocatedParameterCount: 0,
      activeParametersPerToken: 0,
      paramMultiplierVsFrontier256: 0,
      contextMultiplierVsFrontier256: 0,
      sparsityActiveRatioPct: 0,
      step: 0,
      tokensTrained: 0,
      lastLoss: null,
      lastAuxLoss: null,
      lastRouterEntropy: null,
      lastOrthoError: null,
      weightMemoryMb: 0,
      optimizerMemoryMb: 0,
      processRssMb: rssMb,
      availablePresets,
    };
  }

  const m = activeMoe;
  const allocatedParameterCount = countAllocatedMoeParameters(m);
  const weightBytes = allocatedParameterCount * Float32Array.BYTES_PER_ELEMENT;
  let optBytes = (m.adafactor.tokenEmb.rowV.byteLength + m.adafactor.tokenEmb.colV.byteLength) +
    (m.adafactor.lmHeadW.rowV.byteLength + m.adafactor.lmHeadW.colV.byteLength);
  for (const l of m.adafactor.layers) {
    const mats = [l.wq, l.wk, l.wv, l.wo, l.wRouter, l.sharedGate, l.sharedUp, l.sharedDown];
    for (const s of mats) optBytes += s.rowV.byteLength + s.colV.byteLength;
    for (const e of l.experts) {
      optBytes += e.gate.rowV.byteLength + e.gate.colV.byteLength;
      optBytes += e.up.rowV.byteLength + e.up.colV.byteLength;
      optBytes += e.down.rowV.byteLength + e.down.colV.byteLength;
    }
  }

  return {
    initialized: true,
    cfg: m.cfg,
    vocabSize: m.vocabSize,
    totalParameters: m.totalParameters,
    allocatedParameterCount,
    activeParametersPerToken: m.activeParametersPerToken,
    paramMultiplierVsFrontier256: Number((m.totalParameters / frontierBaseParams).toFixed(2)),
    contextMultiplierVsFrontier256: Number((m.cfg.maxSeqLen / frontierBaseCtx).toFixed(2)),
    sparsityActiveRatioPct: Number(((m.activeParametersPerToken / Math.max(1, m.totalParameters)) * 100).toFixed(1)),
    step: m.step,
    tokensTrained: m.tokensTrained,
    lastLoss: m.lastLoss,
    lastAuxLoss: m.lastAuxLoss,
    lastRouterEntropy: m.lastRouterEntropy,
    lastOrthoError: m.lastOrthoError,
    weightMemoryMb: Number((weightBytes / 1048576).toFixed(2)),
    optimizerMemoryMb: Number((optBytes / 1048576).toFixed(2)),
    processRssMb: rssMb,
    availablePresets,
  };
}

function moeRmsNormForward(
  x: Float64Array,
  gamma: Float32Array,
  T: number,
  D: number,
  eps: number
): { out: Float64Array; normX: Float64Array; invRms: Float64Array } {
  const out = new Float64Array(T * D);
  const normX = new Float64Array(T * D);
  const invRms = new Float64Array(T);
  for (let t = 0; t < T; t++) {
    const off = t * D;
    let sq = 0;
    for (let d = 0; d < D; d++) {
      const v = x[off + d];
      sq += v * v;
    }
    const inv = 1 / Math.sqrt(sq / D + eps);
    invRms[t] = inv;
    for (let d = 0; d < D; d++) {
      const nx = x[off + d] * inv;
      normX[off + d] = nx;
      out[off + d] = nx * gamma[d];
    }
  }
  return { out, normX, invRms };
}

function moeRmsNormBackward(
  dOut: Float64Array,
  normX: Float64Array,
  invRms: Float64Array,
  gamma: Float32Array,
  dGamma: Float64Array,
  T: number,
  D: number
): Float64Array {
  const dX = new Float64Array(T * D);
  for (let t = 0; t < T; t++) {
    const off = t * D;
    const inv = invRms[t];
    let dot = 0;
    for (let d = 0; d < D; d++) {
      const nx = normX[off + d];
      const go = dOut[off + d];
      dGamma[d] += go * nx;
      dot += go * gamma[d] * nx;
    }
    const meanDot = dot / D;
    for (let d = 0; d < D; d++) {
      dX[off + d] = inv * (dOut[off + d] * gamma[d] - normX[off + d] * meanDot);
    }
  }
  return dX;
}

function moeApplyRopeInPlace(
  vec: Float64Array,
  T: number,
  nHeads: number,
  headDim: number,
  ropeBase: number,
  invert = false
): void {
  const totalDim = nHeads * headDim;
  const half = headDim >> 1;
  const sign = invert ? -1 : 1;
  for (let t = 0; t < T; t++) {
    for (let h = 0; h < nHeads; h++) {
      const base = t * totalDim + h * headDim;
      for (let i = 0; i < half; i++) {
        const theta = t * Math.pow(ropeBase, (-2 * i) / headDim);
        const c = Math.cos(theta);
        const s = sign * Math.sin(theta);
        const x0 = vec[base + 2 * i];
        const x1 = vec[base + 2 * i + 1];
        vec[base + 2 * i] = x0 * c - x1 * s;
        vec[base + 2 * i + 1] = x0 * s + x1 * c;
      }
    }
  }
}

function matMul32(x: Float64Array, w: Float32Array, rows: number, inDim: number, outDim: number): Float64Array {
  const out = new Float64Array(rows * outDim);
  for (let r = 0; r < rows; r++) {
    const xBase = r * inDim;
    const oBase = r * outDim;
    for (let i = 0; i < inDim; i++) {
      const xv = x[xBase + i];
      if (xv === 0) continue;
      const wBase = i * outDim;
      for (let j = 0; j < outDim; j++) {
        out[oBase + j] += xv * w[wBase + j];
      }
    }
  }
  return out;
}

function matMul32BackwardAccum(
  dOut: Float64Array,
  x: Float64Array,
  w: Float32Array,
  dX: Float64Array,
  dW: Float64Array | Float32Array,
  rows: number,
  inDim: number,
  outDim: number
): void {
  for (let r = 0; r < rows; r++) {
    const xBase = r * inDim;
    const oBase = r * outDim;
    for (let i = 0; i < inDim; i++) {
      const xv = x[xBase + i];
      const wBase = i * outDim;
      let accDx = 0;
      for (let j = 0; j < outDim; j++) {
        const g = dOut[oBase + j];
        accDx += g * w[wBase + j];
        dW[wBase + j] += xv * g;
      }
      dX[xBase + i] += accDx;
    }
  }
}

interface MoeLayerCache {
  xIn: Float64Array;
  norm1X: Float64Array;
  invRms1: Float64Array;
  rms1Out: Float64Array;
  qRope: Float64Array;
  kRope: Float64Array;
  vRaw: Float64Array;
  attnOut: Float64Array;
  attnLse: Float64Array;
  xMid: Float64Array;
  norm2X: Float64Array;
  invRms2: Float64Array;
  rms2Out: Float64Array;
  routerProbs: Float64Array; // [T * E]
  expertFrac: Float64Array;  // [E]
  topIdx: Int32Array;        // [T * topK]
  topWeights: Float64Array;  // [T * topK]
  sharedGatePre: Float64Array;
  sharedUpVal: Float64Array;
  sharedAct: Float64Array;
  expertTokenRecords: Array<Array<{
    expertIdx: number;
    weight: number;
    gatePre: Float64Array;
    upVal: Float64Array;
    act: Float64Array;
  }>>;
}

function swigluTokenForward(
  xRow: Float64Array,
  exp: MoeExpertWeights,
  D: number,
  H: number
): { out: Float64Array; gatePre: Float64Array; upVal: Float64Array; act: Float64Array } {
  const gatePre = new Float64Array(H);
  const upVal = new Float64Array(H);
  const act = new Float64Array(H);
  for (let i = 0; i < D; i++) {
    const xv = xRow[i];
    const base = i * H;
    for (let h = 0; h < H; h++) {
      gatePre[h] += xv * exp.wGate[base + h];
      upVal[h] += xv * exp.wUp[base + h];
    }
  }
  for (let h = 0; h < H; h++) {
    act[h] = silu(gatePre[h]) * upVal[h];
  }
  const out = new Float64Array(D);
  for (let h = 0; h < H; h++) {
    const av = act[h];
    const base = h * D;
    for (let d = 0; d < D; d++) {
      out[d] += av * exp.wDown[base + d];
    }
  }
  return { out, gatePre, upVal, act };
}

function runMoeSequenceForwardAndBackward(
  moe: MoeModelRuntime,
  ids: number[],
  lr: number,
  weightDecay: number,
  useMuon: boolean
): { ceLoss: number; auxLoss: number; routerEntropy: number; activeTokens: number; orthoErr: number | null } {
  const cfg = moe.cfg;
  const D = cfg.dModel;
  const V = moe.vocabSize;
  const kvDim = cfg.nKvHeads * cfg.headDim;
  const T = Math.min(cfg.maxSeqLen, ids.length);
  const seq = ids.slice(0, T);

  // Forward pass across all MoE layers
  let curX = new Float64Array(T * D);
  for (let t = 0; t < T; t++) {
    const eBase = seq[t] * D;
    const xBase = t * D;
    for (let d = 0; d < D; d++) curX[xBase + d] = moe.tokenEmb[eBase + d];
  }

  const layerCaches: MoeLayerCache[] = [];
  let totalAuxLoss = 0;
  let totalEntropy = 0;

  for (let l = 0; l < cfg.nLayers; l++) {
    const lw = moe.layers[l];
    const xIn = new Float64Array(curX);
    const n1 = moeRmsNormForward(xIn, lw.rms1Gamma, T, D, cfg.normEps);

    const q = matMul32(n1.out, lw.wq, T, D, D);
    const k = matMul32(n1.out, lw.wk, T, D, kvDim);
    const vRaw = matMul32(n1.out, lw.wv, T, D, kvDim);
    moeApplyRopeInPlace(q, T, cfg.nHeads, cfg.headDim, cfg.ropeBase, false);
    moeApplyRopeInPlace(k, T, cfg.nKvHeads, cfg.headDim, cfg.ropeBase, false);

    // FlashAttention-2 O(T) Bellekli Dikkat
    const fa = flashAttentionForward(q, k, vRaw, {
      seqLen: T,
      nHeads: cfg.nHeads,
      nKvHeads: cfg.nKvHeads,
      headDim: cfg.headDim,
    });
    const attnProj = matMul32(fa.out, lw.wo, T, D, D);
    const xMid = new Float64Array(T * D);
    for (let i = 0; i < xMid.length; i++) xMid[i] = xIn[i] + attnProj[i];

    const n2 = moeRmsNormForward(xMid, lw.rms2Gamma, T, D, cfg.normEps);

    // Router: softmax(rms2Out @ wRouter) -> Top-k
    const routerLogits = matMul32(n2.out, lw.wRouter, T, D, cfg.nExperts);
    const routerProbs = new Float64Array(T * cfg.nExperts);
    const topIdx = new Int32Array(T * cfg.topK);
    const topWeights = new Float64Array(T * cfg.topK);
    const expertFrac = new Float64Array(cfg.nExperts);
    const expertProbMean = new Float64Array(cfg.nExperts);

    for (let t = 0; t < T; t++) {
      const base = t * cfg.nExperts;
      let mx = -Infinity;
      for (let e = 0; e < cfg.nExperts; e++) if (routerLogits[base + e] > mx) mx = routerLogits[base + e];
      let sumP = 0;
      for (let e = 0; e < cfg.nExperts; e++) {
        const p = Math.exp(routerLogits[base + e] - mx);
        routerProbs[base + e] = p;
        sumP += p;
      }
      for (let e = 0; e < cfg.nExperts; e++) {
        const p = routerProbs[base + e] / sumP;
        routerProbs[base + e] = p;
        expertProbMean[e] += p / T;
        if (p > 1e-12) totalEntropy -= (p * Math.log(p)) / (T * cfg.nLayers);
      }

      // Top-k seçimi (k = 2)
      const ranked = Array.from({ length: cfg.nExperts }, (_, e) => ({ e, p: routerProbs[base + e] }));
      ranked.sort((a, b) => b.p - a.p);
      let topSum = 0;
      for (let kIdx = 0; kIdx < cfg.topK; kIdx++) topSum += ranked[kIdx].p;
      for (let kIdx = 0; kIdx < cfg.topK; kIdx++) {
        const eId = ranked[kIdx].e;
        topIdx[t * cfg.topK + kIdx] = eId;
        topWeights[t * cfg.topK + kIdx] = ranked[kIdx].p / Math.max(1e-12, topSum);
        expertFrac[eId] += 1 / (T * cfg.topK);
      }
    }

    // Switch / DeepSeek Aux Loss: alpha * E * sum(f_e * P_e)
    let layerAux = 0;
    for (let e = 0; e < cfg.nExperts; e++) layerAux += expertFrac[e] * expertProbMean[e];
    totalAuxLoss += cfg.auxLossCoef * cfg.nExperts * layerAux;

    // Shared Expert SwiGLU (tüm tokenlarda aktif)
    const sharedGatePre = matMul32(n2.out, lw.shared.wGate, T, D, cfg.dFFShared);
    const sharedUpVal = matMul32(n2.out, lw.shared.wUp, T, D, cfg.dFFShared);
    const sharedAct = new Float64Array(T * cfg.dFFShared);
    for (let i = 0; i < sharedAct.length; i++) sharedAct[i] = silu(sharedGatePre[i]) * sharedUpVal[i];
    const sharedOut = matMul32(sharedAct, lw.shared.wDown, T, cfg.dFFShared, D);

    // Routed Experts (yalnızca Top-k seçilenler çalışır)
    const nextX = new Float64Array(T * D);
    const expertTokenRecords: MoeLayerCache['expertTokenRecords'] = [];
    for (let t = 0; t < T; t++) {
      const xTok = n2.out.subarray(t * D, (t + 1) * D);
      const recs: MoeLayerCache['expertTokenRecords'][number] = [];
      const baseD = t * D;
      for (let d = 0; d < D; d++) nextX[baseD + d] = xMid[baseD + d] + sharedOut[baseD + d];

      for (let kIdx = 0; kIdx < cfg.topK; kIdx++) {
        const eId = topIdx[t * cfg.topK + kIdx];
        const wGateScalar = topWeights[t * cfg.topK + kIdx];
        const eOut = swigluTokenForward(xTok, lw.experts[eId], D, cfg.dFFExpert);
        for (let d = 0; d < D; d++) nextX[baseD + d] += wGateScalar * eOut.out[d];
        recs.push({
          expertIdx: eId,
          weight: wGateScalar,
          gatePre: eOut.gatePre,
          upVal: eOut.upVal,
          act: eOut.act,
        });
      }
      expertTokenRecords.push(recs);
    }

    layerCaches.push({
      xIn,
      norm1X: n1.normX,
      invRms1: n1.invRms,
      rms1Out: n1.out,
      qRope: q,
      kRope: k,
      vRaw,
      attnOut: fa.out,
      attnLse: fa.logSumExp,
      xMid,
      norm2X: n2.normX,
      invRms2: n2.invRms,
      rms2Out: n2.out,
      routerProbs,
      expertFrac,
      topIdx,
      topWeights,
      sharedGatePre,
      sharedUpVal,
      sharedAct,
      expertTokenRecords,
    });
    curX = nextX;
  }

  // Son RMSNorm + LM Head + Cross-Entropy Loss
  const nf = moeRmsNormForward(curX, moe.rmsFGamma, T, D, cfg.normEps);
  const logits = matMul32(nf.out, moe.lmHeadW, T, D, V);
  for (let t = 0; t < T; t++) {
    for (let v = 0; v < V; v++) logits[t * V + v] += moe.lmHeadB[v];
  }

  const dLogits = new Float64Array(T * V);
  let ceLoss = 0;
  let activePos = 0;
  for (let t = 0; t < T - 1; t++) {
    const target = seq[t + 1];
    if (target === PAD_ID) continue;
    activePos += 1;
  }
  const invPos = 1 / Math.max(1, activePos);
  for (let t = 0; t < T - 1; t++) {
    const target = seq[t + 1];
    if (target === PAD_ID) continue;
    const off = t * V;
    let mx = -Infinity;
    for (let v = 0; v < V; v++) if (logits[off + v] > mx) mx = logits[off + v];
    let sum = 0;
    for (let v = 0; v < V; v++) {
      const e = Math.exp(logits[off + v] - mx);
      dLogits[off + v] = e;
      sum += e;
    }
    for (let v = 0; v < V; v++) {
      const p = dLogits[off + v] / sum;
      dLogits[off + v] = (p - (v === target ? 1 : 0)) * invPos;
      if (v === target) ceLoss += -Math.log(Math.max(1e-12, p)) * invPos;
    }
  }

  // Seyrek Gradyanları Hesapla ve Adım-Adım Adafactor / Muon ile Uygula
  const dLmHeadW = new Float64Array(D * V);
  const dLmHeadB = new Float64Array(V);
  const dNfOut = new Float64Array(T * D);
  for (let t = 0; t < T; t++) {
    for (let v = 0; v < V; v++) dLmHeadB[v] += dLogits[t * V + v];
  }
  matMul32BackwardAccum(dLogits, nf.out, moe.lmHeadW, dNfOut, dLmHeadW, T, D, V);
  const dRmsFGamma = new Float64Array(D);
  let dX = moeRmsNormBackward(dNfOut, nf.normX, nf.invRms, moe.rmsFGamma, dRmsFGamma, T, D);

  // LM Head ve TokenEmb (en sonda güncellenecek) gradyanları hazır
  const dTokenEmb = new Float64Array(V * D);
  let lastOrthoErr: number | null = null;

  for (let l = cfg.nLayers - 1; l >= 0; l--) {
    const lw = moe.layers[l];
    const aSt = moe.adafactor.layers[l];
    const lc = layerCaches[l];

    const dXMid = new Float64Array(dX);
    const dSharedOut = new Float64Array(dX);
    const dN2Out = new Float64Array(T * D);

    // 1. Shared Expert Backward
    const dShWDown = new Float64Array(cfg.dFFShared * D);
    const dShAct = new Float64Array(T * cfg.dFFShared);
    matMul32BackwardAccum(dSharedOut, lc.sharedAct, lw.shared.wDown, dShAct, dShWDown, T, cfg.dFFShared, D);
    const dShGatePre = new Float64Array(T * cfg.dFFShared);
    const dShUpVal = new Float64Array(T * cfg.dFFShared);
    for (let i = 0; i < dShAct.length; i++) {
      const z = lc.sharedGatePre[i];
      const u = lc.sharedUpVal[i];
      const sig = sigmoid(z);
      const dSilu = sig * (1 + z * (1 - sig));
      dShGatePre[i] = dShAct[i] * u * dSilu;
      dShUpVal[i] = dShAct[i] * silu(z);
    }
    const dShWGate = new Float64Array(D * cfg.dFFShared);
    const dShWUp = new Float64Array(D * cfg.dFFShared);
    matMul32BackwardAccum(dShGatePre, lc.rms2Out, lw.shared.wGate, dN2Out, dShWGate, T, D, cfg.dFFShared);
    matMul32BackwardAccum(dShUpVal, lc.rms2Out, lw.shared.wUp, dN2Out, dShWUp, T, D, cfg.dFFShared);

    // 2. Sparse Routed Experts Backward (yalnızca dokunulan uzmanlar için Float64 gradyan ayır!)
    const touchedGrads = new Map<number, { dGate: Float64Array; dUp: Float64Array; dDown: Float64Array }>();
    const getExpGrad = (eId: number) => {
      let g = touchedGrads.get(eId);
      if (!g) {
        g = {
          dGate: new Float64Array(D * cfg.dFFExpert),
          dUp: new Float64Array(D * cfg.dFFExpert),
          dDown: new Float64Array(cfg.dFFExpert * D),
        };
        touchedGrads.set(eId, g);
      }
      return g;
    };

    const dRouterWeights = new Float64Array(D * cfg.nExperts);
    const dTopWeights = new Float64Array(T * cfg.topK);

    for (let t = 0; t < T; t++) {
      const dOutTok = dX.subarray(t * D, (t + 1) * D);
      const xTok = lc.rms2Out.subarray(t * D, (t + 1) * D);
      const recs = lc.expertTokenRecords[t];
      for (let kIdx = 0; kIdx < recs.length; kIdx++) {
        const rec = recs[kIdx];
        const ew = lw.experts[rec.expertIdx];
        const eg = getExpGrad(rec.expertIdx);
        const H = cfg.dFFExpert;

        // d_topWeight = sum_d dOut_d * eOut_d ; d_eOut_d = w * dOut_d
        let dScalar = 0;
        const dAct = new Float64Array(H);
        for (let h = 0; h < H; h++) {
          let eRowDot = 0;
          const downBase = h * D;
          for (let d = 0; d < D; d++) {
            const dOd = dOutTok[d];
            const wd = ew.wDown[downBase + d];
            eRowDot += dOd * wd;
            eg.dDown[downBase + d] += rec.act[h] * rec.weight * dOd;
          }
          dAct[h] = rec.weight * eRowDot;
          dScalar += rec.act[h] * eRowDot;
        }
        dTopWeights[t * cfg.topK + kIdx] = dScalar;

        for (let h = 0; h < H; h++) {
          const z = rec.gatePre[h];
          const u = rec.upVal[h];
          const sig = sigmoid(z);
          const dSilu = sig * (1 + z * (1 - sig));
          const dG = dAct[h] * u * dSilu;
          const dU = dAct[h] * silu(z);
          for (let i = 0; i < D; i++) {
            const xv = xTok[i];
            const wBase = i * H;
            eg.dGate[wBase + h] += xv * dG;
            eg.dUp[wBase + h] += xv * dU;
            dN2Out[t * D + i] += dG * ew.wGate[wBase + h] + dU * ew.wUp[wBase + h];
          }
        }
      }

      // Router softmax + Load-Balancing Aux gradyanı
      const rProbs = lc.routerProbs.subarray(t * cfg.nExperts, (t + 1) * cfg.nExperts);
      const dRouterProbs = new Float64Array(cfg.nExperts);
      let topProbSum = 0;
      for (let kIdx = 0; kIdx < cfg.topK; kIdx++) topProbSum += rProbs[lc.topIdx[t * cfg.topK + kIdx]];
      let dotDTop = 0;
      for (let kIdx = 0; kIdx < cfg.topK; kIdx++) dotDTop += dTopWeights[t * cfg.topK + kIdx] * lc.topWeights[t * cfg.topK + kIdx];
      for (let kIdx = 0; kIdx < cfg.topK; kIdx++) {
        const eId = lc.topIdx[t * cfg.topK + kIdx];
        dRouterProbs[eId] += (dTopWeights[t * cfg.topK + kIdx] - dotDTop) / Math.max(1e-12, topProbSum);
      }
      // Aux grad: d(alpha * E * sum_e f_e P_e)/dP_{t,e} = (alpha * E * f_e) / T
      for (let e = 0; e < cfg.nExperts; e++) {
        dRouterProbs[e] += (cfg.auxLossCoef * cfg.nExperts * lc.expertFrac[e]) / T;
      }

      let rDot = 0;
      for (let e = 0; e < cfg.nExperts; e++) rDot += dRouterProbs[e] * rProbs[e];
      for (let e = 0; e < cfg.nExperts; e++) {
        const dLogit = rProbs[e] * (dRouterProbs[e] - rDot);
        for (let i = 0; i < D; i++) {
          dRouterWeights[i * cfg.nExperts + e] += xTok[i] * dLogit;
          dN2Out[t * D + i] += dLogit * lw.wRouter[i * cfg.nExperts + e];
        }
      }
    }

    const dRms2Gamma = new Float64Array(D);
    const dAttnPlusIn = moeRmsNormBackward(dN2Out, lc.norm2X, lc.invRms2, lw.rms2Gamma, dRms2Gamma, T, D);
    for (let i = 0; i < dAttnPlusIn.length; i++) dAttnPlusIn[i] += dXMid[i];

    // 3. Attention Backward via FlashAttention-2 O(T)
    const dWo = new Float64Array(D * D);
    const dAttnOut = new Float64Array(T * D);
    matMul32BackwardAccum(dAttnPlusIn, lc.attnOut, lw.wo, dAttnOut, dWo, T, D, D);

    const faBwd = flashAttentionBackward(lc.qRope, lc.kRope, lc.vRaw, lc.attnOut, lc.attnLse, dAttnOut, {
      seqLen: T,
      nHeads: cfg.nHeads,
      nKvHeads: cfg.nKvHeads,
      headDim: cfg.headDim,
    });
    moeApplyRopeInPlace(faBwd.dQ, T, cfg.nHeads, cfg.headDim, cfg.ropeBase, true);
    moeApplyRopeInPlace(faBwd.dK, T, cfg.nKvHeads, cfg.headDim, cfg.ropeBase, true);

    const dWq = new Float64Array(D * D);
    const dWk = new Float64Array(D * kvDim);
    const dWv = new Float64Array(D * kvDim);
    const dN1Out = new Float64Array(T * D);
    matMul32BackwardAccum(faBwd.dQ, lc.rms1Out, lw.wq, dN1Out, dWq, T, D, D);
    matMul32BackwardAccum(faBwd.dK, lc.rms1Out, lw.wk, dN1Out, dWk, T, D, kvDim);
    matMul32BackwardAccum(faBwd.dV, lc.rms1Out, lw.wv, dN1Out, dWv, T, D, kvDim);

    const dRms1Gamma = new Float64Array(D);
    const dLayerIn = moeRmsNormBackward(dN1Out, lc.norm1X, lc.invRms1, lw.rms1Gamma, dRms1Gamma, T, D);
    for (let i = 0; i < dLayerIn.length; i++) dLayerIn[i] += dAttnPlusIn[i];

    // Katman ağırlıklarını hemen Adafactor (+ son katmanda isteğe bağlı Muon) ile güncelle ve seyrek gradyanları serbest bırak
    const applyMuonLayer = useMuon && l === cfg.nLayers - 1;
    const wqRes = adafactorFactoredUpdate(lw.wq, dWq, D, D, aSt.wq, lr, 0.999, weightDecay, applyMuonLayer);
    if (wqRes.orthoError !== null) lastOrthoErr = wqRes.orthoError;
    adafactorFactoredUpdate(lw.wk, dWk, D, kvDim, aSt.wk, lr, 0.999, weightDecay, false);
    adafactorFactoredUpdate(lw.wv, dWv, D, kvDim, aSt.wv, lr, 0.999, weightDecay, false);
    adafactorFactoredUpdate(lw.wo, dWo, D, D, aSt.wo, lr, 0.999, weightDecay, applyMuonLayer);
    adafactorFactoredUpdate(lw.wRouter, dRouterWeights, D, cfg.nExperts, aSt.wRouter, lr, 0.999, weightDecay, false);

    adafactorFactoredUpdate(lw.shared.wGate, dShWGate, D, cfg.dFFShared, aSt.sharedGate, lr, 0.999, weightDecay, false);
    adafactorFactoredUpdate(lw.shared.wUp, dShWUp, D, cfg.dFFShared, aSt.sharedUp, lr, 0.999, weightDecay, false);
    adafactorFactoredUpdate(lw.shared.wDown, dShWDown, cfg.dFFShared, D, aSt.sharedDown, lr, 0.999, weightDecay, false);

    for (const [eId, eg] of touchedGrads.entries()) {
      const ew = lw.experts[eId];
      const es = aSt.experts[eId];
      adafactorFactoredUpdate(ew.wGate, eg.dGate, D, cfg.dFFExpert, es.gate, lr, 0.999, weightDecay, false);
      adafactorFactoredUpdate(ew.wUp, eg.dUp, D, cfg.dFFExpert, es.up, lr, 0.999, weightDecay, false);
      adafactorFactoredUpdate(ew.wDown, eg.dDown, cfg.dFFExpert, D, es.down, lr, 0.999, weightDecay, false);
    }
    for (let d = 0; d < D; d++) {
      lw.rms1Gamma[d] -= lr * 0.2 * dRms1Gamma[d];
      lw.rms2Gamma[d] -= lr * 0.2 * dRms2Gamma[d];
    }

    dX = dLayerIn;
  }

  // Embedding & LM Head güncelle
  for (let t = 0; t < T; t++) {
    const tid = seq[t];
    for (let d = 0; d < D; d++) dTokenEmb[tid * D + d] += dX[t * D + d];
  }
  adafactorFactoredUpdate(moe.lmHeadW, dLmHeadW, D, V, moe.adafactor.lmHeadW, lr, 0.999, weightDecay, false);
  adafactorFactoredUpdate(moe.tokenEmb, dTokenEmb, V, D, moe.adafactor.tokenEmb, lr, 0.999, weightDecay, false);
  for (let v = 0; v < V; v++) moe.lmHeadB[v] -= lr * dLmHeadB[v];
  for (let d = 0; d < D; d++) moe.rmsFGamma[d] -= lr * 0.2 * dRmsFGamma[d];

  moe.step += 1;
  moe.tokensTrained += activePos;
  return {
    ceLoss,
    auxLoss: totalAuxLoss,
    routerEntropy: totalEntropy,
    activeTokens: activePos,
    orthoErr: lastOrthoErr,
  };
}

function evaluateMoeLoss(moe: MoeModelRuntime, sequences: number[][]): number {
  const cfg = moe.cfg;
  const D = cfg.dModel;
  const V = moe.vocabSize;
  const kvDim = cfg.nKvHeads * cfg.headDim;
  let totalLoss = 0;
  let totalTok = 0;

  for (const rawSeq of sequences) {
    const T = Math.min(cfg.maxSeqLen, rawSeq.length);
    if (T < 2) continue;
    const seq = rawSeq.slice(0, T);
    let curX = new Float64Array(T * D);
    for (let t = 0; t < T; t++) {
      for (let d = 0; d < D; d++) curX[t * D + d] = moe.tokenEmb[seq[t] * D + d];
    }

    for (let l = 0; l < cfg.nLayers; l++) {
      const lw = moe.layers[l];
      const n1 = moeRmsNormForward(curX, lw.rms1Gamma, T, D, cfg.normEps);
      const q = matMul32(n1.out, lw.wq, T, D, D);
      const k = matMul32(n1.out, lw.wk, T, D, kvDim);
      const vRaw = matMul32(n1.out, lw.wv, T, D, kvDim);
      moeApplyRopeInPlace(q, T, cfg.nHeads, cfg.headDim, cfg.ropeBase, false);
      moeApplyRopeInPlace(k, T, cfg.nKvHeads, cfg.headDim, cfg.ropeBase, false);
      const fa = flashAttentionForward(q, k, vRaw, {
        seqLen: T,
        nHeads: cfg.nHeads,
        nKvHeads: cfg.nKvHeads,
        headDim: cfg.headDim,
      });
      const attnProj = matMul32(fa.out, lw.wo, T, D, D);
      const xMid = new Float64Array(T * D);
      for (let i = 0; i < xMid.length; i++) xMid[i] = curX[i] + attnProj[i];

      const n2 = moeRmsNormForward(xMid, lw.rms2Gamma, T, D, cfg.normEps);
      const rLogits = matMul32(n2.out, lw.wRouter, T, D, cfg.nExperts);
      const shG = matMul32(n2.out, lw.shared.wGate, T, D, cfg.dFFShared);
      const shU = matMul32(n2.out, lw.shared.wUp, T, D, cfg.dFFShared);
      const shA = new Float64Array(T * cfg.dFFShared);
      for (let i = 0; i < shA.length; i++) shA[i] = silu(shG[i]) * shU[i];
      const shOut = matMul32(shA, lw.shared.wDown, T, cfg.dFFShared, D);

      const nextX = new Float64Array(T * D);
      for (let t = 0; t < T; t++) {
        const base = t * cfg.nExperts;
        let mx = -Infinity;
        for (let e = 0; e < cfg.nExperts; e++) if (rLogits[base + e] > mx) mx = rLogits[base + e];
        const probs = new Float64Array(cfg.nExperts);
        let sum = 0;
        for (let e = 0; e < cfg.nExperts; e++) {
          const p = Math.exp(rLogits[base + e] - mx);
          probs[e] = p;
          sum += p;
        }
        const ranked = Array.from({ length: cfg.nExperts }, (_, e) => ({ e, p: probs[e] / sum }));
        ranked.sort((a, b) => b.p - a.p);
        let topSum = 0;
        for (let kIdx = 0; kIdx < cfg.topK; kIdx++) topSum += ranked[kIdx].p;

        const xTok = n2.out.subarray(t * D, (t + 1) * D);
        for (let d = 0; d < D; d++) nextX[t * D + d] = xMid[t * D + d] + shOut[t * D + d];
        for (let kIdx = 0; kIdx < cfg.topK; kIdx++) {
          const w = ranked[kIdx].p / Math.max(1e-12, topSum);
          const eOut = swigluTokenForward(xTok, lw.experts[ranked[kIdx].e], D, cfg.dFFExpert);
          for (let d = 0; d < D; d++) nextX[t * D + d] += w * eOut.out[d];
        }
      }
      curX = nextX;
    }

    const nf = moeRmsNormForward(curX, moe.rmsFGamma, T, D, cfg.normEps);
    const logits = matMul32(nf.out, moe.lmHeadW, T, D, V);
    for (let t = 0; t < T - 1; t++) {
      const target = seq[t + 1];
      if (target === PAD_ID) continue;
      const off = t * V;
      let mx = -Infinity;
      for (let v = 0; v < V; v++) {
        logits[off + v] += moe.lmHeadB[v];
        if (logits[off + v] > mx) mx = logits[off + v];
      }
      let sum = 0;
      for (let v = 0; v < V; v++) sum += Math.exp(logits[off + v] - mx);
      const p = Math.exp(logits[off + target] - mx) / sum;
      totalLoss += -Math.log(Math.max(1e-12, p));
      totalTok += 1;
    }
  }
  return Number((totalLoss / Math.max(1, totalTok)).toFixed(4));
}

export function runMoeTrainSteps(params: {
  presetId?: MoePresetId;
  steps?: number;
  lr?: number;
  useMuon?: boolean;
  usePackedShards?: boolean;
}): {
  stepsRun: number;
  optimizer: string;
  lossBefore: number;
  lossAfter: number;
  auxLossLast: number;
  routerEntropyLast: number;
  orthoErrorLast: number | null;
  tokensPerSec: number;
  durationMs: number;
  chinchilla: ChinchillaPlan;
  shardReport: PackedShardReport | null;
  status: MoeStatusSnapshot;
} {
  if (!activeMoe || (params.presetId && activeMoe.cfg.presetId !== params.presetId)) {
    initMoeModel(params.presetId ?? 'moe-205m-45x');
  }
  const moe = activeMoe!;
  const db = ensureDb();
  const st = loadEngine(db);
  const { trainSeqs } = encodeSplitsToWindows(db, st);

  let poolSeqs = trainSeqs.slice(0, 6);
  let shardReport: PackedShardReport | null = null;
  if (params.usePackedShards !== false && trainSeqs.length > 0) {
    shardReport = buildPackedTokenShards(trainSeqs.slice(0, 10), Math.min(64, moe.cfg.maxSeqLen), EOS_ID, 8);
    if (shardReport.shardFiles.length > 0) {
      const fromDisk = readPackedShardBlock(shardReport.shardDir, shardReport.shardFiles[0]);
      if (fromDisk.length > 0) poolSeqs = fromDisk.slice(0, 4);
    }
  }
  const steps = Math.max(1, Math.min(12, params.steps ?? 4));
  const peakLr = Math.max(1e-4, Math.min(0.05, params.lr ?? 0.002));
  const useMuon = params.useMuon !== false;
  const evalSeqs = poolSeqs.slice(0, Math.min(steps, Math.min(3, poolSeqs.length)));

  const lossBefore = evaluateMoeLoss(moe, evalSeqs);
  const t0 = performance.now();
  let lastAux = 0;
  let lastEnt = 0;
  let lastOrtho: number | null = null;
  let tokensProcessed = 0;

  for (let s = 0; s < steps; s++) {
    const seq = poolSeqs[s % poolSeqs.length];
    const effLr = steps <= 2 ? peakLr * 0.6 : computeWsdLr(s, steps, peakLr);
    const out = runMoeSequenceForwardAndBackward(moe, seq, effLr, 0.01, useMuon);
    lastAux = out.auxLoss;
    lastEnt = out.routerEntropy;
    if (out.orthoErr !== null) lastOrtho = out.orthoErr;
    tokensProcessed += out.activeTokens;
  }

  const lossAfter = evaluateMoeLoss(moe, evalSeqs);
  const durationMs = Math.max(1, Math.round(performance.now() - t0));
  const tokSec = Math.round((tokensProcessed / durationMs) * 1000);

  moe.lastLoss = lossAfter;
  moe.lastAuxLoss = Number(lastAux.toFixed(4));
  moe.lastRouterEntropy = Number(lastEnt.toFixed(4));
  moe.lastOrthoError = lastOrtho;

  return {
    stepsRun: steps,
    optimizer: useMuon ? 'Adafactor-Rank1 + Muon(Newton-Schulz-5)' : 'Adafactor-Rank1',
    lossBefore,
    lossAfter,
    auxLossLast: Number(lastAux.toFixed(4)),
    routerEntropyLast: Number(lastEnt.toFixed(4)),
    orthoErrorLast: lastOrtho,
    tokensPerSec: tokSec,
    durationMs,
    chinchilla: computeChinchillaPlan({
      totalParameters: moe.totalParameters,
      activeParameters: moe.activeParametersPerToken,
      observedCpuTokensPerSec: Math.max(10, tokSec),
    }),
    shardReport,
    status: getMoeStatus(),
  };
}

export function testMoeLongContextFlashPass(seqLen = 11520): {
  seqLen: number;
  contextMultiplierVs256: number;
  attentionWindowSize: number;
  dModel: number;
  nHeads: number;
  nKvHeads: number;
  tileCount: number;
  flashBytesAllocated: number;
  denseEquivalentBytes: number;
  memorySavedPct: number;
  durationMs: number;
  rssMb: number;
} {
  const T = Math.max(256, Math.min(11520, seqLen));
  const nHeads = activeMoe?.cfg.nHeads ?? 8;
  const nKvHeads = activeMoe?.cfg.nKvHeads ?? 2;
  const headDim = activeMoe?.cfg.headDim ?? 48;
  const D = nHeads * headDim;
  const kvDim = nKvHeads * headDim;

  const q = new Float64Array(T * D);
  const k = new Float64Array(T * kvDim);
  const v = new Float64Array(T * kvDim);
  // Deterministic non-zero data across the complete 11,520-token input, not just a prefix.
  for (let i = 0; i < q.length; i++) q[i] = (((i * 17) % 101) - 50) * 0.001;
  for (let i = 0; i < k.length; i++) {
    k[i] = (((i * 13) % 97) - 48) * 0.001;
    v[i] = (((i * 19) % 89) - 44) * 0.001;
  }

  const t0 = performance.now();
  // T=11520 için kayan pencere (windowSize=256) ile O(T * W) zaman + O(T) FlashAttention-2 bellek
  const res = flashAttentionForward(q, k, v, {
    seqLen: T,
    nHeads,
    nKvHeads,
    headDim,
    blockR: 32,
    blockC: 64,
    windowSize: 256,
  });
  const durationMs = Math.max(1, Math.round(performance.now() - t0));

  return {
    seqLen: T,
    contextMultiplierVs256: Number((T / 256).toFixed(2)),
    attentionWindowSize: 256,
    dModel: D,
    nHeads,
    nKvHeads,
    tileCount: res.tileCount,
    flashBytesAllocated: res.bytesAllocated,
    denseEquivalentBytes: res.denseEquivalentBytes,
    memorySavedPct: Number(
      (((res.denseEquivalentBytes - res.bytesAllocated) / Math.max(1, res.denseEquivalentBytes)) * 100).toFixed(3)
    ),
    durationMs,
    rssMb: Number((process.memoryUsage().rss / 1048576).toFixed(1)),
  };
}

// --- 3. Ring All-Reduce + ZeRO-2-style optimizer-state sharding & 3D GPU cluster planner ---

function buildSafeWorkerExecArgv(): string[] {
  const src = process.execArgv;
  const out: string[] = [];
  for (let i = 0; i < src.length; i++) {
    const arg = src[i];
    if (arg === '--import' || arg === '--loader' || arg === '--require' || arg === '-r') {
      if (i + 1 < src.length) {
        out.push(arg, src[i + 1]);
        i += 1;
      }
      continue;
    }
    if (
      arg.startsWith('--import=') ||
      arg.startsWith('--loader=') ||
      arg.startsWith('--require=') ||
      arg.startsWith('--experimental-strip-types')
    ) {
      out.push(arg);
    }
  }
  return out;
}

export interface RingZero2Result {
  stepsRun: number;
  workersUsed: number;
  ringRoundsPerStep: number;
  ringBytesSentTotal: number;
  naiveAllReduceBytesEquivalent: number;
  bandwidthSavingPct: number;
  zero2OptimizerBytesPerWorker: number;
  fullAdamOptimizerBytes: number;
  gradientScratchBytesPerWorker: number;
  optimizerMemorySavingPct: number;
  lossBefore: number;
  lossAfter: number;
  valLossAfter: number | null;
  ringCommMs: number;
  computeMs: number;
  durationMs: number;
  status: TransformerStatusSnapshot;
}

export async function runRingZero2DistributedTrain(params: {
  steps?: number;
  lr?: number;
  numWorkers?: number;
  microBatchSize?: number;
  gradientCheckpointing?: boolean;
}): Promise<RingZero2Result> {
  const db = ensureDb();
  const st = loadEngine(db);
  const { trainSeqs, valSeqs } = encodeSplitsToWindows(db, st);
  if (trainSeqs.length === 0) throw new Error('Ring All-Reduce için eğitim verisi boş.');

  const cpuCores = Math.max(1, os.cpus().length);
  const workersUsed = Math.max(2, Math.min(4, params.numWorkers ?? Math.max(2, cpuCores)));
  const numSteps = Math.max(1, Math.min(16, params.steps ?? 4));
  const lr = Math.max(1e-4, Math.min(0.1, params.lr ?? 0.002));
  const microBatch = Math.max(1, Math.min(trainSeqs.length, params.microBatchSize ?? 2));
  const useCkpt = Boolean(params.gradientCheckpointing);
  const vocabSize = st.bpe.vocab.length;

  const lossBefore = evaluateDatasetLoss(st.cfg, st.weights, trainSeqs, vocabSize).loss;
  let flatWeights = exportFlatWeights(st.weights);

  const workerUrl = new URL('./ringZeroWorker.ts', import.meta.url);
  const execArgv = buildSafeWorkerExecArgv();
  const workers: Worker[] = [];

  for (let i = 0; i < workersUsed; i++) {
    workers.push(new Worker(workerUrl, { execArgv }));
  }

  // MessageChannel halkası: worker i -> worker (i+1)%W
  const channels = Array.from({ length: workersUsed }, () => new MessageChannel());

  const t0 = performance.now();
  let totalRingBytes = 0;
  let totalComputeMs = 0;
  let totalRingCommMs = 0;
  let zero2OptBytesPerWorker = 0;

  try {
    await Promise.all(
      workers.map(
        (w, rank) =>
          new Promise<void>((resolve, reject) => {
            const onMsg = (msg: { type: string }) => {
              if (msg.type === 'ready') {
                w.off('message', onMsg);
                resolve();
              }
            };
            w.on('message', onMsg);
            w.once('error', reject);
            const nextPort = channels[rank].port1;
            const prevPort = channels[(rank - 1 + workersUsed) % workersUsed].port2;
            const initMsg: RingWorkerInitMessage = {
              type: 'init',
              rank,
              worldSize: workersUsed,
              nextPort,
              prevPort,
            };
            w.postMessage(initMsg, [nextPort, prevPort]);
          })
      )
    );

    for (let s = 0; s < numSteps; s++) {
      st.step += 1;
      const effLr = numSteps <= 2 ? lr * 0.5 : computeWsdLr(s, numSteps, lr);
      const jobId = s + 1;
      const stepRes = await Promise.all(
        workers.map((w, rank) => {
          const shard: number[][] = [];
          for (let b = 0; b < microBatch; b++) {
            shard.push(trainSeqs[((s * workersUsed + rank) * microBatch + b) % trainSeqs.length]);
          }
          const copyW = new Float64Array(flatWeights);
          return new Promise<RingWorkerStepResult>((resolve, reject) => {
            const onMsg = (m: RingWorkerStepResult) => {
              if (m.type === 'result' && m.jobId === jobId) {
                w.off('message', onMsg);
                if (m.error) reject(new Error(m.error));
                else resolve(m);
              }
            };
            w.on('message', onMsg);
            const stepMsg: RingWorkerStepMessage = {
              type: 'step',
              jobId,
              cfg: st.cfg,
              vocabSize,
              flatWeights: copyW,
              shardIds: shard,
              lr: effLr,
              weightDecay: 0.01,
              stepNum: st.step,
              gradientCheckpointing: useCkpt,
            };
            w.postMessage(stepMsg, [copyW.buffer]);
          });
        })
      );

      for (const r of stepRes) {
        totalRingBytes += r.ringBytesSent;
        st.totalTokensTrained += r.activeTokens;
      }
      totalComputeMs += stepRes.reduce((mx, r) => Math.max(mx, r.computeMs), 0);
      totalRingCommMs += stepRes.reduce((mx, r) => Math.max(mx, r.ringCommMs), 0);
      // Report the largest shard, not an arbitrary rank, as the conservative per-worker memory requirement.
      zero2OptBytesPerWorker = stepRes.reduce((maxBytes, result) => Math.max(maxBytes, result.zero2OptimizerBytes), 0);
      if (stepRes[0]?.updatedFlatWeights) {
        flatWeights = stepRes[0].updatedFlatWeights;
      }
    }
  } finally {
    await Promise.all(workers.map((w) => w.terminate().catch(() => 0)));
  }

  importFlatWeights(flatWeights, st.weights);
  const postTrain = evaluateDatasetLoss(st.cfg, st.weights, trainSeqs, vocabSize);
  const postVal = valSeqs.length > 0 ? evaluateDatasetLoss(st.cfg, st.weights, valSeqs, vocabSize) : null;
  st.currentLoss = postTrain.loss;
  st.lastValLoss = postVal ? postVal.loss : null;
  if (postVal && (st.bestValLoss === null || postVal.loss < st.bestValLoss)) {
    saveBestCheckpoint(db, st, postVal.loss);
  }
  saveCheckpoint(db, st);

  const paramBytes = flatWeights.byteLength;
  const fullAdamOptBytes = paramBytes * 2; // m + v
  // Naive all-to-all baseline: each worker sends one full gradient vector to each other worker.
  // Ring aggregate sent traffic is 2 * (W - 1) * P; all-to-all is W * (W - 1) * P.
  const naiveEquivBytes = numSteps * workersUsed * (workersUsed - 1) * paramBytes;
  const bwSavingPct =
    naiveEquivBytes > 0
      ? Number(Math.max(0, ((naiveEquivBytes - totalRingBytes) / naiveEquivBytes) * 100).toFixed(1))
      : 0;
  const optSavingPct =
    fullAdamOptBytes > 0
      ? Number((((fullAdamOptBytes - zero2OptBytesPerWorker) / fullAdamOptBytes) * 100).toFixed(1))
      : 0;

  return {
    stepsRun: numSteps,
    workersUsed,
    ringRoundsPerStep: 2 * (workersUsed - 1),
    ringBytesSentTotal: totalRingBytes,
    naiveAllReduceBytesEquivalent: naiveEquivBytes,
    bandwidthSavingPct: bwSavingPct,
    zero2OptimizerBytesPerWorker: zero2OptBytesPerWorker,
    fullAdamOptimizerBytes: fullAdamOptBytes,
    gradientScratchBytesPerWorker: paramBytes * 2, // full structured grads + flat ring buffer per worker
    optimizerMemorySavingPct: optSavingPct,
    lossBefore,
    lossAfter: postTrain.loss,
    valLossAfter: st.lastValLoss,
    ringCommMs: Number(totalRingCommMs.toFixed(2)),
    computeMs: Math.round(totalComputeMs),
    durationMs: Math.max(1, Math.round(performance.now() - t0)),
    status: getTransformerStatus(),
  };
}

export function analyzeClusterAndGenerateScript(params: {
  numGpus?: number;
  gpuVramGb?: number;
  tp?: number;
  pp?: number;
  zeroStage?: 1 | 2 | 3;
  microBatchesPerStep?: number;
  targetParamsBillion?: number;
  targetTokensBillion?: number;
  activationReserveGb?: number;
}): {
  honestLocalNote: string;
  clusterSpec: {
    numGpus: number;
    activeGpuCount: number;
    unusedGpuCount: number;
    activeVramTb: number;
    dpSize: number;
    tpSize: number;
    ppSize: number;
    zeroStage: number;
    totalVramTb: number;
  };
  analytics: {
    memoryPerGpuGb: number;
    weightMemoryGbPerGpu: number;
    gradientMemoryGbPerGpu: number;
    optimizerAndMasterMemoryGbPerGpu: number;
    activationReserveGbPerGpu: number;
    fitsInVram: boolean;
    pipelineBubbleFraction: number;
    estimatedH100DaysForTargetTokens: number;
    ringAllReduceLatencyMsPerStep: number;
    effectiveMfuPct: number;
  };
  pytorchFsdp2Script: string;
} {
  const numGpus = Math.floor(Math.max(1, Math.min(4096, params.numGpus ?? 64)));
  const gpuVramGb = Math.floor(Math.max(16, Math.min(192, params.gpuVramGb ?? 80)));
  const tp = Math.floor(Math.max(1, Math.min(8, params.tp ?? 4)));
  const pp = Math.floor(Math.max(1, Math.min(16, params.pp ?? 2)));
  const modelParallelSize = tp * pp;
  if (modelParallelSize > numGpus) {
    throw new RangeError(`TP × PP (${modelParallelSize}) cannot exceed the available GPU count (${numGpus}).`);
  }
  const dp = Math.floor(numGpus / modelParallelSize);
  const activeGpuCount = dp * modelParallelSize;
  const unusedGpuCount = numGpus - activeGpuCount;
  const zeroStage = params.zeroStage ?? 2;
  const microBatches = Math.max(1, Math.min(128, params.microBatchesPerStep ?? 16));
  const targetParamsB = Math.max(0.05, Math.min(500, params.targetParamsBillion ?? 7));
  const targetTokensB = Math.max(1, Math.min(15000, params.targetTokensBillion ?? 100));
  const activationReserveGb = Math.max(1, Math.min(128, params.activationReserveGb ?? 6.5));

  const P = targetParamsB * 1e9;
  const modelShard = modelParallelSize;
  // BF16 weights/grads: 2 bytes each; FP32 master weights + Adam m/v: 12 bytes.
  // ZeRO-1 shards optimizer; ZeRO-2 additionally shards gradients; ZeRO-3 shards all.
  const weightBytesPerGpu = (2 * P) / (zeroStage === 3 ? modelShard * dp : modelShard);
  const gradientBytesPerGpu = (2 * P) / (zeroStage === 1 ? modelShard : modelShard * dp);
  const optimizerAndMasterBytesPerGpu = (12 * P) / (modelShard * dp);
  const weightGb = weightBytesPerGpu / 1e9;
  const gradientGb = gradientBytesPerGpu / 1e9;
  const optimizerGb = optimizerAndMasterBytesPerGpu / 1e9;
  const memPerGpuGb = Number((weightGb + gradientGb + optimizerGb + activationReserveGb).toFixed(2));
  const bubble = pp > 1 ? Number(((pp - 1) / (pp + microBatches - 1)).toFixed(4)) : 0;

  // Analytic assumption: H100 BF16 peak 989 TFLOP/s; MFU is reduced by pipeline bubble and TP overhead.
  const mfu = Number((0.46 * (1 - bubble) * 0.96).toFixed(3));
  const totalFlops = 6 * P * (targetTokensB * 1e9);
  const effectiveFlopsPerSec = activeGpuCount * 989e12 * mfu;
  const estDays = Number((totalFlops / effectiveFlopsPerSec / 86400).toFixed(2));

  // FSDP2 script reduce_dtype=float32: ring payload is 4 bytes per gradient parameter.
  const gradientShardBytes = (4 * P) / modelShard;
  const msgBytes = 2 * ((dp - 1) / dp) * gradientShardBytes;
  const ringLatMs = Number(((msgBytes / 50e9) * 1000).toFixed(2));

  let gpusPerNode = Math.min(8, activeGpuCount);
  while (gpusPerNode > 1 && activeGpuCount % gpusPerNode !== 0) gpusPerNode -= 1;
  const nodeCount = activeGpuCount / gpusPerNode;
  const pytorchFsdp2Script = `#!/usr/bin/env python3
# Dış Çoklu-GPU Kümesi (PyTorch FSDP2 + torch.compile + FlashAttention-2) Başlangıç iskeleti
# Komut: torchrun --nproc_per_node=${gpusPerNode} --nnodes=${nodeCount} train_fsdp2.py
# Not: Model, optimizer, veri yükleyici ve fully_shard katman sarmalama adımları ayrıca uygulanmalıdır.
import os, math, torch, torch.distributed as dist
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy

def main():
    dist.init_process_group("nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    # GQA + RoPE + RMSNorm + SwiGLU-MoE (${targetParamsB}B hedef, TP=${tp}, PP=${pp}, DP=${dp}, ZeRO-${zeroStage})
    print(f"Rank {dist.get_rank()} / {dist.get_world_size()} hazır (NCCL Ring + FSDP2).")
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
`;

  return {
    honestLocalNote: `Yerel konteynerde ${os.cpus().length} CPU vardır ve GPU yoktur; bu modül gerçek dış çoklu-GPU kümesi için analitik Roofline hesabı ve tamamlanması gereken FSDP2 başlangıç iskeleti üretir.`,
    clusterSpec: {
      numGpus,
      activeGpuCount,
      unusedGpuCount,
      activeVramTb: Number(((activeGpuCount * gpuVramGb) / 1024).toFixed(2)),
      dpSize: dp,
      tpSize: tp,
      ppSize: pp,
      zeroStage,
      totalVramTb: Number(((numGpus * gpuVramGb) / 1024).toFixed(2)),
    },
    analytics: {
      memoryPerGpuGb: memPerGpuGb,
      weightMemoryGbPerGpu: Number(weightGb.toFixed(3)),
      gradientMemoryGbPerGpu: Number(gradientGb.toFixed(3)),
      optimizerAndMasterMemoryGbPerGpu: Number(optimizerGb.toFixed(3)),
      activationReserveGbPerGpu: activationReserveGb,
      fitsInVram: memPerGpuGb <= gpuVramGb * 0.92,
      pipelineBubbleFraction: bubble,
      estimatedH100DaysForTargetTokens: estDays,
      ringAllReduceLatencyMsPerStep: ringLatMs,
      effectiveMfuPct: Number((mfu * 100).toFixed(1)),
    },
    pytorchFsdp2Script,
  };
}

// --- 4. GRPO (Group Relative Policy Optimization + exact categorical forward KL) & Bradley-Terry reward model ---

function loadOrInitRewardHead(db: ReturnType<typeof ensureDb>, D: number): Float64Array {
  const raw = getMeta(db, 'gpt_bt_reward_head_json', '');
  if (raw) {
    try {
      const parsed = JSON.parse(raw) as number[];
      if (Array.isArray(parsed) && parsed.length === D) {
        return new Float64Array(parsed);
      }
    } catch {
      // recreate
    }
  }
  const v = new Float64Array(D);
  for (let i = 0; i < D; i++) v[i] = ((i % 7) - 3) * 0.02;
  return v;
}

function saveRewardHead(db: ReturnType<typeof ensureDb>, head: Float64Array): void {
  setMeta(db, 'gpt_bt_reward_head_json', JSON.stringify(Array.from(head, (x) => Number(x.toFixed(6)))));
}

function scoreWithRewardHead(
  cfg: TransformerConfig,
  weights: ReturnType<typeof loadEngine>['weights'],
  head: Float64Array,
  ids: number[],
  vocabSize: number
): { score: number; pooledH: Float64Array } {
  const cache = transformerForward(cfg, weights, ids, vocabSize);
  const D = cfg.dModel;
  const T = cache.seqLen;
  const pooledH = new Float64Array(D);
  // Son 2 tokenın normalize edilmiş son gizli durum ortalaması
  const start = Math.max(0, T - 2);
  const count = T - start;
  for (let t = start; t < T; t++) {
    for (let d = 0; d < D; d++) pooledH[d] += cache.rmsFNorm[t * D + d] / count;
  }
  let score = 0;
  for (let d = 0; d < D; d++) score += pooledH[d] * head[d];
  return { score, pooledH };
}

export function trainBradleyTerryRewardModel(params: {
  steps?: number;
  lr?: number;
}): {
  stepsRun: number;
  lossBefore: number;
  lossAfter: number;
  pairAccuracyAfter: number;
  marginBefore: number;
  marginAfter: number;
  pairsUsed: number;
} {
  const db = ensureDb();
  const st = loadEngine(db);
  const V = st.bpe.vocab.length;
  const D = st.cfg.dModel;
  const head = loadOrInitRewardHead(db, D);

  const prefRows = db
    .prepare('SELECT prompt, chosen, rejected FROM gpt_preferences ORDER BY id DESC LIMIT 8')
    .all() as Array<{ prompt: string; chosen: string; rejected: string }>;
  const pairs =
    prefRows.length > 0
      ? prefRows
      : [
          { prompt: "Türkiye'nin başkenti", chosen: " Ankara'dır.", rejected: " Paris'tir." },
          { prompt: "Fransa'nın başkenti", chosen: " Paris'tir.", rejected: " Berlin'dir." },
        ];

  const encoded = pairs.map((p) => ({
    chosenIds: encodeBpe(st.bpe, `${p.prompt}${p.chosen}`, true).ids.slice(0, st.cfg.maxSeqLen),
    rejectedIds: encodeBpe(st.bpe, `${p.prompt}${p.rejected}`, true).ids.slice(0, st.cfg.maxSeqLen),
  }));

  const evalBt = () => {
    let lossSum = 0;
    let marginSum = 0;
    let correct = 0;
    for (const pair of encoded) {
      const cw = scoreWithRewardHead(st.cfg, st.weights, head, pair.chosenIds, V).score;
      const cl = scoreWithRewardHead(st.cfg, st.weights, head, pair.rejectedIds, V).score;
      const diff = cw - cl;
      marginSum += diff;
      if (diff > 0) correct += 1;
      lossSum += -Math.log(Math.max(1e-12, sigmoid(diff)));
    }
    return {
      loss: Number((lossSum / encoded.length).toFixed(4)),
      margin: Number((marginSum / encoded.length).toFixed(4)),
      acc: Number((correct / encoded.length).toFixed(3)),
    };
  };

  const before = evalBt();
  const steps = Math.max(1, Math.min(30, params.steps ?? 12));
  const lr = Math.max(1e-3, Math.min(0.5, params.lr ?? 0.08));

  for (let s = 0; s < steps; s++) {
    const grad = new Float64Array(D);
    for (const pair of encoded) {
      const wRes = scoreWithRewardHead(st.cfg, st.weights, head, pair.chosenIds, V);
      const lRes = scoreWithRewardHead(st.cfg, st.weights, head, pair.rejectedIds, V);
      // L = -log sigma(rw - rl) => dL/dv = -(1 - sigma(rw - rl)) * (hw - hl)
      const pWrong = 1 - sigmoid(wRes.score - lRes.score);
      for (let d = 0; d < D; d++) {
        grad[d] += (-pWrong * (wRes.pooledH[d] - lRes.pooledH[d])) / encoded.length;
      }
    }
    for (let d = 0; d < D; d++) {
      head[d] = head[d] * (1 - lr * 0.01) - lr * grad[d];
    }
  }

  saveRewardHead(db, head);
  const after = evalBt();
  return {
    stepsRun: steps,
    lossBefore: before.loss,
    lossAfter: after.loss,
    pairAccuracyAfter: after.acc,
    marginBefore: before.margin,
    marginAfter: after.margin,
    pairsUsed: encoded.length,
  };
}

function computeVerifiableReward(prompt: string, generatedText: string, expectedHint?: string): number {
  let score = 0;
  const clean = generatedText.trim();
  if (clean.length >= 2) score += 0.35;
  if (clean.length >= 5 && clean.length <= 80) score += 0.2;
  // Tekrar cezası
  const words = clean.toLowerCase().split(/\s+/).filter(Boolean);
  const uniq = new Set(words);
  if (words.length >= 2) {
    score += 0.25 * (uniq.size / words.length);
  }
  if (expectedHint) {
    const targetWords = expectedHint
      .toLowerCase()
      .replace(/[^a-zçğıöşü0-9\s]/gi, ' ')
      .split(/\s+/)
      .filter((w) => w.length >= 2);
    for (const tw of targetWords) {
      if (clean.toLowerCase().includes(tw)) {
        score += 0.8;
        break;
      }
    }
  } else if (prompt.toLowerCase().includes('türkiye') && clean.toLowerCase().includes('ankara')) {
    score += 0.8;
  }
  return Number(Math.max(0, Math.min(1.6, score)).toFixed(4));
}

export interface GrpoCandidateTrace {
  candidateIndex: number;
  generatedText: string;
  generatedTokens: number;
  verifiableScore: number;
  btScore: number;
  totalReward: number;
  advantage: number;
  meanKl: number;
}

export interface GrpoResult {
  prompt: string;
  groupSize: number;
  betaKl: number;
  clipEps: number;
  meanRewardBefore: number;
  meanRewardAfter: number;
  objectiveLossBefore: number;
  objectiveLossAfter: number;
  meanKlDiv: number;
  maxInitialRatioError: number;
  gradNorm: number;
  candidates: GrpoCandidateTrace[];
  durationMs: number;
  status: TransformerStatusSnapshot;
}

export function runGrpoAlignmentStep(params: {
  prompt: string;
  expectedHint?: string;
  groupSize?: number;
  maxNewTokens?: number;
  betaKl?: number;
  clipEps?: number;
  lr?: number;
}): GrpoResult {
  const t0 = performance.now();
  const db = ensureDb();
  const st = loadEngine(db);
  const V = st.bpe.vocab.length;
  const rewardHead = loadOrInitRewardHead(db, st.cfg.dModel);

  const G = Math.max(4, Math.min(8, params.groupSize ?? 4));
  const maxNew = Math.max(4, Math.min(16, params.maxNewTokens ?? 8));
  const betaKl = Math.max(0.01, Math.min(1.0, params.betaKl ?? 0.08));
  const clipEps = Math.max(0.05, Math.min(0.5, params.clipEps ?? 0.2));
  const lr = Math.max(1e-4, Math.min(0.05, params.lr ?? 0.004));

  const promptIds = encodeBpe(st.bpe, params.prompt, true).ids.slice(0, -1).slice(-Math.max(4, st.cfg.maxSeqLen - maxNew));
  const refWeights = cloneWeights(st.weights);

  // 1. Grup içi G farklı aday yanıt örnekle (GQA KV-Cache ile)
  interface SampledCand {
    fullIds: number[];
    genIds: number[];
    genText: string;
    oldTokenProbs: number[];
    verifiableScore: number;
    btScore: number;
    totalReward: number;
  }

  const sampled: SampledCand[] = [];
  const maskedPolicyDistribution = (logits: Float64Array, allowEos: boolean): Float64Array => {
    const probs = new Float64Array(V);
    let maxLogit = -Infinity;
    for (let v = 0; v < V; v++) {
      if (v === PAD_ID || v === BOS_ID || (!allowEos && v === EOS_ID)) continue;
      if (logits[v] > maxLogit) maxLogit = logits[v];
    }
    let sum = 0;
    for (let v = 0; v < V; v++) {
      if (v === PAD_ID || v === BOS_ID || (!allowEos && v === EOS_ID)) continue;
      const p = Math.exp(logits[v] - maxLogit);
      probs[v] = p;
      sum += p;
    }
    if (!(sum > 0) || !Number.isFinite(sum)) {
      throw new Error('GRPO policy distribution has no finite probability mass.');
    }
    for (let v = 0; v < V; v++) probs[v] /= sum;
    return probs;
  };

  let maxInitialRatioError = 0;
  for (let g = 0; g < G; g++) {
    const kv = createKvCache(st.cfg, promptIds.length + maxNew + 4);
    let lastLogits: Float64Array | null = null;
    for (const tid of promptIds) {
      lastLogits = transformerStepWithKvCache(st.cfg, st.weights, kv, tid, V);
    }

    const genIds: number[] = [];
    const oldTokenProbs: number[] = [];

    for (let step = 0; step < maxNew && lastLogits; step++) {
      // Sample and store probabilities from the same masked pi_old distribution.
      const probs = maskedPolicyDistribution(lastLogits, step >= 2);
      const u = ((Math.sin((g + 1) * 97.13 + (step + 1) * 31.7 + st.step * 17.3) + 1) * 0.5) % 1;
      let acc = 0;
      let chosen = -1;
      let lastPositive = -1;
      for (let v = 0; v < V; v++) {
        if (probs[v] <= 0) continue;
        lastPositive = v;
        acc += probs[v];
        if (u < acc) {
          chosen = v;
          break;
        }
      }
      if (chosen < 0) chosen = lastPositive;
      if (chosen < 0) throw new Error('GRPO sampling found no selectable token.');
      genIds.push(chosen);
      oldTokenProbs.push(probs[chosen]);
      if (chosen === EOS_ID) break;
      lastLogits = transformerStepWithKvCache(st.cfg, st.weights, kv, chosen, V);
    }

    const fullIds = [...promptIds, ...genIds];
    const genText = decodeBpeIds(st.bpe, genIds);
    const verScore = computeVerifiableReward(params.prompt, genText, params.expectedHint);
    const btRaw = scoreWithRewardHead(st.cfg, st.weights, rewardHead, fullIds, V).score;
    const btNorm = sigmoid(btRaw);
    const totalReward = Number((0.65 * verScore + 0.35 * btNorm).toFixed(4));

    sampled.push({
      fullIds,
      genIds,
      genText,
      oldTokenProbs,
      verifiableScore: verScore,
      btScore: Number(btNorm.toFixed(4)),
      totalReward,
    });
  }

  // 2. Grup-göreli avantaj normalizasyonu: A_i = (r_i - mean) / (std + eps)
  const meanBefore = sampled.reduce((s, c) => s + c.totalReward, 0) / G;
  const varR = sampled.reduce((s, c) => s + Math.pow(c.totalReward - meanBefore, 2), 0) / G;
  const stdR = Math.sqrt(varR) + 1e-6;
  const advantages = sampled.map((c) => (c.totalReward - meanBefore) / stdR);

  // 3. Politika + Referans KL + Analitik Logit Gradyanı Birikimi (GRPO Amaç Fonksiyonu)
  const totalGrads = createZeroGradsExportHelper(st.weights);
  const candTraces: GrpoCandidateTrace[] = [];
  let objectiveLossBefore = 0;

  for (let g = 0; g < G; g++) {
    const c = sampled[g];
    const adv = advantages[g];
    const cacheCur = transformerForward(st.cfg, st.weights, c.fullIds, V);
    const cacheRef = transformerForward(st.cfg, refWeights, c.fullIds, V);

    const dLogits = new Float64Array(c.fullIds.length * V);
    const genLen = Math.max(1, c.genIds.length);
    const invWeight = 1 / (G * genLen);

    for (let t = promptIds.length - 1; t < c.fullIds.length - 1; t++) {
      const targetId = c.fullIds[t + 1];
      const genStep = t - (promptIds.length - 1);
      const pCurDist = maskedPolicyDistribution(cacheCur.logits.subarray(t * V, (t + 1) * V), genStep >= 2);
      const pRefDist = maskedPolicyDistribution(cacheRef.logits.subarray(t * V, (t + 1) * V), genStep >= 2);
      const pCur = Math.max(1e-300, pCurDist[targetId]);
      const pOld = Math.max(1e-300, c.oldTokenProbs[genStep] ?? pCur);
      const ratio = pCur / pOld;
      maxInitialRatioError = Math.max(maxInitialRatioError, Math.abs(ratio - 1));

      const unclipped = ratio * adv;
      const clippedRatio = Math.max(1 - clipEps, Math.min(1 + clipEps, ratio));
      const clipped = clippedRatio * adv;
      const isClipped = (adv >= 0 && unclipped > clipped) || (adv < 0 && unclipped < clipped);

      // Exact categorical forward KL: sum_v pi(v) * log(pi(v) / pi_ref(v)).
      let kl = 0;
      for (let v = 0; v < V; v++) {
        if (pCurDist[v] > 0) {
          kl += pCurDist[v] * Math.log(pCurDist[v] / Math.max(1e-300, pRefDist[v]));
        }
      }
      objectiveLossBefore += (-Math.min(unclipped, clipped) + betaKl * kl) * invWeight;
      // d KL(pi || pi_ref) / d logits_v = pi_v * (log(pi_v/pi_ref_v) - KL).
      const policyLogProbGrad = isClipped ? 0 : -ratio * adv;
      for (let v = 0; v < V; v++) {
        const p = pCurDist[v];
        if (p === 0) {
          dLogits[t * V + v] = 0;
          continue;
        }
        const y = v === targetId ? 1 : 0;
        const policyGrad = policyLogProbGrad * (p - y);
        const klGrad = betaKl * p * (Math.log(p / Math.max(1e-300, pRefDist[v])) - kl);
        dLogits[t * V + v] = (policyGrad + klGrad) * invWeight;
      }
    }

    transformerBackwardFromLogitGrad(st.cfg, st.weights, totalGrads, cacheCur, dLogits, V);

    candTraces.push({
      candidateIndex: g,
      generatedText: c.genText,
      generatedTokens: c.genIds.length,
      verifiableScore: c.verifiableScore,
      btScore: c.btScore,
      totalReward: c.totalReward,
      advantage: Number(adv.toFixed(4)),
      meanKl: 0,
    });
  }

  st.step += 1;
  const refs = collectParamRefs(st.weights, totalGrads, st.adamM, st.adamV);
  const gradNorm = applyOptimizerStep(refs, 'adamw', st.step, lr, 0.01);

  // Güncelleme sonrası gerçek forward-KL ve aynı adaylar üzerindeki ödül ölçümü.
  let rewardAfterSum = 0;
  let totalKlAll = 0;
  let objectiveLossAfter = 0;
  for (let g = 0; g < G; g++) {
    const c = sampled[g];
    const postCache = transformerForward(st.cfg, st.weights, c.fullIds, V);
    const refCache = transformerForward(st.cfg, refWeights, c.fullIds, V);
    const btPost = sigmoid(scoreWithRewardHead(st.cfg, st.weights, rewardHead, c.fullIds, V).score);
    let candidateKl = 0;
    let candidateObjective = 0;
    const adv = advantages[g];
    const genLen = Math.max(1, c.genIds.length);
    for (let t = promptIds.length - 1; t < c.fullIds.length - 1; t++) {
      const genStep = t - (promptIds.length - 1);
      const targetId = c.fullIds[t + 1];
      const pPost = maskedPolicyDistribution(postCache.logits.subarray(t * V, (t + 1) * V), genStep >= 2);
      const pRef = maskedPolicyDistribution(refCache.logits.subarray(t * V, (t + 1) * V), genStep >= 2);
      let tokenKl = 0;
      for (let v = 0; v < V; v++) {
        if (pPost[v] > 0) tokenKl += pPost[v] * Math.log(pPost[v] / Math.max(1e-300, pRef[v]));
      }
      const pOld = Math.max(1e-300, c.oldTokenProbs[genStep] ?? pPost[targetId]);
      const ratio = pPost[targetId] / pOld;
      const unclipped = ratio * adv;
      const clippedRatio = Math.max(1 - clipEps, Math.min(1 + clipEps, ratio));
      const clipped = clippedRatio * adv;
      candidateKl += tokenKl / genLen;
      candidateObjective += (-Math.min(unclipped, clipped) + betaKl * tokenKl) / genLen;
    }
    candTraces[g].meanKl = Number(candidateKl.toFixed(5));
    totalKlAll += candidateKl / G;
    objectiveLossAfter += candidateObjective / G;
    rewardAfterSum += 0.65 * c.verifiableScore + 0.35 * btPost;
  }
  const meanAfter = Number((rewardAfterSum / G).toFixed(4));

  st.totalTokensTrained += sampled.reduce((sum, candidate) => sum + candidate.genIds.length, 0);
  db.prepare(`
    INSERT INTO gpt_grpo_history (
      step, objective_loss_before, objective_loss_after, reward_before, reward_after,
      kl_after, grad_norm, beta_kl, clip_eps, lr, created_at
    )
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
  `).run(
    st.step,
    objectiveLossBefore,
    objectiveLossAfter,
    meanBefore,
    meanAfter,
    totalKlAll,
    gradNorm,
    betaKl,
    clipEps,
    lr,
    new Date().toISOString()
  );
  saveCheckpoint(db, st);

  return {
    prompt: params.prompt,
    groupSize: G,
    betaKl,
    clipEps,
    meanRewardBefore: Number(meanBefore.toFixed(4)),
    meanRewardAfter: meanAfter,
    objectiveLossBefore: Number(objectiveLossBefore.toFixed(6)),
    objectiveLossAfter: Number(objectiveLossAfter.toFixed(6)),
    meanKlDiv: Number(totalKlAll.toFixed(5)),
    maxInitialRatioError: Number(maxInitialRatioError.toExponential(3)),
    gradNorm,
    candidates: candTraces,
    durationMs: Math.max(1, Math.round(performance.now() - t0)),
    status: getTransformerStatus(),
  };
}

function createZeroGradsExportHelper(w: ReturnType<typeof loadEngine>['weights']): ReturnType<typeof loadEngine>['weights'] {
  return {
    tokenEmb: new Float64Array(w.tokenEmb.length),
    layers: w.layers.map((l) => ({
      rms1Gamma: new Float64Array(l.rms1Gamma.length),
      wq: new Float64Array(l.wq.length),
      wk: new Float64Array(l.wk.length),
      wv: new Float64Array(l.wv.length),
      wo: new Float64Array(l.wo.length),
      rms2Gamma: new Float64Array(l.rms2Gamma.length),
      wGate: new Float64Array(l.wGate.length),
      wUp: new Float64Array(l.wUp.length),
      wDown: new Float64Array(l.wDown.length),
    })),
    rmsFGamma: new Float64Array(w.rmsFGamma.length),
    lmHeadW: new Float64Array(w.lmHeadW.length),
    lmHeadB: new Float64Array(w.lmHeadB.length),
  };
}

// --- 5. Çok Alanlı Külliyat & MinHash-LSH Veri Boru Hattı ---

export function curateAndPackMultiDomainCorpus(params?: {
  applyToActiveModel?: boolean;
  targetMerges?: number;
  jaccardThreshold?: number;
}): {
  dedup: Omit<DeduplicationResult, 'entries'>;
  shardReport: PackedShardReport;
  chinchilla: ChinchillaPlan;
  samplePerDomain: Record<string, string[]>;
  appliedToActiveModel: boolean;
  status: TransformerStatusSnapshot;
} {
  const rawEntries = generateDiverseMultiDomainCorpus({ includeSyntheticVariations: true });
  // Bilerek birkaç kopya ekleyip MinHash-LSH temizliğini kanıtla
  const withNearDups = [
    ...rawEntries,
    { ...rawEntries[0] },
    { ...rawEntries[1], text: rawEntries[1].text + ' ' },
    { ...rawEntries[16] },
  ];
  const dedupFull = deduplicateCorpusMinHash(withNearDups, params?.jaccardThreshold ?? 0.72);
  const db = ensureDb();
  const st = loadEngine(db);
  const encodedSeqs = dedupFull.entries.map((e) => encodeBpe(st.bpe, e.text, true).ids);
  const shardReport = buildPackedTokenShards(encodedSeqs, st.cfg.maxSeqLen, EOS_ID, 16);

  const samplePerDomain: Record<string, string[]> = {};
  for (const e of dedupFull.entries) {
    if (!samplePerDomain[e.domain]) samplePerDomain[e.domain] = [];
    if (samplePerDomain[e.domain].length < 2) samplePerDomain[e.domain].push(e.text);
  }

  let applied = false;
  if (params?.applyToActiveModel) {
    // Sıfır sızıntı kuralını koruyarak train/val/test dilimlerini çok alanlı veriden kur ve BPE sözlüğünü yenile
    const allTexts = dedupFull.entries.map((e) => e.text);
    const valTexts = allTexts.filter((_, idx) => idx % 9 === 7).slice(0, 12);
    const testTexts = allTexts.filter((_, idx) => idx % 9 === 8).slice(0, 12);
    const trainTexts = allTexts.filter((_, idx) => idx % 9 !== 7 && idx % 9 !== 8).slice(0, 160);
    updateDatasetSplits({
      train: trainTexts,
      val: valTexts,
      test: testTexts,
      targetMerges: params?.targetMerges ?? 96,
    });
    applied = true;
  }

  const { entries: _entries, ...dedupSummary } = dedupFull;
  const activeStatus = getTransformerStatus();
  const chinchilla = computeChinchillaPlan({
    totalParameters: activeMoe?.totalParameters ?? activeStatus.totalParameters,
    activeParameters: activeMoe?.activeParametersPerToken ?? activeStatus.totalParameters,
    observedCpuTokensPerSec: 180,
  });

  return {
    dedup: dedupSummary,
    shardReport,
    chinchilla,
    samplePerDomain,
    appliedToActiveModel: applied,
    status: activeStatus,
  };
}
