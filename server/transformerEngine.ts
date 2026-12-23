/**
 * Gerçek Sıfırdan Decoder-Only GPT Transformer Motoru (Saf TypeScript + SQLite)
 *
 * Sıfır harici API, sıfır harici ML kütüphanesi. Tüm ileri yayılım (forward pass),
 * analitik geri yayılım (backpropagation), RoPE dönüşümleri, Causal Mask,
 * Multi-Head Scaled Dot-Product Attention, Pre-LayerNorm, GELU FFN,
 * Cross-Entropy Loss (dL/dz_i = p_i - y_i), SGD / Adam / AdamW optimizasyonları,
 * BPE tokenleştirme, SFT (asistan maskeli kayıp) ve DPO tercih optimizasyonu
 * doğrudan bu dosyada gerçek matematikle yürütülür.
 */

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';

export type OptimizerKind = 'sgd' | 'adam' | 'adamw';
export type TrainingStage = 'pretrain' | 'sft' | 'dpo';

export const SPECIAL_TOKENS = ['<PAD>', '<BOS>', '<EOS>', '<UNK>'] as const;
export const PAD_ID = 0;
export const BOS_ID = 1;
export const EOS_ID = 2;
export const UNK_ID = 3;

export interface TransformerConfig {
  dModel: number;
  nHeads: number;
  headDim: number;
  nLayers: number;
  dFF: number;
  maxSeqLen: number;
  normEps: number;
  ropeBase: number;
}

export const DEFAULT_CONFIG: TransformerConfig = {
  dModel: 24,
  nHeads: 2,
  headDim: 12,
  nLayers: 2,
  dFF: 48,
  maxSeqLen: 128,
  normEps: 1e-5,
  ropeBase: 10000,
};

export interface DatasetSplits {
  train: string[];
  val: string[];
  test: string[];
}

export interface HardwareCapabilities {
  cpuCores: number;
  totalMemMb: number;
  freeMemMb: number;
  nodeVersion: string;
  platform: string;
  gpuAvailable: boolean;
  gpuNote: string;
  distributedBackend: 'node:worker_threads-allreduce';
  maxRecommendedWorkers: number;
}

export interface MemoryReport {
  paramCount: number;
  paramMemoryKb: number;
  optimizerMemoryKb: number;
  estimatedStandardActivationKb: number;
  estimatedCheckpointedActivationKb: number;
  activationSavingPct: number;
  processHeapUsedMb: number;
  processRssMb: number;
}

export interface ScalingBenchmarkPoint {
  label: string;
  corpusScale: number;
  corpusLines: number;
  targetMerges: number;
  maxSeqLen: number;
  bpeTrainMs: number;
  vocabSize: number;
  totalParameters: number;
  tokensPerChar: number;
  valUnkRatePct: number;
  avgSeqLen: number;
  stepTimeMs: number;
  tokensPerSec: number;
  peakHeapMb: number;
}

export interface ScalingBenchmarkRecord {
  id: number;
  createdAt: string;
  corpusScalingExponent: number;
  tokenizerCompressionGainPct: number;
  points: ScalingBenchmarkPoint[];
}

export interface BpeMergeRule {
  step: number;
  left: string;
  right: string;
  merged: string;
  frequency: number;
  newTokenId: number;
}

export interface BpeModel {
  vocab: string[];
  tokenToId: Map<string, number>;
  merges: BpeMergeRule[];
}

export interface TrainingHistoryPoint {
  step: number;
  stage: TrainingStage;
  optimizer: OptimizerKind;
  loss: number;
  valLoss?: number | null;
  perplexity: number;
  gradNorm: number;
  lr: number;
  tokensProcessed: number;
  createdAt: string;
}

export interface SftExample {
  id: number;
  prompt: string;
  response: string;
  createdAt: string;
}

export interface PreferenceExample {
  id: number;
  prompt: string;
  chosen: string;
  rejected: string;
  createdAt: string;
}

export interface LayerParams {
  ln1Gamma: Float64Array;
  ln1Beta: Float64Array;
  wq: Float64Array; // [dModel * dModel]
  wk: Float64Array;
  wv: Float64Array;
  wo: Float64Array;
  ln2Gamma: Float64Array;
  ln2Beta: Float64Array;
  w1: Float64Array; // [dModel * dFF]
  b1: Float64Array; // [dFF]
  w2: Float64Array; // [dFF * dModel]
  b2: Float64Array; // [dModel]
}

export interface ModelWeights {
  tokenEmb: Float64Array; // [vocabSize * dModel]
  layers: LayerParams[];
  lnFGamma: Float64Array;
  lnFBeta: Float64Array;
  lmHeadW: Float64Array; // [dModel * vocabSize]
  lmHeadB: Float64Array; // [vocabSize]
}

export interface FlatParamRef {
  name: string;
  data: Float64Array;
  grad: Float64Array;
  m: Float64Array;
  v: Float64Array;
  decay: boolean;
}

export interface KvCacheLayer {
  k: Float64Array; // [maxLen * D]
  v: Float64Array; // [maxLen * D]
}

export interface KvCache {
  maxLen: number;
  length: number;
  layers: KvCacheLayer[];
}

interface LayerCache {
  xIn: Float64Array; // [T * D]
  ln1Mean: Float64Array; // [T]
  ln1InvStd: Float64Array; // [T]
  ln1Norm: Float64Array; // [T * D]
  ln1Out: Float64Array; // [T * D]
  qRaw: Float64Array; // [T * D]
  kRaw: Float64Array; // [T * D]
  vRaw: Float64Array; // [T * D]
  qRope: Float64Array; // [T * D]
  kRope: Float64Array; // [T * D]
  attnScoresRaw: Float64Array; // [H * T * T]
  attnScoresMasked: Float64Array; // [H * T * T]
  attnWeights: Float64Array; // [H * T * T]
  attnConcat: Float64Array; // [T * D]
  attnProj: Float64Array; // [T * D]
  xMid: Float64Array; // [T * D]
  ln2Mean: Float64Array; // [T]
  ln2InvStd: Float64Array; // [T]
  ln2Norm: Float64Array; // [T * D]
  ln2Out: Float64Array; // [T * D]
  ffPre: Float64Array; // [T * F]
  ffAct: Float64Array; // [T * F]
  ffOut: Float64Array; // [T * D]
  xOut: Float64Array; // [T * D]
}

export interface ForwardCache {
  seqLen: number;
  tokenIds: number[];
  xEmb: Float64Array; // [T * D]
  layers: LayerCache[];
  lnFMean: Float64Array;
  lnFInvStd: Float64Array;
  lnFNorm: Float64Array;
  lnFOut: Float64Array;
  logits: Float64Array; // [T * V]
  probs: Float64Array; // [T * V]
}

export interface InspectionReport {
  inputText: string;
  config: TransformerConfig;
  vocabSize: number;
  totalParameters: number;
  step: number;
  bpeTokens: string[];
  tokenIds: number[];
  bpeMergesSample: BpeMergeRule[];
  embeddingsPreview: Array<{ token: string; tokenId: number; pos: number; vector: number[] }>;
  ropePreview: Array<{ pos: number; dimPair: number; theta: number; cos: number; sin: number }>;
  sinusoidalPreview: Array<{ pos: number; vector: number[] }>;
  layer0: {
    ln1Stats: Array<{ pos: number; token: string; mean: number; variance: number; xFirst4: number[]; normFirst4: number[] }>;
    qFirst4: number[][];
    kFirst4: number[][];
    vFirst4: number[][];
    scoresScaledHead0: number[][];
    scoresMaskedHead0: (number | null)[][];
    attentionWeightsHead0: number[][];
    attentionOutFirst4: number[][];
    ffnGeluFirst4: number[][];
    residualNorms: Array<{ pos: number; inNorm: number; midNorm: number; outNorm: number }>;
  };
  nextTokenAnalysis: Array<{
    pos: number;
    inputToken: string;
    targetToken: string;
    targetId: number;
    targetProb: number;
    loss: number;
    dLdzTarget: number;
    topLogits: Array<{
      token: string;
      tokenId: number;
      logit: number;
      prob: number;
      y: number;
      dLdz: number;
    }>;
  }>;
  totalLoss: number;
  perplexity: number;
  gradNorm: number;
  parameterGradSamples: Array<{
    name: string;
    before: number;
    grad: number;
    afterSgd: number;
    afterAdamW: number;
  }>;
  lossBeforeSingleStep: number;
  lossAfterSingleStep: number;
}

export interface TransformerStatusSnapshot {
  apiDependency: 'none';
  architecture: string;
  config: TransformerConfig;
  vocabSize: number;
  totalParameters: number;
  step: number;
  totalTokensTrained: number;
  currentLoss: number;
  currentPerplexity: number;
  valLoss: number | null;
  valPerplexity: number | null;
  testLoss: number | null;
  testPerplexity: number | null;
  overfitGap: number | null;
  bestValLoss: number | null;
  bestStep: number | null;
  lastGradNorm: number;
  lastOptimizer: OptimizerKind;
  lastLr: number;
  datasetCounts: { train: number; val: number; test: number };
  datasetSplits: DatasetSplits;
  corpusSentences: string[];
  bpeMerges: BpeMergeRule[];
  sftExamples: SftExample[];
  preferenceExamples: PreferenceExample[];
  history: TrainingHistoryPoint[];
  hardware: HardwareCapabilities;
  memory: MemoryReport;
  benchmarks: ScalingBenchmarkRecord[];
}

export interface GenerateStepTrace {
  pos: number;
  chosenToken: string;
  chosenId: number;
  chosenProb: number;
  topCandidates: Array<{ token: string; tokenId: number; logit: number; prob: number }>;
}

// --- Varsayılan Bağımsız Türkçe Veri Kümeleri (Train / Val / Test — Sıfır Veri Sızıntısı!) ---
export const DEFAULT_CORPUS: string[] = [
  "Türkiye'nin başkenti Ankara'dır.",
  "Fransa'nın başkenti Paris'tir.",
  "Almanya'nın başkenti Berlin'dir.",
  "İtalya'nın başkenti Roma'dır.",
  "İspanya'nın başkenti Madrid'dir.",
  "Japonya'nın başkenti Tokyo'dur.",
  "Türkiye Cumhuriyeti'nin başkenti Ankara'dır.",
  "Ankara Türkiye'nin başkentidir.",
  "İstanbul Türkiye'nin en büyük şehridir.",
  "İzmir Ege bölgesinin önemli bir liman şehridir.",
  "Yapay zeka verileri matematiksel vektörlere dönüştürür.",
  "Büyük dil modelleri bir sonraki token'ı tahmin eder.",
  "Gradyan inişi kayıp fonksiyonunu küçültmek için ağırlıkları günceller.",
  "Transformer mimarisi çok başlı dikkat mekanizmasını kullanır.",
  "Softmax fonksiyonu logit değerlerini olasılıklara çevirir.",
  "Cross-Entropy kaybı doğru token olasılığı düştükçe büyür.",
  "RoPE pozisyon kodlaması sorgu ve anahtar vektörlerini döndürür.",
  "Katman normalizasyonu eğitim sırasında sayısal kararlılığı artırır.",
  "AdamW optimizasyonu ağırlık çürümesini gradyandan ayrı uygular.",
  "Merhaba nasılsın? İyiyim teşekkürler.",
  "Elma ve armut tatlı meyvelerdir.",
  "BPE tokenleştirme en sık geçen karakter çiftlerini birleştirir.",
];

export const DEFAULT_VAL_CORPUS: string[] = [
  "İngiltere'nin başkenti Londra'dır.",
  "Rusya'nın başkenti Moskova'dır.",
  "Bursa Türkiye'nin tarihi bir şehridir.",
  "Geri yayılım zincir kuralı ile kısmi türevleri hesaplar.",
  "Dikkat ağırlıkları geçmiş tokenların bilgi katkısını belirler.",
  "Portakal ve muz vitamin bakımından zengin meyvelerdir.",
];

export const DEFAULT_TEST_CORPUS: string[] = [
  "Mısır'ın başkenti Kahire'dir.",
  "Yunanistan'ın başkenti Atina'dır.",
  "Antalya Akdeniz kıyısında sıcak bir şehirdir.",
  "Öğrenme oranı çok büyük olursa kayıp fonksiyonu salınır.",
  "Causal maske gelecek token bilgisinin sızmasını engeller.",
  "Kiraz ve çilek yaz aylarında yetişen meyvelerdir.",
];

export const DEFAULT_SFT_PAIRS: Array<{ prompt: string; response: string }> = [
  { prompt: "Soru: Türkiye'nin başkenti neresidir?", response: "Cevap: Ankara'dır." },
  { prompt: "Soru: Fransa'nın başkenti neresidir?", response: "Cevap: Paris'tir." },
  { prompt: "Soru: Merhaba nasılsın?", response: "Cevap: İyiyim teşekkürler." },
  { prompt: "Soru: Softmax ne yapar?", response: "Cevap: Logitleri olasılığa çevirir." },
];

export const DEFAULT_PREFERENCE_PAIRS: Array<{ prompt: string; chosen: string; rejected: string }> = [
  {
    prompt: "Türkiye'nin başkenti",
    chosen: " Ankara'dır.",
    rejected: " Paris'tir.",
  },
  {
    prompt: "Fransa'nın başkenti",
    chosen: " Paris'tir.",
    rejected: " Ankara'dır.",
  },
];

// --- Deterministik PRNG (Box-Muller Gaussian başlatma) ---
let prngState = 20261223;
function seedPrng(seed: number): void {
  prngState = seed >>> 0 || 1;
}
function nextUniform(): number {
  prngState = (Math.imul(prngState, 1664525) + 1013904223) >>> 0;
  return prngState / 0x100000000;
}
function nextGaussian(std: number): number {
  const u1 = Math.max(1e-12, nextUniform());
  const u2 = nextUniform();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2) * std;
}

// --- 1. Gerçek Byte-Pair Encoding (BPE) Tokenleştirici ---

function preTokenizeText(text: string): string[] {
  // Kelimelerden önceki boşluğu '▁' sembolüyle koru (SentencePiece/GPT-2 benzeri geri dönüşümlü kodlama)
  const norm = text.replace(/\r\n/g, '\n');
  const pieces = norm.match(/\s*[^\s]+|\s+/g) ?? [];
  return pieces.map((p) => p.replace(/ /g, '▁'));
}

export function trainBpeTokenizer(corpus: string[], targetMerges = 48): BpeModel {
  const vocab: string[] = [...SPECIAL_TOKENS];
  const tokenToId = new Map<string, number>();
  vocab.forEach((t, i) => tokenToId.set(t, i));

  // Taban karakter sözlüğü
  const charSet = new Set<string>();
  const wordsFreq = new Map<string[], number>();
  const keyToTokens = new Map<string, string[]>();

  for (const line of corpus) {
    for (const piece of preTokenizeText(line)) {
      const chars = Array.from(piece);
      for (const ch of chars) charSet.add(ch);
      const key = chars.join('\u0000');
      let arr = keyToTokens.get(key);
      if (!arr) {
        arr = chars;
        keyToTokens.set(key, arr);
        wordsFreq.set(arr, 1);
      } else {
        wordsFreq.set(arr, (wordsFreq.get(arr) ?? 0) + 1);
      }
    }
  }

  for (const ch of Array.from(charSet).sort()) {
    if (!tokenToId.has(ch)) {
      tokenToId.set(ch, vocab.length);
      vocab.push(ch);
    }
  }

  const merges: BpeMergeRule[] = [];
  let working = Array.from(wordsFreq.entries()).map(([tokens, freq]) => ({
    tokens: [...tokens],
    freq,
  }));

  for (let step = 1; step <= targetMerges; step++) {
    const pairCounts = new Map<string, { left: string; right: string; count: number }>();
    for (const entry of working) {
      const t = entry.tokens;
      for (let i = 0; i < t.length - 1; i++) {
        const key = `${t[i]}\u0001${t[i + 1]}`;
        const prev = pairCounts.get(key);
        if (prev) prev.count += entry.freq;
        else pairCounts.set(key, { left: t[i], right: t[i + 1], count: entry.freq });
      }
    }

    let best: { left: string; right: string; count: number } | null = null;
    for (const val of pairCounts.values()) {
      if (val.count < 2) continue;
      if (!best || val.count > best.count) best = val;
    }
    if (!best) break;

    const merged = best.left + best.right;
    let newId = tokenToId.get(merged);
    if (newId === undefined) {
      newId = vocab.length;
      tokenToId.set(merged, newId);
      vocab.push(merged);
    }

    merges.push({
      step,
      left: best.left,
      right: best.right,
      merged,
      frequency: best.count,
      newTokenId: newId,
    });

    // Birleşimi tüm kelimelere uygula
    for (const entry of working) {
      const next: string[] = [];
      let i = 0;
      while (i < entry.tokens.length) {
        if (
          i < entry.tokens.length - 1 &&
          entry.tokens[i] === best.left &&
          entry.tokens[i + 1] === best.right
        ) {
          next.push(merged);
          i += 2;
        } else {
          next.push(entry.tokens[i]);
          i++;
        }
      }
      entry.tokens = next;
    }
  }

  return { vocab, tokenToId, merges };
}

export function encodeBpe(
  bpe: BpeModel,
  text: string,
  addSpecial = true
): { tokens: string[]; ids: number[] } {
  const outTokens: string[] = [];
  if (addSpecial) outTokens.push('<BOS>');

  for (const piece of preTokenizeText(text)) {
    let syms = Array.from(piece);
    for (const rule of bpe.merges) {
      let i = 0;
      let changed = false;
      const next: string[] = [];
      while (i < syms.length) {
        if (i < syms.length - 1 && syms[i] === rule.left && syms[i + 1] === rule.right) {
          next.push(rule.merged);
          i += 2;
          changed = true;
        } else {
          next.push(syms[i]);
          i++;
        }
      }
      if (changed) syms = next;
    }
    outTokens.push(...syms);
  }
  if (addSpecial) outTokens.push('<EOS>');

  const ids = outTokens.map((t) => bpe.tokenToId.get(t) ?? UNK_ID);
  return { tokens: outTokens, ids };
}

export function decodeBpeIds(bpe: BpeModel, ids: number[]): string {
  return ids
    .filter((id) => id !== PAD_ID && id !== BOS_ID && id !== EOS_ID)
    .map((id) => bpe.vocab[id] ?? '')
    .join('')
    .replace(/▁/g, ' ');
}

// --- 2. Matematiksel Aktivasyon, Normalizasyon ve RoPE Fonksiyonları ---

const SQRT_2_OVER_PI = Math.sqrt(2 / Math.PI);

function geluForward(x: number): number {
  const inner = SQRT_2_OVER_PI * (x + 0.044715 * x * x * x);
  return 0.5 * x * (1 + Math.tanh(inner));
}

function geluBackward(x: number, dy: number): number {
  const x2 = x * x;
  const x3 = x2 * x;
  const inner = SQRT_2_OVER_PI * (x + 0.044715 * x3);
  const t = Math.tanh(inner);
  const sech2 = 1 - t * t;
  const dInner = SQRT_2_OVER_PI * (1 + 3 * 0.044715 * x2);
  const dGelu = 0.5 * (1 + t) + 0.5 * x * sech2 * dInner;
  return dy * dGelu;
}

function applyRopeInPlace(
  vec: Float64Array,
  offset: number,
  pos: number,
  headDim: number,
  base: number,
  inverse = false
): void {
  const sign = inverse ? -1 : 1;
  for (let i = 0; i < headDim; i += 2) {
    const theta = Math.pow(base, -i / headDim);
    const angle = pos * theta * sign;
    const c = Math.cos(angle);
    const s = Math.sin(angle);
    const a = vec[offset + i];
    const b = vec[offset + i + 1];
    vec[offset + i] = a * c - b * s;
    vec[offset + i + 1] = a * s + b * c;
  }
}

function layerNormForward(
  x: Float64Array,
  gamma: Float64Array,
  beta: Float64Array,
  T: number,
  D: number,
  eps: number
): { mean: Float64Array; invStd: Float64Array; norm: Float64Array; out: Float64Array } {
  const mean = new Float64Array(T);
  const invStd = new Float64Array(T);
  const norm = new Float64Array(T * D);
  const out = new Float64Array(T * D);

  for (let t = 0; t < T; t++) {
    const off = t * D;
    let mu = 0;
    for (let i = 0; i < D; i++) mu += x[off + i];
    mu /= D;
    let varSum = 0;
    for (let i = 0; i < D; i++) {
      const diff = x[off + i] - mu;
      varSum += diff * diff;
    }
    const variance = varSum / D;
    const rstd = 1 / Math.sqrt(variance + eps);
    mean[t] = mu;
    invStd[t] = rstd;
    for (let i = 0; i < D; i++) {
      const n = (x[off + i] - mu) * rstd;
      norm[off + i] = n;
      out[off + i] = n * gamma[i] + beta[i];
    }
  }
  return { mean, invStd, norm, out };
}

function layerNormBackward(
  dOut: Float64Array,
  norm: Float64Array,
  invStd: Float64Array,
  gamma: Float64Array,
  dGamma: Float64Array,
  dBeta: Float64Array,
  T: number,
  D: number
): Float64Array {
  const dX = new Float64Array(T * D);
  for (let t = 0; t < T; t++) {
    const off = t * D;
    let sumDyG = 0;
    let sumDyGN = 0;
    for (let i = 0; i < D; i++) {
      const dy = dOut[off + i];
      const n = norm[off + i];
      dGamma[i] += dy * n;
      dBeta[i] += dy;
      const dg = dy * gamma[i];
      sumDyG += dg;
      sumDyGN += dg * n;
    }
    const rstd = invStd[t];
    for (let i = 0; i < D; i++) {
      const dyG = dOut[off + i] * gamma[i];
      dX[off + i] = (rstd / D) * (D * dyG - sumDyG - norm[off + i] * sumDyGN);
    }
  }
  return dX;
}

// --- 3. Ağırlık Oluşturma & Parametre Listesi ---

export function initWeights(cfg: TransformerConfig, vocabSize: number, seed = 20261223): ModelWeights {
  seedPrng(seed);
  const D = cfg.dModel;
  const F = cfg.dFF;
  const embStd = 0.08;
  const linStd = 0.08;

  const randArr = (len: number, std: number): Float64Array => {
    const a = new Float64Array(len);
    for (let i = 0; i < len; i++) a[i] = nextGaussian(std);
    return a;
  };
  const ones = (len: number): Float64Array => {
    const a = new Float64Array(len);
    a.fill(1);
    return a;
  };

  const layers: LayerParams[] = [];
  for (let l = 0; l < cfg.nLayers; l++) {
    layers.push({
      ln1Gamma: ones(D),
      ln1Beta: new Float64Array(D),
      wq: randArr(D * D, linStd),
      wk: randArr(D * D, linStd),
      wv: randArr(D * D, linStd),
      wo: randArr(D * D, linStd / Math.sqrt(2 * cfg.nLayers)),
      ln2Gamma: ones(D),
      ln2Beta: new Float64Array(D),
      w1: randArr(D * F, linStd),
      b1: new Float64Array(F),
      w2: randArr(F * D, linStd / Math.sqrt(2 * cfg.nLayers)),
      b2: new Float64Array(D),
    });
  }

  return {
    tokenEmb: randArr(vocabSize * D, embStd),
    layers,
    lnFGamma: ones(D),
    lnFBeta: new Float64Array(D),
    lmHeadW: randArr(D * vocabSize, linStd),
    lmHeadB: new Float64Array(vocabSize),
  };
}

export function createZeroGrads(weights: ModelWeights): ModelWeights {
  return {
    tokenEmb: new Float64Array(weights.tokenEmb.length),
    layers: weights.layers.map((l) => ({
      ln1Gamma: new Float64Array(l.ln1Gamma.length),
      ln1Beta: new Float64Array(l.ln1Beta.length),
      wq: new Float64Array(l.wq.length),
      wk: new Float64Array(l.wk.length),
      wv: new Float64Array(l.wv.length),
      wo: new Float64Array(l.wo.length),
      ln2Gamma: new Float64Array(l.ln2Gamma.length),
      ln2Beta: new Float64Array(l.ln2Beta.length),
      w1: new Float64Array(l.w1.length),
      b1: new Float64Array(l.b1.length),
      w2: new Float64Array(l.w2.length),
      b2: new Float64Array(l.b2.length),
    })),
    lnFGamma: new Float64Array(weights.lnFGamma.length),
    lnFBeta: new Float64Array(weights.lnFBeta.length),
    lmHeadW: new Float64Array(weights.lmHeadW.length),
    lmHeadB: new Float64Array(weights.lmHeadB.length),
  };
}

export function collectParamRefs(
  w: ModelWeights,
  g: ModelWeights,
  m: ModelWeights,
  v: ModelWeights
): FlatParamRef[] {
  const refs: FlatParamRef[] = [
    { name: 'tokenEmb', data: w.tokenEmb, grad: g.tokenEmb, m: m.tokenEmb, v: v.tokenEmb, decay: true },
  ];
  w.layers.forEach((l, i) => {
    const gl = g.layers[i];
    const ml = m.layers[i];
    const vl = v.layers[i];
    refs.push(
      { name: `L${i}.ln1Gamma`, data: l.ln1Gamma, grad: gl.ln1Gamma, m: ml.ln1Gamma, v: vl.ln1Gamma, decay: false },
      { name: `L${i}.ln1Beta`, data: l.ln1Beta, grad: gl.ln1Beta, m: ml.ln1Beta, v: vl.ln1Beta, decay: false },
      { name: `L${i}.wq`, data: l.wq, grad: gl.wq, m: ml.wq, v: vl.wq, decay: true },
      { name: `L${i}.wk`, data: l.wk, grad: gl.wk, m: ml.wk, v: vl.wk, decay: true },
      { name: `L${i}.wv`, data: l.wv, grad: gl.wv, m: ml.wv, v: vl.wv, decay: true },
      { name: `L${i}.wo`, data: l.wo, grad: gl.wo, m: ml.wo, v: vl.wo, decay: true },
      { name: `L${i}.ln2Gamma`, data: l.ln2Gamma, grad: gl.ln2Gamma, m: ml.ln2Gamma, v: vl.ln2Gamma, decay: false },
      { name: `L${i}.ln2Beta`, data: l.ln2Beta, grad: gl.ln2Beta, m: ml.ln2Beta, v: vl.ln2Beta, decay: false },
      { name: `L${i}.w1`, data: l.w1, grad: gl.w1, m: ml.w1, v: vl.w1, decay: true },
      { name: `L${i}.b1`, data: l.b1, grad: gl.b1, m: ml.b1, v: vl.b1, decay: false },
      { name: `L${i}.w2`, data: l.w2, grad: gl.w2, m: ml.w2, v: vl.w2, decay: true },
      { name: `L${i}.b2`, data: l.b2, grad: gl.b2, m: ml.b2, v: vl.b2, decay: false }
    );
  });
  refs.push(
    { name: 'lnFGamma', data: w.lnFGamma, grad: g.lnFGamma, m: m.lnFGamma, v: v.lnFGamma, decay: false },
    { name: 'lnFBeta', data: w.lnFBeta, grad: g.lnFBeta, m: m.lnFBeta, v: v.lnFBeta, decay: false },
    { name: 'lmHeadW', data: w.lmHeadW, grad: g.lmHeadW, m: m.lmHeadW, v: v.lmHeadW, decay: true },
    { name: 'lmHeadB', data: w.lmHeadB, grad: g.lmHeadB, m: m.lmHeadB, v: v.lmHeadB, decay: false }
  );
  return refs;
}

export function countParameters(w: ModelWeights): number {
  const zero = createZeroGrads(w);
  return collectParamRefs(w, zero, zero, zero).reduce((sum, r) => sum + r.data.length, 0);
}

// --- 4. İleri Yayılım (Forward Pass) ---

function matMulAddBias(
  x: Float64Array, // [T * inDim]
  w: Float64Array, // [inDim * outDim]
  b: Float64Array | null,
  T: number,
  inDim: number,
  outDim: number
): Float64Array {
  const out = new Float64Array(T * outDim);
  for (let t = 0; t < T; t++) {
    const xOff = t * inDim;
    const oOff = t * outDim;
    for (let j = 0; j < outDim; j++) {
      let sum = b ? b[j] : 0;
      for (let i = 0; i < inDim; i++) {
        sum += x[xOff + i] * w[i * outDim + j];
      }
      out[oOff + j] = sum;
    }
  }
  return out;
}

function forwardSingleLayer(
  cfg: TransformerConfig,
  lp: LayerParams,
  currentX: Float64Array,
  T: number
): LayerCache {
  const D = cfg.dModel;
  const H = cfg.nHeads;
  const dk = cfg.headDim;
  const F = cfg.dFF;
  const scale = 1 / Math.sqrt(dk);

  const ln1 = layerNormForward(currentX, lp.ln1Gamma, lp.ln1Beta, T, D, cfg.normEps);
  const qRaw = matMulAddBias(ln1.out, lp.wq, null, T, D, D);
  const kRaw = matMulAddBias(ln1.out, lp.wk, null, T, D, D);
  const vRaw = matMulAddBias(ln1.out, lp.wv, null, T, D, D);

  const qRope = new Float64Array(qRaw);
  const kRope = new Float64Array(kRaw);
  for (let t = 0; t < T; t++) {
    for (let h = 0; h < H; h++) {
      const off = t * D + h * dk;
      applyRopeInPlace(qRope, off, t, dk, cfg.ropeBase, false);
      applyRopeInPlace(kRope, off, t, dk, cfg.ropeBase, false);
    }
  }

  const attnScoresRaw = new Float64Array(H * T * T);
  const attnScoresMasked = new Float64Array(H * T * T);
  const attnWeights = new Float64Array(H * T * T);
  const attnConcat = new Float64Array(T * D);

  for (let h = 0; h < H; h++) {
    const hOff = h * dk;
    const matOff = h * T * T;
    for (let i = 0; i < T; i++) {
      let maxScore = -Infinity;
      for (let j = 0; j < T; j++) {
        let dot = 0;
        const qiOff = i * D + hOff;
        const kjOff = j * D + hOff;
        for (let d = 0; d < dk; d++) {
          dot += qRope[qiOff + d] * kRope[kjOff + d];
        }
        const s = dot * scale;
        attnScoresRaw[matOff + i * T + j] = s;
        if (j <= i) {
          attnScoresMasked[matOff + i * T + j] = s;
          if (s > maxScore) maxScore = s;
        } else {
          attnScoresMasked[matOff + i * T + j] = -Infinity;
        }
      }
      let sumExp = 0;
      for (let j = 0; j <= i; j++) {
        const e = Math.exp(attnScoresMasked[matOff + i * T + j] - maxScore);
        attnWeights[matOff + i * T + j] = e;
        sumExp += e;
      }
      const inv = sumExp > 0 ? 1 / sumExp : 1;
      for (let j = 0; j <= i; j++) {
        attnWeights[matOff + i * T + j] *= inv;
      }
      for (let d = 0; d < dk; d++) {
        let out = 0;
        for (let j = 0; j <= i; j++) {
          out += attnWeights[matOff + i * T + j] * vRaw[j * D + hOff + d];
        }
        attnConcat[i * D + hOff + d] = out;
      }
    }
  }

  const attnProj = matMulAddBias(attnConcat, lp.wo, null, T, D, D);
  const xMid = new Float64Array(T * D);
  for (let idx = 0; idx < xMid.length; idx++) xMid[idx] = currentX[idx] + attnProj[idx];

  const ln2 = layerNormForward(xMid, lp.ln2Gamma, lp.ln2Beta, T, D, cfg.normEps);
  const ffPre = matMulAddBias(ln2.out, lp.w1, lp.b1, T, D, F);
  const ffAct = new Float64Array(ffPre.length);
  for (let idx = 0; idx < ffPre.length; idx++) ffAct[idx] = geluForward(ffPre[idx]);
  const ffOut = matMulAddBias(ffAct, lp.w2, lp.b2, T, F, D);

  const xOut = new Float64Array(T * D);
  for (let idx = 0; idx < xOut.length; idx++) xOut[idx] = xMid[idx] + ffOut[idx];

  return {
    xIn: currentX,
    ln1Mean: ln1.mean,
    ln1InvStd: ln1.invStd,
    ln1Norm: ln1.norm,
    ln1Out: ln1.out,
    qRaw,
    kRaw,
    vRaw,
    qRope,
    kRope,
    attnScoresRaw,
    attnScoresMasked,
    attnWeights,
    attnConcat,
    attnProj,
    xMid,
    ln2Mean: ln2.mean,
    ln2InvStd: ln2.invStd,
    ln2Norm: ln2.norm,
    ln2Out: ln2.out,
    ffPre,
    ffAct,
    ffOut,
    xOut,
  };
}

function backwardSingleLayer(
  cfg: TransformerConfig,
  lp: LayerParams,
  gl: LayerParams,
  lc: LayerCache,
  dCurrentX: Float64Array,
  T: number
): Float64Array {
  const D = cfg.dModel;
  const H = cfg.nHeads;
  const dk = cfg.headDim;
  const F = cfg.dFF;
  const scale = 1 / Math.sqrt(dk);

  const dFfOut = dCurrentX;
  const dXMid = new Float64Array(dCurrentX);

  const dFfAct = new Float64Array(T * F);
  for (let t = 0; t < T; t++) {
    const oOff = t * D;
    const aOff = t * F;
    for (let j = 0; j < D; j++) {
      const dy = dFfOut[oOff + j];
      gl.b2[j] += dy;
      for (let i = 0; i < F; i++) {
        gl.w2[i * D + j] += lc.ffAct[aOff + i] * dy;
        dFfAct[aOff + i] += dy * lp.w2[i * D + j];
      }
    }
  }

  const dFfPre = new Float64Array(T * F);
  for (let idx = 0; idx < dFfPre.length; idx++) {
    dFfPre[idx] = geluBackward(lc.ffPre[idx], dFfAct[idx]);
  }

  const dLn2Out = new Float64Array(T * D);
  for (let t = 0; t < T; t++) {
    const pOff = t * F;
    const xOff = t * D;
    for (let j = 0; j < F; j++) {
      const dy = dFfPre[pOff + j];
      gl.b1[j] += dy;
      for (let i = 0; i < D; i++) {
        gl.w1[i * F + j] += lc.ln2Out[xOff + i] * dy;
        dLn2Out[xOff + i] += dy * lp.w1[i * F + j];
      }
    }
  }

  const dXMidFromLn2 = layerNormBackward(
    dLn2Out,
    lc.ln2Norm,
    lc.ln2InvStd,
    lp.ln2Gamma,
    gl.ln2Gamma,
    gl.ln2Beta,
    T,
    D
  );
  for (let idx = 0; idx < dXMid.length; idx++) dXMid[idx] += dXMidFromLn2[idx];

  const dAttnProj = dXMid;
  const dXIn = new Float64Array(dXMid);

  const dAttnConcat = new Float64Array(T * D);
  for (let t = 0; t < T; t++) {
    const off = t * D;
    for (let j = 0; j < D; j++) {
      const dy = dAttnProj[off + j];
      for (let i = 0; i < D; i++) {
        gl.wo[i * D + j] += lc.attnConcat[off + i] * dy;
        dAttnConcat[off + i] += dy * lp.wo[i * D + j];
      }
    }
  }

  const dQRope = new Float64Array(T * D);
  const dKRope = new Float64Array(T * D);
  const dVRaw = new Float64Array(T * D);

  for (let h = 0; h < H; h++) {
    const hOff = h * dk;
    const matOff = h * T * T;
    for (let i = 0; i < T; i++) {
      const dA = new Float64Array(i + 1);
      for (let j = 0; j <= i; j++) {
        const aw = lc.attnWeights[matOff + i * T + j];
        let dotGrad = 0;
        for (let d = 0; d < dk; d++) {
          const doVal = dAttnConcat[i * D + hOff + d];
          dVRaw[j * D + hOff + d] += aw * doVal;
          dotGrad += doVal * lc.vRaw[j * D + hOff + d];
        }
        dA[j] = dotGrad;
      }

      let dotADa = 0;
      for (let j = 0; j <= i; j++) {
        dotADa += lc.attnWeights[matOff + i * T + j] * dA[j];
      }
      for (let j = 0; j <= i; j++) {
        const aw = lc.attnWeights[matOff + i * T + j];
        const dScore = aw * (dA[j] - dotADa) * scale;
        const qiOff = i * D + hOff;
        const kjOff = j * D + hOff;
        for (let d = 0; d < dk; d++) {
          dQRope[qiOff + d] += dScore * lc.kRope[kjOff + d];
          dKRope[kjOff + d] += dScore * lc.qRope[qiOff + d];
        }
      }
    }
  }

  const dQRaw = new Float64Array(dQRope);
  const dKRaw = new Float64Array(dKRope);
  for (let t = 0; t < T; t++) {
    for (let h = 0; h < H; h++) {
      const off = t * D + h * dk;
      applyRopeInPlace(dQRaw, off, t, dk, cfg.ropeBase, true);
      applyRopeInPlace(dKRaw, off, t, dk, cfg.ropeBase, true);
    }
  }

  const dLn1Out = new Float64Array(T * D);
  for (let t = 0; t < T; t++) {
    const off = t * D;
    for (let j = 0; j < D; j++) {
      const gq = dQRaw[off + j];
      const gk = dKRaw[off + j];
      const gv = dVRaw[off + j];
      for (let i = 0; i < D; i++) {
        const xi = lc.ln1Out[off + i];
        gl.wq[i * D + j] += xi * gq;
        gl.wk[i * D + j] += xi * gk;
        gl.wv[i * D + j] += xi * gv;
        dLn1Out[off + i] += gq * lp.wq[i * D + j] + gk * lp.wk[i * D + j] + gv * lp.wv[i * D + j];
      }
    }
  }

  const dXInFromLn1 = layerNormBackward(
    dLn1Out,
    lc.ln1Norm,
    lc.ln1InvStd,
    lp.ln1Gamma,
    gl.ln1Gamma,
    gl.ln1Beta,
    T,
    D
  );
  for (let idx = 0; idx < dXIn.length; idx++) dXIn[idx] += dXInFromLn1[idx];
  return dXIn;
}

export function transformerForward(
  cfg: TransformerConfig,
  weights: ModelWeights,
  tokenIds: number[],
  vocabSize: number
): ForwardCache {
  const T = Math.min(tokenIds.length, cfg.maxSeqLen);
  const seqIds = tokenIds.slice(0, T);
  const D = cfg.dModel;

  const xEmb = new Float64Array(T * D);
  for (let t = 0; t < T; t++) {
    const id = Math.max(0, Math.min(vocabSize - 1, seqIds[t]));
    const eOff = id * D;
    const tOff = t * D;
    for (let i = 0; i < D; i++) xEmb[tOff + i] = weights.tokenEmb[eOff + i];
  }

  let currentX: Float64Array = xEmb;
  const layerCaches: LayerCache[] = [];
  for (let l = 0; l < cfg.nLayers; l++) {
    const lc = forwardSingleLayer(cfg, weights.layers[l], currentX, T);
    layerCaches.push(lc);
    currentX = lc.xOut;
  }

  const lnF = layerNormForward(currentX, weights.lnFGamma, weights.lnFBeta, T, D, cfg.normEps);
  const logits = matMulAddBias(lnF.out, weights.lmHeadW, weights.lmHeadB, T, D, vocabSize);
  const probs = new Float64Array(T * vocabSize);

  for (let t = 0; t < T; t++) {
    const off = t * vocabSize;
    let maxL = -Infinity;
    for (let v = 0; v < vocabSize; v++) {
      if (logits[off + v] > maxL) maxL = logits[off + v];
    }
    let sumExp = 0;
    for (let v = 0; v < vocabSize; v++) {
      const e = Math.exp(Math.max(-45, Math.min(45, logits[off + v] - maxL)));
      probs[off + v] = e;
      sumExp += e;
    }
    const inv = sumExp > 0 ? 1 / sumExp : 1 / vocabSize;
    for (let v = 0; v < vocabSize; v++) probs[off + v] *= inv;
  }

  return {
    seqLen: T,
    tokenIds: seqIds,
    xEmb,
    layers: layerCaches,
    lnFMean: lnF.mean,
    lnFInvStd: lnF.invStd,
    lnFNorm: lnF.norm,
    lnFOut: lnF.out,
    logits,
    probs,
  };
}

// --- 5. Analitik Geri Yayılım + Gerçek Activation Checkpointing + KV-Cache ---

export function transformerBackwardFromLogitGrad(
  cfg: TransformerConfig,
  weights: ModelWeights,
  grads: ModelWeights,
  cache: ForwardCache,
  dLogits: Float64Array,
  vocabSize: number
): void {
  const T = cache.seqLen;
  const D = cfg.dModel;

  const dLnFOut = new Float64Array(T * D);
  for (let t = 0; t < T; t++) {
    const lOff = t * vocabSize;
    const xOff = t * D;
    for (let v = 0; v < vocabSize; v++) {
      const dl = dLogits[lOff + v];
      if (dl === 0) continue;
      grads.lmHeadB[v] += dl;
      for (let i = 0; i < D; i++) {
        grads.lmHeadW[i * vocabSize + v] += cache.lnFOut[xOff + i] * dl;
        dLnFOut[xOff + i] += dl * weights.lmHeadW[i * vocabSize + v];
      }
    }
  }

  let dCurrentX = layerNormBackward(
    dLnFOut,
    cache.lnFNorm,
    cache.lnFInvStd,
    weights.lnFGamma,
    grads.lnFGamma,
    grads.lnFBeta,
    T,
    D
  );

  for (let l = cfg.nLayers - 1; l >= 0; l--) {
    dCurrentX = backwardSingleLayer(cfg, weights.layers[l], grads.layers[l], cache.layers[l], dCurrentX, T);
  }

  for (let t = 0; t < T; t++) {
    const id = Math.max(0, Math.min(vocabSize - 1, cache.tokenIds[t]));
    const eOff = id * D;
    const tOff = t * D;
    for (let i = 0; i < D; i++) {
      grads.tokenEmb[eOff + i] += dCurrentX[tOff + i];
    }
  }
}

/**
 * Gerçek Activation Checkpointing (Gradient Checkpointing):
 * İleri yayılımda yalnızca her katmanın giriş vektörü (xIn) saklanır; ara Q/K/V,
 * Attention skorları ve FFN matrisleri atılır ve geri yayılımda katman başına
 * yeniden hesaplanarak tepe aktivasyon belleği ciddi biçimde düşürülür.
 */
export function transformerForwardAndBackwardCheckpointed(
  cfg: TransformerConfig,
  weights: ModelWeights,
  grads: ModelWeights,
  tokenIds: number[],
  vocabSize: number,
  lossStartPos = 0,
  scaleWeight = 1
): { loss: number; activePositions: number } {
  const T = Math.min(tokenIds.length, cfg.maxSeqLen);
  const seqIds = tokenIds.slice(0, T);
  const D = cfg.dModel;

  const layerInputs: Float64Array[] = [];
  let currentX: Float64Array = new Float64Array(T * D);
  for (let t = 0; t < T; t++) {
    const id = Math.max(0, Math.min(vocabSize - 1, seqIds[t]));
    const eOff = id * D;
    const tOff = t * D;
    for (let i = 0; i < D; i++) currentX[tOff + i] = weights.tokenEmb[eOff + i];
  }

  for (let l = 0; l < cfg.nLayers; l++) {
    layerInputs.push(currentX);
    const tmp = forwardSingleLayer(cfg, weights.layers[l], currentX, T);
    currentX = tmp.xOut;
    // tmp referansı döngü sonunda GC için serbest kalır — ara aktivasyonlar tutulmaz!
  }

  const lnF = layerNormForward(currentX, weights.lnFGamma, weights.lnFBeta, T, D, cfg.normEps);
  const logits = matMulAddBias(lnF.out, weights.lmHeadW, weights.lmHeadB, T, D, vocabSize);
  const probs = new Float64Array(T * vocabSize);
  for (let t = 0; t < T; t++) {
    const off = t * vocabSize;
    let maxL = -Infinity;
    for (let v = 0; v < vocabSize; v++) if (logits[off + v] > maxL) maxL = logits[off + v];
    let sumExp = 0;
    for (let v = 0; v < vocabSize; v++) {
      const e = Math.exp(Math.max(-45, Math.min(45, logits[off + v] - maxL)));
      probs[off + v] = e;
      sumExp += e;
    }
    const inv = sumExp > 0 ? 1 / sumExp : 1 / vocabSize;
    for (let v = 0; v < vocabSize; v++) probs[off + v] *= inv;
  }

  let active = 0;
  for (let t = Math.max(0, lossStartPos); t < T - 1; t++) active++;
  if (active === 0) return { loss: 0, activePositions: 0 };

  const dLogits = new Float64Array(T * vocabSize);
  let lossSum = 0;
  const invN = scaleWeight / active;
  for (let t = Math.max(0, lossStartPos); t < T - 1; t++) {
    const targetId = Math.max(0, Math.min(vocabSize - 1, seqIds[t + 1]));
    const off = t * vocabSize;
    const pTarget = Math.max(1e-12, probs[off + targetId]);
    lossSum += -Math.log(pTarget);
    for (let v = 0; v < vocabSize; v++) {
      dLogits[off + v] = (probs[off + v] - (v === targetId ? 1 : 0)) * invN;
    }
  }

  const dLnFOut = new Float64Array(T * D);
  for (let t = 0; t < T; t++) {
    const lOff = t * vocabSize;
    const xOff = t * D;
    for (let v = 0; v < vocabSize; v++) {
      const dl = dLogits[lOff + v];
      if (dl === 0) continue;
      grads.lmHeadB[v] += dl;
      for (let i = 0; i < D; i++) {
        grads.lmHeadW[i * vocabSize + v] += lnF.out[xOff + i] * dl;
        dLnFOut[xOff + i] += dl * weights.lmHeadW[i * vocabSize + v];
      }
    }
  }

  let dCurrentX = layerNormBackward(
    dLnFOut,
    lnF.norm,
    lnF.invStd,
    weights.lnFGamma,
    grads.lnFGamma,
    grads.lnFBeta,
    T,
    D
  );

  // Katmanları ters sırada recompute + backward!
  for (let l = cfg.nLayers - 1; l >= 0; l--) {
    const recomputed = forwardSingleLayer(cfg, weights.layers[l], layerInputs[l], T);
    dCurrentX = backwardSingleLayer(cfg, weights.layers[l], grads.layers[l], recomputed, dCurrentX, T);
  }

  for (let t = 0; t < T; t++) {
    const id = Math.max(0, Math.min(vocabSize - 1, seqIds[t]));
    const eOff = id * D;
    const tOff = t * D;
    for (let i = 0; i < D; i++) {
      grads.tokenEmb[eOff + i] += dCurrentX[tOff + i];
    }
  }

  return { loss: lossSum / active, activePositions: active };
}

export function createKvCache(cfg: TransformerConfig, maxLen = 256): KvCache {
  const D = cfg.dModel;
  return {
    maxLen,
    length: 0,
    layers: Array.from({ length: cfg.nLayers }, () => ({
      k: new Float64Array(maxLen * D),
      v: new Float64Array(maxLen * D),
    })),
  };
}

/**
 * Gerçek KV-Cache İleri Yayılımı (Tek token decode veya prefill):
 * Geçmiş tokenların K (RoPE uygulanmış) ve V vektörleri önbellekte tutulur;
 * her yeni token yalnızca 1×D projeksiyon ve 1×(pos+1) attention hesaplar.
 */
export function transformerStepWithKvCache(
  cfg: TransformerConfig,
  weights: ModelWeights,
  kv: KvCache,
  newTokenId: number,
  vocabSize: number
): Float64Array {
  const D = cfg.dModel;
  const H = cfg.nHeads;
  const dk = cfg.headDim;
  const F = cfg.dFF;
  const scale = 1 / Math.sqrt(dk);
  const pos = kv.length;
  if (pos >= kv.maxLen) throw new Error(`KV-Cache kapasitesi aşıldı (${kv.maxLen}).`);

  const id = Math.max(0, Math.min(vocabSize - 1, newTokenId));
  let x = new Float64Array(D);
  for (let i = 0; i < D; i++) x[i] = weights.tokenEmb[id * D + i];

  for (let l = 0; l < cfg.nLayers; l++) {
    const lp = weights.layers[l];
    const cl = kv.layers[l];
    const ln1 = layerNormForward(x, lp.ln1Gamma, lp.ln1Beta, 1, D, cfg.normEps);

    const q = matMulAddBias(ln1.out, lp.wq, null, 1, D, D);
    const k = matMulAddBias(ln1.out, lp.wk, null, 1, D, D);
    const v = matMulAddBias(ln1.out, lp.wv, null, 1, D, D);

    for (let h = 0; h < H; h++) {
      applyRopeInPlace(q, h * dk, pos, dk, cfg.ropeBase, false);
      applyRopeInPlace(k, h * dk, pos, dk, cfg.ropeBase, false);
    }

    // Cache'e yaz
    cl.k.set(k, pos * D);
    cl.v.set(v, pos * D);

    const attnConcat = new Float64Array(D);
    const seqLenNow = pos + 1;
    const scores = new Float64Array(seqLenNow);

    for (let h = 0; h < H; h++) {
      const hOff = h * dk;
      let maxS = -Infinity;
      for (let j = 0; j < seqLenNow; j++) {
        let dot = 0;
        const kOff = j * D + hOff;
        for (let d = 0; d < dk; d++) dot += q[hOff + d] * cl.k[kOff + d];
        const s = dot * scale;
        scores[j] = s;
        if (s > maxS) maxS = s;
      }
      let sumE = 0;
      for (let j = 0; j < seqLenNow; j++) {
        const e = Math.exp(Math.max(-45, Math.min(45, scores[j] - maxS)));
        scores[j] = e;
        sumE += e;
      }
      const inv = sumE > 0 ? 1 / sumE : 1;
      for (let d = 0; d < dk; d++) {
        let acc = 0;
        for (let j = 0; j < seqLenNow; j++) {
          acc += scores[j] * inv * cl.v[j * D + hOff + d];
        }
        attnConcat[hOff + d] = acc;
      }
    }

    const attnProj = matMulAddBias(attnConcat, lp.wo, null, 1, D, D);
    const xMid = new Float64Array(D);
    for (let i = 0; i < D; i++) xMid[i] = x[i] + attnProj[i];

    const ln2 = layerNormForward(xMid, lp.ln2Gamma, lp.ln2Beta, 1, D, cfg.normEps);
    const ffPre = matMulAddBias(ln2.out, lp.w1, lp.b1, 1, D, F);
    const ffAct = new Float64Array(F);
    for (let i = 0; i < F; i++) ffAct[i] = geluForward(ffPre[i]);
    const ffOut = matMulAddBias(ffAct, lp.w2, lp.b2, 1, F, D);

    const xOut = new Float64Array(D);
    for (let i = 0; i < D; i++) xOut[i] = xMid[i] + ffOut[i];
    x = xOut;
  }

  kv.length = pos + 1;
  const lnF = layerNormForward(x, weights.lnFGamma, weights.lnFBeta, 1, D, cfg.normEps);
  return matMulAddBias(lnF.out, weights.lmHeadW, weights.lmHeadB, 1, D, vocabSize);
}

export function computeSequenceLossAndGrad(
  cache: ForwardCache,
  vocabSize: number,
  lossStartPos = 0,
  scaleWeight = 1
): { loss: number; dLogits: Float64Array; activePositions: number } {
  const T = cache.seqLen;
  const dLogits = new Float64Array(T * vocabSize);
  let active = 0;
  for (let t = Math.max(0, lossStartPos); t < T - 1; t++) active++;
  if (active === 0) return { loss: 0, dLogits, activePositions: 0 };

  let lossSum = 0;
  const invN = scaleWeight / active;
  for (let t = Math.max(0, lossStartPos); t < T - 1; t++) {
    const targetId = Math.max(0, Math.min(vocabSize - 1, cache.tokenIds[t + 1]));
    const off = t * vocabSize;
    const pTarget = Math.max(1e-12, cache.probs[off + targetId]);
    lossSum += -Math.log(pTarget);
    // Legendary gradient identity: dL / dz_i = (p_i - y_i) / N
    for (let v = 0; v < vocabSize; v++) {
      dLogits[off + v] = (cache.probs[off + v] - (v === targetId ? 1 : 0)) * invN;
    }
  }

  return { loss: lossSum / active, dLogits, activePositions: active };
}

function sequenceLogProb(cache: ForwardCache, vocabSize: number, startPos: number): number {
  let sum = 0;
  for (let t = Math.max(0, startPos); t < cache.seqLen - 1; t++) {
    const targetId = Math.max(0, Math.min(vocabSize - 1, cache.tokenIds[t + 1]));
    const p = Math.max(1e-12, cache.probs[t * vocabSize + targetId]);
    sum += Math.log(p);
  }
  return sum;
}

// --- 6. Optimizer: SGD / Adam / AdamW ---

export function computeGradNorm(refs: FlatParamRef[]): number {
  let sq = 0;
  for (const r of refs) {
    for (let i = 0; i < r.grad.length; i++) sq += r.grad[i] * r.grad[i];
  }
  return Math.sqrt(sq);
}

export function applyOptimizerStep(
  refs: FlatParamRef[],
  kind: OptimizerKind,
  step: number,
  lr: number,
  weightDecay = 0.01,
  clipNorm = 5.0
): number {
  const gNorm = computeGradNorm(refs);
  const clipScale = gNorm > clipNorm ? clipNorm / gNorm : 1.0;

  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;
  const b1Corr = 1 - Math.pow(beta1, Math.max(1, step));
  const b2Corr = 1 - Math.pow(beta2, Math.max(1, step));

  for (const r of refs) {
    const { data, grad, m, v, decay } = r;
    for (let i = 0; i < data.length; i++) {
      const g = grad[i] * clipScale;
      if (kind === 'sgd') {
        const effG = decay ? g + weightDecay * data[i] : g;
        data[i] -= lr * effG;
      } else if (kind === 'adam') {
        const effG = decay ? g + weightDecay * data[i] : g;
        m[i] = beta1 * m[i] + (1 - beta1) * effG;
        v[i] = beta2 * v[i] + (1 - beta2) * effG * effG;
        const mHat = m[i] / b1Corr;
        const vHat = v[i] / b2Corr;
        data[i] -= lr * (mHat / (Math.sqrt(vHat) + eps));
      } else {
        // AdamW: decoupled weight decay!
        if (decay) data[i] *= 1 - lr * weightDecay;
        m[i] = beta1 * m[i] + (1 - beta1) * g;
        v[i] = beta2 * v[i] + (1 - beta2) * g * g;
        const mHat = m[i] / b1Corr;
        const vHat = v[i] / b2Corr;
        data[i] -= lr * (mHat / (Math.sqrt(vHat) + eps));
      }
      grad[i] = 0;
    }
  }
  return gNorm;
}

// --- 6b. Ölçekleme Yardımcıları: Sliding Window, Length-Bucket Batching, Cosine Warmup, Flat Transfer ---

export function computeScheduledLr(
  stepIdx: number,
  totalSteps: number,
  peakLr: number,
  warmupSteps = 3,
  minLrRatio = 0.1
): number {
  const s = Math.max(0, stepIdx);
  const w = Math.max(0, Math.min(totalSteps, warmupSteps));
  if (w > 0 && s < w) {
    return Math.max(peakLr * 0.1, peakLr * ((s + 1) / w));
  }
  const denom = Math.max(1, totalSteps - w);
  const progress = Math.min(1, Math.max(0, (s - w) / denom));
  const cosine = 0.5 * (1 + Math.cos(Math.PI * progress));
  return peakLr * (minLrRatio + (1 - minLrRatio) * cosine);
}

/**
 * Uzun belgeleri sessizce kesmek (truncate) yerine kayan pencere (sliding window)
 * ile maxSeqLen boyutunda örtüşen eğitim bloklarına böler.
 */
export function chunkSequenceSlidingWindow(
  ids: number[],
  maxSeqLen: number,
  stride?: number
): number[][] {
  if (ids.length < 2) return [];
  if (ids.length <= maxSeqLen) return [ids];
  const step = Math.max(1, Math.min(maxSeqLen - 1, stride ?? Math.floor(maxSeqLen * 0.75)));
  const chunks: number[][] = [];
  for (let start = 0; start < ids.length - 1; start += step) {
    const end = Math.min(ids.length, start + maxSeqLen);
    const slice = ids.slice(start, end);
    if (slice.length >= 2) chunks.push(slice);
    if (end === ids.length) break;
  }
  return chunks;
}

/**
 * Dinamik Uzunluk Gruplamalı (Length-Sorted Bucket) Mini-Batching:
 * Benzer uzunluktaki dizileri aynı batch'e koyarak gereksiz dolgu (padding) oranını
 * en aza indirir ve gerçek paddingWastePct yüzdesini raporlar.
 */
export function bucketAndBatchSequences(
  sequences: number[][],
  batchSize: number,
  seed?: number
): { batches: number[][][]; paddingWastePct: number } {
  if (sequences.length === 0) return { batches: [], paddingWastePct: 0 };
  const sorted = [...sequences].sort((a, b) => a.length - b.length);
  const batches: number[][][] = [];
  let totalActual = 0;
  let totalPadded = 0;

  for (let i = 0; i < sorted.length; i += Math.max(1, batchSize)) {
    const chunk = sorted.slice(i, i + Math.max(1, batchSize));
    const maxLen = Math.max(...chunk.map((s) => s.length));
    for (const seq of chunk) totalActual += seq.length;
    totalPadded += chunk.length * maxLen;
    batches.push(chunk);
  }

  // Deterministik veya rastgele batch karıştırma (sıralı uzunluk yanlılığını önler)
  if (seed !== undefined && batches.length > 1) {
    let s = seed >>> 0 || 1;
    for (let i = batches.length - 1; i > 0; i--) {
      s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
      const j = s % (i + 1);
      const tmp = batches[i];
      batches[i] = batches[j];
      batches[j] = tmp;
    }
  }

  const paddingWastePct =
    totalPadded > 0 ? Number((((totalPadded - totalActual) / totalPadded) * 100).toFixed(2)) : 0;
  return { batches, paddingWastePct };
}

export function exportFlatWeights(w: ModelWeights): Float64Array {
  const dummy = createZeroGrads(w);
  const refs = collectParamRefs(w, dummy, dummy, dummy);
  const total = refs.reduce((s, r) => s + r.data.length, 0);
  const flat = new Float64Array(total);
  let off = 0;
  for (const r of refs) {
    flat.set(r.data, off);
    off += r.data.length;
  }
  return flat;
}

export function importFlatWeights(flat: Float64Array, target: ModelWeights): void {
  const dummy = createZeroGrads(target);
  const refs = collectParamRefs(target, dummy, dummy, dummy);
  let off = 0;
  for (const r of refs) {
    r.data.set(flat.subarray(off, off + r.data.length));
    off += r.data.length;
  }
}

export function evaluateDatasetLoss(
  cfg: TransformerConfig,
  weights: ModelWeights,
  encodedSeqs: number[][],
  vocabSize: number
): { loss: number; perplexity: number; tokensEvaluated: number } {
  if (encodedSeqs.length === 0) return { loss: 0, perplexity: 1, tokensEvaluated: 0 };
  let totalWeightedLoss = 0;
  let totalTokens = 0;
  for (const ids of encodedSeqs) {
    if (ids.length < 2) continue;
    const cache = transformerForward(cfg, weights, ids, vocabSize);
    const active = cache.seqLen - 1;
    if (active <= 0) continue;
    let seqLossSum = 0;
    for (let t = 0; t < active; t++) {
      const targetId = Math.max(0, Math.min(vocabSize - 1, cache.tokenIds[t + 1]));
      const pTarget = Math.max(1e-12, cache.probs[t * vocabSize + targetId]);
      seqLossSum += -Math.log(pTarget);
    }
    totalWeightedLoss += seqLossSum;
    totalTokens += active;
  }
  const meanLoss = totalTokens > 0 ? totalWeightedLoss / totalTokens : 0;
  return {
    loss: Number(meanLoss.toFixed(4)),
    perplexity: Number(Math.exp(Math.min(12, meanLoss)).toFixed(2)),
    tokensEvaluated: totalTokens,
  };
}

export function getHardwareCapabilities(): HardwareCapabilities {
  const cpus = Math.max(1, os.cpus().length);
  const totalMemMb = Math.round(os.totalmem() / 1048576);
  const freeMemMb = Math.round(os.freemem() / 1048576);
  return {
    cpuCores: cpus,
    totalMemMb,
    freeMemMb,
    nodeVersion: process.version,
    platform: `${os.platform()}/${os.arch()}`,
    gpuAvailable: false,
    gpuNote:
      'Bu sunucu ortamında CUDA/GPU donanımı yok. Gerçek dağıtık eğitim Node.js worker_threads ile çok çekirdekli CPU Data-Parallel All-Reduce üzerinde yürütülür.',
    distributedBackend: 'node:worker_threads-allreduce',
    maxRecommendedWorkers: Math.min(8, Math.max(2, cpus)),
  };
}

export function computeMemoryReport(
  cfg: TransformerConfig,
  weights: ModelWeights,
  seqLen = cfg.maxSeqLen,
  batchSize = 4
): MemoryReport {
  const paramCount = countParameters(weights);
  // Float64Array = 8 byte/eleman (AdamW m + v = 2x ek bellek)
  const paramMemoryKb = Number(((paramCount * 8) / 1024).toFixed(1));
  const optimizerMemoryKb = Number(((paramCount * 8 * 2) / 1024).toFixed(1));
  const D = cfg.dModel;
  const H = cfg.nHeads;
  const F = cfg.dFF;
  const T = Math.min(seqLen, cfg.maxSeqLen);
  const floatsPerLayerStd =
    T * D * 12 + // xIn, ln1Norm/Out, q/k/vRaw, q/kRope, attnConcat/Proj, xMid, ln2Norm/Out
    H * T * T * 3 + // attnScoresRaw/Masked/Weights
    T * F * 2; // ffPre, ffAct
  const stdFloats = batchSize * cfg.nLayers * floatsPerLayerStd;
  // Activation checkpointing yalnızca katman girdisi + 1 aktif katmanın geçici belleğini tutar
  const ckptFloats = batchSize * (cfg.nLayers * T * D + floatsPerLayerStd);
  const stdKb = Number(((stdFloats * 8) / 1024).toFixed(1));
  const ckptKb = Number(((ckptFloats * 8) / 1024).toFixed(1));
  const saving = stdKb > 0 ? Number((((stdKb - ckptKb) / stdKb) * 100).toFixed(1)) : 0;
  const mem = process.memoryUsage();
  return {
    paramCount,
    paramMemoryKb,
    optimizerMemoryKb,
    estimatedStandardActivationKb: stdKb,
    estimatedCheckpointedActivationKb: ckptKb,
    activationSavingPct: Math.max(0, saving),
    processHeapUsedMb: Number((mem.heapUsed / 1048576).toFixed(1)),
    processRssMb: Number((mem.rss / 1048576).toFixed(1)),
  };
}

// --- 7. SQLite Kalıcılık ---

export interface EngineState {
  cfg: TransformerConfig;
  bpe: BpeModel;
  weights: ModelWeights;
  adamM: ModelWeights;
  adamV: ModelWeights;
  step: number;
  totalTokensTrained: number;
  currentLoss: number;
  lastValLoss: number | null;
  lastTestLoss: number | null;
  bestValLoss: number | null;
  bestStep: number | null;
  lastGradNorm: number;
  lastOptimizer: OptimizerKind;
  lastLr: number;
}

let dbInst: DatabaseSync | null = null;
let dbPathCurrent: string | null = null;
let cachedEngine: EngineState | null = null;

function resolveDbPath(): string {
  const envCustom = process.env.TRANSFORMER_DB_PATH?.trim();
  if (envCustom) return envCustom;
  return path.resolve(process.cwd(), 'data', 'transformer_gpt.db');
}

function f64ToBlob(arr: Float64Array): Buffer {
  const f32 = new Float32Array(arr.length);
  for (let i = 0; i < arr.length; i++) f32[i] = arr[i];
  return Buffer.from(f32.buffer, f32.byteOffset, f32.byteLength);
}

function blobToF64(raw: unknown, len: number): Float64Array {
  const out = new Float64Array(len);
  if (!raw) return out;
  const buf = raw instanceof Uint8Array ? raw : Buffer.from(raw as ArrayBuffer);
  const f32 = new Float32Array(Math.floor(buf.byteLength / 4));
  new Uint8Array(f32.buffer).set(buf.subarray(0, f32.byteLength * 4));
  for (let i = 0; i < Math.min(len, f32.length); i++) out[i] = f32[i];
  return out;
}

function serializeWeights(w: ModelWeights): Buffer {
  const dummy = createZeroGrads(w);
  const refs = collectParamRefs(w, dummy, dummy, dummy);
  const totalFloats = refs.reduce((s, r) => s + r.data.length, 0);
  const merged = new Float64Array(totalFloats);
  let off = 0;
  for (const r of refs) {
    merged.set(r.data, off);
    off += r.data.length;
  }
  return f64ToBlob(merged);
}

function deserializeWeights(raw: unknown, target: ModelWeights): void {
  const dummy = createZeroGrads(target);
  const refs = collectParamRefs(target, dummy, dummy, dummy);
  const totalFloats = refs.reduce((s, r) => s + r.data.length, 0);
  const merged = blobToF64(raw, totalFloats);
  let off = 0;
  for (const r of refs) {
    r.data.set(merged.subarray(off, off + r.data.length));
    off += r.data.length;
  }
}

export function ensureDb(): DatabaseSync {
  const target = resolveDbPath();
  if (dbInst && dbPathCurrent === target) return dbInst;
  if (dbInst) {
    try {
      dbInst.close();
    } catch {
      // ignore
    }
    dbInst = null;
    cachedEngine = null;
  }
  if (target !== ':memory:') fs.mkdirSync(path.dirname(target), { recursive: true });
  const db = new DatabaseSync(target);
  if (target !== ':memory:') db.exec('PRAGMA journal_mode = WAL;');
  db.exec(`
    CREATE TABLE IF NOT EXISTS gpt_meta (
      key TEXT PRIMARY KEY,
      value TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS gpt_checkpoint (
      id TEXT PRIMARY KEY,
      vocab_json TEXT NOT NULL,
      merges_json TEXT NOT NULL,
      weights_blob BLOB NOT NULL,
      m_blob BLOB NOT NULL,
      v_blob BLOB NOT NULL,
      updated_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS gpt_best_checkpoint (
      id TEXT PRIMARY KEY,
      step INTEGER NOT NULL,
      val_loss REAL NOT NULL,
      weights_blob BLOB NOT NULL,
      updated_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS gpt_corpus (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      text TEXT NOT NULL,
      created_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS gpt_dataset (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      split TEXT NOT NULL,
      text TEXT NOT NULL,
      created_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS gpt_sft (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      prompt TEXT NOT NULL,
      response TEXT NOT NULL,
      created_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS gpt_preferences (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      prompt TEXT NOT NULL,
      chosen TEXT NOT NULL,
      rejected TEXT NOT NULL,
      created_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS gpt_history (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      step INTEGER NOT NULL,
      stage TEXT NOT NULL,
      optimizer TEXT NOT NULL,
      loss REAL NOT NULL,
      val_loss REAL,
      perplexity REAL NOT NULL,
      grad_norm REAL NOT NULL,
      lr REAL NOT NULL,
      tokens_processed INTEGER NOT NULL,
      created_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS gpt_benchmarks (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      created_at TEXT NOT NULL,
      scaling_exponent REAL NOT NULL,
      compression_gain_pct REAL NOT NULL,
      points_json TEXT NOT NULL
    );
  `);
  // Eski DB şemalarından güvenli geçiş: val_loss sütunu yoksa ekle
  try {
    db.exec('ALTER TABLE gpt_history ADD COLUMN val_loss REAL;');
  } catch {
    // sütun zaten var
  }
  dbInst = db;
  dbPathCurrent = target;
  ensureInitialized(db);
  return db;
}

export function resetTransformerDbForTests(customPath?: string): void {
  if (dbInst) {
    try {
      dbInst.close();
    } catch {
      // ignore
    }
  }
  dbInst = null;
  dbPathCurrent = null;
  cachedEngine = null;
  if (customPath !== undefined) process.env.TRANSFORMER_DB_PATH = customPath;
}

function getMeta(db: DatabaseSync, key: string, fallback = ''): string {
  const row = db.prepare('SELECT value FROM gpt_meta WHERE key = ?').get(key) as
    | { value: string }
    | undefined;
  return row ? row.value : fallback;
}
function setMeta(db: DatabaseSync, key: string, value: string): void {
  db.prepare(
    'INSERT INTO gpt_meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value'
  ).run(key, value);
}

export function saveCheckpoint(db: DatabaseSync, st: EngineState): void {
  const now = new Date().toISOString();
  db.prepare(`
    INSERT INTO gpt_checkpoint (id, vocab_json, merges_json, weights_blob, m_blob, v_blob, updated_at)
    VALUES ('primary', ?, ?, ?, ?, ?, ?)
    ON CONFLICT(id) DO UPDATE SET
      vocab_json = excluded.vocab_json,
      merges_json = excluded.merges_json,
      weights_blob = excluded.weights_blob,
      m_blob = excluded.m_blob,
      v_blob = excluded.v_blob,
      updated_at = excluded.updated_at
  `).run(
    JSON.stringify(st.bpe.vocab),
    JSON.stringify(st.bpe.merges),
    serializeWeights(st.weights),
    serializeWeights(st.adamM),
    serializeWeights(st.adamV),
    now
  );
  setMeta(db, 'step', String(st.step));
  setMeta(db, 'total_tokens', String(st.totalTokensTrained));
  setMeta(db, 'current_loss', String(st.currentLoss));
  setMeta(db, 'last_val_loss', st.lastValLoss === null ? '' : String(st.lastValLoss));
  setMeta(db, 'last_test_loss', st.lastTestLoss === null ? '' : String(st.lastTestLoss));
  setMeta(db, 'best_val_loss', st.bestValLoss === null ? '' : String(st.bestValLoss));
  setMeta(db, 'best_step', st.bestStep === null ? '' : String(st.bestStep));
  setMeta(db, 'last_grad_norm', String(st.lastGradNorm));
  setMeta(db, 'last_optimizer', st.lastOptimizer);
  setMeta(db, 'last_lr', String(st.lastLr));
}

export function saveBestCheckpoint(db: DatabaseSync, st: EngineState, valLoss: number): void {
  const now = new Date().toISOString();
  db.prepare(`
    INSERT INTO gpt_best_checkpoint (id, step, val_loss, weights_blob, updated_at)
    VALUES ('best', ?, ?, ?, ?)
    ON CONFLICT(id) DO UPDATE SET
      step = excluded.step,
      val_loss = excluded.val_loss,
      weights_blob = excluded.weights_blob,
      updated_at = excluded.updated_at
  `).run(st.step, valLoss, serializeWeights(st.weights), now);
  st.bestValLoss = Number(valLoss.toFixed(4));
  st.bestStep = st.step;
  setMeta(db, 'best_val_loss', String(st.bestValLoss));
  setMeta(db, 'best_step', String(st.bestStep));
}

function parseNullableNum(raw: string): number | null {
  if (!raw || raw.trim() === '') return null;
  const n = Number(raw);
  return Number.isFinite(n) ? n : null;
}

export function loadEngine(db: DatabaseSync): EngineState {
  if (cachedEngine) return cachedEngine;
  const row = db
    .prepare('SELECT vocab_json, merges_json, weights_blob, m_blob, v_blob FROM gpt_checkpoint WHERE id = ?')
    .get('primary') as
    | {
        vocab_json: string;
        merges_json: string;
        weights_blob: Uint8Array;
        m_blob: Uint8Array;
        v_blob: Uint8Array;
      }
    | undefined;
  if (!row) {
    throw new Error('Transformer checkpoint bulunamadı.');
  }
  const vocab = JSON.parse(row.vocab_json) as string[];
  const merges = JSON.parse(row.merges_json) as BpeMergeRule[];
  const tokenToId = new Map<string, number>();
  vocab.forEach((t, i) => tokenToId.set(t, i));

  const weights = initWeights(DEFAULT_CONFIG, vocab.length, 20261223);
  const adamM = createZeroGrads(weights);
  const adamV = createZeroGrads(weights);
  deserializeWeights(row.weights_blob, weights);
  deserializeWeights(row.m_blob, adamM);
  deserializeWeights(row.v_blob, adamV);

  const st: EngineState = {
    cfg: DEFAULT_CONFIG,
    bpe: { vocab, tokenToId, merges },
    weights,
    adamM,
    adamV,
    step: Number(getMeta(db, 'step', '0')) || 0,
    totalTokensTrained: Number(getMeta(db, 'total_tokens', '0')) || 0,
    currentLoss: Number(getMeta(db, 'current_loss', '0')) || 0,
    lastValLoss: parseNullableNum(getMeta(db, 'last_val_loss', '')),
    lastTestLoss: parseNullableNum(getMeta(db, 'last_test_loss', '')),
    bestValLoss: parseNullableNum(getMeta(db, 'best_val_loss', '')),
    bestStep: parseNullableNum(getMeta(db, 'best_step', '')),
    lastGradNorm: Number(getMeta(db, 'last_grad_norm', '0')) || 0,
    lastOptimizer: (getMeta(db, 'last_optimizer', 'adamw') as OptimizerKind) || 'adamw',
    lastLr: Number(getMeta(db, 'last_lr', '0.02')) || 0.02,
  };
  cachedEngine = st;
  return st;
}

function seedDatasetRows(db: DatabaseSync, splits: DatasetSplits, now: string): void {
  db.exec('DELETE FROM gpt_dataset; DELETE FROM gpt_corpus;');
  for (const s of splits.train) {
    db.prepare('INSERT INTO gpt_dataset (split, text, created_at) VALUES (?, ?, ?)').run('train', s, now);
    db.prepare('INSERT INTO gpt_corpus (text, created_at) VALUES (?, ?)').run(s, now);
  }
  for (const s of splits.val) {
    db.prepare('INSERT INTO gpt_dataset (split, text, created_at) VALUES (?, ?, ?)').run('val', s, now);
  }
  for (const s of splits.test) {
    db.prepare('INSERT INTO gpt_dataset (split, text, created_at) VALUES (?, ?, ?)').run('test', s, now);
  }
}

export function getDatasetSplits(db: DatabaseSync): DatasetSplits {
  const rows = db.prepare('SELECT split, text FROM gpt_dataset ORDER BY id ASC').all() as unknown as Array<{
    split: string;
    text: string;
  }>;
  if (rows.length > 0) {
    return {
      train: rows.filter((r) => r.split === 'train').map((r) => r.text),
      val: rows.filter((r) => r.split === 'val').map((r) => r.text),
      test: rows.filter((r) => r.split === 'test').map((r) => r.text),
    };
  }
  // Eski DB uyumluluğu: gpt_corpus varsa onu train olarak yükle
  const legacy = (db.prepare('SELECT text FROM gpt_corpus ORDER BY id ASC').all() as unknown as Array<{ text: string }>).map(
    (r) => r.text
  );
  return {
    train: legacy.length > 0 ? legacy : [...DEFAULT_CORPUS],
    val: [...DEFAULT_VAL_CORPUS],
    test: [...DEFAULT_TEST_CORPUS],
  };
}

function ensureInitialized(db: DatabaseSync): void {
  const now = new Date().toISOString();
  // Eski gpt_boot_v1 veritabanında bağımsız val/test splitleri yoksa sessizce doldur
  const existingSplitCount = (
    db.prepare('SELECT COUNT(*) AS cnt FROM gpt_dataset').get() as unknown as { cnt: number }
  ).cnt;
  if (getMeta(db, 'gpt_boot_v1', '') === 'true') {
    if (existingSplitCount === 0) {
      const splits = getDatasetSplits(db);
      seedDatasetRows(db, splits, now);
    }
    return;
  }

  seedDatasetRows(db, { train: DEFAULT_CORPUS, val: DEFAULT_VAL_CORPUS, test: DEFAULT_TEST_CORPUS }, now);
  for (const p of DEFAULT_SFT_PAIRS) {
    db.prepare('INSERT INTO gpt_sft (prompt, response, created_at) VALUES (?, ?, ?)').run(p.prompt, p.response, now);
  }
  for (const pref of DEFAULT_PREFERENCE_PAIRS) {
    db.prepare('INSERT INTO gpt_preferences (prompt, chosen, rejected, created_at) VALUES (?, ?, ?, ?)').run(
      pref.prompt,
      pref.chosen,
      pref.rejected,
      now
    );
  }

  // SIFIR VERİ SIZINTISI: BPE sözlüğü YALNIZCA eğitim (train) seti üzerinde eğitilir!
  const bpe = trainBpeTokenizer(DEFAULT_CORPUS, 64);
  const weights = initWeights(DEFAULT_CONFIG, bpe.vocab.length, 20261223);
  const adamM = createZeroGrads(weights);
  const adamV = createZeroGrads(weights);

  const trainSeqs = DEFAULT_CORPUS.flatMap((line) =>
    chunkSequenceSlidingWindow(encodeBpe(bpe, line, true).ids, DEFAULT_CONFIG.maxSeqLen)
  );
  const valSeqs = DEFAULT_VAL_CORPUS.flatMap((line) =>
    chunkSequenceSlidingWindow(encodeBpe(bpe, line, true).ids, DEFAULT_CONFIG.maxSeqLen)
  );
  const initTrainEval = evaluateDatasetLoss(DEFAULT_CONFIG, weights, trainSeqs, bpe.vocab.length);
  const initValEval = evaluateDatasetLoss(DEFAULT_CONFIG, weights, valSeqs, bpe.vocab.length);

  const st: EngineState = {
    cfg: DEFAULT_CONFIG,
    bpe,
    weights,
    adamM,
    adamV,
    step: 0,
    totalTokensTrained: 0,
    currentLoss: initTrainEval.loss,
    lastValLoss: initValEval.loss,
    lastTestLoss: null,
    bestValLoss: initValEval.loss,
    bestStep: 0,
    lastGradNorm: 0,
    lastOptimizer: 'adamw',
    lastLr: 0.02,
  };
  saveCheckpoint(db, st);
  saveBestCheckpoint(db, st, initValEval.loss);
  db.prepare(`
    INSERT INTO gpt_history (step, stage, optimizer, loss, val_loss, perplexity, grad_norm, lr, tokens_processed, created_at)
    VALUES (0, 'pretrain', 'adamw', ?, ?, ?, 0, 0.02, 0, ?)
  `).run(initTrainEval.loss, initValEval.loss, initTrainEval.perplexity, now);

  setMeta(db, 'gpt_boot_v1', 'true');
  cachedEngine = st;
}

// --- 8. Eğitim: Pretrain, SFT (Prompt-Masked) ve DPO (Tercih Optimizasyonu) ---

function getCorpusLines(db: DatabaseSync): string[] {
  const rows = db.prepare('SELECT text FROM gpt_corpus ORDER BY id ASC').all() as unknown as Array<{ text: string }>;
  return rows.map((r) => r.text);
}

export function updateDatasetSplits(params: {
  train: string[];
  val?: string[];
  test?: string[];
  targetMerges?: number;
}): TransformerStatusSnapshot {
  const db = ensureDb();
  const cleanTrain = params.train.map((l) => l.trim()).filter((l) => l.length >= 2).slice(0, 400);
  if (cleanTrain.length === 0) throw new Error('En az bir eğitim (train) cümlesi gereklidir.');

  const currentSplits = getDatasetSplits(db);
  const cleanVal = (params.val ? params.val : currentSplits.val)
    .map((l) => l.trim())
    .filter((l) => l.length >= 2)
    .slice(0, 120);
  const cleanTest = (params.test ? params.test : currentSplits.test)
    .map((l) => l.trim())
    .filter((l) => l.length >= 2)
    .slice(0, 120);

  const now = new Date().toISOString();
  seedDatasetRows(db, { train: cleanTrain, val: cleanVal, test: cleanTest }, now);
  db.exec('DELETE FROM gpt_history; DELETE FROM gpt_best_checkpoint;');

  // SIFIR VERİ SIZINTISI: BPE sözlüğü YALNIZCA eğitim (train) verisi üzerinde eğitilir!
  const targetMerges = Math.max(8, Math.min(256, params.targetMerges ?? 64));
  const bpe = trainBpeTokenizer(cleanTrain, targetMerges);
  const weights = initWeights(DEFAULT_CONFIG, bpe.vocab.length, 20261223);
  const adamM = createZeroGrads(weights);
  const adamV = createZeroGrads(weights);

  const trainSeqs = cleanTrain.flatMap((line) =>
    chunkSequenceSlidingWindow(encodeBpe(bpe, line, true).ids, DEFAULT_CONFIG.maxSeqLen)
  );
  const valSeqs = cleanVal.flatMap((line) =>
    chunkSequenceSlidingWindow(encodeBpe(bpe, line, true).ids, DEFAULT_CONFIG.maxSeqLen)
  );
  const initTrain = evaluateDatasetLoss(DEFAULT_CONFIG, weights, trainSeqs, bpe.vocab.length);
  const initVal = evaluateDatasetLoss(DEFAULT_CONFIG, weights, valSeqs, bpe.vocab.length);

  const st: EngineState = {
    cfg: DEFAULT_CONFIG,
    bpe,
    weights,
    adamM,
    adamV,
    step: 0,
    totalTokensTrained: 0,
    currentLoss: initTrain.loss,
    lastValLoss: cleanVal.length > 0 ? initVal.loss : null,
    lastTestLoss: null,
    bestValLoss: cleanVal.length > 0 ? initVal.loss : null,
    bestStep: cleanVal.length > 0 ? 0 : null,
    lastGradNorm: 0,
    lastOptimizer: 'adamw',
    lastLr: 0.02,
  };
  saveCheckpoint(db, st);
  if (cleanVal.length > 0) saveBestCheckpoint(db, st, initVal.loss);
  db.prepare(`
    INSERT INTO gpt_history (step, stage, optimizer, loss, val_loss, perplexity, grad_norm, lr, tokens_processed, created_at)
    VALUES (0, 'pretrain', 'adamw', ?, ?, ?, 0, 0.02, 0, ?)
  `).run(initTrain.loss, st.lastValLoss, initTrain.perplexity, now);

  cachedEngine = st;
  return getTransformerStatus();
}

export function updateCorpusAndRebuildVocab(lines: string[], targetMerges = 64): TransformerStatusSnapshot {
  return updateDatasetSplits({ train: lines, targetMerges });
}

export function encodeSplitsToWindows(
  db: DatabaseSync,
  st: EngineState
): { trainSeqs: number[][]; valSeqs: number[][]; testSeqs: number[][] } {
  const splits = getDatasetSplits(db);
  const maxLen = st.cfg.maxSeqLen;
  return {
    trainSeqs: splits.train.flatMap((l) => chunkSequenceSlidingWindow(encodeBpe(st.bpe, l, true).ids, maxLen)),
    valSeqs: splits.val.flatMap((l) => chunkSequenceSlidingWindow(encodeBpe(st.bpe, l, true).ids, maxLen)),
    testSeqs: splits.test.flatMap((l) => chunkSequenceSlidingWindow(encodeBpe(st.bpe, l, true).ids, maxLen)),
  };
}

export function evaluateIndependentTestSet(): {
  trainLoss: number;
  trainPerplexity: number;
  valLoss: number | null;
  valPerplexity: number | null;
  testLoss: number;
  testPerplexity: number;
  testTokens: number;
  overfitGap: number | null;
  status: TransformerStatusSnapshot;
} {
  const db = ensureDb();
  const st = loadEngine(db);
  const { trainSeqs, valSeqs, testSeqs } = encodeSplitsToWindows(db, st);
  const vocabSize = st.bpe.vocab.length;
  const trEval = evaluateDatasetLoss(st.cfg, st.weights, trainSeqs, vocabSize);
  const vaEval = valSeqs.length > 0 ? evaluateDatasetLoss(st.cfg, st.weights, valSeqs, vocabSize) : null;
  const teEval = evaluateDatasetLoss(st.cfg, st.weights, testSeqs, vocabSize);

  st.currentLoss = trEval.loss;
  st.lastValLoss = vaEval ? vaEval.loss : null;
  st.lastTestLoss = teEval.loss;
  saveCheckpoint(db, st);

  return {
    trainLoss: trEval.loss,
    trainPerplexity: trEval.perplexity,
    valLoss: vaEval ? vaEval.loss : null,
    valPerplexity: vaEval ? vaEval.perplexity : null,
    testLoss: teEval.loss,
    testPerplexity: teEval.perplexity,
    testTokens: teEval.tokensEvaluated,
    overfitGap: vaEval ? Number((vaEval.loss - trEval.loss).toFixed(4)) : null,
    status: getTransformerStatus(),
  };
}

export function restoreBestCheckpoint(): TransformerStatusSnapshot {
  const db = ensureDb();
  const st = loadEngine(db);
  const row = db
    .prepare('SELECT step, val_loss, weights_blob FROM gpt_best_checkpoint WHERE id = ?')
    .get('best') as { step: number; val_loss: number; weights_blob: Uint8Array } | undefined;
  if (!row) throw new Error('Kayıtlı en iyi (best) checkpoint bulunamadı.');
  deserializeWeights(row.weights_blob, st.weights);
  const { trainSeqs, valSeqs } = encodeSplitsToWindows(db, st);
  const trEval = evaluateDatasetLoss(st.cfg, st.weights, trainSeqs, st.bpe.vocab.length);
  const vaEval = valSeqs.length > 0 ? evaluateDatasetLoss(st.cfg, st.weights, valSeqs, st.bpe.vocab.length) : null;
  st.currentLoss = trEval.loss;
  st.lastValLoss = vaEval ? vaEval.loss : row.val_loss;
  saveCheckpoint(db, st);
  return getTransformerStatus();
}

export function saveBenchmarkRecord(record: Omit<ScalingBenchmarkRecord, 'id' | 'createdAt'>): ScalingBenchmarkRecord {
  const db = ensureDb();
  const now = new Date().toISOString();
  const res = db
    .prepare(
      'INSERT INTO gpt_benchmarks (created_at, scaling_exponent, compression_gain_pct, points_json) VALUES (?, ?, ?, ?)'
    )
    .run(now, record.corpusScalingExponent, record.tokenizerCompressionGainPct, JSON.stringify(record.points));
  return {
    id: Number(res.lastInsertRowid),
    createdAt: now,
    ...record,
  };
}

function listBenchmarks(db: DatabaseSync): ScalingBenchmarkRecord[] {
  const rows = db
    .prepare('SELECT id, created_at, scaling_exponent, compression_gain_pct, points_json FROM gpt_benchmarks ORDER BY id DESC LIMIT 6')
    .all() as unknown as Array<{
    id: number;
    created_at: string;
    scaling_exponent: number;
    compression_gain_pct: number;
    points_json: string;
  }>;
  return rows.map((r) => ({
    id: r.id,
    createdAt: r.created_at,
    corpusScalingExponent: r.scaling_exponent,
    tokenizerCompressionGainPct: r.compression_gain_pct,
    points: JSON.parse(r.points_json) as ScalingBenchmarkPoint[],
  }));
}

export function runPretrainSteps(params: {
  steps?: number;
  lr?: number;
  optimizer?: OptimizerKind;
  weightDecay?: number;
  batchSize?: number;
  accumSteps?: number;
  bucketBatching?: boolean;
  gradientCheckpointing?: boolean;
  warmupSteps?: number;
  cosineSchedule?: boolean;
}): {
  stepsRun: number;
  lossBefore: number;
  lossAfter: number;
  trainLossAfter: number;
  lastBatchPreUpdateLoss: number;
  valLossBefore: number | null;
  valLossAfter: number | null;
  valPerplexityAfter: number | null;
  overfitGap: number | null;
  bestCheckpointUpdated: boolean;
  perplexityAfter: number;
  gradNorm: number;
  effectiveBatchSize: number;
  paddingWastePct: number;
  tokensPerSec: number;
  durationMs: number;
  usedGradientCheckpointing: boolean;
  status: TransformerStatusSnapshot;
} {
  const db = ensureDb();
  const st = loadEngine(db);
  const { trainSeqs, valSeqs } = encodeSplitsToWindows(db, st);
  if (trainSeqs.length === 0) throw new Error('Eğitim (train) kümesi boş.');

  const numSteps = Math.max(1, Math.min(80, params.steps ?? 20));
  const peakLr = Math.max(1e-4, Math.min(0.25, params.lr ?? 0.02));
  const opt: OptimizerKind = params.optimizer ?? 'adamw';
  const wd = Math.max(0, Math.min(0.2, params.weightDecay ?? 0.01));
  const microBatch = Math.max(1, Math.min(trainSeqs.length, params.batchSize ?? Math.min(4, trainSeqs.length)));
  const accumSteps = Math.max(1, Math.min(8, params.accumSteps ?? 1));
  const useBucket = params.bucketBatching !== false;
  const useCkpt = Boolean(params.gradientCheckpointing);
  const useCosine = params.cosineSchedule !== false;
  const warmupSteps = Math.max(0, Math.min(numSteps, params.warmupSteps ?? Math.min(3, Math.floor(numSteps / 4))));
  const vocabSize = st.bpe.vocab.length;

  // GERÇEK EĞİTİM ÖNCESİ DEĞERLENDİRME (tüm Train & Val split üzerinde ileri yayılım)
  const preTrainEval = evaluateDatasetLoss(st.cfg, st.weights, trainSeqs, vocabSize);
  const preValEval = valSeqs.length > 0 ? evaluateDatasetLoss(st.cfg, st.weights, valSeqs, vocabSize) : null;
  const lossBefore = preTrainEval.loss;
  const valLossBefore = preValEval ? preValEval.loss : null;

  let lastBatchPreUpdateLoss = lossBefore;
  let lastGradNorm = 0;
  let totalPaddingWaste = 0;
  let wasteCount = 0;
  let tokensThisRun = 0;
  const tStart = performance.now();

  let bucketed = useBucket
    ? bucketAndBatchSequences(trainSeqs, microBatch, 2026 + st.step)
    : { batches: [], paddingWastePct: 0 };
  let batchCursor = 0;

  for (let s = 0; s < numSteps; s++) {
    const grads = createZeroGrads(st.weights);
    let stepPreLoss = 0;
    let stepTokens = 0;

    for (let a = 0; a < accumSteps; a++) {
      let currentBatch: number[][];
      if (useBucket) {
        if (batchCursor >= bucketed.batches.length) {
          bucketed = bucketAndBatchSequences(trainSeqs, microBatch, 2026 + st.step + a);
          batchCursor = 0;
        }
        currentBatch = bucketed.batches[batchCursor++];
        totalPaddingWaste += bucketed.paddingWastePct;
        wasteCount += 1;
      } else {
        currentBatch = [];
        for (let b = 0; b < microBatch; b++) {
          const idx = ((st.step * accumSteps + a) * microBatch + b) % trainSeqs.length;
          currentBatch.push(trainSeqs[idx]);
        }
      }

      const scaleWeight = 1 / (accumSteps * currentBatch.length);
      for (const ids of currentBatch) {
        if (useCkpt) {
          const out = transformerForwardAndBackwardCheckpointed(
            st.cfg,
            st.weights,
            grads,
            ids,
            vocabSize,
            0,
            scaleWeight
          );
          stepPreLoss += out.loss * scaleWeight;
          stepTokens += out.activePositions;
        } else {
          const cache = transformerForward(st.cfg, st.weights, ids, vocabSize);
          const { loss, dLogits, activePositions } = computeSequenceLossAndGrad(cache, vocabSize, 0, scaleWeight);
          transformerBackwardFromLogitGrad(st.cfg, st.weights, grads, cache, dLogits, vocabSize);
          stepPreLoss += loss * scaleWeight;
          stepTokens += activePositions;
        }
      }
    }

    const effLr = useCosine ? computeScheduledLr(s, numSteps, peakLr, warmupSteps, 0.1) : peakLr;
    st.step += 1;
    const refs = collectParamRefs(st.weights, grads, st.adamM, st.adamV);
    lastGradNorm = applyOptimizerStep(refs, opt, st.step, effLr, wd);
    lastBatchPreUpdateLoss = stepPreLoss;
    tokensThisRun += stepTokens;
    st.totalTokensTrained += stepTokens;
    st.lastGradNorm = Number(lastGradNorm.toFixed(4));
    st.lastOptimizer = opt;
    st.lastLr = Number(effLr.toFixed(6));

    // Ara geçmiş noktalarını güncelleme öncesi batch kaybı yerine son noktada post-update ile kaydet
    if (s < numSteps - 1 && (s + 1) % Math.max(1, Math.floor(numSteps / 10)) === 0) {
      db.prepare(`
        INSERT INTO gpt_history (step, stage, optimizer, loss, val_loss, perplexity, grad_norm, lr, tokens_processed, created_at)
        VALUES (?, 'pretrain', ?, ?, NULL, ?, ?, ?, ?, ?)
      `).run(
        st.step,
        opt,
        Number(stepPreLoss.toFixed(4)),
        Number(Math.exp(Math.min(12, stepPreLoss)).toFixed(2)),
        st.lastGradNorm,
        st.lastLr,
        st.totalTokensTrained,
        new Date().toISOString()
      );
    }
  }

  const durationMs = Math.max(1, Math.round(performance.now() - tStart));
  const tokensPerSec = Math.round((tokensThisRun / durationMs) * 1000);

  // KRİTİK DÜZELTME: Son ağırlık güncellemesinden SONRA tam Train & Val seti yeniden ölçülür!
  const postTrainEval = evaluateDatasetLoss(st.cfg, st.weights, trainSeqs, vocabSize);
  const postValEval = valSeqs.length > 0 ? evaluateDatasetLoss(st.cfg, st.weights, valSeqs, vocabSize) : null;

  st.currentLoss = postTrainEval.loss;
  st.lastValLoss = postValEval ? postValEval.loss : null;

  let bestCheckpointUpdated = false;
  if (postValEval && (st.bestValLoss === null || postValEval.loss < st.bestValLoss)) {
    saveBestCheckpoint(db, st, postValEval.loss);
    bestCheckpointUpdated = true;
  }

  db.prepare(`
    INSERT INTO gpt_history (step, stage, optimizer, loss, val_loss, perplexity, grad_norm, lr, tokens_processed, created_at)
    VALUES (?, 'pretrain', ?, ?, ?, ?, ?, ?, ?, ?)
  `).run(
    st.step,
    opt,
    postTrainEval.loss,
    st.lastValLoss,
    postTrainEval.perplexity,
    st.lastGradNorm,
    st.lastLr,
    st.totalTokensTrained,
    new Date().toISOString()
  );

  saveCheckpoint(db, st);
  return {
    stepsRun: numSteps,
    lossBefore,
    lossAfter: postTrainEval.loss,
    trainLossAfter: postTrainEval.loss,
    lastBatchPreUpdateLoss: Number(lastBatchPreUpdateLoss.toFixed(4)),
    valLossBefore,
    valLossAfter: st.lastValLoss,
    valPerplexityAfter: postValEval ? postValEval.perplexity : null,
    overfitGap: postValEval ? Number((postValEval.loss - postTrainEval.loss).toFixed(4)) : null,
    bestCheckpointUpdated,
    perplexityAfter: postTrainEval.perplexity,
    gradNorm: st.lastGradNorm,
    effectiveBatchSize: microBatch * accumSteps,
    paddingWastePct: wasteCount > 0 ? Number((totalPaddingWaste / wasteCount).toFixed(2)) : 0,
    tokensPerSec,
    durationMs,
    usedGradientCheckpointing: useCkpt,
    status: getTransformerStatus(),
  };
}

export function runSftSteps(params: {
  prompt?: string;
  response?: string;
  steps?: number;
  lr?: number;
}): {
  stepsRun: number;
  lossBefore: number;
  lossAfter: number;
  lastBatchPreUpdateLoss: number;
  status: TransformerStatusSnapshot;
} {
  const db = ensureDb();
  const st = loadEngine(db);
  if (params.prompt?.trim() && params.response?.trim()) {
    db.prepare('INSERT INTO gpt_sft (prompt, response, created_at) VALUES (?, ?, ?)').run(
      params.prompt.trim(),
      params.response.trim(),
      new Date().toISOString()
    );
  }
  const rows = db.prepare('SELECT prompt, response FROM gpt_sft ORDER BY id ASC').all() as unknown as Array<{
    prompt: string;
    response: string;
  }>;
  if (rows.length === 0) throw new Error('SFT çifti bulunamadı.');

  const numSteps = Math.max(1, Math.min(40, params.steps ?? 10));
  const lr = Math.max(1e-4, Math.min(0.15, params.lr ?? 0.015));
  const vocabSize = st.bpe.vocab.length;

  const encodedPairs = rows.map((pair) => {
    const pEnc = encodeBpe(st.bpe, pair.prompt, true).ids.slice(0, -1);
    const rEnc = encodeBpe(st.bpe, pair.response, false).ids;
    const fullIds = [...pEnc, ...rEnc, EOS_ID].slice(0, st.cfg.maxSeqLen);
    return { fullIds, lossStart: Math.max(0, pEnc.length - 1) };
  });

  const evalSftLoss = (): number => {
    let sum = 0;
    for (const pair of encodedPairs) {
      const cache = transformerForward(st.cfg, st.weights, pair.fullIds, vocabSize);
      sum += computeSequenceLossAndGrad(cache, vocabSize, pair.lossStart, 1).loss;
    }
    return Number((sum / encodedPairs.length).toFixed(4));
  };

  // Gerçek güncelleme öncesi SFT kaybı
  const lossBefore = evalSftLoss();
  let lastBatchPreUpdateLoss = lossBefore;

  for (let s = 0; s < numSteps; s++) {
    const grads = createZeroGrads(st.weights);
    let totalLoss = 0;
    let totalToks = 0;
    for (const pair of encodedPairs) {
      const cache = transformerForward(st.cfg, st.weights, pair.fullIds, vocabSize);
      const { loss, dLogits, activePositions } = computeSequenceLossAndGrad(
        cache,
        vocabSize,
        pair.lossStart,
        1 / encodedPairs.length
      );
      transformerBackwardFromLogitGrad(st.cfg, st.weights, grads, cache, dLogits, vocabSize);
      totalLoss += loss / encodedPairs.length;
      totalToks += activePositions;
    }
    st.step += 1;
    const refs = collectParamRefs(st.weights, grads, st.adamM, st.adamV);
    const gNorm = applyOptimizerStep(refs, 'adamw', st.step, lr, 0.01);
    lastBatchPreUpdateLoss = totalLoss;
    st.totalTokensTrained += totalToks;
    st.lastGradNorm = Number(gNorm.toFixed(4));
    st.lastOptimizer = 'adamw';
    st.lastLr = lr;
  }

  // KRİTİK DÜZELTME: Son ağırlık güncellemesinden SONRA SFT yanıt kaybını yeniden ölç!
  const lossAfter = evalSftLoss();
  const { valSeqs } = encodeSplitsToWindows(db, st);
  const postVal = valSeqs.length > 0 ? evaluateDatasetLoss(st.cfg, st.weights, valSeqs, vocabSize) : null;
  st.currentLoss = lossAfter;
  st.lastValLoss = postVal ? postVal.loss : st.lastValLoss;

  db.prepare(`
    INSERT INTO gpt_history (step, stage, optimizer, loss, val_loss, perplexity, grad_norm, lr, tokens_processed, created_at)
    VALUES (?, 'sft', 'adamw', ?, ?, ?, ?, ?, ?, ?)
  `).run(
    st.step,
    lossAfter,
    st.lastValLoss,
    Number(Math.exp(Math.min(12, lossAfter)).toFixed(2)),
    st.lastGradNorm,
    lr,
    st.totalTokensTrained,
    new Date().toISOString()
  );
  saveCheckpoint(db, st);
  return {
    stepsRun: numSteps,
    lossBefore,
    lossAfter,
    lastBatchPreUpdateLoss: Number(lastBatchPreUpdateLoss.toFixed(4)),
    status: getTransformerStatus(),
  };
}

export function runDpoPreferenceStep(params: {
  prompt: string;
  chosen: string;
  rejected: string;
  beta?: number;
  lr?: number;
}): {
  chosenLogProbBefore: number;
  rejectedLogProbBefore: number;
  chosenLogProbAfter: number;
  rejectedLogProbAfter: number;
  marginBefore: number;
  marginAfter: number;
  dpoLoss: number;
  status: TransformerStatusSnapshot;
} {
  const db = ensureDb();
  const st = loadEngine(db);
  const beta = Math.max(0.05, Math.min(2.0, params.beta ?? 0.4));
  const lr = Math.max(1e-4, Math.min(0.1, params.lr ?? 0.015));
  const vocabSize = st.bpe.vocab.length;

  db.prepare('INSERT INTO gpt_preferences (prompt, chosen, rejected, created_at) VALUES (?, ?, ?, ?)').run(
    params.prompt.trim(),
    params.chosen,
    params.rejected,
    new Date().toISOString()
  );

  const pIds = encodeBpe(st.bpe, params.prompt, true).ids.slice(0, -1);
  const posIds = [...pIds, ...encodeBpe(st.bpe, params.chosen, false).ids, EOS_ID].slice(0, st.cfg.maxSeqLen);
  const negIds = [...pIds, ...encodeBpe(st.bpe, params.rejected, false).ids, EOS_ID].slice(0, st.cfg.maxSeqLen);
  const startPos = Math.max(0, pIds.length - 1);

  const cPosBefore = transformerForward(st.cfg, st.weights, posIds, vocabSize);
  const cNegBefore = transformerForward(st.cfg, st.weights, negIds, vocabSize);
  const lpPosBefore = sequenceLogProb(cPosBefore, vocabSize, startPos);
  const lpNegBefore = sequenceLogProb(cNegBefore, vocabSize, startPos);

  // DPO-benzeri tercih kaybı: -log(sigmoid(beta * (log pi+ - log pi-)))
  const diff = beta * (lpPosBefore - lpNegBefore);
  const sig = 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, diff))));
  const dpoLoss = -Math.log(Math.max(1e-12, sig));
  const gradFactor = beta * (1 - sig);

  const grads = createZeroGrads(st.weights);
  // Pozitif (chosen) olasılığını artır: -gradFactor * d(log pi+)/dz
  const dPosLogits = new Float64Array(cPosBefore.seqLen * vocabSize);
  for (let t = startPos; t < cPosBefore.seqLen - 1; t++) {
    const tgt = cPosBefore.tokenIds[t + 1];
    const off = t * vocabSize;
    for (let v = 0; v < vocabSize; v++) {
      dPosLogits[off + v] = gradFactor * (cPosBefore.probs[off + v] - (v === tgt ? 1 : 0));
    }
  }
  transformerBackwardFromLogitGrad(st.cfg, st.weights, grads, cPosBefore, dPosLogits, vocabSize);

  // Negatif (rejected) olasılığını düşür: +gradFactor * d(log pi-)/dz
  const dNegLogits = new Float64Array(cNegBefore.seqLen * vocabSize);
  for (let t = startPos; t < cNegBefore.seqLen - 1; t++) {
    const tgt = cNegBefore.tokenIds[t + 1];
    const off = t * vocabSize;
    for (let v = 0; v < vocabSize; v++) {
      dNegLogits[off + v] = -gradFactor * (cNegBefore.probs[off + v] - (v === tgt ? 1 : 0));
    }
  }
  transformerBackwardFromLogitGrad(st.cfg, st.weights, grads, cNegBefore, dNegLogits, vocabSize);

  st.step += 1;
  // Stale Pretrain/SFT momentum (adamM) küçük gradFactor ile çakışıp margin'i ters yöne itmesin
  const dpoRefs = collectParamRefs(st.weights, grads, createZeroGrads(st.weights), createZeroGrads(st.weights));
  const gNorm = applyOptimizerStep(dpoRefs, 'sgd', st.step, lr, 0);
  st.lastGradNorm = Number(gNorm.toFixed(4));
  st.lastOptimizer = 'sgd';
  st.lastLr = lr;

  const cPosAfter = transformerForward(st.cfg, st.weights, posIds, vocabSize);
  const cNegAfter = transformerForward(st.cfg, st.weights, negIds, vocabSize);
  const lpPosAfter = sequenceLogProb(cPosAfter, vocabSize, startPos);
  const lpNegAfter = sequenceLogProb(cNegAfter, vocabSize, startPos);

  db.prepare(`
    INSERT INTO gpt_history (step, stage, optimizer, loss, perplexity, grad_norm, lr, tokens_processed, created_at)
    VALUES (?, 'dpo', 'sgd', ?, ?, ?, ?, ?, ?)
  `).run(
    st.step,
    Number(dpoLoss.toFixed(4)),
    Number(Math.exp(Math.min(12, dpoLoss)).toFixed(2)),
    st.lastGradNorm,
    lr,
    st.totalTokensTrained,
    new Date().toISOString()
  );
  saveCheckpoint(db, st);

  return {
    chosenLogProbBefore: Number(lpPosBefore.toFixed(4)),
    rejectedLogProbBefore: Number(lpNegBefore.toFixed(4)),
    chosenLogProbAfter: Number(lpPosAfter.toFixed(4)),
    rejectedLogProbAfter: Number(lpNegAfter.toFixed(4)),
    marginBefore: Number((lpPosBefore - lpNegBefore).toFixed(4)),
    marginAfter: Number((lpPosAfter - lpNegAfter).toFixed(4)),
    dpoLoss: Number(dpoLoss.toFixed(4)),
    status: getTransformerStatus(),
  };
}

// --- 9. Tam Adım Adım Sayısal İnceleme (`inspectTransformerStep`) ---

function roundVec(arr: ArrayLike<number>, start: number, len: number, digits = 4): number[] {
  const out: number[] = [];
  for (let i = 0; i < len && start + i < arr.length; i++) {
    out.push(Number(arr[start + i].toFixed(digits)));
  }
  return out;
}

function l2Norm(arr: ArrayLike<number>, start: number, len: number): number {
  let sq = 0;
  for (let i = 0; i < len && start + i < arr.length; i++) {
    sq += arr[start + i] * arr[start + i];
  }
  return Number(Math.sqrt(sq).toFixed(4));
}

function cloneWeights(w: ModelWeights): ModelWeights {
  return {
    tokenEmb: new Float64Array(w.tokenEmb),
    layers: w.layers.map((l) => ({
      ln1Gamma: new Float64Array(l.ln1Gamma),
      ln1Beta: new Float64Array(l.ln1Beta),
      wq: new Float64Array(l.wq),
      wk: new Float64Array(l.wk),
      wv: new Float64Array(l.wv),
      wo: new Float64Array(l.wo),
      ln2Gamma: new Float64Array(l.ln2Gamma),
      ln2Beta: new Float64Array(l.ln2Beta),
      w1: new Float64Array(l.w1),
      b1: new Float64Array(l.b1),
      w2: new Float64Array(l.w2),
      b2: new Float64Array(l.b2),
    })),
    lnFGamma: new Float64Array(w.lnFGamma),
    lnFBeta: new Float64Array(w.lnFBeta),
    lmHeadW: new Float64Array(w.lmHeadW),
    lmHeadB: new Float64Array(w.lmHeadB),
  };
}

export function inspectTransformerStep(
  text = "Türkiye'nin başkenti Ankara'dır.",
  probeLr = 0.02
): InspectionReport {
  const db = ensureDb();
  const st = loadEngine(db);
  const vocabSize = st.bpe.vocab.length;
  const enc = encodeBpe(st.bpe, text, true);
  const tokenIds = enc.ids.slice(0, Math.min(18, st.cfg.maxSeqLen));
  const tokens = tokenIds.map((id) => st.bpe.vocab[id] ?? '<UNK>');
  const T = tokenIds.length;
  const D = st.cfg.dModel;
  const F = st.cfg.dFF;

  const cache = transformerForward(st.cfg, st.weights, tokenIds, vocabSize);
  const { loss, dLogits } = computeSequenceLossAndGrad(cache, vocabSize);

  const grads = createZeroGrads(st.weights);
  transformerBackwardFromLogitGrad(st.cfg, st.weights, grads, cache, dLogits, vocabSize);
  const zeroM = createZeroGrads(st.weights);
  const zeroV = createZeroGrads(st.weights);
  const refs = collectParamRefs(st.weights, grads, zeroM, zeroV);
  const gradNorm = computeGradNorm(refs);

  // Tek adımlık gerçek klon güncelleme kanıtı (modelin durumunu bozmadan önce/sonra loss karşılaştırması!)
  const probeW = cloneWeights(st.weights);
  const probeM = cloneWeights(st.adamM);
  const probeV = cloneWeights(st.adamV);
  const probeG = cloneWeights(grads);
  const probeRefs = collectParamRefs(probeW, probeG, probeM, probeV);
  applyOptimizerStep(probeRefs, 'adamw', st.step + 1, probeLr, 0.01);
  const afterCache = transformerForward(st.cfg, probeW, tokenIds, vocabSize);
  const lossAfter = computeSequenceLossAndGrad(afterCache, vocabSize).loss;

  // Örnek parametrelerin SGD ve AdamW güncelleme karşılaştırması
  const parameterGradSamples: InspectionReport['parameterGradSamples'] = [];
  const sampleTargets: Array<{ name: string; arr: Float64Array; g: Float64Array; idx: number }> = [
    { name: 'lmHeadW[0]', arr: st.weights.lmHeadW, g: grads.lmHeadW, idx: 0 },
    { name: 'lmHeadB[target]', arr: st.weights.lmHeadB, g: grads.lmHeadB, idx: Math.min(vocabSize - 1, tokenIds[1] ?? 0) },
    { name: 'L0.wq[0]', arr: st.weights.layers[0].wq, g: grads.layers[0].wq, idx: 0 },
    { name: 'L0.w1[0]', arr: st.weights.layers[0].w1, g: grads.layers[0].w1, idx: 0 },
    { name: `tokenEmb[${tokenIds[1] ?? 0}][0]`, arr: st.weights.tokenEmb, g: grads.tokenEmb, idx: (tokenIds[1] ?? 0) * D },
  ];
  for (const s of sampleTargets) {
    const before = s.arr[s.idx];
    const g = s.g[s.idx];
    const afterSgd = before - probeLr * g;
    const mHat = g;
    const vHat = g * g;
    const afterAdamW = before * (1 - probeLr * 0.01) - probeLr * (mHat / (Math.sqrt(vHat) + 1e-8));
    parameterGradSamples.push({
      name: s.name,
      before: Number(before.toFixed(6)),
      grad: Number(g.toFixed(6)),
      afterSgd: Number(afterSgd.toFixed(6)),
      afterAdamW: Number(afterAdamW.toFixed(6)),
    });
  }

  // Layer 0 tensör özetleri
  const l0 = cache.layers[0];
  const dispT = Math.min(T, 10);
  const scoresScaledHead0: number[][] = [];
  const scoresMaskedHead0: (number | null)[][] = [];
  const attentionWeightsHead0: number[][] = [];
  for (let i = 0; i < dispT; i++) {
    const sr: number[] = [];
    const sm: (number | null)[] = [];
    const aw: number[] = [];
    for (let j = 0; j < dispT; j++) {
      sr.push(Number(l0.attnScoresRaw[i * T + j].toFixed(4)));
      const mv = l0.attnScoresMasked[i * T + j];
      sm.push(Number.isFinite(mv) ? Number(mv.toFixed(4)) : null);
      aw.push(Number(l0.attnWeights[i * T + j].toFixed(4)));
    }
    scoresScaledHead0.push(sr);
    scoresMaskedHead0.push(sm);
    attentionWeightsHead0.push(aw);
  }

  // RoPE + Sinüzoidal pozisyon tablosu
  const ropePreview: InspectionReport['ropePreview'] = [];
  const sinusoidalPreview: InspectionReport['sinusoidalPreview'] = [];
  for (let pos = 0; pos < Math.min(T, 6); pos++) {
    const theta = Math.pow(st.cfg.ropeBase, -0 / st.cfg.headDim);
    ropePreview.push({
      pos,
      dimPair: 0,
      theta: Number(theta.toFixed(4)),
      cos: Number(Math.cos(pos * theta).toFixed(4)),
      sin: Number(Math.sin(pos * theta).toFixed(4)),
    });
    const sv: number[] = [];
    for (let i = 0; i < 6; i++) {
      const freq = Math.pow(10000, -(2 * Math.floor(i / 2)) / D);
      sv.push(Number((i % 2 === 0 ? Math.sin(pos * freq) : Math.cos(pos * freq)).toFixed(4)));
    }
    sinusoidalPreview.push({ pos, vector: sv });
  }

  // Next-token logits + dL/dz = p - y tablosu
  const nextTokenAnalysis: InspectionReport['nextTokenAnalysis'] = [];
  for (let t = 0; t < T - 1; t++) {
    const off = t * vocabSize;
    const targetId = tokenIds[t + 1];
    const targetProb = cache.probs[off + targetId];
    const posLoss = -Math.log(Math.max(1e-12, targetProb));
    const entries: Array<{ tokenId: number; prob: number; logit: number }> = [];
    for (let v = 0; v < vocabSize; v++) {
      entries.push({ tokenId: v, prob: cache.probs[off + v], logit: cache.logits[off + v] });
    }
    entries.sort((a, b) => b.prob - a.prob);
    const top5 = entries.slice(0, 5);
    if (!top5.some((e) => e.tokenId === targetId)) {
      top5.push({ tokenId: targetId, prob: targetProb, logit: cache.logits[off + targetId] });
    }
    nextTokenAnalysis.push({
      pos: t,
      inputToken: tokens[t],
      targetToken: tokens[t + 1],
      targetId,
      targetProb: Number(targetProb.toFixed(4)),
      loss: Number(posLoss.toFixed(4)),
      dLdzTarget: Number((targetProb - 1).toFixed(4)),
      topLogits: top5.map((e) => ({
        token: st.bpe.vocab[e.tokenId] ?? '<UNK>',
        tokenId: e.tokenId,
        logit: Number(e.logit.toFixed(4)),
        prob: Number(e.prob.toFixed(4)),
        y: e.tokenId === targetId ? 1 : 0,
        dLdz: Number((e.prob - (e.tokenId === targetId ? 1 : 0)).toFixed(4)),
      })),
    });
  }

  return {
    inputText: text,
    config: st.cfg,
    vocabSize,
    totalParameters: countParameters(st.weights),
    step: st.step,
    bpeTokens: tokens,
    tokenIds,
    bpeMergesSample: st.bpe.merges.slice(0, 16),
    embeddingsPreview: tokens.slice(0, 8).map((tok, pos) => ({
      token: tok,
      tokenId: tokenIds[pos],
      pos,
      vector: roundVec(cache.xEmb, pos * D, 6),
    })),
    ropePreview,
    sinusoidalPreview,
    layer0: {
      ln1Stats: tokens.slice(0, 6).map((tok, pos) => {
        const inv = l0.ln1InvStd[pos];
        const variance = Math.max(0, 1 / (inv * inv) - st.cfg.normEps);
        return {
          pos,
          token: tok,
          mean: Number(l0.ln1Mean[pos].toFixed(4)),
          variance: Number(variance.toFixed(4)),
          xFirst4: roundVec(l0.xIn, pos * D, 4),
          normFirst4: roundVec(l0.ln1Norm, pos * D, 4),
        };
      }),
      qFirst4: Array.from({ length: Math.min(dispT, 6) }, (_, pos) => roundVec(l0.qRope, pos * D, 4)),
      kFirst4: Array.from({ length: Math.min(dispT, 6) }, (_, pos) => roundVec(l0.kRope, pos * D, 4)),
      vFirst4: Array.from({ length: Math.min(dispT, 6) }, (_, pos) => roundVec(l0.vRaw, pos * D, 4)),
      scoresScaledHead0,
      scoresMaskedHead0,
      attentionWeightsHead0,
      attentionOutFirst4: Array.from({ length: Math.min(dispT, 6) }, (_, pos) => roundVec(l0.attnConcat, pos * D, 4)),
      ffnGeluFirst4: Array.from({ length: Math.min(dispT, 6) }, (_, pos) => roundVec(l0.ffAct, pos * F, 4)),
      residualNorms: Array.from({ length: Math.min(dispT, 6) }, (_, pos) => ({
        pos,
        inNorm: l2Norm(l0.xIn, pos * D, D),
        midNorm: l2Norm(l0.xMid, pos * D, D),
        outNorm: l2Norm(l0.xOut, pos * D, D),
      })),
    },
    nextTokenAnalysis,
    totalLoss: Number(loss.toFixed(4)),
    perplexity: Number(Math.exp(Math.min(12, loss)).toFixed(2)),
    gradNorm: Number(gradNorm.toFixed(4)),
    parameterGradSamples,
    lossBeforeSingleStep: Number(loss.toFixed(4)),
    lossAfterSingleStep: Number(lossAfter.toFixed(4)),
  };
}

// --- 10. Gerçek Autoregressive Çıkarım (Inference) ---

export function generateWithTransformer(params: {
  prompt: string;
  maxNewTokens?: number;
  temperature?: number;
  topK?: number;
  useKvCache?: boolean;
}): {
  prompt: string;
  generatedText: string;
  fullText: string;
  kvCacheEnabled: boolean;
  prefillTokens: number;
  decodeSteps: number;
  naiveForwardTokens: number;
  cachedForwardTokens: number;
  computeSavedPct: number;
  trace: GenerateStepTrace[];
} {
  const db = ensureDb();
  const st = loadEngine(db);
  const vocabSize = st.bpe.vocab.length;
  const maxNew = Math.max(1, Math.min(64, params.maxNewTokens ?? 14));
  const temp = Math.max(0.05, Math.min(2.0, params.temperature ?? 0.6));
  const topK = Math.max(1, Math.min(vocabSize, params.topK ?? 5));
  const useKvCache = params.useKvCache !== false;

  const ids = encodeBpe(st.bpe, params.prompt, true).ids.slice(0, -1); // EOS olmadan devam et
  const prefillIds = ids.slice(-st.cfg.maxSeqLen);
  const prefillTokens = prefillIds.length;
  const trace: GenerateStepTrace[] = [];
  const generatedIds: number[] = [];

  let kv: KvCache | null = null;
  let lastLogits: Float64Array | null = null;
  let cachedForwardTokens = 0;
  let naiveForwardTokens = 0;

  if (useKvCache) {
    kv = createKvCache(st.cfg, Math.max(256, prefillTokens + maxNew + 4));
    for (const tid of prefillIds) {
      lastLogits = transformerStepWithKvCache(st.cfg, st.weights, kv, tid, vocabSize);
      cachedForwardTokens += 1;
    }
  }

  for (let step = 0; step < maxNew; step++) {
    let logitsRow: Float64Array;
    const currentTotalLen = prefillTokens + generatedIds.length;
    naiveForwardTokens += Math.min(st.cfg.maxSeqLen, currentTotalLen);

    if (useKvCache && kv && lastLogits) {
      logitsRow = lastLogits;
    } else {
      const windowIds = ids.slice(-st.cfg.maxSeqLen);
      const cache = transformerForward(st.cfg, st.weights, windowIds, vocabSize);
      const off = (cache.seqLen - 1) * vocabSize;
      logitsRow = cache.logits.subarray(off, off + vocabSize);
    }

    const candidates: Array<{ tokenId: number; logit: number; scaled: number }> = [];
    let maxScaled = -Infinity;
    for (let v = 0; v < vocabSize; v++) {
      if (v === PAD_ID || v === BOS_ID) continue;
      const logit = logitsRow[v];
      candidates.push({ tokenId: v, logit, scaled: logit / temp });
    }
    candidates.sort((a, b) => b.scaled - a.scaled);
    const kept = candidates.slice(0, topK);
    for (const c of kept) if (c.scaled > maxScaled) maxScaled = c.scaled;

    let sumE = 0;
    const probs = kept.map((c) => {
      const e = Math.exp(Math.max(-40, Math.min(40, c.scaled - maxScaled)));
      sumE += e;
      return e;
    });
    const normProbs = probs.map((p) => p / Math.max(1e-12, sumE));

    let chosenIdx = 0;
    if (temp > 0.25) {
      const r = nextUniform();
      let acc = 0;
      for (let i = 0; i < normProbs.length; i++) {
        acc += normProbs[i];
        if (r <= acc) {
          chosenIdx = i;
          break;
        }
      }
    }
    const chosen = kept[chosenIdx];
    const chosenProb = normProbs[chosenIdx];

    trace.push({
      pos: ids.length,
      chosenToken: st.bpe.vocab[chosen.tokenId] ?? '',
      chosenId: chosen.tokenId,
      chosenProb: Number(chosenProb.toFixed(4)),
      topCandidates: kept.slice(0, 5).map((c, idx) => ({
        token: st.bpe.vocab[c.tokenId] ?? '',
        tokenId: c.tokenId,
        logit: Number(c.logit.toFixed(3)),
        prob: Number(normProbs[idx].toFixed(4)),
      })),
    });

    if (chosen.tokenId === EOS_ID) break;
    ids.push(chosen.tokenId);
    generatedIds.push(chosen.tokenId);

    if (useKvCache && kv && step < maxNew - 1) {
      lastLogits = transformerStepWithKvCache(st.cfg, st.weights, kv, chosen.tokenId, vocabSize);
      cachedForwardTokens += 1;
    }
  }

  const computeSavedPct =
    useKvCache && naiveForwardTokens > 0
      ? Number(Math.max(0, ((naiveForwardTokens - cachedForwardTokens) / naiveForwardTokens) * 100).toFixed(1))
      : 0;
  const generatedText = decodeBpeIds(st.bpe, generatedIds);
  return {
    prompt: params.prompt,
    generatedText,
    fullText: `${params.prompt}${generatedText}`,
    kvCacheEnabled: useKvCache,
    prefillTokens,
    decodeSteps: trace.length,
    naiveForwardTokens,
    cachedForwardTokens: useKvCache ? cachedForwardTokens : naiveForwardTokens,
    computeSavedPct,
    trace,
  };
}

// --- 11. Sayısal Gradyan Doğrulama Yardımcısı (Testler için) ---

export function verifyAnalyticalGradientNumerical(epsilon = 1e-5): {
  checks: Array<{ name: string; analytical: number; numerical: number; absError: number }>;
  maxAbsError: number;
} {
  const cfg: TransformerConfig = {
    dModel: 8,
    nHeads: 2,
    headDim: 4,
    nLayers: 1,
    dFF: 16,
    maxSeqLen: 8,
    normEps: 1e-5,
    ropeBase: 10000,
  };
  const vocabSize = 12;
  const ids = [1, 4, 7, 5, 2];
  const weights = initWeights(cfg, vocabSize, 42);
  const grads = createZeroGrads(weights);

  const cache = transformerForward(cfg, weights, ids, vocabSize);
  const { dLogits } = computeSequenceLossAndGrad(cache, vocabSize);
  transformerBackwardFromLogitGrad(cfg, weights, grads, cache, dLogits, vocabSize);

  const targets: Array<{ name: string; w: Float64Array; g: Float64Array; idx: number }> = [
    { name: 'lmHeadW[0]', w: weights.lmHeadW, g: grads.lmHeadW, idx: 0 },
    { name: 'lmHeadB[2]', w: weights.lmHeadB, g: grads.lmHeadB, idx: 2 },
    { name: 'lnFGamma[3]', w: weights.lnFGamma, g: grads.lnFGamma, idx: 3 },
    { name: 'L0.w2[5]', w: weights.layers[0].w2, g: grads.layers[0].w2, idx: 5 },
    { name: 'L0.w1[3]', w: weights.layers[0].w1, g: grads.layers[0].w1, idx: 3 },
    { name: 'L0.wo[1]', w: weights.layers[0].wo, g: grads.layers[0].wo, idx: 1 },
    { name: 'L0.wq[2]', w: weights.layers[0].wq, g: grads.layers[0].wq, idx: 2 },
    { name: 'L0.wk[4]', w: weights.layers[0].wk, g: grads.layers[0].wk, idx: 4 },
    { name: 'L0.wv[0]', w: weights.layers[0].wv, g: grads.layers[0].wv, idx: 0 },
    { name: 'L0.ln1Gamma[1]', w: weights.layers[0].ln1Gamma, g: grads.layers[0].ln1Gamma, idx: 1 },
    { name: 'tokenEmb[4*8+2]', w: weights.tokenEmb, g: grads.tokenEmb, idx: 4 * 8 + 2 },
  ];

  const checks: Array<{ name: string; analytical: number; numerical: number; absError: number }> = [];
  let maxAbsError = 0;

  for (const t of targets) {
    const orig = t.w[t.idx];
    t.w[t.idx] = orig + epsilon;
    const cPlus = transformerForward(cfg, weights, ids, vocabSize);
    const lPlus = computeSequenceLossAndGrad(cPlus, vocabSize).loss;

    t.w[t.idx] = orig - epsilon;
    const cMinus = transformerForward(cfg, weights, ids, vocabSize);
    const lMinus = computeSequenceLossAndGrad(cMinus, vocabSize).loss;

    t.w[t.idx] = orig;
    const numGrad = (lPlus - lMinus) / (2 * epsilon);
    const anaGrad = t.g[t.idx];
    const absError = Math.abs(numGrad - anaGrad);
    if (absError > maxAbsError) maxAbsError = absError;
    checks.push({
      name: t.name,
      analytical: Number(anaGrad.toFixed(8)),
      numerical: Number(numGrad.toFixed(8)),
      absError: Number(absError.toExponential(3)),
    });
  }

  return { checks, maxAbsError };
}

// --- 12. Durum & Sıfırlama ---

export function getTransformerStatus(): TransformerStatusSnapshot {
  const db = ensureDb();
  const st = loadEngine(db);
  const splits = getDatasetSplits(db);
  const sftExamples = db
    .prepare('SELECT id, prompt, response, created_at AS createdAt FROM gpt_sft ORDER BY id ASC')
    .all() as unknown as SftExample[];
  const preferenceExamples = db
    .prepare('SELECT id, prompt, chosen, rejected, created_at AS createdAt FROM gpt_preferences ORDER BY id DESC LIMIT 20')
    .all() as unknown as PreferenceExample[];
  const history = db
    .prepare(
      `SELECT step, stage, optimizer, loss, val_loss AS valLoss, perplexity, grad_norm AS gradNorm, lr,
              tokens_processed AS tokensProcessed, created_at AS createdAt
       FROM gpt_history
       ORDER BY id ASC
       LIMIT 200`
    )
    .all() as unknown as TrainingHistoryPoint[];

  return {
    apiDependency: 'none',
    architecture:
      'Decoder-Only GPT Transformer (BPE + RoPE + KV-Cache + Pre-LN + Multi-Head Causal Attention + GELU FFN + Activation Checkpointing + AdamW)',
    config: st.cfg,
    vocabSize: st.bpe.vocab.length,
    totalParameters: countParameters(st.weights),
    step: st.step,
    totalTokensTrained: st.totalTokensTrained,
    currentLoss: st.currentLoss,
    currentPerplexity: Number(Math.exp(Math.min(12, st.currentLoss)).toFixed(2)),
    valLoss: st.lastValLoss,
    valPerplexity: st.lastValLoss !== null ? Number(Math.exp(Math.min(12, st.lastValLoss)).toFixed(2)) : null,
    testLoss: st.lastTestLoss,
    testPerplexity: st.lastTestLoss !== null ? Number(Math.exp(Math.min(12, st.lastTestLoss)).toFixed(2)) : null,
    overfitGap:
      st.lastValLoss !== null ? Number((st.lastValLoss - st.currentLoss).toFixed(4)) : null,
    bestValLoss: st.bestValLoss,
    bestStep: st.bestStep,
    lastGradNorm: st.lastGradNorm,
    lastOptimizer: st.lastOptimizer,
    lastLr: st.lastLr,
    datasetCounts: {
      train: splits.train.length,
      val: splits.val.length,
      test: splits.test.length,
    },
    datasetSplits: splits,
    corpusSentences: splits.train,
    bpeMerges: st.bpe.merges,
    sftExamples,
    preferenceExamples,
    history,
    hardware: getHardwareCapabilities(),
    memory: computeMemoryReport(st.cfg, st.weights, st.cfg.maxSeqLen, 4),
    benchmarks: listBenchmarks(db),
  };
}

export function resetTransformerToScratch(): TransformerStatusSnapshot {
  const db = ensureDb();
  db.exec(`
    DELETE FROM gpt_meta;
    DELETE FROM gpt_checkpoint;
    DELETE FROM gpt_best_checkpoint;
    DELETE FROM gpt_corpus;
    DELETE FROM gpt_dataset;
    DELETE FROM gpt_sft;
    DELETE FROM gpt_preferences;
    DELETE FROM gpt_history;
    DELETE FROM gpt_benchmarks;
  `);
  cachedEngine = null;
  ensureInitialized(db);
  return getTransformerStatus();
}
