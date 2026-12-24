/**
 * Gerçek Sıfırdan İleri Seviye Decoder-Only GPT Transformer Motoru (Saf TypeScript + SQLite)
 *
 * Sıfır harici API, sıfır harici ML kütüphanesi.
 * Modern Llama-3 / Gemma / Qwen2 sınıfı mimari:
 * - RMSNorm (Pre-Norm kararlılığı)
 * - RoPE (Rotary Position Embedding)
 * - GQA (Grouped-Query Attention: Q başlıkları KV başlıklarını paylaşır + 4× sıkıştırılmış KV-Cache)
 * - SwiGLU FFN: (SiLU(x W_gate) ⊙ (x W_up)) W_down
 * - Varsayılan 256 boyutlu, 8 katmanlı (~4.52M parametre) yapı + 11.2M+ parametreye kadar seçilebilir profiller
 * - Analitik geri yayılım, Activation Checkpointing, Length-Bucket Batching, Cosine Warmup, AdamW, SFT ve DPO
 */

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { resolveWritableDataPath } from './writableDataPath.ts';

export type OptimizerKind = 'sgd' | 'adam' | 'adamw';
export type TrainingStage = 'pretrain' | 'sft' | 'dpo';
export type ArchitecturePresetId = 'compact-128' | 'frontier-256' | 'deep-256x12' | 'mega-256x20' | 'custom';

export const SPECIAL_TOKENS = ['<PAD>', '<BOS>', '<EOS>', '<UNK>'] as const;
export const PAD_ID = 0;
export const BOS_ID = 1;
export const EOS_ID = 2;
export const UNK_ID = 3;

export const BASELINE_LEGACY_STATS = {
  dModel: 24,
  nLayers: 2,
  nHeads: 2,
  maxSeqLen: 36,
  params: 15382,
} as const;

export interface TransformerConfig {
  presetId: ArchitecturePresetId;
  dModel: number;
  nHeads: number;
  nKvHeads: number;
  headDim: number;
  nLayers: number;
  dFF: number;
  maxSeqLen: number;
  normEps: number;
  ropeBase: number;
}

export interface ArchitecturePresetInfo {
  id: Exclude<ArchitecturePresetId, 'custom'>;
  label: string;
  description: string;
  config: TransformerConfig;
  estimatedParams: number;
}

export const ARCHITECTURE_PRESETS: Record<Exclude<ArchitecturePresetId, 'custom'>, ArchitecturePresetInfo> = {
  'compact-128': {
    id: 'compact-128',
    label: 'Kompakt (128d · 4L)',
    description: 'Hızlı CPU denemeleri için ~670K parametreli GQA + SwiGLU modeli (eski modelin ~43× katı).',
    config: {
      presetId: 'compact-128',
      dModel: 128,
      nHeads: 4,
      nKvHeads: 2,
      headDim: 32,
      nLayers: 4,
      dFF: 320,
      maxSeqLen: 256,
      normEps: 1e-5,
      ropeBase: 10000,
    },
    estimatedParams: 669_560,
  },
  'frontier-256': {
    id: 'frontier-256',
    label: '10×+ Temel (256d · 8L)',
    description: 'Varsayılan 256 boyutlu, 8 katmanlı, 8Q/2KV GQA + SwiGLU modeli (~4.52M parametre · ~294× kapasite).',
    config: {
      presetId: 'frontier-256',
      dModel: 256,
      nHeads: 8,
      nKvHeads: 2,
      headDim: 32,
      nLayers: 8,
      dFF: 512,
      maxSeqLen: 256,
      normEps: 1e-5,
      ropeBase: 10000,
    },
    estimatedParams: 4_522_360,
  },
  'deep-256x12': {
    id: 'deep-256x12',
    label: 'Derin (256d · 12L · 512 ctx)',
    description: '12 katmanlı, 512 bağlamlı ileri seviye yapı (~8.02M parametre · ~521× kapasite).',
    config: {
      presetId: 'deep-256x12',
      dModel: 256,
      nHeads: 8,
      nKvHeads: 2,
      headDim: 32,
      nLayers: 12,
      dFF: 640,
      maxSeqLen: 512,
      normEps: 1e-5,
      ropeBase: 10000,
    },
    estimatedParams: 8_019_576,
  },
  'mega-256x20': {
    id: 'mega-256x20',
    label: 'Mega 10×10 (256d · 20L · 512 ctx)',
    description: 'Hem gizli boyutta (>10×) hem katman sayısında (10× = 20L) tam ölçek (~11.2M parametre · ~729× kapasite).',
    config: {
      presetId: 'mega-256x20',
      dModel: 256,
      nHeads: 8,
      nKvHeads: 2,
      headDim: 32,
      nLayers: 20,
      dFF: 512,
      maxSeqLen: 512,
      normEps: 1e-5,
      ropeBase: 10000,
    },
    estimatedParams: 11_217_272,
  },
};

export const DEFAULT_CONFIG: TransformerConfig = ARCHITECTURE_PRESETS['frontier-256'].config;

export interface CapacityComparison {
  baselineParams: number;
  baselineDModel: number;
  baselineNLayers: number;
  baselineMaxSeqLen: number;
  paramMultiplier: number;
  dModelMultiplier: number;
  layersMultiplier: number;
  contextMultiplier: number;
}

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
  rms1Gamma: Float64Array; // [D]
  wq: Float64Array;        // [D * D]
  wk: Float64Array;        // [D * kvDim]
  wv: Float64Array;        // [D * kvDim]
  wo: Float64Array;        // [D * D]
  rms2Gamma: Float64Array; // [D]
  wGate: Float64Array;     // [D * F]
  wUp: Float64Array;       // [D * F]
  wDown: Float64Array;     // [F * D]
}

export interface ModelWeights {
  tokenEmb: Float64Array;  // [V * D]
  layers: LayerParams[];
  rmsFGamma: Float64Array; // [D]
  lmHeadW: Float64Array;   // [D * V]
  lmHeadB: Float64Array;   // [V]
}

export interface WeightGradPair {
  name: string;
  data: Float64Array;
  grad: Float64Array;
  decay: boolean;
}

export interface FlatParamRef extends WeightGradPair {
  m: Float64Array;
  v: Float64Array;
}

export interface KvCacheLayer {
  k: Float64Array; // [maxLen * kvDim]
  v: Float64Array; // [maxLen * kvDim]
}

export interface KvCache {
  maxLen: number;
  length: number;
  layers: KvCacheLayer[];
}

interface LayerCache {
  xIn: Float64Array;
  rms1Inv: Float64Array;
  rms1Norm: Float64Array;
  rms1Out: Float64Array;
  qRaw: Float64Array;
  kRaw: Float64Array;
  vRaw: Float64Array;
  qRope: Float64Array;
  kRope: Float64Array;
  attnScoresRaw: Float64Array;
  attnScoresMasked: Float64Array;
  attnWeights: Float64Array;
  attnConcat: Float64Array;
  attnProj: Float64Array;
  xMid: Float64Array;
  rms2Inv: Float64Array;
  rms2Norm: Float64Array;
  rms2Out: Float64Array;
  ffGatePre: Float64Array;
  ffUp: Float64Array;
  ffAct: Float64Array;
  ffOut: Float64Array;
  xOut: Float64Array;
}

export interface ForwardCache {
  seqLen: number;
  tokenIds: number[];
  xEmb: Float64Array;
  layers: LayerCache[];
  rmsFInv: Float64Array;
  rmsFNorm: Float64Array;
  rmsFOut: Float64Array;
  logits: Float64Array;
  probs: Float64Array;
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
    ln1Stats: Array<{ pos: number; token: string; mean: number; variance: number; rms?: number; xFirst4: number[]; normFirst4: number[] }>;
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
  capacityVsBaseline: CapacityComparison;
  architecturePresets: ArchitecturePresetInfo[];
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
  "RMSNorm katman normalizasyonu eğitim sırasında sayısal kararlılığı artırır.",
  "SwiGLU aktivasyonu kapılı doğrusal olmayan dönüşümle temsil gücünü yükseltir.",
  "Grouped-Query Attention KV önbellek boyutunu dört kat küçültür.",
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
  "Antalya Akdeniz kıyısında sıcak bir şehridir.",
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

// --- Konfigürasyon Doğrulama ---
export function normalizeConfig(input: Partial<TransformerConfig> & { presetId?: ArchitecturePresetId }): TransformerConfig {
  const basePreset =
    input.presetId && input.presetId !== 'custom' && ARCHITECTURE_PRESETS[input.presetId]
      ? ARCHITECTURE_PRESETS[input.presetId].config
      : DEFAULT_CONFIG;

  if (input.presetId && input.presetId !== 'custom' && input.dModel === undefined && input.nLayers === undefined) {
    return { ...basePreset };
  }

  const dModel = Math.max(8, Math.min(384, Math.round(input.dModel ?? basePreset.dModel)));
  let nHeads = Math.max(1, Math.min(16, Math.round(input.nHeads ?? basePreset.nHeads)));
  while (nHeads > 1 && (dModel % nHeads !== 0 || (dModel / nHeads) % 2 !== 0)) {
    nHeads -= 1;
  }
  const headDim = Math.floor(dModel / nHeads);
  if (headDim % 2 !== 0) {
    throw new Error(`dModel (${dModel}) / nHeads (${nHeads}) = headDim (${headDim}) RoPE için çift sayı olmalıdır.`);
  }
  let nKvHeads = Math.max(1, Math.min(nHeads, Math.round(input.nKvHeads ?? basePreset.nKvHeads)));
  while (nKvHeads > 1 && nHeads % nKvHeads !== 0) {
    nKvHeads -= 1;
  }
  const nLayers = Math.max(1, Math.min(24, Math.round(input.nLayers ?? basePreset.nLayers)));
  const dFF = Math.max(16, Math.min(1536, Math.round(input.dFF ?? Math.max(32, dModel * 2))));
  const maxSeqLen = Math.max(16, Math.min(512, Math.round(input.maxSeqLen ?? basePreset.maxSeqLen)));

  const matchesPreset = (Object.values(ARCHITECTURE_PRESETS)).find(
    (p) =>
      p.config.dModel === dModel &&
      p.config.nHeads === nHeads &&
      p.config.nKvHeads === nKvHeads &&
      p.config.nLayers === nLayers &&
      p.config.dFF === dFF &&
      p.config.maxSeqLen === maxSeqLen
  );

  return {
    presetId: matchesPreset ? matchesPreset.id : 'custom',
    dModel,
    nHeads,
    nKvHeads,
    headDim,
    nLayers,
    dFF,
    maxSeqLen,
    normEps: input.normEps ?? 1e-5,
    ropeBase: input.ropeBase ?? 10000,
  };
}

export function computeCapacityComparison(cfg: TransformerConfig, paramCount: number): CapacityComparison {
  return {
    baselineParams: BASELINE_LEGACY_STATS.params,
    baselineDModel: BASELINE_LEGACY_STATS.dModel,
    baselineNLayers: BASELINE_LEGACY_STATS.nLayers,
    baselineMaxSeqLen: BASELINE_LEGACY_STATS.maxSeqLen,
    paramMultiplier: Number((paramCount / BASELINE_LEGACY_STATS.params).toFixed(1)),
    dModelMultiplier: Number((cfg.dModel / BASELINE_LEGACY_STATS.dModel).toFixed(1)),
    layersMultiplier: Number((cfg.nLayers / BASELINE_LEGACY_STATS.nLayers).toFixed(1)),
    contextMultiplier: Number((cfg.maxSeqLen / BASELINE_LEGACY_STATS.maxSeqLen).toFixed(1)),
  };
}

// --- 1. Gerçek Byte-Pair Encoding (BPE) Tokenleştirici ---

function preTokenizeText(text: string): string[] {
  const norm = text.replace(/\r\n/g, '\n');
  const pieces = norm.match(/\s*[^\s]+|\s+/g) ?? [];
  return pieces.map((p) => p.replace(/ /g, '▁'));
}

export function trainBpeTokenizer(corpus: string[], targetMerges = 64): BpeModel {
  const vocab: string[] = [...SPECIAL_TOKENS];
  const tokenToId = new Map<string, number>();
  vocab.forEach((t, i) => tokenToId.set(t, i));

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
  const working = Array.from(wordsFreq.entries()).map(([tokens, freq]) => ({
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

// --- 2. RoPE & RMSNorm & Cache-Friendly MatMul Çekirdekleri ---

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

function rmsNormForward(
  x: Float64Array,
  gamma: Float64Array,
  T: number,
  D: number,
  eps: number
): { invRms: Float64Array; norm: Float64Array; out: Float64Array } {
  const invRms = new Float64Array(T);
  const norm = new Float64Array(T * D);
  const out = new Float64Array(T * D);

  for (let t = 0; t < T; t++) {
    const off = t * D;
    let sqSum = 0;
    for (let i = 0; i < D; i++) {
      const v = x[off + i];
      sqSum += v * v;
    }
    const r = 1 / Math.sqrt(sqSum / D + eps);
    invRms[t] = r;
    for (let i = 0; i < D; i++) {
      const n = x[off + i] * r;
      norm[off + i] = n;
      out[off + i] = n * gamma[i];
    }
  }
  return { invRms, norm, out };
}

function rmsNormBackward(
  dOut: Float64Array,
  norm: Float64Array,
  invRms: Float64Array,
  gamma: Float64Array,
  dGamma: Float64Array,
  T: number,
  D: number
): Float64Array {
  const dX = new Float64Array(T * D);
  for (let t = 0; t < T; t++) {
    const off = t * D;
    let dot = 0;
    for (let i = 0; i < D; i++) {
      const dy = dOut[off + i];
      const n = norm[off + i];
      dGamma[i] += dy * n;
      dot += dy * gamma[i] * n;
    }
    const r = invRms[t];
    const meanDot = dot / D;
    for (let i = 0; i < D; i++) {
      const g = dOut[off + i] * gamma[i];
      dX[off + i] = r * (g - norm[off + i] * meanDot);
    }
  }
  return dX;
}

/**
 * Sıralı (cache-friendly) i-dış / j-iç matris çarpımı: out[T×outDim] = x[T×inDim] · W[inDim×outDim] + b
 */
function matMulAddBias(
  x: Float64Array,
  w: Float64Array,
  b: Float64Array | null,
  T: number,
  inDim: number,
  outDim: number
): Float64Array {
  const out = new Float64Array(T * outDim);
  let t = 0;
  for (; t + 7 < T; t += 8) {
    const x0 = t * inDim;
    const x1 = x0 + inDim;
    const x2 = x1 + inDim;
    const x3 = x2 + inDim;
    const x4 = x3 + inDim;
    const x5 = x4 + inDim;
    const x6 = x5 + inDim;
    const x7 = x6 + inDim;
    const o0 = t * outDim;
    const o1 = o0 + outDim;
    const o2 = o1 + outDim;
    const o3 = o2 + outDim;
    const o4 = o3 + outDim;
    const o5 = o4 + outDim;
    const o6 = o5 + outDim;
    const o7 = o6 + outDim;
    if (b) {
      for (let j = 0; j < outDim; j++) {
        const bv = b[j];
        out[o0 + j] = bv;
        out[o1 + j] = bv;
        out[o2 + j] = bv;
        out[o3 + j] = bv;
        out[o4 + j] = bv;
        out[o5 + j] = bv;
        out[o6 + j] = bv;
        out[o7 + j] = bv;
      }
    }
    for (let i = 0; i < inDim; i++) {
      const a0 = x[x0 + i];
      const a1 = x[x1 + i];
      const a2 = x[x2 + i];
      const a3 = x[x3 + i];
      const a4 = x[x4 + i];
      const a5 = x[x5 + i];
      const a6 = x[x6 + i];
      const a7 = x[x7 + i];
      const wOff = i * outDim;
      for (let j = 0; j < outDim; j++) {
        const wv = w[wOff + j];
        out[o0 + j] += a0 * wv;
        out[o1 + j] += a1 * wv;
        out[o2 + j] += a2 * wv;
        out[o3 + j] += a3 * wv;
        out[o4 + j] += a4 * wv;
        out[o5 + j] += a5 * wv;
        out[o6 + j] += a6 * wv;
        out[o7 + j] += a7 * wv;
      }
    }
  }
  for (; t + 3 < T; t += 4) {
    const x0 = t * inDim;
    const x1 = x0 + inDim;
    const x2 = x1 + inDim;
    const x3 = x2 + inDim;
    const o0 = t * outDim;
    const o1 = o0 + outDim;
    const o2 = o1 + outDim;
    const o3 = o2 + outDim;
    if (b) {
      for (let j = 0; j < outDim; j++) {
        const bv = b[j];
        out[o0 + j] = bv;
        out[o1 + j] = bv;
        out[o2 + j] = bv;
        out[o3 + j] = bv;
      }
    }
    for (let i = 0; i < inDim; i++) {
      const a0 = x[x0 + i];
      const a1 = x[x1 + i];
      const a2 = x[x2 + i];
      const a3 = x[x3 + i];
      const wOff = i * outDim;
      for (let j = 0; j < outDim; j++) {
        const wv = w[wOff + j];
        out[o0 + j] += a0 * wv;
        out[o1 + j] += a1 * wv;
        out[o2 + j] += a2 * wv;
        out[o3 + j] += a3 * wv;
      }
    }
  }
  const outDim4 = outDim - (outDim & 3);
  for (; t < T; t++) {
    const xOff = t * inDim;
    const oOff = t * outDim;
    if (b) {
      for (let j = 0; j < outDim; j++) out[oOff + j] = b[j];
    }
    for (let i = 0; i < inDim; i++) {
      const xi = x[xOff + i];
      if (xi === 0) continue;
      const wOff = i * outDim;
      let j = 0;
      for (; j < outDim4; j += 4) {
        out[oOff + j] += xi * w[wOff + j];
        out[oOff + j + 1] += xi * w[wOff + j + 1];
        out[oOff + j + 2] += xi * w[wOff + j + 2];
        out[oOff + j + 3] += xi * w[wOff + j + 3];
      }
      for (; j < outDim; j++) {
        out[oOff + j] += xi * w[wOff + j];
      }
    }
  }
  return out;
}

/**
 * Sıralı matris geri yayılımı:
 * dW[inDim×outDim] += x^T · dOut
 * dX[T×inDim]     += dOut · W^T
 */
function matMulBackwardAccum(
  x: Float64Array,
  w: Float64Array,
  dOut: Float64Array,
  dW: Float64Array,
  dX: Float64Array,
  T: number,
  inDim: number,
  outDim: number,
  dB: Float64Array | null = null
): void {
  const outDim4 = outDim - (outDim & 3);
  for (let t = 0; t < T; t++) {
    const xOff = t * inDim;
    const oOff = t * outDim;
    if (dB) {
      for (let j = 0; j < outDim; j++) dB[j] += dOut[oOff + j];
    }
    for (let i = 0; i < inDim; i++) {
      const xi = x[xOff + i];
      const wOff = i * outDim;
      let accDx = 0;
      let j = 0;
      for (; j < outDim4; j += 4) {
        const dy0 = dOut[oOff + j];
        const dy1 = dOut[oOff + j + 1];
        const dy2 = dOut[oOff + j + 2];
        const dy3 = dOut[oOff + j + 3];
        dW[wOff + j] += xi * dy0;
        dW[wOff + j + 1] += xi * dy1;
        dW[wOff + j + 2] += xi * dy2;
        dW[wOff + j + 3] += xi * dy3;
        accDx += dy0 * w[wOff + j] + dy1 * w[wOff + j + 1] + dy2 * w[wOff + j + 2] + dy3 * w[wOff + j + 3];
      }
      for (; j < outDim; j++) {
        const dy = dOut[oOff + j];
        dW[wOff + j] += xi * dy;
        accDx += dy * w[wOff + j];
      }
      dX[xOff + i] += accDx;
    }
  }
}

// --- 3. Ağırlık Oluşturma & Parametre Listesi ---

export function initWeights(cfg: TransformerConfig, vocabSize: number, seed = 20261223): ModelWeights {
  seedPrng(seed);
  const D = cfg.dModel;
  const F = cfg.dFF;
  const kvDim = cfg.nKvHeads * cfg.headDim;
  const embStd = Math.min(0.05, 0.5 / Math.sqrt(D));
  const linStd = Math.min(0.05, 0.65 / Math.sqrt(D));
  const downStd = Math.min(0.05, 0.65 / Math.sqrt(F)) / Math.sqrt(2 * cfg.nLayers);
  const outStd = Math.min(0.05, 0.65 / Math.sqrt(D)) / Math.sqrt(2 * cfg.nLayers);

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
      rms1Gamma: ones(D),
      wq: randArr(D * D, linStd),
      wk: randArr(D * kvDim, linStd),
      wv: randArr(D * kvDim, linStd),
      wo: randArr(D * D, outStd),
      rms2Gamma: ones(D),
      wGate: randArr(D * F, linStd),
      wUp: randArr(D * F, linStd),
      wDown: randArr(F * D, downStd),
    });
  }

  return {
    tokenEmb: randArr(vocabSize * D, embStd),
    layers,
    rmsFGamma: ones(D),
    lmHeadW: randArr(D * vocabSize, linStd),
    lmHeadB: new Float64Array(vocabSize),
  };
}

export function createZeroGrads(weights: ModelWeights): ModelWeights {
  return {
    tokenEmb: new Float64Array(weights.tokenEmb.length),
    layers: weights.layers.map((l) => ({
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
    rmsFGamma: new Float64Array(weights.rmsFGamma.length),
    lmHeadW: new Float64Array(weights.lmHeadW.length),
    lmHeadB: new Float64Array(weights.lmHeadB.length),
  };
}

export function collectWeightGradPairs(w: ModelWeights, g: ModelWeights): WeightGradPair[] {
  const pairs: WeightGradPair[] = [
    { name: 'tokenEmb', data: w.tokenEmb, grad: g.tokenEmb, decay: true },
  ];
  w.layers.forEach((l, i) => {
    const gl = g.layers[i];
    pairs.push(
      { name: `L${i}.rms1Gamma`, data: l.rms1Gamma, grad: gl.rms1Gamma, decay: false },
      { name: `L${i}.wq`, data: l.wq, grad: gl.wq, decay: true },
      { name: `L${i}.wk`, data: l.wk, grad: gl.wk, decay: true },
      { name: `L${i}.wv`, data: l.wv, grad: gl.wv, decay: true },
      { name: `L${i}.wo`, data: l.wo, grad: gl.wo, decay: true },
      { name: `L${i}.rms2Gamma`, data: l.rms2Gamma, grad: gl.rms2Gamma, decay: false },
      { name: `L${i}.wGate`, data: l.wGate, grad: gl.wGate, decay: true },
      { name: `L${i}.wUp`, data: l.wUp, grad: gl.wUp, decay: true },
      { name: `L${i}.wDown`, data: l.wDown, grad: gl.wDown, decay: true }
    );
  });
  pairs.push(
    { name: 'rmsFGamma', data: w.rmsFGamma, grad: g.rmsFGamma, decay: false },
    { name: 'lmHeadW', data: w.lmHeadW, grad: g.lmHeadW, decay: true },
    { name: 'lmHeadB', data: w.lmHeadB, grad: g.lmHeadB, decay: false }
  );
  return pairs;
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
      { name: `L${i}.rms1Gamma`, data: l.rms1Gamma, grad: gl.rms1Gamma, m: ml.rms1Gamma, v: vl.rms1Gamma, decay: false },
      { name: `L${i}.wq`, data: l.wq, grad: gl.wq, m: ml.wq, v: vl.wq, decay: true },
      { name: `L${i}.wk`, data: l.wk, grad: gl.wk, m: ml.wk, v: vl.wk, decay: true },
      { name: `L${i}.wv`, data: l.wv, grad: gl.wv, m: ml.wv, v: vl.wv, decay: true },
      { name: `L${i}.wo`, data: l.wo, grad: gl.wo, m: ml.wo, v: vl.wo, decay: true },
      { name: `L${i}.rms2Gamma`, data: l.rms2Gamma, grad: gl.rms2Gamma, m: ml.rms2Gamma, v: vl.rms2Gamma, decay: false },
      { name: `L${i}.wGate`, data: l.wGate, grad: gl.wGate, m: ml.wGate, v: vl.wGate, decay: true },
      { name: `L${i}.wUp`, data: l.wUp, grad: gl.wUp, m: ml.wUp, v: vl.wUp, decay: true },
      { name: `L${i}.wDown`, data: l.wDown, grad: gl.wDown, m: ml.wDown, v: vl.wDown, decay: true }
    );
  });
  refs.push(
    { name: 'rmsFGamma', data: w.rmsFGamma, grad: g.rmsFGamma, m: m.rmsFGamma, v: v.rmsFGamma, decay: false },
    { name: 'lmHeadW', data: w.lmHeadW, grad: g.lmHeadW, m: m.lmHeadW, v: v.lmHeadW, decay: true },
    { name: 'lmHeadB', data: w.lmHeadB, grad: g.lmHeadB, m: m.lmHeadB, v: v.lmHeadB, decay: false }
  );
  return refs;
}

export function countParameters(w: ModelWeights): number {
  let total = w.tokenEmb.length + w.rmsFGamma.length + w.lmHeadW.length + w.lmHeadB.length;
  for (const l of w.layers) {
    total +=
      l.rms1Gamma.length +
      l.wq.length +
      l.wk.length +
      l.wv.length +
      l.wo.length +
      l.rms2Gamma.length +
      l.wGate.length +
      l.wUp.length +
      l.wDown.length;
  }
  return total;
}

export function estimateParameterCount(cfg: TransformerConfig, vocabSize = 118): number {
  const D = cfg.dModel;
  const kvDim = cfg.nKvHeads * cfg.headDim;
  const F = cfg.dFF;
  const perLayer = 2 * D + 2 * D * D + 2 * D * kvDim + 3 * D * F;
  return vocabSize * D + cfg.nLayers * perLayer + D + D * vocabSize + vocabSize;
}

// --- 4. İleri Yayılım (RMSNorm + GQA + RoPE + Causal Mask + SwiGLU) ---

function forwardSingleLayer(
  cfg: TransformerConfig,
  lp: LayerParams,
  currentX: Float64Array,
  T: number
): LayerCache {
  const D = cfg.dModel;
  const H = cfg.nHeads;
  const kvH = cfg.nKvHeads;
  const dk = cfg.headDim;
  const kvDim = kvH * dk;
  const groupSize = Math.max(1, Math.floor(H / kvH));
  const F = cfg.dFF;
  const scale = 1 / Math.sqrt(dk);

  const rms1 = rmsNormForward(currentX, lp.rms1Gamma, T, D, cfg.normEps);
  const qRaw = matMulAddBias(rms1.out, lp.wq, null, T, D, D);
  const kRaw = matMulAddBias(rms1.out, lp.wk, null, T, D, kvDim);
  const vRaw = matMulAddBias(rms1.out, lp.wv, null, T, D, kvDim);

  const qRope = new Float64Array(qRaw);
  const kRope = new Float64Array(kRaw);
  for (let t = 0; t < T; t++) {
    for (let h = 0; h < H; h++) {
      applyRopeInPlace(qRope, t * D + h * dk, t, dk, cfg.ropeBase, false);
    }
    for (let kvh = 0; kvh < kvH; kvh++) {
      applyRopeInPlace(kRope, t * kvDim + kvh * dk, t, dk, cfg.ropeBase, false);
    }
  }

  const attnScoresRaw = new Float64Array(H * T * T);
  const attnScoresMasked = new Float64Array(H * T * T);
  const attnWeights = new Float64Array(H * T * T);
  const attnConcat = new Float64Array(T * D);

  for (let h = 0; h < H; h++) {
    const hOff = h * dk;
    const kvh = Math.floor(h / groupSize);
    const kvOff = kvh * dk;
    const matOff = h * T * T;
    for (let i = 0; i < T; i++) {
      let maxScore = -Infinity;
      const qiOff = i * D + hOff;
      for (let j = 0; j < T; j++) {
        let dot = 0;
        const kjOff = j * kvDim + kvOff;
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
          out += attnWeights[matOff + i * T + j] * vRaw[j * kvDim + kvOff + d];
        }
        attnConcat[i * D + hOff + d] = out;
      }
    }
  }

  const attnProj = matMulAddBias(attnConcat, lp.wo, null, T, D, D);
  const xMid = new Float64Array(T * D);
  for (let idx = 0; idx < xMid.length; idx++) xMid[idx] = currentX[idx] + attnProj[idx];

  const rms2 = rmsNormForward(xMid, lp.rms2Gamma, T, D, cfg.normEps);
  const ffGatePre = matMulAddBias(rms2.out, lp.wGate, null, T, D, F);
  const ffUp = matMulAddBias(rms2.out, lp.wUp, null, T, D, F);
  const ffAct = new Float64Array(T * F);
  for (let idx = 0; idx < ffAct.length; idx++) {
    const g = ffGatePre[idx];
    const sig = 1 / (1 + Math.exp(-Math.max(-45, Math.min(45, g))));
    ffAct[idx] = g * sig * ffUp[idx];
  }
  const ffOut = matMulAddBias(ffAct, lp.wDown, null, T, F, D);

  const xOut = new Float64Array(T * D);
  for (let idx = 0; idx < xOut.length; idx++) xOut[idx] = xMid[idx] + ffOut[idx];

  return {
    xIn: currentX,
    rms1Inv: rms1.invRms,
    rms1Norm: rms1.norm,
    rms1Out: rms1.out,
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
    rms2Inv: rms2.invRms,
    rms2Norm: rms2.norm,
    rms2Out: rms2.out,
    ffGatePre,
    ffUp,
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
  const kvH = cfg.nKvHeads;
  const dk = cfg.headDim;
  const kvDim = kvH * dk;
  const groupSize = Math.max(1, Math.floor(H / kvH));
  const F = cfg.dFF;
  const scale = 1 / Math.sqrt(dk);

  const dFfOut = dCurrentX;
  const dXMid = new Float64Array(dCurrentX);

  // 1. SwiGLU backward
  const dFfAct = new Float64Array(T * F);
  matMulBackwardAccum(lc.ffAct, lp.wDown, dFfOut, gl.wDown, dFfAct, T, F, D);

  const dGate = new Float64Array(T * F);
  const dUp = new Float64Array(T * F);
  for (let idx = 0; idx < dFfAct.length; idx++) {
    const da = dFfAct[idx];
    const g = lc.ffGatePre[idx];
    const u = lc.ffUp[idx];
    const sig = 1 / (1 + Math.exp(-Math.max(-45, Math.min(45, g))));
    const silu = g * sig;
    dUp[idx] = da * silu;
    const dSilu = da * u;
    dGate[idx] = dSilu * sig * (1 + g * (1 - sig));
  }

  const dRms2Out = new Float64Array(T * D);
  matMulBackwardAccum(lc.rms2Out, lp.wGate, dGate, gl.wGate, dRms2Out, T, D, F);
  matMulBackwardAccum(lc.rms2Out, lp.wUp, dUp, gl.wUp, dRms2Out, T, D, F);

  const dXMidFromRms2 = rmsNormBackward(
    dRms2Out,
    lc.rms2Norm,
    lc.rms2Inv,
    lp.rms2Gamma,
    gl.rms2Gamma,
    T,
    D
  );
  for (let idx = 0; idx < dXMid.length; idx++) dXMid[idx] += dXMidFromRms2[idx];

  // 2. Attention Wo backward
  const dAttnProj = dXMid;
  const dXIn = new Float64Array(dXMid);
  const dAttnConcat = new Float64Array(T * D);
  matMulBackwardAccum(lc.attnConcat, lp.wo, dAttnProj, gl.wo, dAttnConcat, T, D, D);

  // 3. GQA Attention backward
  const dQRope = new Float64Array(T * D);
  const dKRope = new Float64Array(T * kvDim);
  const dVRaw = new Float64Array(T * kvDim);

  for (let h = 0; h < H; h++) {
    const hOff = h * dk;
    const kvh = Math.floor(h / groupSize);
    const kvOff = kvh * dk;
    const matOff = h * T * T;
    for (let i = 0; i < T; i++) {
      const dA = new Float64Array(i + 1);
      for (let j = 0; j <= i; j++) {
        const aw = lc.attnWeights[matOff + i * T + j];
        let dotGrad = 0;
        for (let d = 0; d < dk; d++) {
          const doVal = dAttnConcat[i * D + hOff + d];
          dVRaw[j * kvDim + kvOff + d] += aw * doVal;
          dotGrad += doVal * lc.vRaw[j * kvDim + kvOff + d];
        }
        dA[j] = dotGrad;
      }

      let dotADa = 0;
      for (let j = 0; j <= i; j++) {
        dotADa += lc.attnWeights[matOff + i * T + j] * dA[j];
      }
      const qiOff = i * D + hOff;
      for (let j = 0; j <= i; j++) {
        const aw = lc.attnWeights[matOff + i * T + j];
        const dScore = aw * (dA[j] - dotADa) * scale;
        const kjOff = j * kvDim + kvOff;
        for (let d = 0; d < dk; d++) {
          dQRope[qiOff + d] += dScore * lc.kRope[kjOff + d];
          dKRope[kjOff + d] += dScore * lc.qRope[qiOff + d];
        }
      }
    }
  }

  // Inverse RoPE on dQ and dK
  const dQRaw = dQRope;
  const dKRaw = dKRope;
  for (let t = 0; t < T; t++) {
    for (let h = 0; h < H; h++) {
      applyRopeInPlace(dQRaw, t * D + h * dk, t, dk, cfg.ropeBase, true);
    }
    for (let kvh = 0; kvh < kvH; kvh++) {
      applyRopeInPlace(dKRaw, t * kvDim + kvh * dk, t, dk, cfg.ropeBase, true);
    }
  }

  const dRms1Out = new Float64Array(T * D);
  matMulBackwardAccum(lc.rms1Out, lp.wq, dQRaw, gl.wq, dRms1Out, T, D, D);
  matMulBackwardAccum(lc.rms1Out, lp.wk, dKRaw, gl.wk, dRms1Out, T, D, kvDim);
  matMulBackwardAccum(lc.rms1Out, lp.wv, dVRaw, gl.wv, dRms1Out, T, D, kvDim);

  const dXInFromRms1 = rmsNormBackward(
    dRms1Out,
    lc.rms1Norm,
    lc.rms1Inv,
    lp.rms1Gamma,
    gl.rms1Gamma,
    T,
    D
  );
  for (let idx = 0; idx < dXIn.length; idx++) dXIn[idx] += dXInFromRms1[idx];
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

  const rmsF = rmsNormForward(currentX, weights.rmsFGamma, T, D, cfg.normEps);
  const logits = matMulAddBias(rmsF.out, weights.lmHeadW, weights.lmHeadB, T, D, vocabSize);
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
    rmsFInv: rmsF.invRms,
    rmsFNorm: rmsF.norm,
    rmsFOut: rmsF.out,
    logits,
    probs,
  };
}

// --- 5. Analitik Geri Yayılım + Gerçek Activation Checkpointing + GQA KV-Cache ---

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

  const dRmsFOut = new Float64Array(T * D);
  matMulBackwardAccum(cache.rmsFOut, weights.lmHeadW, dLogits, grads.lmHeadW, dRmsFOut, T, D, vocabSize, grads.lmHeadB);

  let dCurrentX = rmsNormBackward(
    dRmsFOut,
    cache.rmsFNorm,
    cache.rmsFInv,
    weights.rmsFGamma,
    grads.rmsFGamma,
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
  }

  const rmsF = rmsNormForward(currentX, weights.rmsFGamma, T, D, cfg.normEps);
  const logits = matMulAddBias(rmsF.out, weights.lmHeadW, weights.lmHeadB, T, D, vocabSize);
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

  const dRmsFOut = new Float64Array(T * D);
  matMulBackwardAccum(rmsF.out, weights.lmHeadW, dLogits, grads.lmHeadW, dRmsFOut, T, D, vocabSize, grads.lmHeadB);

  let dCurrentX = rmsNormBackward(
    dRmsFOut,
    rmsF.norm,
    rmsF.invRms,
    weights.rmsFGamma,
    grads.rmsFGamma,
    T,
    D
  );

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

export function createKvCache(cfg: TransformerConfig, maxLen = 512): KvCache {
  const kvDim = cfg.nKvHeads * cfg.headDim;
  return {
    maxLen,
    length: 0,
    layers: Array.from({ length: cfg.nLayers }, () => ({
      k: new Float64Array(maxLen * kvDim),
      v: new Float64Array(maxLen * kvDim),
    })),
  };
}

/**
 * Gerçek GQA KV-Cache İleri Yayılımı:
 * Yalnızca `nKvHeads` kadar K ve V vektörü saklar (MHA'ya kıyasla H/nKvHeads kat bellek tasarrufu).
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
  const kvH = cfg.nKvHeads;
  const dk = cfg.headDim;
  const kvDim = kvH * dk;
  const groupSize = Math.max(1, Math.floor(H / kvH));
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
    const rms1 = rmsNormForward(x, lp.rms1Gamma, 1, D, cfg.normEps);

    const q = matMulAddBias(rms1.out, lp.wq, null, 1, D, D);
    const k = matMulAddBias(rms1.out, lp.wk, null, 1, D, kvDim);
    const v = matMulAddBias(rms1.out, lp.wv, null, 1, D, kvDim);

    for (let h = 0; h < H; h++) {
      applyRopeInPlace(q, h * dk, pos, dk, cfg.ropeBase, false);
    }
    for (let kvh = 0; kvh < kvH; kvh++) {
      applyRopeInPlace(k, kvh * dk, pos, dk, cfg.ropeBase, false);
    }

    cl.k.set(k, pos * kvDim);
    cl.v.set(v, pos * kvDim);

    const attnConcat = new Float64Array(D);
    const seqLenNow = pos + 1;
    const scores = new Float64Array(seqLenNow);

    for (let h = 0; h < H; h++) {
      const hOff = h * dk;
      const kvOff = Math.floor(h / groupSize) * dk;
      let maxS = -Infinity;
      for (let j = 0; j < seqLenNow; j++) {
        let dot = 0;
        const kOff = j * kvDim + kvOff;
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
          acc += scores[j] * inv * cl.v[j * kvDim + kvOff + d];
        }
        attnConcat[hOff + d] = acc;
      }
    }

    const attnProj = matMulAddBias(attnConcat, lp.wo, null, 1, D, D);
    const xMid = new Float64Array(D);
    for (let i = 0; i < D; i++) xMid[i] = x[i] + attnProj[i];

    const rms2 = rmsNormForward(xMid, lp.rms2Gamma, 1, D, cfg.normEps);
    const ffGatePre = matMulAddBias(rms2.out, lp.wGate, null, 1, D, F);
    const ffUp = matMulAddBias(rms2.out, lp.wUp, null, 1, D, F);
    const ffAct = new Float64Array(F);
    for (let i = 0; i < F; i++) {
      const g = ffGatePre[i];
      const sig = 1 / (1 + Math.exp(-Math.max(-45, Math.min(45, g))));
      ffAct[i] = g * sig * ffUp[i];
    }
    const ffOut = matMulAddBias(ffAct, lp.wDown, null, 1, F, D);

    const xOut = new Float64Array(D);
    for (let i = 0; i < D; i++) xOut[i] = xMid[i] + ffOut[i];
    x = xOut;
  }

  kv.length = pos + 1;
  const rmsF = rmsNormForward(x, weights.rmsFGamma, 1, D, cfg.normEps);
  return matMulAddBias(rmsF.out, weights.lmHeadW, weights.lmHeadB, 1, D, vocabSize);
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
  clipNorm = 1.0
): number {
  const gNorm = computeGradNorm(refs);
  const safeNorm = Number.isFinite(gNorm) ? gNorm : 0;
  const clipScale = safeNorm > clipNorm ? clipNorm / safeNorm : 1.0;

  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;
  const b1Corr = 1 - Math.pow(beta1, Math.max(1, step));
  const b2Corr = 1 - Math.pow(beta2, Math.max(1, step));

  for (const r of refs) {
    const { data, grad, m, v, decay } = r;
    for (let i = 0; i < data.length; i++) {
      const rawG = grad[i];
      if (!Number.isFinite(rawG)) {
        grad[i] = 0;
        continue;
      }
      const g = rawG * clipScale;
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
  return safeNorm;
}

// --- 6b. Ölçekleme Yardımcıları ---

export function computeScheduledLr(
  stepIdx: number,
  totalSteps: number,
  peakLr: number,
  warmupSteps = 3,
  minLrRatio = 0.1
): number {
  const T = Math.max(1, Math.floor(totalSteps));
  const s = Math.max(0, Math.min(T - 1, Math.floor(stepIdx)));
  if (T === 1) return peakLr;
  const w = Math.max(0, Math.min(T - 1, Math.round(warmupSteps)));
  if (w > 0 && s < w) {
    return Math.max(peakLr * 0.1, peakLr * ((s + 1) / w));
  }
  const decaySteps = Math.max(1, T - w);
  const progress = Math.min(1, Math.max(0, (s - w + 1) / decaySteps));
  const cosine = 0.5 * (1 + Math.cos(Math.PI * progress));
  return peakLr * (minLrRatio + (1 - minLrRatio) * cosine);
}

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
  const zero = createZeroGrads(w);
  const pairs = collectWeightGradPairs(w, zero);
  const total = pairs.reduce((s, r) => s + r.data.length, 0);
  const flat = new Float64Array(total);
  let off = 0;
  for (const r of pairs) {
    flat.set(r.data, off);
    off += r.data.length;
  }
  return flat;
}

export function importFlatWeights(flat: Float64Array, target: ModelWeights): void {
  const zero = createZeroGrads(target);
  const pairs = collectWeightGradPairs(target, zero);
  let off = 0;
  for (const r of pairs) {
    r.data.set(flat.subarray(off, off + r.data.length));
    off += r.data.length;
  }
}

function forwardSequenceLossOnly(
  cfg: TransformerConfig,
  weights: ModelWeights,
  tokenIds: number[],
  vocabSize: number
): { seqLossSum: number; activeTokens: number } {
  const T = Math.min(tokenIds.length, cfg.maxSeqLen);
  const active = T - 1;
  if (active <= 0) return { seqLossSum: 0, activeTokens: 0 };

  const D = cfg.dModel;
  const H = cfg.nHeads;
  const kvH = cfg.nKvHeads;
  const dk = cfg.headDim;
  const kvDim = kvH * dk;
  const groupSize = Math.max(1, Math.floor(H / kvH));
  const F = cfg.dFF;
  const scale = 1 / Math.sqrt(dk);

  let currentX = new Float64Array(T * D);
  for (let t = 0; t < T; t++) {
    const id = Math.max(0, Math.min(vocabSize - 1, tokenIds[t]));
    const eOff = id * D;
    const tOff = t * D;
    for (let i = 0; i < D; i++) currentX[tOff + i] = weights.tokenEmb[eOff + i];
  }

  const scoresRow = new Float64Array(T);
  const attnConcat = new Float64Array(T * D);
  const ffAct = new Float64Array(T * F);

  for (let l = 0; l < cfg.nLayers; l++) {
    const lp = weights.layers[l];
    const rms1 = rmsNormForward(currentX, lp.rms1Gamma, T, D, cfg.normEps);
    const qRope = matMulAddBias(rms1.out, lp.wq, null, T, D, D);
    const kRope = matMulAddBias(rms1.out, lp.wk, null, T, D, kvDim);
    const vRaw = matMulAddBias(rms1.out, lp.wv, null, T, D, kvDim);

    for (let t = 0; t < T; t++) {
      for (let h = 0; h < H; h++) {
        applyRopeInPlace(qRope, t * D + h * dk, t, dk, cfg.ropeBase, false);
      }
      for (let kvh = 0; kvh < kvH; kvh++) {
        applyRopeInPlace(kRope, t * kvDim + kvh * dk, t, dk, cfg.ropeBase, false);
      }
    }

    attnConcat.fill(0);
    for (let h = 0; h < H; h++) {
      const hOff = h * dk;
      const kvh = Math.floor(h / groupSize);
      const kvOff = kvh * dk;
      for (let i = 0; i < T; i++) {
        let maxScore = -Infinity;
        const qiOff = i * D + hOff;
        for (let j = 0; j <= i; j++) {
          let dot = 0;
          const kjOff = j * kvDim + kvOff;
          for (let d = 0; d < dk; d++) {
            dot += qRope[qiOff + d] * kRope[kjOff + d];
          }
          const s = dot * scale;
          scoresRow[j] = s;
          if (s > maxScore) maxScore = s;
        }
        let sumExp = 0;
        for (let j = 0; j <= i; j++) {
          const e = Math.exp(scoresRow[j] - maxScore);
          scoresRow[j] = e;
          sumExp += e;
        }
        const inv = sumExp > 0 ? 1 / sumExp : 1;
        const outBase = i * D + hOff;
        for (let j = 0; j <= i; j++) {
          const w = scoresRow[j] * inv;
          const vBase = j * kvDim + kvOff;
          for (let d = 0; d < dk; d++) {
            attnConcat[outBase + d] += w * vRaw[vBase + d];
          }
        }
      }
    }

    const attnProj = matMulAddBias(attnConcat, lp.wo, null, T, D, D);
    const xMid = new Float64Array(T * D);
    for (let idx = 0; idx < xMid.length; idx++) xMid[idx] = currentX[idx] + attnProj[idx];

    const rms2 = rmsNormForward(xMid, lp.rms2Gamma, T, D, cfg.normEps);
    const ffGatePre = matMulAddBias(rms2.out, lp.wGate, null, T, D, F);
    const ffUp = matMulAddBias(rms2.out, lp.wUp, null, T, D, F);
    for (let idx = 0; idx < ffAct.length; idx++) {
      const g = ffGatePre[idx];
      const sig = 1 / (1 + Math.exp(-Math.max(-45, Math.min(45, g))));
      ffAct[idx] = g * sig * ffUp[idx];
    }
    const ffOut = matMulAddBias(ffAct, lp.wDown, null, T, F, D);

    for (let idx = 0; idx < xMid.length; idx++) xMid[idx] += ffOut[idx];
    currentX = xMid;
  }

  const rmsF = rmsNormForward(currentX, weights.rmsFGamma, active, D, cfg.normEps);
  const logits = matMulAddBias(rmsF.out, weights.lmHeadW, weights.lmHeadB, active, D, vocabSize);

  let seqLossSum = 0;
  for (let t = 0; t < active; t++) {
    const off = t * vocabSize;
    let maxL = -Infinity;
    for (let v = 0; v < vocabSize; v++) {
      if (logits[off + v] > maxL) maxL = logits[off + v];
    }
    let sumExp = 0;
    for (let v = 0; v < vocabSize; v++) {
      sumExp += Math.exp(Math.max(-45, Math.min(45, logits[off + v] - maxL)));
    }
    const targetId = Math.max(0, Math.min(vocabSize - 1, tokenIds[t + 1]));
    const targetExp = Math.exp(Math.max(-45, Math.min(45, logits[off + targetId] - maxL)));
    const pTarget = Math.max(1e-12, sumExp > 0 ? targetExp / sumExp : 1 / vocabSize);
    seqLossSum += -Math.log(pTarget);
  }

  return { seqLossSum, activeTokens: active };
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
    const { seqLossSum, activeTokens } = forwardSequenceLossOnly(cfg, weights, ids, vocabSize);
    if (activeTokens <= 0) continue;
    totalWeightedLoss += seqLossSum;
    totalTokens += activeTokens;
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
  const paramMemoryKb = Number(((paramCount * 8) / 1024).toFixed(1));
  const optimizerMemoryKb = Number(((paramCount * 8 * 2) / 1024).toFixed(1));
  const D = cfg.dModel;
  const H = cfg.nHeads;
  const kvDim = cfg.nKvHeads * cfg.headDim;
  const F = cfg.dFF;
  const T = Math.min(seqLen, cfg.maxSeqLen);
  const floatsPerLayerStd =
    T * D * 8 +      // xIn, rms1Norm/Out, qRaw/Rope, attnConcat/Proj, xMid, rms2Norm/Out
    T * kvDim * 5 +  // kRaw/Rope, vRaw, dKRope, dVRaw
    H * T * T * 3 +  // attnScoresRaw/Masked/Weights
    T * F * 3;       // ffGatePre, ffUp, ffAct
  const stdFloats = batchSize * cfg.nLayers * floatsPerLayerStd;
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
  return resolveWritableDataPath('TRANSFORMER_DB_PATH', 'transformer_gpt.db');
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
  return f64ToBlob(exportFlatWeights(w));
}

function deserializeWeights(raw: unknown, target: ModelWeights): void {
  const zero = createZeroGrads(target);
  const pairs = collectWeightGradPairs(target, zero);
  const totalFloats = pairs.reduce((s, r) => s + r.data.length, 0);
  const merged = blobToF64(raw, totalFloats);
  let off = 0;
  for (const r of pairs) {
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

export function getMeta(db: DatabaseSync, key: string, fallback = ''): string {
  const row = db.prepare('SELECT value FROM gpt_meta WHERE key = ?').get(key) as
    | { value: string }
    | undefined;
  return row ? row.value : fallback;
}
export function setMeta(db: DatabaseSync, key: string, value: string): void {
  db.prepare(
    'INSERT INTO gpt_meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value'
  ).run(key, value);
}

export function saveCheckpoint(db: DatabaseSync, st: EngineState, preSerializedWeights?: Buffer): void {
  const now = new Date().toISOString();
  const weightsBlob = preSerializedWeights ?? serializeWeights(st.weights);
  const zeroOptBlob = st.step === 0 ? Buffer.alloc(weightsBlob.byteLength) : null;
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
    weightsBlob,
    zeroOptBlob ?? serializeWeights(st.adamM),
    zeroOptBlob ?? serializeWeights(st.adamV),
    now
  );
  setMeta(db, 'config_json', JSON.stringify(st.cfg));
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

export function saveBestCheckpoint(db: DatabaseSync, st: EngineState, valLoss: number, preSerializedWeights?: Buffer): void {
  const now = new Date().toISOString();
  db.prepare(`
    INSERT INTO gpt_best_checkpoint (id, step, val_loss, weights_blob, updated_at)
    VALUES ('best', ?, ?, ?, ?)
    ON CONFLICT(id) DO UPDATE SET
      step = excluded.step,
      val_loss = excluded.val_loss,
      weights_blob = excluded.weights_blob,
      updated_at = excluded.updated_at
  `).run(st.step, valLoss, preSerializedWeights ?? serializeWeights(st.weights), now);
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

  let cfg = DEFAULT_CONFIG;
  const rawCfg = getMeta(db, 'config_json', '');
  if (rawCfg) {
    try {
      cfg = normalizeConfig(JSON.parse(rawCfg) as Partial<TransformerConfig>);
    } catch {
      cfg = DEFAULT_CONFIG;
    }
  }

  const weights = initWeights(cfg, vocab.length, 20261223);
  const adamM = createZeroGrads(weights);
  const adamV = createZeroGrads(weights);
  deserializeWeights(row.weights_blob, weights);
  deserializeWeights(row.m_blob, adamM);
  deserializeWeights(row.v_blob, adamV);

  const st: EngineState = {
    cfg,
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
    lastLr: Number(getMeta(db, 'last_lr', '0.004')) || 0.004,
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
  return {
    train: [...DEFAULT_CORPUS],
    val: [...DEFAULT_VAL_CORPUS],
    test: [...DEFAULT_TEST_CORPUS],
  };
}

function initializeFreshModelOnSplits(
  db: DatabaseSync,
  cfg: TransformerConfig,
  splits: DatasetSplits,
  targetMerges = 64
): EngineState {
  const now = new Date().toISOString();
  db.exec('DELETE FROM gpt_history; DELETE FROM gpt_best_checkpoint;');

  // SIFIR VERİ SIZINTISI: BPE sözlüğü YALNIZCA eğitim (train) seti üzerinde eğitilir!
  const bpe = trainBpeTokenizer(splits.train, targetMerges);
  const weights = initWeights(cfg, bpe.vocab.length, 20261223);
  const adamM = createZeroGrads(weights);
  const adamV = createZeroGrads(weights);

  const trainSeqs = splits.train.flatMap((line) =>
    chunkSequenceSlidingWindow(encodeBpe(bpe, line, true).ids, cfg.maxSeqLen)
  );
  const valSeqs = splits.val.flatMap((line) =>
    chunkSequenceSlidingWindow(encodeBpe(bpe, line, true).ids, cfg.maxSeqLen)
  );
  const isLargeInit = countParameters(weights) > 1_000_000;
  const initTrainSeqs = isLargeInit && trainSeqs.length > 6 ? trainSeqs.slice(0, 6) : trainSeqs;
  const initValSeqs = isLargeInit && valSeqs.length > 3 ? valSeqs.slice(0, 3) : valSeqs;
  const initTrain = evaluateDatasetLoss(cfg, weights, initTrainSeqs, bpe.vocab.length);
  const initVal = splits.val.length > 0 ? evaluateDatasetLoss(cfg, weights, initValSeqs, bpe.vocab.length) : null;

  const st: EngineState = {
    cfg,
    bpe,
    weights,
    adamM,
    adamV,
    step: 0,
    totalTokensTrained: 0,
    currentLoss: initTrain.loss,
    lastValLoss: initVal ? initVal.loss : null,
    lastTestLoss: null,
    bestValLoss: initVal ? initVal.loss : null,
    bestStep: initVal ? 0 : null,
    lastGradNorm: 0,
    lastOptimizer: 'adamw',
    lastLr: 0.004,
  };
  const serializedWeights = serializeWeights(st.weights);
  saveCheckpoint(db, st, serializedWeights);
  if (initVal) saveBestCheckpoint(db, st, initVal.loss, serializedWeights);
  db.prepare(`
    INSERT INTO gpt_history (step, stage, optimizer, loss, val_loss, perplexity, grad_norm, lr, tokens_processed, created_at)
    VALUES (0, 'pretrain', 'adamw', ?, ?, ?, 0, 0.004, 0, ?)
  `).run(initTrain.loss, st.lastValLoss, initTrain.perplexity, now);

  cachedEngine = st;
  return st;
}

function ensureInitialized(db: DatabaseSync): void {
  // Eski v1 (24d/2L GELU) DB'den veya ilk kurulumdan otomatik olarak v2 GQA+SwiGLU+RMSNorm 256d/8L mimarisine geç
  if (getMeta(db, 'gpt_boot_v2_gqa_swiglu', '') === 'true') {
    return;
  }

  const now = new Date().toISOString();
  const existingSplits = getDatasetSplits(db);
  const hasExistingData = (db.prepare('SELECT COUNT(*) AS cnt FROM gpt_dataset').get() as { cnt: number }).cnt > 0;
  const splits = hasExistingData
    ? existingSplits
    : { train: [...DEFAULT_CORPUS], val: [...DEFAULT_VAL_CORPUS], test: [...DEFAULT_TEST_CORPUS] };

  db.exec('BEGIN IMMEDIATE;');
  try {
    if (!hasExistingData) {
      seedDatasetRows(db, splits, now);
    }
    const sftCnt = (db.prepare('SELECT COUNT(*) AS cnt FROM gpt_sft').get() as { cnt: number }).cnt;
    if (sftCnt === 0) {
      for (const p of DEFAULT_SFT_PAIRS) {
        db.prepare('INSERT INTO gpt_sft (prompt, response, created_at) VALUES (?, ?, ?)').run(p.prompt, p.response, now);
      }
    }
    const prefCnt = (db.prepare('SELECT COUNT(*) AS cnt FROM gpt_preferences').get() as { cnt: number }).cnt;
    if (prefCnt === 0) {
      for (const pref of DEFAULT_PREFERENCE_PAIRS) {
        db.prepare('INSERT INTO gpt_preferences (prompt, chosen, rejected, created_at) VALUES (?, ?, ?, ?)').run(
          pref.prompt,
          pref.chosen,
          pref.rejected,
          now
        );
      }
    }

    initializeFreshModelOnSplits(db, DEFAULT_CONFIG, splits, 64);
    setMeta(db, 'gpt_boot_v2_gqa_swiglu', 'true');
    db.exec('COMMIT;');
  } catch (err) {
    try {
      db.exec('ROLLBACK;');
    } catch {
      // ignore
    }
    throw err;
  }
}

// --- 8. Mimari Değiştirme, Veri Kümesi Ayrımı, Eğitim (Pretrain / SFT / DPO) ---

export function updateModelArchitecture(params: {
  presetId?: ArchitecturePresetId;
  dModel?: number;
  nHeads?: number;
  nKvHeads?: number;
  nLayers?: number;
  dFF?: number;
  maxSeqLen?: number;
}): TransformerStatusSnapshot {
  const db = ensureDb();
  const st = loadEngine(db);
  const nextCfg = normalizeConfig(params);
  const splits = getDatasetSplits(db);
  const mergesCount = Math.max(8, Math.min(256, st.bpe.merges.length || 64));
  initializeFreshModelOnSplits(db, nextCfg, splits, mergesCount);
  setMeta(db, 'gpt_boot_v2_gqa_swiglu', 'true');
  return getTransformerStatus();
}

export function updateDatasetSplits(params: {
  train: string[];
  val?: string[];
  test?: string[];
  targetMerges?: number;
}): TransformerStatusSnapshot {
  const db = ensureDb();
  const currentSt = loadEngine(db);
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
  const nextSplits = { train: cleanTrain, val: cleanVal, test: cleanTest };
  seedDatasetRows(db, nextSplits, now);
  const targetMerges = Math.max(8, Math.min(256, params.targetMerges ?? 64));
  initializeFreshModelOnSplits(db, currentSt.cfg, nextSplits, targetMerges);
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

  const numSteps = Math.max(1, Math.min(80, params.steps ?? 10));
  const peakLr = Math.max(1e-4, Math.min(0.25, params.lr ?? 0.004));
  const opt: OptimizerKind = params.optimizer ?? 'adamw';
  const wd = Math.max(0, Math.min(0.2, params.weightDecay ?? 0.01));
  const microBatch = Math.max(1, Math.min(trainSeqs.length, params.batchSize ?? Math.min(4, trainSeqs.length)));
  const accumSteps = Math.max(1, Math.min(8, params.accumSteps ?? 1));
  const useBucket = params.bucketBatching !== false;
  const useCkpt = Boolean(params.gradientCheckpointing);
  const useCosine = params.cosineSchedule !== false;
  const warmupSteps = Math.max(0, Math.min(numSteps, params.warmupSteps ?? Math.min(3, Math.floor(numSteps / 4))));
  const vocabSize = st.bpe.vocab.length;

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

  // Son ağırlık güncellemesinden SONRA tam Train & Val seti yeniden ölçülür!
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

  const numSteps = Math.max(1, Math.min(40, params.steps ?? 8));
  const lr = Math.max(1e-4, Math.min(0.15, params.lr ?? 0.003));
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
  const lr = Math.max(1e-4, Math.min(0.1, params.lr ?? 0.01));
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

  const diff = beta * (lpPosBefore - lpNegBefore);
  const sig = 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, diff))));
  const dpoLoss = -Math.log(Math.max(1e-12, sig));
  const gradFactor = beta * (1 - sig);

  const grads = createZeroGrads(st.weights);
  const dPosLogits = new Float64Array(cPosBefore.seqLen * vocabSize);
  for (let t = startPos; t < cPosBefore.seqLen - 1; t++) {
    const tgt = cPosBefore.tokenIds[t + 1];
    const off = t * vocabSize;
    for (let v = 0; v < vocabSize; v++) {
      dPosLogits[off + v] = gradFactor * (cPosBefore.probs[off + v] - (v === tgt ? 1 : 0));
    }
  }
  transformerBackwardFromLogitGrad(st.cfg, st.weights, grads, cPosBefore, dPosLogits, vocabSize);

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
  const dpoRefs = collectParamRefs(st.weights, grads, createZeroGrads(st.weights), createZeroGrads(st.weights));
  const gNorm = applyOptimizerStep(dpoRefs, 'sgd', st.step, lr, 0, 5.0);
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

export function cloneWeights(w: ModelWeights): ModelWeights {
  return {
    tokenEmb: new Float64Array(w.tokenEmb),
    layers: w.layers.map((l) => ({
      rms1Gamma: new Float64Array(l.rms1Gamma),
      wq: new Float64Array(l.wq),
      wk: new Float64Array(l.wk),
      wv: new Float64Array(l.wv),
      wo: new Float64Array(l.wo),
      rms2Gamma: new Float64Array(l.rms2Gamma),
      wGate: new Float64Array(l.wGate),
      wUp: new Float64Array(l.wUp),
      wDown: new Float64Array(l.wDown),
    })),
    rmsFGamma: new Float64Array(w.rmsFGamma),
    lmHeadW: new Float64Array(w.lmHeadW),
    lmHeadB: new Float64Array(w.lmHeadB),
  };
}

export function inspectTransformerStep(
  text = "Türkiye'nin başkenti Ankara'dır.",
  probeLr = 0.004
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
  const gradPairs = collectWeightGradPairs(st.weights, grads);
  let gNormSq = 0;
  for (const p of gradPairs) {
    for (let i = 0; i < p.grad.length; i++) gNormSq += p.grad[i] * p.grad[i];
  }
  const gradNorm = Math.sqrt(gNormSq);

  // Belleği şişirmeden yalnızca probeW kopyası üzerinde tek adımlık AdamW önizlemesi uygula
  const probeW = cloneWeights(st.weights);
  const clipScale = gradNorm > 1.0 ? 1.0 / gradNorm : 1.0;
  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;
  const nextStep = Math.max(1, st.step + 1);
  const b1Corr = 1 - Math.pow(beta1, nextStep);
  const b2Corr = 1 - Math.pow(beta2, nextStep);
  const baseRefs = collectParamRefs(st.weights, grads, st.adamM, st.adamV);
  const probeZeroG = createZeroGrads(probeW);
  const probeRefs = collectParamRefs(probeW, probeZeroG, probeZeroG, probeZeroG);
  for (let r = 0; r < baseRefs.length; r++) {
    const src = baseRefs[r];
    const dst = probeRefs[r].data;
    const len = dst.length;
    for (let i = 0; i < len; i++) {
      const g = src.grad[i] * clipScale;
      const mNext = beta1 * src.m[i] + (1 - beta1) * g;
      const vNext = beta2 * src.v[i] + (1 - beta2) * g * g;
      const wBase = src.decay ? dst[i] * (1 - probeLr * 0.01) : dst[i];
      dst[i] = wBase - probeLr * ((mNext / b1Corr) / (Math.sqrt(vNext / b2Corr) + eps));
    }
  }
  const afterCache = transformerForward(st.cfg, probeW, tokenIds, vocabSize);
  const lossAfter = computeSequenceLossAndGrad(afterCache, vocabSize).loss;

  const parameterGradSamples: InspectionReport['parameterGradSamples'] = [];
  const sampleTargets: Array<{ name: string; arr: Float64Array; g: Float64Array; idx: number }> = [
    { name: 'lmHeadW[0]', arr: st.weights.lmHeadW, g: grads.lmHeadW, idx: 0 },
    { name: 'lmHeadB[target]', arr: st.weights.lmHeadB, g: grads.lmHeadB, idx: Math.min(vocabSize - 1, tokenIds[1] ?? 0) },
    { name: 'L0.wq[0]', arr: st.weights.layers[0].wq, g: grads.layers[0].wq, idx: 0 },
    { name: 'L0.wk[0]', arr: st.weights.layers[0].wk, g: grads.layers[0].wk, idx: 0 },
    { name: 'L0.wGate[0]', arr: st.weights.layers[0].wGate, g: grads.layers[0].wGate, idx: 0 },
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

  const kvDim = st.cfg.nKvHeads * st.cfg.headDim;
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
        const off = pos * D;
        let mean = 0;
        for (let i = 0; i < D; i++) mean += l0.xIn[off + i];
        mean /= D;
        let vSum = 0;
        for (let i = 0; i < D; i++) {
          const diff = l0.xIn[off + i] - mean;
          vSum += diff * diff;
        }
        const rms = 1 / Math.max(1e-12, l0.rms1Inv[pos]);
        return {
          pos,
          token: tok,
          mean: Number(mean.toFixed(4)),
          variance: Number((vSum / D).toFixed(4)),
          rms: Number(rms.toFixed(4)),
          xFirst4: roundVec(l0.xIn, pos * D, 4),
          normFirst4: roundVec(l0.rms1Norm, pos * D, 4),
        };
      }),
      qFirst4: Array.from({ length: Math.min(dispT, 6) }, (_, pos) => roundVec(l0.qRope, pos * D, 4)),
      kFirst4: Array.from({ length: Math.min(dispT, 6) }, (_, pos) => roundVec(l0.kRope, pos * kvDim, 4)),
      vFirst4: Array.from({ length: Math.min(dispT, 6) }, (_, pos) => roundVec(l0.vRaw, pos * kvDim, 4)),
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

// --- 10. Gerçek Autoregressive Çıkarım (Inference + GQA KV-Cache) ---

export function generateWithTransformer(params: {
  prompt: string;
  maxNewTokens?: number;
  minNewTokens?: number;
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
  const maxNew = Math.max(1, Math.min(64, params.maxNewTokens ?? 16));
  const minNew = Math.max(0, Math.min(maxNew, params.minNewTokens ?? (maxNew > 1 ? 1 : 0)));
  const temp = Math.max(0.05, Math.min(2.0, params.temperature ?? 0.6));
  const topK = Math.max(1, Math.min(vocabSize, params.topK ?? 5));
  const useKvCache = params.useKvCache !== false;

  const ids = encodeBpe(st.bpe, params.prompt, true).ids.slice(0, -1);
  const prefillIds = ids.slice(-st.cfg.maxSeqLen);
  const prefillTokens = prefillIds.length;
  const trace: GenerateStepTrace[] = [];
  const generatedIds: number[] = [];

  let kv: KvCache | null = null;
  let lastLogits: Float64Array | null = null;
  let cachedForwardTokens = 0;
  let naiveForwardTokens = 0;

  if (useKvCache) {
    kv = createKvCache(st.cfg, Math.max(512, prefillTokens + maxNew + 4));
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
      if (v === EOS_ID && step < minNew && vocabSize > 4) continue;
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

// --- 11. Sayısal Gradyan Doğrulama Yardımcısı (GQA + SwiGLU + RMSNorm + RoPE) ---

export function verifyAnalyticalGradientNumerical(epsilon = 1e-5): {
  checks: Array<{ name: string; analytical: number; numerical: number; absError: number; relError: number }>;
  maxAbsError: number;
  maxRelError: number;
  cosineSimilarity: number;
} {
  const cfg: TransformerConfig = {
    presetId: 'custom',
    dModel: 16,
    nHeads: 4,
    nKvHeads: 2,
    headDim: 4,
    nLayers: 2,
    dFF: 24,
    maxSeqLen: 16,
    normEps: 1e-5,
    ropeBase: 10000,
  };
  const vocabSize = 14;
  const ids = [1, 4, 7, 5, 9, 2];
  const weights = initWeights(cfg, vocabSize, 42);
  const grads = createZeroGrads(weights);

  const cache = transformerForward(cfg, weights, ids, vocabSize);
  const { dLogits } = computeSequenceLossAndGrad(cache, vocabSize);
  transformerBackwardFromLogitGrad(cfg, weights, grads, cache, dLogits, vocabSize);

  const targets: Array<{ name: string; w: Float64Array; g: Float64Array; idx: number }> = [
    { name: 'lmHeadW[3]', w: weights.lmHeadW, g: grads.lmHeadW, idx: 3 },
    { name: 'lmHeadB[2]', w: weights.lmHeadB, g: grads.lmHeadB, idx: 2 },
    { name: 'rmsFGamma[5]', w: weights.rmsFGamma, g: grads.rmsFGamma, idx: 5 },
    { name: 'L1.wDown[7]', w: weights.layers[1].wDown, g: grads.layers[1].wDown, idx: 7 },
    { name: 'L1.wGate[4]', w: weights.layers[1].wGate, g: grads.layers[1].wGate, idx: 4 },
    { name: 'L1.wUp[9]', w: weights.layers[1].wUp, g: grads.layers[1].wUp, idx: 9 },
    { name: 'L0.wo[11]', w: weights.layers[0].wo, g: grads.layers[0].wo, idx: 11 },
    { name: 'L0.wq[6]', w: weights.layers[0].wq, g: grads.layers[0].wq, idx: 6 },
    { name: 'L0.wk[5]', w: weights.layers[0].wk, g: grads.layers[0].wk, idx: 5 },
    { name: 'L0.wv[3]', w: weights.layers[0].wv, g: grads.layers[0].wv, idx: 3 },
    { name: 'L0.rms1Gamma[2]', w: weights.layers[0].rms1Gamma, g: grads.layers[0].rms1Gamma, idx: 2 },
    { name: 'tokenEmb[4*16+2]', w: weights.tokenEmb, g: grads.tokenEmb, idx: 4 * 16 + 2 },
  ];

  const checks: Array<{ name: string; analytical: number; numerical: number; absError: number; relError: number }> = [];
  let maxAbsError = 0;
  let maxRelError = 0;
  let dotAN = 0;
  let normASq = 0;
  let normNSq = 0;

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
    const relError = absError / Math.max(1e-8, Math.abs(numGrad), Math.abs(anaGrad));
    if (absError > maxAbsError) maxAbsError = absError;
    if (relError > maxRelError) maxRelError = relError;
    dotAN += anaGrad * numGrad;
    normASq += anaGrad * anaGrad;
    normNSq += numGrad * numGrad;
    checks.push({
      name: t.name,
      analytical: Number(anaGrad.toFixed(8)),
      numerical: Number(numGrad.toFixed(8)),
      absError: Number(absError.toExponential(3)),
      relError: Number(relError.toExponential(3)),
    });
  }

  const cosineSimilarity =
    normASq > 0 && normNSq > 0 ? Number((dotAN / (Math.sqrt(normASq) * Math.sqrt(normNSq))).toFixed(9)) : 1;

  return { checks, maxAbsError, maxRelError, cosineSimilarity };
}

// --- 11b. Açık Uçlu Sözlük Genişletme & Sürekli Canlı Öğrenme (0 <UNK> + Replay) ---

function resizeVocabTensorSet(
  weights: ModelWeights,
  adamM: ModelWeights,
  adamV: ModelWeights,
  oldV: number,
  newV: number,
  D: number,
  newTokens: string[],
  tokenToId: Map<string, number>,
  seedBase = 77123
): void {
  if (newV <= oldV) return;

  const growTokenEmb = (oldArr: Float64Array, initRandom: boolean): Float64Array => {
    const next = new Float64Array(newV * D);
    next.set(oldArr.subarray(0, oldV * D));
    if (initRandom) {
      seedPrng(seedBase + newV * 13);
      const embStd = Math.min(0.05, 0.5 / Math.sqrt(D));
      for (let v = oldV; v < newV; v++) {
        const tok = newTokens[v - oldV] ?? '';
        const chars = Array.from(tok);
        let copiedFromChars = 0;
        if (chars.length > 1) {
          for (const ch of chars) {
            const cid = tokenToId.get(ch);
            if (cid !== undefined && cid < oldV) {
              for (let d = 0; d < D; d++) {
                next[v * D + d] += next[cid * D + d];
              }
              copiedFromChars += 1;
            }
          }
        }
        if (copiedFromChars > 0) {
          const inv = 1 / copiedFromChars;
          for (let d = 0; d < D; d++) {
            next[v * D + d] = next[v * D + d] * inv + nextGaussian(embStd * 0.15);
          }
        } else {
          for (let d = 0; d < D; d++) {
            next[v * D + d] = nextGaussian(embStd);
          }
        }
      }
    }
    return next;
  };

  const growLmHeadW = (oldArr: Float64Array, initRandom: boolean): Float64Array => {
    const next = new Float64Array(D * newV);
    for (let i = 0; i < D; i++) {
      const oldRowOff = i * oldV;
      const newRowOff = i * newV;
      next.set(oldArr.subarray(oldRowOff, oldRowOff + oldV), newRowOff);
    }
    if (initRandom) {
      seedPrng(seedBase + newV * 29);
      const linStd = Math.min(0.05, 0.65 / Math.sqrt(D));
      for (let v = oldV; v < newV; v++) {
        const tok = newTokens[v - oldV] ?? '';
        const chars = Array.from(tok);
        const charIds: number[] = [];
        if (chars.length > 1) {
          for (const ch of chars) {
            const cid = tokenToId.get(ch);
            if (cid !== undefined && cid < oldV) charIds.push(cid);
          }
        }
        if (charIds.length > 0) {
          const inv = 1 / charIds.length;
          for (let i = 0; i < D; i++) {
            let avg = 0;
            const rowBase = i * newV;
            for (const cid of charIds) avg += next[rowBase + cid];
            next[rowBase + v] = avg * inv + nextGaussian(linStd * 0.15);
          }
        } else {
          for (let i = 0; i < D; i++) {
            next[i * newV + v] = nextGaussian(linStd);
          }
        }
      }
    }
    return next;
  };

  const growBias = (oldArr: Float64Array): Float64Array => {
    const next = new Float64Array(newV);
    next.set(oldArr.subarray(0, oldV));
    return next;
  };

  weights.tokenEmb = growTokenEmb(weights.tokenEmb, true);
  adamM.tokenEmb = growTokenEmb(adamM.tokenEmb, false);
  adamV.tokenEmb = growTokenEmb(adamV.tokenEmb, false);

  weights.lmHeadW = growLmHeadW(weights.lmHeadW, true);
  adamM.lmHeadW = growLmHeadW(adamM.lmHeadW, false);
  adamV.lmHeadW = growLmHeadW(adamV.lmHeadW, false);

  weights.lmHeadB = growBias(weights.lmHeadB);
  adamM.lmHeadB = growBias(adamM.lmHeadB);
  adamV.lmHeadB = growBias(adamV.lmHeadB);
}

export function expandModelVocabularyForTexts(st: EngineState, texts: string[]): {
  addedTokens: string[];
  addedMerges: number;
  vocabSizeBefore: number;
  vocabSizeAfter: number;
} {
  const vocabSizeBefore = st.bpe.vocab.length;
  const addedTokens: string[] = [];

  // 1. Eksik olan tüm Unicode karakterlerini/sembollerini ekle (0 <UNK> garantisi)
  for (const txt of texts) {
    for (const piece of preTokenizeText(txt)) {
      for (const ch of Array.from(piece)) {
        if (!st.bpe.tokenToId.has(ch)) {
          const id = st.bpe.vocab.length;
          st.bpe.vocab.push(ch);
          st.bpe.tokenToId.set(ch, id);
          addedTokens.push(ch);
        }
      }
    }
  }

  // 2. Yeni öğretilen metindeki sık bitişik alt-kelime/kelime parçalarından en fazla 6 birleştirme ekle
  let addedMerges = 0;
  const candidatePieces = new Set<string>();
  for (const txt of texts) {
    for (const piece of preTokenizeText(txt)) {
      const clean = piece.replace(/^▁/, '');
      if (clean.length >= 2 && clean.length <= 16 && !st.bpe.tokenToId.has(piece)) {
        candidatePieces.add(piece);
      }
    }
  }
  for (const piece of Array.from(candidatePieces).slice(0, 6)) {
    const enc = encodeBpe(st.bpe, piece.replace(/▁/g, ' '), false).tokens;
    if (enc.length === 2) {
      const [left, right] = enc;
      const merged = left + right;
      if (!st.bpe.tokenToId.has(merged)) {
        const newId = st.bpe.vocab.length;
        st.bpe.vocab.push(merged);
        st.bpe.tokenToId.set(merged, newId);
        addedTokens.push(merged);
        st.bpe.merges.push({
          step: st.bpe.merges.length + 1,
          left,
          right,
          merged,
          frequency: 2,
          newTokenId: newId,
        });
        addedMerges += 1;
      }
    }
  }

  const vocabSizeAfter = st.bpe.vocab.length;
  if (vocabSizeAfter > vocabSizeBefore) {
    resizeVocabTensorSet(
      st.weights,
      st.adamM,
      st.adamV,
      vocabSizeBefore,
      vocabSizeAfter,
      st.cfg.dModel,
      addedTokens,
      st.bpe.tokenToId
    );
  }

  return {
    addedTokens,
    addedMerges,
    vocabSizeBefore,
    vocabSizeAfter,
  };
}

function measureTokenAccuracy(
  cfg: TransformerConfig,
  weights: ModelWeights,
  seqs: number[][],
  vocabSize: number
): number {
  let correct = 0;
  let total = 0;
  for (const seq of seqs) {
    if (seq.length < 2) continue;
    const cache = transformerForward(cfg, weights, seq, vocabSize);
    for (let t = 0; t < cache.seqLen - 1; t++) {
      const target = seq[t + 1];
      if (target === PAD_ID) continue;
      const off = t * vocabSize;
      let bestId = 0;
      let bestLogit = -Infinity;
      for (let v = 0; v < vocabSize; v++) {
        if (cache.logits[off + v] > bestLogit) {
          bestLogit = cache.logits[off + v];
          bestId = v;
        }
      }
      if (bestId === target) correct += 1;
      total += 1;
    }
  }
  return total > 0 ? Number((correct / total).toFixed(4)) : 0;
}

function evaluateLossAndAccuracy(
  cfg: TransformerConfig,
  weights: ModelWeights,
  seqs: number[][],
  vocabSize: number
): { loss: number; accuracy: number } {
  let totalLoss = 0;
  let correct = 0;
  let total = 0;
  for (const seq of seqs) {
    if (seq.length < 2) continue;
    const cache = transformerForward(cfg, weights, seq, vocabSize);
    for (let t = 0; t < cache.seqLen - 1; t++) {
      const target = seq[t + 1];
      if (target === PAD_ID) continue;
      const off = t * vocabSize;
      let maxLogit = -Infinity;
      let bestId = 0;
      for (let v = 0; v < vocabSize; v++) {
        const l = cache.logits[off + v];
        if (l > maxLogit) {
          maxLogit = l;
          bestId = v;
        }
      }
      let sumExp = 0;
      for (let v = 0; v < vocabSize; v++) {
        sumExp += Math.exp(Math.max(-40, Math.min(40, cache.logits[off + v] - maxLogit)));
      }
      const probTarget = Math.exp(Math.max(-40, Math.min(40, cache.logits[off + target] - maxLogit))) / Math.max(1e-12, sumExp);
      totalLoss += -Math.log(Math.max(1e-12, probTarget));
      if (bestId === target) correct += 1;
      total += 1;
    }
  }
  return {
    loss: total > 0 ? Number((totalLoss / total).toFixed(4)) : 0,
    accuracy: total > 0 ? Number((correct / total).toFixed(4)) : 0,
  };
}

function buildSyntacticGeneralizationSplit(
  rawText: string,
  rawResp: string | null
): { auxTrainText: string | null; heldOutProbe: string } {
  const stop = new Set(['nedir', 'nasil', 'neden', 'kimdir', 'hangi', 'what', 'is', 'the', 'a', 'an', 'of', 'in', 'ile', 've', 'bir', 'bu', 'ne', 'hakkinda', 'ozet']);
  const words = rawText
    .replace(/[?!.,:;()[\]"'`]/g, ' ')
    .split(/\s+/)
    .map((w) => w.trim())
    .filter((w) => w.length >= 2 && !stop.has(w.toLowerCase()));
  const core = (words.length > 0 ? words : rawText.split(/\s+/).filter(Boolean)).slice(0, 4).join(' ');
  const reversedCore = words.length >= 2 ? words.slice(0, 3).reverse().join(' ') : core;
  if (rawResp) {
    return {
      auxTrainText: core && core.toLowerCase() !== rawText.toLowerCase() ? `${core}: ${rawResp}` : null,
      heldOutProbe: `${reversedCore || core} özetle -> ${rawResp}`,
    };
  }
  return {
    auxTrainText: null,
    heldOutProbe: `Özet bilgi: ${rawText}`,
  };
}

export function teachOpenTextAndTrain(params: {
  text: string;
  response?: string;
  steps?: number;
  lr?: number;
}): {
  taughtText: string;
  responseText: string | null;
  vocabSizeBefore: number;
  vocabSizeAfter: number;
  newTokensAdded: number;
  unkCount: number;
  stepsRun: number;
  targetLossBefore: number;
  targetLossAfter: number;
  heldOutLossBefore: number;
  heldOutLossAfter: number;
  retentionLossBefore: number;
  retentionLossAfter: number;
  tokenAccuracyBefore: number;
  tokenAccuracyAfter: number;
  weightDeltaNorm: number;
  generatedPreview: string;
  status: TransformerStatusSnapshot;
} {
  const db = ensureDb();
  const st = loadEngine(db);
  const rawText = params.text.trim();
  const rawResp = params.response?.trim() || null;
  if (rawText.length < 1) {
    throw new Error('Öğretilecek metin boş olamaz.');
  }

  const now = new Date().toISOString();
  const trainingLines: string[] = [];
  if (rawResp) {
    trainingLines.push(`${rawText} -> ${rawResp}`);
    db.prepare('INSERT INTO gpt_sft (prompt, response, created_at) VALUES (?, ?, ?)').run(rawText, rawResp, now);
  } else {
    trainingLines.push(rawText);
  }

  const existingTrain = new Set(getDatasetSplits(db).train);
  for (const line of trainingLines) {
    if (line.length >= 2 && !existingTrain.has(line)) {
      db.prepare('INSERT INTO gpt_dataset (split, text, created_at) VALUES (?, ?, ?)').run('train', line, now);
      db.prepare('INSERT INTO gpt_corpus (text, created_at) VALUES (?, ?)').run(line, now);
      existingTrain.add(line);
    }
  }

  const { auxTrainText, heldOutProbe } = buildSyntacticGeneralizationSplit(rawText, rawResp);

  const vocabExp = expandModelVocabularyForTexts(st, [
    rawText,
    ...(rawResp ? [rawResp] : []),
    ...(auxTrainText ? [auxTrainText] : []),
    heldOutProbe,
  ]);
  const vocabSize = st.bpe.vocab.length;

  const targetIdsRaw = rawResp
    ? [
        ...encodeBpe(st.bpe, rawText, true).ids.slice(0, -1),
        ...encodeBpe(st.bpe, ` -> ${rawResp}`, false).ids,
        EOS_ID,
      ]
    : encodeBpe(st.bpe, rawText, true).ids;
  const targetSeqs = chunkSequenceSlidingWindow(targetIdsRaw, st.cfg.maxSeqLen);
  const safeTargetSeqs = targetSeqs.length > 0 ? targetSeqs : [targetIdsRaw.slice(0, st.cfg.maxSeqLen)];
  const unkCount = targetIdsRaw.filter((id) => id === UNK_ID).length;

  const auxSeqs = auxTrainText
    ? chunkSequenceSlidingWindow(encodeBpe(st.bpe, auxTrainText, true).ids, st.cfg.maxSeqLen)
    : [];
  const heldOutIds = encodeBpe(st.bpe, heldOutProbe, true).ids.slice(0, st.cfg.maxSeqLen);
  const heldOutSeqs = heldOutIds.length >= 2 ? [heldOutIds] : safeTargetSeqs;

  const splits = getDatasetSplits(db);
  const replayPool = splits.train
    .filter((l) => !trainingLines.includes(l))
    .slice(0, 2)
    .flatMap((l) => chunkSequenceSlidingWindow(encodeBpe(st.bpe, l, true).ids, st.cfg.maxSeqLen));

  const targetBefore = evaluateLossAndAccuracy(st.cfg, st.weights, safeTargetSeqs, vocabSize);
  const targetLossBefore = targetBefore.loss;
  const tokenAccuracyBefore = targetBefore.accuracy;
  const heldOutLossBefore = evaluateDatasetLoss(st.cfg, st.weights, heldOutSeqs, vocabSize).loss;
  const retentionLossBefore =
    replayPool.length > 0 ? evaluateDatasetLoss(st.cfg, st.weights, replayPool, vocabSize).loss : targetLossBefore;

  const snapshotBefore = exportFlatWeights(st.weights);

  const steps = Math.max(1, Math.min(32, params.steps ?? 8));
  const peakLr = Math.max(1e-4, Math.min(0.05, params.lr ?? 0.005));
  const warmup = Math.min(2, Math.floor(steps / 3));
  const grads = createZeroGrads(st.weights);
  const refs = collectParamRefs(st.weights, grads, st.adamM, st.adamV);

  for (let s = 0; s < steps; s++) {
    const hasReplay = replayPool.length > 0;
    const hasAux = auxSeqs.length > 0;
    const doAux = hasAux && (!hasReplay || s % 2 === 0);
    const doReplay = hasReplay && (!hasAux || s % 2 === 1);
    const targetWeight = doAux || doReplay ? 0.72 : 1.0;

    for (const seq of safeTargetSeqs) {
      if (seq.length < 2) continue;
      const w = targetWeight / safeTargetSeqs.length;
      const cache = transformerForward(st.cfg, st.weights, seq, vocabSize);
      const { dLogits, activePositions } = computeSequenceLossAndGrad(cache, vocabSize, 0, w);
      transformerBackwardFromLogitGrad(st.cfg, st.weights, grads, cache, dLogits, vocabSize);
      st.totalTokensTrained += activePositions;
    }

    if (doAux) {
      const aSeq = auxSeqs[s % auxSeqs.length];
      if (aSeq && aSeq.length >= 2) {
        const cache = transformerForward(st.cfg, st.weights, aSeq, vocabSize);
        const { dLogits, activePositions } = computeSequenceLossAndGrad(cache, vocabSize, 0, 0.28);
        transformerBackwardFromLogitGrad(st.cfg, st.weights, grads, cache, dLogits, vocabSize);
        st.totalTokensTrained += activePositions;
      }
    }

    if (doReplay) {
      const rSeq = replayPool[s % replayPool.length];
      if (rSeq && rSeq.length >= 2) {
        const cache = transformerForward(st.cfg, st.weights, rSeq, vocabSize);
        const { dLogits, activePositions } = computeSequenceLossAndGrad(cache, vocabSize, 0, 0.28);
        transformerBackwardFromLogitGrad(st.cfg, st.weights, grads, cache, dLogits, vocabSize);
        st.totalTokensTrained += activePositions;
      }
    }

    const effLr = computeScheduledLr(s, steps, peakLr, warmup, 0.15);
    st.step += 1;
    const gNorm = applyOptimizerStep(refs, 'adamw', st.step, effLr, 0.01);
    st.lastGradNorm = Number(gNorm.toFixed(4));
    st.lastOptimizer = 'adamw';
    st.lastLr = Number(effLr.toFixed(6));
  }

  const snapshotAfter = exportFlatWeights(st.weights);
  let deltaSq = 0;
  for (let i = 0; i < snapshotBefore.length; i++) {
    const d = snapshotAfter[i] - snapshotBefore[i];
    deltaSq += d * d;
  }
  const weightDeltaNorm = Number(Math.sqrt(deltaSq).toFixed(5));

  const targetAfter = evaluateLossAndAccuracy(st.cfg, st.weights, safeTargetSeqs, vocabSize);
  const targetLossAfter = targetAfter.loss;
  const tokenAccuracyAfter = targetAfter.accuracy;
  const heldOutLossAfter = evaluateDatasetLoss(st.cfg, st.weights, heldOutSeqs, vocabSize).loss;
  const retentionLossAfter =
    replayPool.length > 0 ? evaluateDatasetLoss(st.cfg, st.weights, replayPool, vocabSize).loss : targetLossAfter;

  const valSubset = splits.val
    .slice(0, 3)
    .flatMap((l) => chunkSequenceSlidingWindow(encodeBpe(st.bpe, l, true).ids, st.cfg.maxSeqLen));
  const fullVal = valSubset.length > 0 ? evaluateDatasetLoss(st.cfg, st.weights, valSubset, vocabSize) : null;
  st.currentLoss = Number((0.5 * targetLossAfter + 0.5 * retentionLossAfter).toFixed(4));
  st.lastValLoss = fullVal ? fullVal.loss : st.lastValLoss;

  db.prepare(`
    INSERT INTO gpt_history (step, stage, optimizer, loss, val_loss, perplexity, grad_norm, lr, tokens_processed, created_at)
    VALUES (?, ?, 'adamw', ?, ?, ?, ?, ?, ?, ?)
  `).run(
    st.step,
    rawResp ? 'sft' : 'pretrain',
    targetLossAfter,
    st.lastValLoss,
    Number(Math.exp(Math.min(12, targetLossAfter)).toFixed(2)),
    st.lastGradNorm,
    st.lastLr,
    st.totalTokensTrained,
    now
  );
  saveCheckpoint(db, st);

  const words = rawText.split(/\s+/).filter(Boolean);
  const probePrompt = rawResp
    ? `${rawText} ->`
    : words.length > 1
    ? words.slice(0, Math.ceil(words.length / 2)).join(' ')
    : rawText.slice(0, Math.max(1, Math.ceil(rawText.length / 2)));
  const gen = generateWithTransformer({
    prompt: probePrompt,
    maxNewTokens: 16,
    temperature: 0.1,
    topK: 3,
    useKvCache: true,
  });

  return {
    taughtText: rawText,
    responseText: rawResp,
    vocabSizeBefore: vocabExp.vocabSizeBefore,
    vocabSizeAfter: vocabExp.vocabSizeAfter,
    newTokensAdded: vocabExp.addedTokens.length,
    unkCount,
    stepsRun: steps,
    targetLossBefore,
    targetLossAfter,
    heldOutLossBefore,
    heldOutLossAfter,
    retentionLossBefore,
    retentionLossAfter,
    tokenAccuracyBefore,
    tokenAccuracyAfter,
    weightDeltaNorm,
    generatedPreview: gen.fullText,
    status: getTransformerStatus(),
  };
}

// --- 12. Durum & Sıfırlama ---

export function getTransformerStatus(): TransformerStatusSnapshot {
  const db = ensureDb();
  const st = loadEngine(db);
  const splits = getDatasetSplits(db);
  const totalParameters = countParameters(st.weights);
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

  const architecturePresets = Object.values(ARCHITECTURE_PRESETS).map((preset) => ({
    ...preset,
    estimatedParams: estimateParameterCount(preset.config, st.bpe.vocab.length),
  }));

  return {
    apiDependency: 'none',
    architecture:
      'Decoder-Only Frontier GPT (BPE + RMSNorm + RoPE + Grouped-Query Attention + 4× GQA KV-Cache + SwiGLU FFN + Activation Checkpointing + AdamW)',
    config: st.cfg,
    capacityVsBaseline: computeCapacityComparison(st.cfg, totalParameters),
    architecturePresets,
    vocabSize: st.bpe.vocab.length,
    totalParameters,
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

export function resetTransformerToScratch(presetId?: ArchitecturePresetId): TransformerStatusSnapshot {
  const db = ensureDb();
  const nextCfg = presetId && presetId !== 'custom' && ARCHITECTURE_PRESETS[presetId]
    ? ARCHITECTURE_PRESETS[presetId].config
    : DEFAULT_CONFIG;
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
  const now = new Date().toISOString();
  const splits = { train: [...DEFAULT_CORPUS], val: [...DEFAULT_VAL_CORPUS], test: [...DEFAULT_TEST_CORPUS] };
  seedDatasetRows(db, splits, now);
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
  initializeFreshModelOnSplits(db, nextCfg, splits, 64);
  setMeta(db, 'gpt_boot_v2_gqa_swiglu', 'true');
  return getTransformerStatus();
}
