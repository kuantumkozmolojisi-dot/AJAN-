import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  CheckCircle2,
  Cpu,
  Database,
  Layers,
  Play,
  RotateCcw,
  Server,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import { TransformerMicroLab } from './TransformerMicroLab';
import { TransformerReference } from './TransformerReference';
import {
  TransformerBenchmarkPanel,
  type ScalingBenchmarkRecord,
} from './TransformerBenchmarkPanel';
import { TransformerFrontierPanel } from './TransformerFrontierPanel';
import { fetchJsonSafe } from '../lib/safeFetch';

type LabTab = 'train' | 'frontier' | 'inspect' | 'posttrain' | 'benchmark' | 'micro' | 'guide';
type SplitTab = 'train' | 'val' | 'test';
type OptimizerKind = 'sgd' | 'adam' | 'adamw';

interface BpeMergeRule {
  step: number;
  left: string;
  right: string;
  merged: string;
  frequency: number;
  newTokenId: number;
}

interface HistoryPoint {
  step: number;
  stage: 'pretrain' | 'sft' | 'dpo';
  optimizer: OptimizerKind;
  loss: number;
  valLoss?: number | null;
  perplexity: number;
  gradNorm: number;
  lr: number;
  tokensProcessed: number;
  createdAt: string;
}

interface HardwareCapabilities {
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

interface MemoryReport {
  paramCount: number;
  paramMemoryKb: number;
  optimizerMemoryKb: number;
  estimatedStandardActivationKb: number;
  estimatedCheckpointedActivationKb: number;
  activationSavingPct: number;
  processHeapUsedMb: number;
  processRssMb: number;
}

type ArchitecturePresetId = 'compact-128' | 'frontier-256' | 'deep-256x12' | 'mega-256x20' | 'custom';

interface TransformerConfigUi {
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

interface ArchitecturePresetInfo {
  id: Exclude<ArchitecturePresetId, 'custom'>;
  label: string;
  description: string;
  config: TransformerConfigUi;
  estimatedParams: number;
}

interface CapacityComparison {
  baselineParams: number;
  baselineDModel: number;
  baselineNLayers: number;
  baselineMaxSeqLen: number;
  paramMultiplier: number;
  dModelMultiplier: number;
  layersMultiplier: number;
  contextMultiplier: number;
}

interface TransformerStatus {
  apiDependency: 'none';
  architecture: string;
  config: TransformerConfigUi;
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
  datasetSplits: { train: string[]; val: string[]; test: string[] };
  corpusSentences: string[];
  bpeMerges: BpeMergeRule[];
  sftExamples: Array<{ id: number; prompt: string; response: string; createdAt: string }>;
  preferenceExamples: Array<{ id: number; prompt: string; chosen: string; rejected: string; createdAt: string }>;
  history: HistoryPoint[];
  hardware: HardwareCapabilities;
  memory: MemoryReport;
  benchmarks: ScalingBenchmarkRecord[];
}

interface InspectionReport {
  inputText: string;
  config: TransformerStatus['config'];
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

interface GradCheckResult {
  checks: Array<{ name: string; analytical: number; numerical: number; absError: number; relError?: number }>;
  maxAbsError: number;
  maxRelError?: number;
  cosineSimilarity?: number;
}

interface TeachLiveResult {
  taughtText: string;
  responseText: string | null;
  vocabSizeBefore: number;
  vocabSizeAfter: number;
  newTokensAdded: number;
  unkCount: number;
  stepsRun: number;
  targetLossBefore: number;
  targetLossAfter: number;
  heldOutLossBefore?: number;
  heldOutLossAfter?: number;
  retentionLossBefore: number;
  retentionLossAfter: number;
  tokenAccuracyBefore?: number;
  tokenAccuracyAfter?: number;
  weightDeltaNorm?: number;
  generatedPreview: string;
  status: TransformerStatus;
}

export type TransformerLabSection = LabTab;

export interface TransformerLabProps {
  externalTab?: LabTab;
  hideInternalTabs?: boolean;
}

interface GenerateResult {
  prompt: string;
  generatedText: string;
  fullText: string;
  kvCacheEnabled: boolean;
  prefillTokens: number;
  decodeSteps: number;
  naiveForwardTokens: number;
  cachedForwardTokens: number;
  computeSavedPct: number;
  trace: Array<{
    pos: number;
    chosenToken: string;
    chosenId: number;
    chosenProb: number;
    topCandidates: Array<{ token: string; tokenId: number; logit: number; prob: number }>;
  }>;
}

interface TrainSummary {
  mode: 'single' | 'distributed';
  stepsRun: number;
  workersUsed?: number;
  effectiveBatchSize: number;
  lossBefore: number;
  lossAfter: number;
  lastBatchPreUpdateLoss: number;
  valLossBefore: number | null;
  valLossAfter: number | null;
  valPerplexityAfter: number | null;
  overfitGap: number | null;
  bestCheckpointUpdated: boolean;
  paddingWastePct: number;
  tokensPerSec: number;
  durationMs: number;
  usedGradientCheckpointing: boolean;
  totalComputeMs?: number;
  totalAllReduceMs?: number;
  allReduceOverheadPct?: number;
}

interface DpoResult {
  chosenLogProbBefore: number;
  rejectedLogProbBefore: number;
  chosenLogProbAfter: number;
  rejectedLogProbAfter: number;
  marginBefore: number;
  marginAfter: number;
  dpoLoss: number;
  status: TransformerStatus;
}

function LossCurveSvg({ history }: { history: HistoryPoint[] }) {
  const width = 760;
  const height = 220;
  const padL = 48;
  const padR = 16;
  const padT = 16;
  const padB = 28;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;

  const { trainPathD, valPathD, valPoints, maxLoss, minLoss } = useMemo(() => {
    if (history.length === 0) {
      return { trainPathD: '', valPathD: '', valPoints: [] as Array<{ x: number; y: number; step: number; val: number }>, maxLoss: 5, minLoss: 0 };
    }
    const vals: number[] = [];
    for (const h of history) {
      vals.push(h.loss);
      if (typeof h.valLoss === 'number' && Number.isFinite(h.valLoss)) vals.push(h.valLoss);
    }
    const maxL = Math.max(0.5, ...vals);
    const minL = Math.max(0, Math.min(...vals) * 0.9);
    const span = Math.max(0.1, maxL - minL);
    const xStep = history.length > 1 ? innerW / (history.length - 1) : 0;
    const xAt = (i: number) => (history.length > 1 ? padL + i * xStep : padL + innerW / 2);
    const yAt = (v: number) => padT + innerH * (1 - (v - minL) / span);

    const trPts = history.map((h, i) => `${i === 0 ? 'M' : 'L'} ${xAt(i).toFixed(1)} ${yAt(h.loss).toFixed(1)}`);
    const vp: Array<{ x: number; y: number; step: number; val: number }> = [];
    history.forEach((h, i) => {
      if (typeof h.valLoss === 'number' && Number.isFinite(h.valLoss)) {
        vp.push({ x: xAt(i), y: yAt(h.valLoss), step: h.step, val: h.valLoss });
      }
    });
    const valD = vp.map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(' ');
    return { trainPathD: trPts.join(' '), valPathD: valD, valPoints: vp, maxLoss: maxL, minLoss: minL };
  }, [history, innerW, innerH]);

  if (history.length === 0) {
    return (
      <div className="flex h-[220px] items-center justify-center rounded-md border border-[#E2E5EA] bg-[#FAFBFD] text-xs text-[#64748B]">
        Eğitim geçmişi yok.
      </div>
    );
  }

  return (
    <div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full rounded-md border border-[#E2E5EA] bg-[#FAFBFD]"
        role="img"
        aria-label="Train ve Validation Cross-Entropy Kayıp Eğrisi"
      >
        {[0, 0.25, 0.5, 0.75, 1].map((t) => {
          const y = padT + innerH * (1 - t);
          const v = minLoss + t * (maxLoss - minLoss);
          return (
            <g key={t}>
              <line x1={padL} y1={y} x2={width - padR} y2={y} stroke="#E2E5EA" strokeWidth="1" />
              <text x={padL - 8} y={y + 4} textAnchor="end" fontSize="10" fill="#64748B">
                {v.toFixed(2)}
              </text>
            </g>
          );
        })}
        {history.length > 1 && <path d={trainPathD} fill="none" stroke="#1D4ED8" strokeWidth="2.2" />}
        {valPoints.length > 1 && (
          <path d={valPathD} fill="none" stroke="#D97706" strokeWidth="2" strokeDasharray="5 3" />
        )}
        {history.map((h, i) => {
          const span = Math.max(0.1, maxLoss - minLoss);
          const xStep = history.length > 1 ? innerW / (history.length - 1) : 0;
          const x = history.length > 1 ? padL + i * xStep : padL + innerW / 2;
          const y = padT + innerH * (1 - (h.loss - minLoss) / span);
          const color = h.stage === 'sft' ? '#15803D' : h.stage === 'dpo' ? '#7C3AED' : '#1D4ED8';
          return <circle key={`${h.step}-${i}`} cx={x} cy={y} r="3" fill={color} />;
        })}
        {valPoints.map((vp, idx) => (
          <rect
            key={`val-${vp.step}-${idx}`}
            x={vp.x - 3}
            y={vp.y - 3}
            width="6"
            height="6"
            fill="#D97706"
          />
        ))}
      </svg>
      <div className="mt-1.5 flex flex-wrap gap-4 text-[11px] text-[#475569]">
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-2 w-2 rounded-full bg-[#1D4ED8]" /> Train Loss (Pretrain)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-0.5 w-3.5 border-t-2 border-dashed border-[#D97706]" /> Validation Loss (Bağımsız)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-2 w-2 rounded-full bg-[#15803D]" /> SFT (Yanıt Maskeli)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-2 w-2 rounded-full bg-[#7C3AED]" /> DPO (Tercih Kaybı)
        </span>
      </div>
    </div>
  );
}

export function TransformerLab({ externalTab, hideInternalTabs = false }: TransformerLabProps = {}) {
  const [internalTab, setInternalTab] = useState<LabTab>(externalTab ?? 'train');
  const tab = externalTab ?? internalTab;
  const setTab = (next: LabTab) => setInternalTab(next);
  const [status, setStatus] = useState<TransformerStatus | null>(null);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<{ kind: 'ok' | 'err'; text: string } | null>(null);

  // Eğitim ayarları
  const [steps, setSteps] = useState(12);
  const [lr, setLr] = useState(0.004);
  const [optimizer, setOptimizer] = useState<OptimizerKind>('adamw');
  const [weightDecay, setWeightDecay] = useState(0.01);
  const [batchSize, setBatchSize] = useState(2);
  const [accumSteps, setAccumSteps] = useState(1);
  const [warmupSteps, setWarmupSteps] = useState(3);
  const [bucketBatching, setBucketBatching] = useState(true);
  const [gradientCheckpointing, setGradientCheckpointing] = useState(false);
  const [cosineSchedule, setCosineSchedule] = useState(true);
  const [numWorkers, setNumWorkers] = useState(2);
  const [lastTrainSummary, setLastTrainSummary] = useState<TrainSummary | null>(null);

  // Mimari ölçek seçici (128d -> 256d/20L 11.2M+ parametre)
  const [showCustomArch, setShowCustomArch] = useState(false);
  const [customDModel, setCustomDModel] = useState(256);
  const [customNLayers, setCustomNLayers] = useState(8);
  const [customNHeads, setCustomNHeads] = useState(8);
  const [customNKvHeads, setCustomNKvHeads] = useState(2);
  const [customDFF, setCustomDFF] = useState(512);
  const [customMaxSeqLen, setCustomMaxSeqLen] = useState(256);

  // 3 yollu veri kümesi (Train / Val / Test — sıfır sızıntı)
  const [splitTab, setSplitTab] = useState<SplitTab>('train');
  const [trainDraft, setTrainDraft] = useState('');
  const [valDraft, setValDraft] = useState('');
  const [testDraft, setTestDraft] = useState('');
  const [targetMerges, setTargetMerges] = useState(64);
  const [splitsDirty, setSplitsDirty] = useState(false);

  // Benchmark
  const [includeLargeScale, setIncludeLargeScale] = useState(false);

  // Üretim (KV-Cache destekli)
  const [genPrompt, setGenPrompt] = useState("Türkiye'nin başkenti");
  const [genMaxTokens, setGenMaxTokens] = useState(16);
  const [genTemp, setGenTemp] = useState(0.25);
  const [genTopK, setGenTopK] = useState(4);
  const [useKvCache, setUseKvCache] = useState(true);
  const [genResult, setGenResult] = useState<GenerateResult | null>(null);

  // İnceleme & Gradyan doğrulama
  const [inspectText, setInspectText] = useState("Türkiye'nin başkenti Ankara'dır.");
  const [inspection, setInspection] = useState<InspectionReport | null>(null);
  const [gradCheck, setGradCheck] = useState<GradCheckResult | null>(null);

  // SFT & DPO
  const [sftPrompt, setSftPrompt] = useState("Türkiye'nin başkenti");
  const [sftResponse, setSftResponse] = useState(" Ankara'dır.");
  const [sftSteps, setSftSteps] = useState(8);
  const [dpoPrompt, setDpoPrompt] = useState("Türkiye'nin başkenti");
  const [dpoChosen, setDpoChosen] = useState(" Ankara'dır.");
  const [dpoRejected, setDpoRejected] = useState(" Paris'tir.");
  const [dpoBeta, setDpoBeta] = useState(0.5);
  const [lastDpo, setLastDpo] = useState<DpoResult | null>(null);

  // Serbest Metin / Soru-Cevap Canlı Eğit (0 <UNK> + Replay)
  const [liveTeachText, setLiveTeachText] = useState('');
  const [liveTeachResponse, setLiveTeachResponse] = useState('');
  const [liveTeachSteps, setLiveTeachSteps] = useState(8);
  const [liveTeachResult, setLiveTeachResult] = useState<TeachLiveResult | null>(null);
  const splitsDirtyRef = useRef(false);

  const syncArchInputs = useCallback((cfg: TransformerConfigUi) => {
    setCustomDModel(cfg.dModel);
    setCustomNLayers(cfg.nLayers);
    setCustomNHeads(cfg.nHeads);
    setCustomNKvHeads(cfg.nKvHeads);
    setCustomDFF(cfg.dFF);
    setCustomMaxSeqLen(cfg.maxSeqLen);
  }, []);

  const syncDraftsFromStatus = useCallback((st: TransformerStatus, force = false) => {
    if (force || !splitsDirtyRef.current) {
      setTrainDraft(st.datasetSplits.train.join('\n'));
      setValDraft(st.datasetSplits.val.join('\n'));
      setTestDraft(st.datasetSplits.test.join('\n'));
      splitsDirtyRef.current = false;
      setSplitsDirty(false);
    }
  }, []);

  const loadStatus = useCallback(async () => {
    try {
      const { data: st } = await fetchJsonSafe<TransformerStatus>('/api/transformer/status');
      setStatus(st);
      syncArchInputs(st.config);
      setNumWorkers((prev) => Math.min(Math.max(1, prev), st.hardware.maxRecommendedWorkers));
      syncDraftsFromStatus(st, false);
    } catch (err) {
      setNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Bağlantı hatası.' });
    }
  }, [syncArchInputs, syncDraftsFromStatus]);

  const runInspect = useCallback(async (text?: string) => {
    const target = (text ?? inspectText).trim() || "Türkiye'nin başkenti Ankara'dır.";
    setBusy(true);
    try {
      const { data } = await fetchJsonSafe<InspectionReport>('/api/transformer/inspect', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: target, probeLr: lr }),
      });
      setInspection(data);
    } catch (err) {
      setNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Hata oluştu.' });
    } finally {
      setBusy(false);
    }
  }, [inspectText, lr]);

  useEffect(() => {
    void loadStatus();
  }, [loadStatus]);

  useEffect(() => {
    if (tab === 'inspect' && !inspection) {
      void runInspect("Türkiye'nin başkenti Ankara'dır.");
    }
  }, [tab, inspection, runInspect]);

  const handleTeachLive = async () => {
    if (!liveTeachText.trim()) {
      setNotice({ kind: 'err', text: 'Öğretilecek serbest metin boş olamaz.' });
      return;
    }
    setBusy(true);
    setNotice(null);
    try {
      const { data } = await fetchJsonSafe<TeachLiveResult>('/api/transformer/teach-live', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          text: liveTeachText.trim(),
          response: liveTeachResponse.trim() || undefined,
          steps: liveTeachSteps,
          lr: Math.min(0.05, Math.max(0.0005, lr)),
        }),
      });
      setLiveTeachResult(data);
      setStatus(data.status);
      syncDraftsFromStatus(data.status, false);
      setNotice({
        kind: 'ok',
        text: `Canlı öğrenildi (0 <UNK>=${data.unkCount === 0 ? 'evet' : data.unkCount}): Hedef kayıp ${data.targetLossBefore.toFixed(4)} → ${data.targetLossAfter.toFixed(4)} · Önceki bilgi kaybı ${data.retentionLossBefore.toFixed(4)} → ${data.retentionLossAfter.toFixed(4)}.`,
      });
    } catch (err) {
      setNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Canlı öğretme başarısız.' });
    } finally {
      setBusy(false);
    }
  };

  const handleTrain = async () => {
    setBusy(true);
    setNotice(null);
    try {
      const { data } = await fetchJsonSafe<{
        status: TransformerStatus;
        stepsRun: number;
        effectiveBatchSize: number;
        lossBefore: number;
        lossAfter: number;
        lastBatchPreUpdateLoss: number;
        valLossBefore: number | null;
        valLossAfter: number | null;
        valPerplexityAfter: number | null;
        overfitGap: number | null;
        bestCheckpointUpdated: boolean;
        paddingWastePct: number;
        tokensPerSec: number;
        durationMs: number;
        usedGradientCheckpointing: boolean;
      }>('/api/transformer/train', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          steps,
          lr,
          optimizer,
          weightDecay,
          batchSize,
          accumSteps,
          bucketBatching,
          gradientCheckpointing,
          warmupSteps,
          cosineSchedule,
        }),
      });
      setStatus(data.status);
      setLastTrainSummary({
        mode: 'single',
        stepsRun: data.stepsRun,
        effectiveBatchSize: data.effectiveBatchSize,
        lossBefore: data.lossBefore,
        lossAfter: data.lossAfter,
        lastBatchPreUpdateLoss: data.lastBatchPreUpdateLoss,
        valLossBefore: data.valLossBefore,
        valLossAfter: data.valLossAfter,
        valPerplexityAfter: data.valPerplexityAfter,
        overfitGap: data.overfitGap,
        bestCheckpointUpdated: Boolean(data.bestCheckpointUpdated),
        paddingWastePct: data.paddingWastePct,
        tokensPerSec: data.tokensPerSec,
        durationMs: data.durationMs,
        usedGradientCheckpointing: Boolean(data.usedGradientCheckpointing),
      });
      setNotice({
        kind: 'ok',
        text: `${data.stepsRun} ${optimizer.toUpperCase()} adımı tamamlandı — Train: ${data.lossBefore.toFixed(4)} → ${data.lossAfter.toFixed(4)} (post-update)${data.valLossAfter !== null ? ` · Val: ${data.valLossAfter.toFixed(4)}` : ''}.`,
      });
    } catch (err) {
      setNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Hata oluştu.' });
    } finally {
      setBusy(false);
    }
  };

  const handleDistributedTrain = async () => {
    setBusy(true);
    setNotice(null);
    try {
      const { data } = await fetchJsonSafe<{
        status: TransformerStatus;
        stepsRun: number;
        workersUsed: number;
        effectiveBatchSize: number;
        lossBefore: number;
        lossAfter: number;
        lastBatchPreUpdateLoss: number;
        valLossBefore: number | null;
        valLossAfter: number | null;
        valPerplexityAfter: number | null;
        overfitGap: number | null;
        bestCheckpointUpdated: boolean;
        paddingWastePct: number;
        tokensPerSec: number;
        durationMs: number;
        usedGradientCheckpointing: boolean;
        totalComputeMs: number;
        totalAllReduceMs: number;
        allReduceOverheadPct: number;
      }>('/api/transformer/train-distributed', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          steps: Math.min(60, steps),
          lr,
          optimizer,
          weightDecay,
          numWorkers,
          microBatchSize: batchSize,
          accumSteps: Math.min(6, accumSteps),
          bucketBatching,
          gradientCheckpointing,
          warmupSteps,
          cosineSchedule,
        }),
      });
      setStatus(data.status);
      setLastTrainSummary({
        mode: 'distributed',
        stepsRun: data.stepsRun,
        workersUsed: data.workersUsed,
        effectiveBatchSize: data.effectiveBatchSize,
        lossBefore: data.lossBefore,
        lossAfter: data.lossAfter,
        lastBatchPreUpdateLoss: data.lastBatchPreUpdateLoss,
        valLossBefore: data.valLossBefore,
        valLossAfter: data.valLossAfter,
        valPerplexityAfter: data.valPerplexityAfter,
        overfitGap: data.overfitGap,
        bestCheckpointUpdated: Boolean(data.bestCheckpointUpdated),
        paddingWastePct: data.paddingWastePct,
        tokensPerSec: data.tokensPerSec,
        durationMs: data.durationMs,
        usedGradientCheckpointing: Boolean(data.usedGradientCheckpointing),
        totalComputeMs: data.totalComputeMs,
        totalAllReduceMs: data.totalAllReduceMs,
        allReduceOverheadPct: data.allReduceOverheadPct,
      });
      setNotice({
        kind: 'ok',
        text: `${data.workersUsed} worker_threads All-Reduce ile ${data.stepsRun} adım tamamlandı — Train: ${data.lossBefore.toFixed(4)} → ${data.lossAfter.toFixed(4)} · All-Reduce: ${data.totalAllReduceMs.toFixed(1)} ms.`,
      });
    } catch (err) {
      setNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Hata oluştu.' });
    } finally {
      setBusy(false);
    }
  };

  const handleRebuildSplits = async () => {
    const parseLines = (raw: string) =>
      raw
        .split('\n')
        .map((l) => l.trim())
        .filter((l) => l.length >= 2);
    const train = parseLines(trainDraft);
    const val = parseLines(valDraft);
    const test = parseLines(testDraft);
    if (train.length === 0) {
      setNotice({ kind: 'err', text: 'En az bir eğitim (train) cümlesi girin.' });
      return;
    }
    setBusy(true);
    setNotice(null);
    try {
      const { data: st } = await fetchJsonSafe<TransformerStatus>('/api/transformer/splits', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ train, val, test, targetMerges }),
      });
      setStatus(st);
      splitsDirtyRef.current = false;
      setSplitsDirty(false);
      setLastTrainSummary(null);
      setNotice({
        kind: 'ok',
        text: `Train/Val/Test (${st.datasetCounts.train}/${st.datasetCounts.val}/${st.datasetCounts.test}) kaydedildi. BPE yalnızca train üzerinde sıfır sızıntıyla kuruldu (${st.vocabSize} token).`,
      });
    } catch (err) {
      setNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Hata oluştu.' });
    } finally {
      setBusy(false);
    }
  };

  const handleEvaluateTest = async () => {
    setBusy(true);
    setNotice(null);
    try {
      const { data } = await fetchJsonSafe<{
        status: TransformerStatus;
        testLoss: number;
        testPerplexity: number;
        testTokens: number;
      }>('/api/transformer/evaluate-test', { method: 'POST' });
      setStatus(data.status);
      setNotice({
        kind: 'ok',
        text: `Bağımsız Test Seti: Loss ${data.testLoss.toFixed(4)} · PPL ${data.testPerplexity.toFixed(2)} (${data.testTokens} token, yalnızca ileri yayılım).`,
      });
    } catch (err) {
      setNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Hata oluştu.' });
    } finally {
      setBusy(false);
    }
  };

  const handleRestoreBest = async () => {
    setBusy(true);
    setNotice(null);
    try {
      const { data: st } = await fetchJsonSafe<TransformerStatus>('/api/transformer/restore-best', {
        method: 'POST',
      });
      setStatus(st);
      setNotice({
        kind: 'ok',
        text: `En iyi checkpoint geri yüklendi (adım #${st.bestStep ?? 0}, val loss: ${st.bestValLoss?.toFixed(4) ?? '-'}).`,
      });
    } catch (err) {
      setNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Hata oluştu.' });
    } finally {
      setBusy(false);
    }
  };

  const handleRunBenchmark = async () => {
    setBusy(true);
    setNotice(null);
    try {
      const { data } = await fetchJsonSafe<{
        status: TransformerStatus;
        record: ScalingBenchmarkRecord;
      }>('/api/transformer/benchmark', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ includeLargeScale }),
      });
      setStatus(data.status);
      setNotice({
        kind: 'ok',
        text: `Ölçekleme benchmarkı tamamlandı: α=${data.record.corpusScalingExponent.toFixed(3)}, sıkıştırma kazancı %${data.record.tokenizerCompressionGainPct.toFixed(1)}.`,
      });
    } catch (err) {
      setNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Hata oluştu.' });
    } finally {
      setBusy(false);
    }
  };

  const handleGenerate = async () => {
    if (!genPrompt.trim()) return;
    setBusy(true);
    setNotice(null);
    try {
      const { data } = await fetchJsonSafe<GenerateResult>('/api/transformer/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          prompt: genPrompt,
          maxNewTokens: genMaxTokens,
          temperature: genTemp,
          topK: genTopK,
          useKvCache,
        }),
      });
      setGenResult(data);
    } catch (err) {
      setNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Hata oluştu.' });
    } finally {
      setBusy(false);
    }
  };

  const handleVerifyGrads = async () => {
    setBusy(true);
    setNotice(null);
    try {
      const { data: gc } = await fetchJsonSafe<GradCheckResult>('/api/transformer/verify-gradients', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ epsilon: 1e-5 }),
      });
      setGradCheck(gc);
      setNotice({
        kind: gc.maxAbsError < 1e-3 ? 'ok' : 'err',
        text: `Analitik vs sayısal gradyan kontrolü tamamlandı (maks mutlak hata: ${gc.maxAbsError.toExponential(2)}${typeof gc.cosineSimilarity === 'number' ? ` · kosinüs: ${gc.cosineSimilarity}` : ''}).`,
      });
    } catch (err) {
      setNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Hata oluştu.' });
    } finally {
      setBusy(false);
    }
  };

  const handleRunSft = async () => {
    setBusy(true);
    setNotice(null);
    try {
      const { data } = await fetchJsonSafe<{
        status: TransformerStatus;
        stepsRun: number;
        lossBefore: number;
        lossAfter: number;
      }>('/api/transformer/sft', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt: sftPrompt, response: sftResponse, steps: sftSteps, lr: 0.003 }),
      });
      setStatus(data.status);
      setNotice({
        kind: 'ok',
        text: `${data.stepsRun} SFT adımı tamamlandı: Kayıp ${data.lossBefore.toFixed(4)} → ${data.lossAfter.toFixed(4)}.`,
      });
    } catch (err) {
      setNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Hata oluştu.' });
    } finally {
      setBusy(false);
    }
  };

  const handleRunDpo = async () => {
    setBusy(true);
    setNotice(null);
    try {
      const { data: resDpo } = await fetchJsonSafe<DpoResult>('/api/transformer/dpo', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          prompt: dpoPrompt,
          chosen: dpoChosen,
          rejected: dpoRejected,
          beta: dpoBeta,
          lr: 0.01,
        }),
      });
      setLastDpo(resDpo);
      setStatus(resDpo.status);
      setNotice({
        kind: 'ok',
        text: `DPO adımı tamamlandı: Log-olasılık farkı ${resDpo.marginBefore.toFixed(4)} → ${resDpo.marginAfter.toFixed(4)}.`,
      });
    } catch (err) {
      setNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Hata oluştu.' });
    } finally {
      setBusy(false);
    }
  };

  const handleApplyArchitecture = async (presetId?: ArchitecturePresetId) => {
    setBusy(true);
    setNotice(null);
    try {
      const payload =
        presetId && presetId !== 'custom'
          ? { presetId }
          : {
              presetId: 'custom' as const,
              dModel: customDModel,
              nLayers: customNLayers,
              nHeads: customNHeads,
              nKvHeads: customNKvHeads,
              dFF: customDFF,
              maxSeqLen: customMaxSeqLen,
            };
      const { data: st } = await fetchJsonSafe<TransformerStatus>('/api/transformer/architecture', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      setStatus(st);
      syncArchInputs(st.config);
      setGenResult(null);
      setLastTrainSummary(null);
      setInspection(null);
      setNotice({
        kind: 'ok',
        text: `Mimari güncellendi: ${st.config.nLayers}L · d=${st.config.dModel} · ${st.config.nHeads}Q/${st.config.nKvHeads}KV GQA · ${st.totalParameters.toLocaleString('tr-TR')} parametre (~${Math.round(st.capacityVsBaseline.paramMultiplier)}× kapasite).`,
      });
    } catch (err) {
      setNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Hata oluştu.' });
    } finally {
      setBusy(false);
    }
  };

  const handleReset = async () => {
    setBusy(true);
    setNotice(null);
    try {
      const { data: st } = await fetchJsonSafe<TransformerStatus>('/api/transformer/reset', {
        method: 'POST',
      });
      setStatus(st);
      syncArchInputs(st.config);
      syncDraftsFromStatus(st, true);
      setGenResult(null);
      setLastDpo(null);
      setLastTrainSummary(null);
      setLiveTeachResult(null);
      setInspection(null);
      setNotice({
        kind: 'ok',
        text: `Transformer sıfırdan ${st.config.dModel}d · ${st.config.nLayers} katman · ${st.config.nHeads}Q/${st.config.nKvHeads}KV GQA (${st.totalParameters.toLocaleString('tr-TR')} param) olarak yeniden kuruldu.`,
      });
    } catch (err) {
      setNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Hata oluştu.' });
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-4">
      {/* Üst Metrik Şeridi */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
        <div className="rounded-lg border border-[#E2E5EA] bg-white p-3">
          <div className="text-[11px] font-medium text-[#64748B]">Mimari &amp; Bağlam</div>
          <div className="mt-1 font-mono text-sm font-bold text-[#111827]">
            {status ? `${status.config.nLayers}L · d=${status.config.dModel} · ${status.config.nHeads}Q/${status.config.nKvHeads}KV` : '…'}
          </div>
          <div className="mt-0.5 text-[10px] text-[#64748B]">
            ctx={status?.config.maxSeqLen ?? '…'} · RMSNorm · RoPE · SwiGLU
          </div>
        </div>
        <div className="rounded-lg border border-[#E2E5EA] bg-white p-3">
          <div className="text-[11px] font-medium text-[#64748B]">Parametre &amp; Ölçek</div>
          <div className="mt-1 font-mono text-lg font-bold tabular-nums text-[#111827]">
            {status ? status.totalParameters.toLocaleString('tr-TR') : '…'}
          </div>
          <div className="mt-0.5 text-[10px] text-[#15803D]">
            {status
              ? `~${Math.round(status.capacityVsBaseline.paramMultiplier)}× kapasite (${status.capacityVsBaseline.dModelMultiplier}× boyut) · V=${status.vocabSize}`
              : '…'}
          </div>
        </div>
        <div className="rounded-lg border border-[#E2E5EA] bg-white p-3">
          <div className="text-[11px] font-medium text-[#64748B]">Train Loss (Post-Update)</div>
          <div className="mt-1 font-mono text-lg font-bold tabular-nums text-[#1D4ED8]">
            {status ? status.currentLoss.toFixed(4) : '…'}
          </div>
          <div className="mt-0.5 text-[10px] text-[#64748B]">
            Adım {status?.step ?? 0} · PPL {status?.currentPerplexity.toFixed(2) ?? '…'}
          </div>
        </div>
        <div className="rounded-lg border border-[#E2E5EA] bg-white p-3">
          <div className="text-[11px] font-medium text-[#64748B]">Val Loss &amp; Gap</div>
          <div className="mt-1 font-mono text-lg font-bold tabular-nums text-[#D97706]">
            {status?.valLoss !== null && status?.valLoss !== undefined ? status.valLoss.toFixed(4) : '—'}
          </div>
          <div className="mt-0.5 text-[10px] text-[#64748B]">
            Gap: {status?.overfitGap !== null && status?.overfitGap !== undefined ? `${status.overfitGap >= 0 ? '+' : ''}${status.overfitGap.toFixed(3)}` : '—'}
          </div>
        </div>
        <div className="rounded-lg border border-[#E2E5EA] bg-white p-3">
          <div className="text-[11px] font-medium text-[#64748B]">Test &amp; En İyi Kayıt</div>
          <div className="mt-1 font-mono text-lg font-bold tabular-nums text-[#15803D]">
            {status?.testLoss !== null && status?.testLoss !== undefined ? status.testLoss.toFixed(4) : '—'}
          </div>
          <div className="mt-0.5 text-[10px] text-[#64748B]">
            Best #{status?.bestStep ?? 0}: {status?.bestValLoss !== null && status?.bestValLoss !== undefined ? status.bestValLoss.toFixed(3) : '—'}
          </div>
        </div>
        <div className="rounded-lg border border-[#E2E5EA] bg-white p-3">
          <div className="text-[11px] font-medium text-[#64748B]">Donanım / Dağıtık</div>
          <div className="mt-1 font-mono text-sm font-bold text-[#111827]">
            {status ? `${status.hardware.cpuCores} CPU · GPU Yok` : '…'}
          </div>
          <div className="mt-0.5 text-[10px] text-[#64748B]">worker_threads All-Reduce</div>
        </div>
      </div>

      {/* Alt Sekmeler (yalnızca bağımsız modda veya gizlenmediğinde) */}
      {!hideInternalTabs && (
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#E2E8F0]">
          <div className="no-scrollbar flex items-center gap-1 overflow-x-auto">
            {(
              [
                { id: 'train', label: 'Canlı Eğitim & Üretim' },
                { id: 'frontier', label: 'İleri Matematik & MoE' },
                { id: 'benchmark', label: 'Ölçekleme Benchmarkı' },
                { id: 'inspect', label: 'Matris İnceleme' },
                { id: 'posttrain', label: 'SFT & DPO' },
                { id: 'micro', label: 'Mikro Laboratuvar' },
                { id: 'guide', label: 'Teknik Rehber' },
              ] as Array<{ id: LabTab; label: string }>
            ).map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => setTab(t.id)}
                className={`whitespace-nowrap shrink-0 border-b-2 px-3 py-2 text-xs font-semibold transition-colors ${
                  tab === t.id
                    ? 'border-[#2563EB] text-[#2563EB]'
                    : 'border-transparent text-[#64748B] hover:text-[#0F172A]'
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>

          <button
            type="button"
            disabled={busy}
            onClick={() => void handleReset()}
            className="mb-1 inline-flex items-center gap-1 rounded-md border border-[#CBD5E1] bg-white px-2.5 py-1 text-[11px] font-medium text-[#475569] hover:bg-[#F8FAFC] disabled:opacity-50"
          >
            <RotateCcw className="h-3 w-3" />
            <span>Modeli Sıfırla</span>
          </button>
        </div>
      )}

      {notice && (
        <div
          className={`rounded-md border px-3.5 py-2 text-xs ${
            notice.kind === 'ok'
              ? 'border-[#BBF7D0] bg-[#F0FDF4] text-[#166534]'
              : 'border-[#FECACA] bg-[#FEF2F2] text-[#991B1B]'
          }`}
        >
          {notice.text}
        </div>
      )}

      {/* 1. Canlı Eğitim & Üretim */}
      {tab === 'train' && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
          <div className="space-y-4 lg:col-span-2">
            {/* Mimari Kapasite & Ölçek Seçici */}
            {status && (
              <div className="rounded-lg border border-[#E2E5EA] bg-white p-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="flex items-center gap-2 text-sm font-semibold text-[#111827]">
                      <Layers className="h-4 w-4 text-[#1D4ED8]" />
                      <span>Model Kapasitesi &amp; İleri Seviye Mimari Ölçeği</span>
                    </div>
                    <p className="mt-0.5 text-[11px] text-[#64748B]">
                      Eski 24d / 2L (15.382 param) temelinden {status.capacityVsBaseline.dModelMultiplier}× boyut ·{' '}
                      {status.capacityVsBaseline.layersMultiplier}× katman ·{' '}
                      <b>~{Math.round(status.capacityVsBaseline.paramMultiplier)}× parametre</b> ölçeğine yükseltildi (GQA + SwiGLU + RMSNorm).
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => setShowCustomArch((prev) => !prev)}
                    className="rounded border border-[#CBD5E1] bg-white px-2.5 py-1 text-[11px] font-medium text-[#334155] hover:bg-[#F8FAFC]"
                  >
                    {showCustomArch ? 'Özel Ayarı Gizle' : 'Özel Boyut / Katman'}
                  </button>
                </div>

                <div className="mt-2.5 grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-4">
                  {status.architecturePresets.map((preset) => {
                    const active = status.config.presetId === preset.id;
                    return (
                      <button
                        key={preset.id}
                        type="button"
                        disabled={busy}
                        onClick={() => void handleApplyArchitecture(preset.id)}
                        className={`rounded-md border p-2.5 text-left transition-colors disabled:opacity-50 ${
                          active
                            ? 'border-[#1D4ED8] bg-[#EFF6FF]'
                            : 'border-[#E2E5EA] bg-[#FAFBFD] hover:border-[#94A3B8]'
                        }`}
                      >
                        <div className="flex items-center justify-between gap-1">
                          <span className={`text-xs font-semibold ${active ? 'text-[#1D4ED8]' : 'text-[#111827]'}`}>
                            {preset.label}
                          </span>
                        </div>
                        <div className="mt-1 font-mono text-[10px] text-[#475569]">
                          {(preset.estimatedParams / 1_000_000).toFixed(2)}M param · {preset.config.nHeads}Q/{preset.config.nKvHeads}KV
                        </div>
                      </button>
                    );
                  })}
                </div>

                {showCustomArch && (
                  <div className="mt-3 rounded-md border border-[#E2E5EA] bg-[#FAFBFD] p-3">
                    <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6">
                      <label className="text-[11px] font-medium text-[#475569]">
                        <span className="mb-1 block">dModel (24–512)</span>
                        <input
                          type="number"
                          min={24}
                          max={512}
                          step={8}
                          value={customDModel}
                          onChange={(e) => setCustomDModel(Math.max(24, Math.min(512, Number(e.target.value) || 256)))}
                          className="w-full rounded border border-[#CBD5E1] bg-white px-2 py-1 font-mono text-xs tabular-nums"
                        />
                      </label>
                      <label className="text-[11px] font-medium text-[#475569]">
                        <span className="mb-1 block">Katman (2–24)</span>
                        <input
                          type="number"
                          min={2}
                          max={24}
                          value={customNLayers}
                          onChange={(e) => setCustomNLayers(Math.max(2, Math.min(24, Number(e.target.value) || 8)))}
                          className="w-full rounded border border-[#CBD5E1] bg-white px-2 py-1 font-mono text-xs tabular-nums"
                        />
                      </label>
                      <label className="text-[11px] font-medium text-[#475569]">
                        <span className="mb-1 block">Q Başlık</span>
                        <input
                          type="number"
                          min={2}
                          max={16}
                          value={customNHeads}
                          onChange={(e) => setCustomNHeads(Math.max(2, Math.min(16, Number(e.target.value) || 8)))}
                          className="w-full rounded border border-[#CBD5E1] bg-white px-2 py-1 font-mono text-xs tabular-nums"
                        />
                      </label>
                      <label className="text-[11px] font-medium text-[#475569]">
                        <span className="mb-1 block">KV Başlık (GQA)</span>
                        <input
                          type="number"
                          min={1}
                          max={16}
                          value={customNKvHeads}
                          onChange={(e) => setCustomNKvHeads(Math.max(1, Math.min(16, Number(e.target.value) || 2)))}
                          className="w-full rounded border border-[#CBD5E1] bg-white px-2 py-1 font-mono text-xs tabular-nums"
                        />
                      </label>
                      <label className="text-[11px] font-medium text-[#475569]">
                        <span className="mb-1 block">FFN (dFF)</span>
                        <input
                          type="number"
                          min={48}
                          max={2048}
                          step={32}
                          value={customDFF}
                          onChange={(e) => setCustomDFF(Math.max(48, Math.min(2048, Number(e.target.value) || 512)))}
                          className="w-full rounded border border-[#CBD5E1] bg-white px-2 py-1 font-mono text-xs tabular-nums"
                        />
                      </label>
                      <label className="text-[11px] font-medium text-[#475569]">
                        <span className="mb-1 block">Bağlam (ctx)</span>
                        <input
                          type="number"
                          min={32}
                          max={512}
                          step={32}
                          value={customMaxSeqLen}
                          onChange={(e) => setCustomMaxSeqLen(Math.max(32, Math.min(512, Number(e.target.value) || 256)))}
                          className="w-full rounded border border-[#CBD5E1] bg-white px-2 py-1 font-mono text-xs tabular-nums"
                        />
                      </label>
                    </div>
                    <div className="mt-2.5 flex justify-end">
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => void handleApplyArchitecture('custom')}
                        className="rounded-md bg-[#0F172A] px-3 py-1.5 text-xs font-semibold text-white hover:bg-[#1E293B] disabled:opacity-50"
                      >
                        Özel Mimariyi Uygula
                      </button>
                    </div>
                  </div>
                )}
              </div>
            )}

            <div className="rounded-lg border border-[#E2E5EA] bg-white p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2 text-sm font-semibold text-[#111827]">
                  <Activity className="h-4 w-4 text-[#1D4ED8]" />
                  <span>Gerçek Pretraining, Dağıtık All-Reduce &amp; Doğrulama Eğrisi</span>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => void handleTrain()}
                    className="inline-flex items-center gap-1.5 rounded-md bg-[#1D4ED8] px-3 py-1.5 text-xs font-semibold text-white hover:bg-[#1E40AF] disabled:opacity-50"
                  >
                    <Play className="h-3.5 w-3.5" />
                    <span>{busy ? 'Çalışıyor…' : `Eğit (${steps})`}</span>
                  </button>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => void handleDistributedTrain()}
                    className="inline-flex items-center gap-1.5 rounded-md bg-[#0F172A] px-3 py-1.5 text-xs font-semibold text-white hover:bg-[#1E293B] disabled:opacity-50"
                  >
                    <Server className="h-3.5 w-3.5" />
                    <span>Dağıtık ({numWorkers} Worker)</span>
                  </button>
                </div>
              </div>

              <div className="mt-3 grid grid-cols-2 gap-2.5 sm:grid-cols-4 lg:grid-cols-8">
                <label className="text-[11px] font-medium text-[#475569]">
                  <span className="mb-1 block">Optimizasyon</span>
                  <select
                    value={optimizer}
                    onChange={(e) => setOptimizer(e.target.value as OptimizerKind)}
                    className="w-full rounded border border-[#CBD5E1] bg-white px-2 py-1 text-xs"
                  >
                    <option value="adamw">AdamW</option>
                    <option value="adam">Adam</option>
                    <option value="sgd">SGD</option>
                  </select>
                </label>
                <label className="text-[11px] font-medium text-[#475569]">
                  <span className="mb-1 block">Adım</span>
                  <input
                    type="number"
                    min={1}
                    max={80}
                    value={steps}
                    onChange={(e) => setSteps(Math.max(1, Math.min(80, Number(e.target.value) || 1)))}
                    className="w-full rounded border border-[#CBD5E1] px-2 py-1 font-mono text-xs tabular-nums"
                  />
                </label>
                <label className="text-[11px] font-medium text-[#475569]">
                  <span className="mb-1 block">LR (η)</span>
                  <input
                    type="number"
                    step={0.005}
                    min={0.0001}
                    max={0.25}
                    value={lr}
                    onChange={(e) => setLr(Math.max(0.0001, Math.min(0.25, Number(e.target.value) || 0.02)))}
                    className="w-full rounded border border-[#CBD5E1] px-2 py-1 font-mono text-xs tabular-nums"
                  />
                </label>
                <label className="text-[11px] font-medium text-[#475569]">
                  <span className="mb-1 block">Decay (λ)</span>
                  <input
                    type="number"
                    step={0.005}
                    min={0}
                    max={0.2}
                    value={weightDecay}
                    onChange={(e) => setWeightDecay(Math.max(0, Math.min(0.2, Number(e.target.value) || 0)))}
                    className="w-full rounded border border-[#CBD5E1] px-2 py-1 font-mono text-xs tabular-nums"
                  />
                </label>
                <label className="text-[11px] font-medium text-[#475569]">
                  <span className="mb-1 block">Micro-Batch</span>
                  <input
                    type="number"
                    min={1}
                    max={16}
                    value={batchSize}
                    onChange={(e) => setBatchSize(Math.max(1, Math.min(16, Number(e.target.value) || 1)))}
                    className="w-full rounded border border-[#CBD5E1] px-2 py-1 font-mono text-xs tabular-nums"
                  />
                </label>
                <label className="text-[11px] font-medium text-[#475569]">
                  <span className="mb-1 block">Accum</span>
                  <input
                    type="number"
                    min={1}
                    max={8}
                    value={accumSteps}
                    onChange={(e) => setAccumSteps(Math.max(1, Math.min(8, Number(e.target.value) || 1)))}
                    className="w-full rounded border border-[#CBD5E1] px-2 py-1 font-mono text-xs tabular-nums"
                  />
                </label>
                <label className="text-[11px] font-medium text-[#475569]">
                  <span className="mb-1 block">Warmup</span>
                  <input
                    type="number"
                    min={0}
                    max={20}
                    value={warmupSteps}
                    onChange={(e) => setWarmupSteps(Math.max(0, Math.min(20, Number(e.target.value) || 0)))}
                    className="w-full rounded border border-[#CBD5E1] px-2 py-1 font-mono text-xs tabular-nums"
                  />
                </label>
                <label className="text-[11px] font-medium text-[#475569]">
                  <span className="mb-1 block">Workers</span>
                  <input
                    type="number"
                    min={1}
                    max={status?.hardware.maxRecommendedWorkers ?? 4}
                    value={numWorkers}
                    onChange={(e) =>
                      setNumWorkers(
                        Math.max(1, Math.min(status?.hardware.maxRecommendedWorkers ?? 4, Number(e.target.value) || 1))
                      )
                    }
                    className="w-full rounded border border-[#CBD5E1] px-2 py-1 font-mono text-xs tabular-nums"
                  />
                </label>
              </div>

              <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#475569]">
                <div className="flex flex-wrap items-center gap-4">
                  <label className="inline-flex items-center gap-1.5">
                    <input
                      type="checkbox"
                      checked={bucketBatching}
                      onChange={(e) => setBucketBatching(e.target.checked)}
                    />
                    <span>Length-Bucket Batching</span>
                  </label>
                  <label className="inline-flex items-center gap-1.5">
                    <input
                      type="checkbox"
                      checked={gradientCheckpointing}
                      onChange={(e) => setGradientCheckpointing(e.target.checked)}
                    />
                    <span>Gradient Checkpointing</span>
                  </label>
                  <label className="inline-flex items-center gap-1.5">
                    <input
                      type="checkbox"
                      checked={cosineSchedule}
                      onChange={(e) => setCosineSchedule(e.target.checked)}
                    />
                    <span>Cosine Warmup LR</span>
                  </label>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => void handleEvaluateTest()}
                    className="rounded border border-[#15803D] bg-[#F0FDF4] px-2.5 py-1 text-[11px] font-semibold text-[#166534] hover:bg-[#DCFCE7] disabled:opacity-50"
                  >
                    Test Setini Değerlendir
                  </button>
                  <button
                    type="button"
                    disabled={busy || status?.bestStep === null || status?.bestStep === undefined}
                    onClick={() => void handleRestoreBest()}
                    className="rounded border border-[#CBD5E1] bg-white px-2.5 py-1 text-[11px] font-medium text-[#334155] hover:bg-[#F8FAFC] disabled:opacity-50"
                  >
                    En İyi Checkpoint’i Geri Yükle
                  </button>
                </div>
              </div>

              <div className="mt-3">
                <LossCurveSvg history={status?.history ?? []} />
              </div>

              {lastTrainSummary && (
                <div className="mt-3 grid grid-cols-2 gap-2 rounded-md border border-[#E2E5EA] bg-[#FAFBFD] p-3 font-mono text-[11px] tabular-nums sm:grid-cols-4">
                  <div>
                    <div className="font-sans text-[10px] text-[#64748B]">Train (Post-Update)</div>
                    <div className="font-bold text-[#1D4ED8]">
                      {lastTrainSummary.lossBefore.toFixed(4)} → {lastTrainSummary.lossAfter.toFixed(4)}
                    </div>
                  </div>
                  <div>
                    <div className="font-sans text-[10px] text-[#64748B]">Son Batch (Pre-Update)</div>
                    <div className="text-[#475569]">{lastTrainSummary.lastBatchPreUpdateLoss.toFixed(4)}</div>
                  </div>
                  <div>
                    <div className="font-sans text-[10px] text-[#64748B]">Val (Bağımsız)</div>
                    <div className="font-bold text-[#D97706]">
                      {lastTrainSummary.valLossBefore !== null && lastTrainSummary.valLossAfter !== null
                        ? `${lastTrainSummary.valLossBefore.toFixed(4)} → ${lastTrainSummary.valLossAfter.toFixed(4)}`
                        : '—'}
                    </div>
                  </div>
                  <div>
                    <div className="font-sans text-[10px] text-[#64748B]">Efektif Batch / Padding</div>
                    <div>
                      B={lastTrainSummary.effectiveBatchSize} · %{lastTrainSummary.paddingWastePct.toFixed(1)} atık
                    </div>
                  </div>
                  <div>
                    <div className="font-sans text-[10px] text-[#64748B]">Hız &amp; Süre</div>
                    <div>
                      {lastTrainSummary.tokensPerSec} tok/s · {lastTrainSummary.durationMs} ms
                    </div>
                  </div>
                  <div>
                    <div className="font-sans text-[10px] text-[#64748B]">Overfit Gap (Val−Train)</div>
                    <div>
                      {lastTrainSummary.overfitGap !== null
                        ? `${lastTrainSummary.overfitGap >= 0 ? '+' : ''}${lastTrainSummary.overfitGap.toFixed(4)}`
                        : '—'}
                    </div>
                  </div>
                  <div>
                    <div className="font-sans text-[10px] text-[#64748B]">Checkpointing / Best</div>
                    <div>
                      {lastTrainSummary.usedGradientCheckpointing ? 'Açık' : 'Kapalı'} ·{' '}
                      {lastTrainSummary.bestCheckpointUpdated ? 'Yeni Best ✓' : 'Korundu'}
                    </div>
                  </div>
                  <div>
                    <div className="font-sans text-[10px] text-[#64748B]">
                      {lastTrainSummary.mode === 'distributed' ? 'All-Reduce / Compute' : 'Çalışma Modu'}
                    </div>
                    <div>
                      {lastTrainSummary.mode === 'distributed'
                        ? `${(lastTrainSummary.totalAllReduceMs ?? 0).toFixed(1)}ms / ${lastTrainSummary.totalComputeMs ?? 0}ms (%${lastTrainSummary.allReduceOverheadPct ?? 0})`
                        : 'Tek Çekirdek'}
                    </div>
                  </div>
                </div>
              )}
            </div>

            {/* Serbest Metin / Soru-Cevap Canlı Eğit (0 <UNK> + Replay) */}
            <div className="rounded-lg border border-[#E2E5EA] bg-white p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <div className="flex items-center gap-2 text-sm font-semibold text-[#111827]">
                    <Sparkles className="h-4 w-4 text-[#15803D]" />
                    <span>Serbest Metin / Soru-Cevap Canlı Eğit (0 &lt;UNK&gt; + Replay)</span>
                  </div>
                  <p className="mt-0.5 text-[11px] text-[#64748B]">
                    Modelin hiç görmediği herhangi bir kelime veya diyaloğu yazın; eksik Unicode/alt-kelime tokenları
                    mevcut ağırlıklar bozulmadan eklenir (0 &lt;UNK&gt;) ve geçmiş örneklerle tekrar düzenlileştirmesi
                    (replay) uygulanarak unutma önlenir.
                  </p>
                </div>
              </div>
              <div className="mt-2.5 grid grid-cols-1 gap-2 sm:grid-cols-6">
                <input
                  type="text"
                  value={liveTeachText}
                  onChange={(e) => setLiveTeachText(e.target.value)}
                  placeholder="Öğretilecek cümle / soru (ör: merhaba nasılsın)"
                  className="sm:col-span-3 rounded-md border border-[#CBD5E1] px-3 py-1.5 text-xs focus:border-[#1D4ED8] focus:outline-none"
                />
                <input
                  type="text"
                  value={liveTeachResponse}
                  onChange={(e) => setLiveTeachResponse(e.target.value)}
                  placeholder="İsteğe bağlı hedef yanıt (ör: İyiyim, teşekkürler!)"
                  className="sm:col-span-2 rounded-md border border-[#CBD5E1] px-3 py-1.5 text-xs focus:border-[#1D4ED8] focus:outline-none"
                />
                <div className="flex items-center gap-1.5">
                  <input
                    type="number"
                    min={1}
                    max={32}
                    value={liveTeachSteps}
                    onChange={(e) => setLiveTeachSteps(Math.max(1, Math.min(32, Number(e.target.value) || 8)))}
                    className="w-14 rounded border border-[#CBD5E1] px-1.5 py-1.5 font-mono text-xs tabular-nums"
                    title="Canlı eğitim adım sayısı"
                  />
                  <button
                    type="button"
                    disabled={busy || !liveTeachText.trim()}
                    onClick={() => void handleTeachLive()}
                    className="flex-1 rounded-md bg-[#15803D] px-3 py-1.5 text-xs font-semibold text-white hover:bg-[#166534] disabled:opacity-50"
                  >
                    Canlı Eğit
                  </button>
                </div>
              </div>
              {liveTeachResult && (
                <div className="mt-2.5 grid grid-cols-2 gap-3 rounded-lg border border-[#BBF7D0] bg-[#F0FDF4] p-3 font-mono text-[11px] tabular-nums sm:grid-cols-3 lg:grid-cols-6">
                  <div>
                    <div className="font-sans text-[10px] font-medium text-[#166534]">Sözlük &amp; UNK</div>
                    <div className="font-bold text-[#15803D]">
                      {liveTeachResult.vocabSizeBefore}→{liveTeachResult.vocabSizeAfter} · UNK:{liveTeachResult.unkCount}
                    </div>
                  </div>
                  <div>
                    <div className="font-sans text-[10px] font-medium text-[#166534]">Hedef Kaybı</div>
                    <div className="font-bold text-[#2563EB]">
                      {liveTeachResult.targetLossBefore.toFixed(3)} → {liveTeachResult.targetLossAfter.toFixed(3)}
                    </div>
                  </div>
                  <div>
                    <div className="font-sans text-[10px] font-medium text-[#166534]">Parafraz (Görülmemiş)</div>
                    <div className="font-bold text-[#0F172A]">
                      {liveTeachResult.heldOutLossBefore !== undefined && liveTeachResult.heldOutLossAfter !== undefined
                        ? `${liveTeachResult.heldOutLossBefore.toFixed(3)} → ${liveTeachResult.heldOutLossAfter.toFixed(3)}`
                        : '—'}
                    </div>
                  </div>
                  <div>
                    <div className="font-sans text-[10px] font-medium text-[#166534]">Token Doğruluğu</div>
                    <div className="font-bold text-[#15803D]">
                      {liveTeachResult.tokenAccuracyBefore !== undefined && liveTeachResult.tokenAccuracyAfter !== undefined
                        ? `%${(liveTeachResult.tokenAccuracyBefore * 100).toFixed(1)} → %${(liveTeachResult.tokenAccuracyAfter * 100).toFixed(1)}`
                        : '—'}
                    </div>
                  </div>
                  <div>
                    <div className="font-sans text-[10px] font-medium text-[#166534]">Ağırlık ||Δθ||₂</div>
                    <div className="font-bold text-[#0F172A]">
                      {liveTeachResult.weightDeltaNorm !== undefined ? liveTeachResult.weightDeltaNorm.toFixed(3) : '—'}
                    </div>
                  </div>
                  <div className="truncate">
                    <div className="font-sans text-[10px] font-medium text-[#166534]">GPT Devamı</div>
                    <div className="truncate text-[#0F172A]">{liveTeachResult.generatedPreview}</div>
                  </div>
                </div>
              )}
            </div>

            {/* Autoregressive Çıkarım (KV-Cache) */}
            <div className="rounded-lg border border-[#E2E5EA] bg-white p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2 text-sm font-semibold text-[#111827]">
                  <Sparkles className="h-4 w-4 text-[#1D4ED8]" />
                  <span>Autoregressive Metin Üretimi (KV-Cache)</span>
                </div>
                <label className="inline-flex items-center gap-1.5 text-xs text-[#475569]">
                  <input
                    type="checkbox"
                    checked={useKvCache}
                    onChange={(e) => setUseKvCache(e.target.checked)}
                  />
                  <span>KV-Cache Aktif</span>
                </label>
              </div>
              <div className="mt-2.5 flex flex-wrap gap-2">
                <input
                  type="text"
                  value={genPrompt}
                  onChange={(e) => setGenPrompt(e.target.value)}
                  placeholder="Başlangıç metni (ör: Türkiye'nin başkenti)"
                  className="min-w-[200px] flex-1 rounded-md border border-[#CBD5E1] px-3 py-1.5 text-sm"
                />
                <label className="flex items-center gap-1 text-[11px] text-[#475569]">
                  <span>Token:</span>
                  <input
                    type="number"
                    min={1}
                    max={64}
                    value={genMaxTokens}
                    onChange={(e) => setGenMaxTokens(Math.max(1, Math.min(64, Number(e.target.value) || 1)))}
                    className="w-14 rounded border border-[#CBD5E1] px-1.5 py-1 font-mono text-xs tabular-nums"
                  />
                </label>
                <label className="flex items-center gap-1 text-[11px] text-[#475569]">
                  <span>T:</span>
                  <input
                    type="number"
                    step={0.05}
                    min={0.05}
                    max={2.0}
                    value={genTemp}
                    onChange={(e) => setGenTemp(Math.max(0.05, Math.min(2, Number(e.target.value) || 0.25)))}
                    className="w-14 rounded border border-[#CBD5E1] px-1.5 py-1 font-mono text-xs tabular-nums"
                  />
                </label>
                <label className="flex items-center gap-1 text-[11px] text-[#475569]">
                  <span>Top-K:</span>
                  <input
                    type="number"
                    min={1}
                    max={40}
                    value={genTopK}
                    onChange={(e) => setGenTopK(Math.max(1, Math.min(40, Number(e.target.value) || 4)))}
                    className="w-12 rounded border border-[#CBD5E1] px-1.5 py-1 font-mono text-xs tabular-nums"
                  />
                </label>
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => void handleGenerate()}
                  className="rounded-md bg-[#0F172A] px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-[#1E293B] disabled:opacity-50"
                >
                  Üret
                </button>
              </div>

              {genResult && (
                <div className="mt-3 space-y-2.5">
                  <div className="rounded-md border border-[#DBEAFE] bg-[#EFF6FF] p-3 text-sm text-[#1E3A8A]">
                    <span className="font-semibold">{genResult.prompt}</span>
                    <span className="bg-[#DBEAFE] px-0.5 font-mono text-[#1D4ED8]">
                      {genResult.generatedText}
                    </span>
                  </div>
                  <div className="flex flex-wrap gap-3 rounded border border-[#E2E5EA] bg-[#FAFBFD] px-3 py-1.5 font-mono text-[11px] tabular-nums text-[#475569]">
                    <span>Mod: <b>{genResult.kvCacheEnabled ? 'KV-Cache' : 'Naive Tam Dizi'}</b></span>
                    <span>Prefill: <b>{genResult.prefillTokens}</b> tok</span>
                    <span>Decode: <b>{genResult.decodeSteps}</b> adım</span>
                    <span>
                      Forward Token: <b>{genResult.cachedForwardTokens}</b> / {genResult.naiveForwardTokens}
                    </span>
                    <span className="text-[#15803D]">
                      Tasarruf: <b>%{genResult.computeSavedPct.toFixed(1)}</b>
                    </span>
                  </div>
                  <div className="max-h-52 overflow-y-auto rounded-md border border-[#E2E5EA]">
                    <table className="w-full text-left font-mono text-[11px] tabular-nums">
                      <thead className="sticky top-0 bg-[#F8FAFC] text-[#64748B]">
                        <tr>
                          <th className="px-2.5 py-1.5">Poz</th>
                          <th className="px-2.5 py-1.5">Seçilen Token</th>
                          <th className="px-2.5 py-1.5">Olasılık</th>
                          <th className="px-2.5 py-1.5">En Yüksek Adaylar (Top-K)</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#E2E5EA]">
                        {genResult.trace.map((tr) => (
                          <tr key={tr.pos}>
                            <td className="px-2.5 py-1 text-[#64748B]">{tr.pos}</td>
                            <td className="px-2.5 py-1 font-bold text-[#111827]">
                              {JSON.stringify(tr.chosenToken)}
                            </td>
                            <td className="px-2.5 py-1 text-[#15803D]">
                              %{(tr.chosenProb * 100).toFixed(1)}
                            </td>
                            <td className="px-2.5 py-1 text-[#475569]">
                              {tr.topCandidates
                                .map((c) => `${c.token}(%${(c.prob * 100).toFixed(0)})`)
                                .join(' · ')}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* Sağ Panel: 3'lü Train/Val/Test Veri Kümesi & Bellek/Donanım */}
          <div className="space-y-4">
            <div className="rounded-lg border border-[#E2E5EA] bg-white p-4">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-1.5 text-sm font-semibold text-[#111827]">
                  <Database className="h-4 w-4 text-[#1D4ED8]" />
                  <span>Train / Val / Test Ayrımı</span>
                </div>
                <label className="flex items-center gap-1 text-[10px] text-[#475569]">
                  <span>Merge:</span>
                  <input
                    type="number"
                    min={8}
                    max={256}
                    value={targetMerges}
                    onChange={(e) => setTargetMerges(Math.max(8, Math.min(256, Number(e.target.value) || 64)))}
                    className="w-14 rounded border border-[#CBD5E1] px-1.5 py-0.5 font-mono text-[11px] tabular-nums"
                  />
                </label>
              </div>
              <p className="mt-0.5 text-[11px] text-[#64748B]">
                Sıfır veri sızıntısı: BPE sözlüğü yalnızca <b>Train</b> bölümünden öğrenilir; Val/Test ayrık tutulur.
              </p>

              <div className="mt-2.5 flex border-b border-[#E2E5EA] text-[11px] font-semibold">
                {(
                  [
                    { id: 'train', label: `Train (${status?.datasetCounts.train ?? 0})` },
                    { id: 'val', label: `Val (${status?.datasetCounts.val ?? 0})` },
                    { id: 'test', label: `Test (${status?.datasetCounts.test ?? 0})` },
                  ] as Array<{ id: SplitTab; label: string }>
                ).map((s) => (
                  <button
                    key={s.id}
                    type="button"
                    onClick={() => setSplitTab(s.id)}
                    className={`border-b-2 px-2.5 py-1.5 ${
                      splitTab === s.id
                        ? 'border-[#1D4ED8] text-[#1D4ED8]'
                        : 'border-transparent text-[#64748B] hover:text-[#111827]'
                    }`}
                  >
                    {s.label}
                  </button>
                ))}
              </div>

              <textarea
                rows={9}
                value={splitTab === 'train' ? trainDraft : splitTab === 'val' ? valDraft : testDraft}
                onChange={(e) => {
                  splitsDirtyRef.current = true;
                  setSplitsDirty(true);
                  if (splitTab === 'train') setTrainDraft(e.target.value);
                  else if (splitTab === 'val') setValDraft(e.target.value);
                  else setTestDraft(e.target.value);
                }}
                className="mt-2 w-full rounded-md border border-[#CBD5E1] p-2 font-mono text-[11px] leading-relaxed focus:border-[#1D4ED8] focus:outline-none"
              />
              <button
                type="button"
                disabled={busy}
                onClick={() => void handleRebuildSplits()}
                className="mt-2 w-full rounded-md border border-[#1D4ED8] bg-white px-3 py-1.5 text-xs font-semibold text-[#1D4ED8] hover:bg-[#EFF6FF] disabled:opacity-50"
              >
                Ayrımı Kaydet &amp; BPE’yi Sıfır Sızıntıyla Kur
              </button>
            </div>

            {status && (
              <div className="rounded-lg border border-[#E2E5EA] bg-white p-4">
                <h3 className="text-sm font-semibold text-[#111827]">Bellek &amp; Donanım Telemetrisi</h3>
                <div className="mt-2 space-y-1.5 font-mono text-[11px] tabular-nums text-[#334155]">
                  <div className="flex justify-between">
                    <span className="font-sans text-[#64748B]">Parametre / AdamW</span>
                    <span>
                      {status.memory.paramMemoryKb} KB / {status.memory.optimizerMemoryKb} KB
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="font-sans text-[#64748B]">Standart Aktivasyon</span>
                    <span>{status.memory.estimatedStandardActivationKb} KB</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="font-sans text-[#64748B]">Checkpointed Aktivasyon</span>
                    <span className="text-[#15803D]">
                      {status.memory.estimatedCheckpointedActivationKb} KB (-%{status.memory.activationSavingPct})
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="font-sans text-[#64748B]">Node Heap / RSS</span>
                    <span>
                      {status.memory.processHeapUsedMb} MB / {status.memory.processRssMb} MB
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="font-sans text-[#64748B]">Ortam</span>
                    <span>
                      {status.hardware.cpuCores} çekirdek · {status.hardware.totalMemMb} MB RAM
                    </span>
                  </div>
                </div>
                <p className="mt-2 rounded border border-[#E2E5EA] bg-[#FAFBFD] p-2 text-[10px] leading-relaxed text-[#64748B]">
                  {status.hardware.gpuNote}
                </p>
              </div>
            )}

            <div className="rounded-lg border border-[#E2E5EA] bg-white p-4">
              <h3 className="text-sm font-semibold text-[#111827]">Öğrenilen İlk BPE Kuralları</h3>
              <div className="mt-2 max-h-40 overflow-y-auto rounded border border-[#E2E5EA]">
                <table className="w-full text-left font-mono text-[10px] tabular-nums">
                  <thead className="sticky top-0 bg-[#F8FAFC] text-[#64748B]">
                    <tr>
                      <th className="px-2 py-1">#</th>
                      <th className="px-2 py-1">Birleşme</th>
                      <th className="px-2 py-1">Sıklık</th>
                      <th className="px-2 py-1">ID</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#E2E5EA]">
                    {(status?.bpeMerges ?? []).slice(0, 20).map((m) => (
                      <tr key={m.step}>
                        <td className="px-2 py-1 text-[#64748B]">{m.step}</td>
                        <td className="px-2 py-1 text-[#111827]">
                          {JSON.stringify(m.left)} + {JSON.stringify(m.right)} → <b>{JSON.stringify(m.merged)}</b>
                        </td>
                        <td className="px-2 py-1 text-[#475569]">{m.frequency}</td>
                        <td className="px-2 py-1 text-[#1D4ED8]">{m.newTokenId}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Ölçekleme Benchmarkı */}
      {tab === 'benchmark' && (
        <TransformerBenchmarkPanel
          benchmarks={status?.benchmarks ?? []}
          busy={busy}
          includeLargeScale={includeLargeScale}
          onToggleLargeScale={setIncludeLargeScale}
          onRunBenchmark={() => void handleRunBenchmark()}
        />
      )}

      {/* 2. Adım Adım Matris İnceleme */}
      {tab === 'inspect' && (
        <div className="space-y-4">
          <div className="rounded-lg border border-[#E2E5EA] bg-white p-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-sm font-semibold text-[#111827]">
                <Layers className="h-4 w-4 text-[#1D4ED8]" />
                <span>Uçtan Uca Canlı İleri &amp; Geri Yayılım İncelemesi (Bölüm 9)</span>
              </div>
              <button
                type="button"
                disabled={busy}
                onClick={() => void handleVerifyGrads()}
                className="inline-flex items-center gap-1.5 rounded-md border border-[#15803D] bg-[#F0FDF4] px-3 py-1.5 text-xs font-semibold text-[#166534] hover:bg-[#DCFCE7] disabled:opacity-50"
              >
                <ShieldCheck className="h-3.5 w-3.5" />
                <span>Analitik vs Sayısal Gradyan Doğrula</span>
              </button>
            </div>
            <div className="mt-2.5 flex flex-wrap gap-2">
              <input
                type="text"
                value={inspectText}
                onChange={(e) => setInspectText(e.target.value)}
                className="min-w-[260px] flex-1 rounded-md border border-[#CBD5E1] px-3 py-1.5 text-sm"
              />
              <button
                type="button"
                disabled={busy}
                onClick={() => void runInspect()}
                className="rounded-md bg-[#1D4ED8] px-4 py-1.5 text-xs font-semibold text-white hover:bg-[#1E40AF] disabled:opacity-50"
              >
                Tensörleri Hesapla
              </button>
            </div>

            {gradCheck && (
              <div className="mt-3 rounded-md border border-[#E2E5EA] bg-[#FAFBFD] p-3">
                <div className="mb-2 flex flex-wrap items-center gap-2 text-xs font-semibold text-[#111827]">
                  <CheckCircle2 className="h-4 w-4 text-[#15803D]" />
                  <span>
                    Merkezi Sonlu Fark Doğrulaması (ε = 1e-5) — Maks Mutlak Hata:{' '}
                    <code className="text-[#15803D]">{gradCheck.maxAbsError.toExponential(3)}</code>
                    {typeof gradCheck.maxRelError === 'number' && (
                      <> · Maks Bağıl: <code className="text-[#1D4ED8]">{gradCheck.maxRelError.toExponential(2)}</code></>
                    )}
                    {typeof gradCheck.cosineSimilarity === 'number' && (
                      <> · Kosinüs: <code className="text-[#15803D]">{gradCheck.cosineSimilarity}</code></>
                    )}
                  </span>
                </div>
                <div className="max-h-48 overflow-y-auto">
                  <table className="w-full text-left font-mono text-[11px] tabular-nums">
                    <thead className="text-[#64748B]">
                      <tr>
                        <th className="py-1">Tensör / Parametre</th>
                        <th className="py-1 text-right">Analitik (Backprop)</th>
                        <th className="py-1 text-right">Sayısal</th>
                        <th className="py-1 text-right">|Hata|</th>
                        <th className="py-1 text-right">Bağıl</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#E2E5EA]">
                      {gradCheck.checks.map((c) => (
                        <tr key={c.name}>
                          <td className="py-1 text-[#111827]">{c.name}</td>
                          <td className="py-1 text-right">{c.analytical.toFixed(8)}</td>
                          <td className="py-1 text-right">{c.numerical.toFixed(8)}</td>
                          <td className="py-1 text-right text-[#15803D]">{c.absError.toExponential(2)}</td>
                          <td className="py-1 text-right text-[#1D4ED8]">{typeof c.relError === 'number' ? c.relError.toExponential(2) : '—'}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>

          {inspection && (
            <>
              {/* BPE Token & Embedding & RoPE */}
              <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                <div className="rounded-lg border border-[#E2E5EA] bg-white p-4">
                  <h4 className="mb-2 text-xs font-semibold text-[#111827]">
                    Adım 1–3: BPE Tokenları, Token ID &amp; Embedding (ilk 6 boyut)
                  </h4>
                  <div className="mb-2.5 flex flex-wrap gap-1.5">
                    {inspection.bpeTokens.map((tok, i) => (
                      <span
                        key={i}
                        className="rounded border border-[#CBD5E1] bg-[#FAFBFD] px-1.5 py-0.5 font-mono text-[11px]"
                      >
                        <span className="text-[#111827]">{tok}</span>
                        <span className="ml-1 text-[#1D4ED8]">#{inspection.tokenIds[i]}</span>
                      </span>
                    ))}
                  </div>
                  <div className="max-h-48 overflow-y-auto rounded border border-[#E2E5EA]">
                    <table className="w-full text-left font-mono text-[10px] tabular-nums">
                      <thead className="sticky top-0 bg-[#F8FAFC] text-[#64748B]">
                        <tr>
                          <th className="px-2 py-1">Pos / Token</th>
                          <th className="px-2 py-1">E[id] (ilk 6)</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#E2E5EA]">
                        {inspection.embeddingsPreview.map((e) => (
                          <tr key={e.pos}>
                            <td className="px-2 py-1 text-[#111827]">
                              {e.pos}: {e.token} (#{e.tokenId})
                            </td>
                            <td className="px-2 py-1 text-[#475569]">
                              [{e.vector.map((v) => v.toFixed(3)).join(', ')}]
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                <div className="rounded-lg border border-[#E2E5EA] bg-white p-4">
                  <h4 className="mb-2 text-xs font-semibold text-[#111827]">
                    Adım 4a: RoPE (cos/sin) ve Pre-RMSNorm İstatistikleri
                  </h4>
                  <div className="max-h-56 overflow-y-auto rounded border border-[#E2E5EA]">
                    <table className="w-full text-left font-mono text-[10px] tabular-nums">
                      <thead className="sticky top-0 bg-[#F8FAFC] text-[#64748B]">
                        <tr>
                          <th className="px-2 py-1">Pos</th>
                          <th className="px-2 py-1">cos(mθ)</th>
                          <th className="px-2 py-1">sin(mθ)</th>
                          <th className="px-2 py-1">RMS</th>
                          <th className="px-2 py-1">Var</th>
                          <th className="px-2 py-1">‖x_in‖→‖x_out‖</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#E2E5EA]">
                        {inspection.layer0.ln1Stats.map((ln, idx) => {
                          const rp = inspection.ropePreview[idx];
                          const rn = inspection.layer0.residualNorms[idx];
                          const rmsVal = ln.rms ?? Math.sqrt(Math.max(0, ln.variance));
                          return (
                            <tr key={ln.pos}>
                              <td className="px-2 py-1 text-[#111827]">{ln.pos}:{ln.token}</td>
                              <td className="px-2 py-1">{rp?.cos.toFixed(3) ?? '-'}</td>
                              <td className="px-2 py-1">{rp?.sin.toFixed(3) ?? '-'}</td>
                              <td className="px-2 py-1">{rmsVal.toFixed(3)}</td>
                              <td className="px-2 py-1">{ln.variance.toFixed(3)}</td>
                              <td className="px-2 py-1 text-[#1D4ED8]">
                                {rn ? `${rn.inNorm.toFixed(2)}→${rn.outNorm.toFixed(2)}` : '-'}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>

              {/* Attention Isı Haritası */}
              <div className="rounded-lg border border-[#E2E5EA] bg-white p-4">
                <h4 className="mb-1 text-xs font-semibold text-[#111827]">
                  Adım 4b: Layer 0, Head 0 — Causal GQA (Grouped-Query Attention) &amp; SwiGLU Ağırlıkları Softmax(QKᵀ/√dₖ)
                </h4>
                <p className="mb-2.5 text-[11px] text-[#64748B]">
                  Üst üçgendeki tüm hücreler Causal Mask nedeniyle kesin olarak 0.000’dır (gelecek token sızıntısı yok); Q başlıkları K/V başlıklarını paylaşır.
                </p>
                <div className="overflow-x-auto">
                  <table className="border-collapse font-mono text-[10px] tabular-nums">
                    <thead>
                      <tr>
                        <th className="border border-[#E2E5EA] bg-[#F8FAFC] px-2 py-1 text-[#64748B]">Q \ K</th>
                        {inspection.layer0.attentionWeightsHead0.map((_, j) => (
                          <th key={j} className="border border-[#E2E5EA] bg-[#F8FAFC] px-2 py-1 text-[#475569]">
                            {j}:{inspection.bpeTokens[j] ?? ''}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {inspection.layer0.attentionWeightsHead0.map((row, i) => (
                        <tr key={i}>
                          <td className="border border-[#E2E5EA] bg-[#F8FAFC] px-2 py-1 font-semibold text-[#475569]">
                            {i}:{inspection.bpeTokens[i] ?? ''}
                          </td>
                          {row.map((val, j) => (
                            <td
                              key={j}
                              className="border border-[#E2E5EA] px-2 py-1 text-center"
                              style={{
                                backgroundColor:
                                  j > i ? '#F8FAFC' : `rgba(29, 78, 216, ${Math.min(0.65, val * 0.7)})`,
                                color: j > i ? '#94A3B8' : val > 0.55 ? '#FFFFFF' : '#111827',
                              }}
                            >
                              {val.toFixed(3)}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* Logits, dL/dz = p - y ve Tek Adımlık İyileşme Kanıtı */}
              <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                <div className="rounded-lg border border-[#E2E5EA] bg-white p-4">
                  <h4 className="mb-2 text-xs font-semibold text-[#111827]">
                    Adım 5–7: Sonraki Token Logit, Softmax &amp; dL/dzᵢ = pᵢ − yᵢ
                  </h4>
                  <div className="max-h-72 overflow-y-auto rounded border border-[#E2E5EA]">
                    <table className="w-full text-left font-mono text-[10px] tabular-nums">
                      <thead className="sticky top-0 bg-[#F8FAFC] text-[#64748B]">
                        <tr>
                          <th className="px-2 py-1">Girdi → Hedef</th>
                          <th className="px-2 py-1 text-right">p_hedef</th>
                          <th className="px-2 py-1 text-right">Loss</th>
                          <th className="px-2 py-1 text-right">dL/dz (p−1)</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#E2E5EA]">
                        {inspection.nextTokenAnalysis.map((nt) => (
                          <tr key={nt.pos}>
                            <td className="px-2 py-1 text-[#111827]">
                              {JSON.stringify(nt.inputToken)} → <b className="text-[#1D4ED8]">{JSON.stringify(nt.targetToken)}</b>
                            </td>
                            <td className="px-2 py-1 text-right">{(nt.targetProb * 100).toFixed(2)}%</td>
                            <td className="px-2 py-1 text-right text-[#D97706]">{nt.loss.toFixed(4)}</td>
                            <td className="px-2 py-1 text-right text-[#991B1B]">{nt.dLdzTarget.toFixed(4)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                <div className="rounded-lg border border-[#E2E5EA] bg-white p-4">
                  <h4 className="mb-1 text-xs font-semibold text-[#111827]">
                    Adım 8–9: Tek Adımlık Parametre Güncellemesi (SGD vs AdamW)
                  </h4>
                  <p className="mb-2 font-mono text-[11px] tabular-nums">
                    Klon güncelleme kanıtı — Kayıp:{' '}
                    <strong className="text-[#D97706]">{inspection.lossBeforeSingleStep.toFixed(4)}</strong>{' '}
                    →{' '}
                    <strong
                      className={
                        inspection.lossAfterSingleStep < inspection.lossBeforeSingleStep
                          ? 'text-[#15803D]'
                          : 'text-[#991B1B]'
                      }
                    >
                      {inspection.lossAfterSingleStep.toFixed(4)}
                    </strong>{' '}
                    (‖g‖ = {inspection.gradNorm.toFixed(4)})
                  </p>
                  <div className="overflow-x-auto rounded border border-[#E2E5EA]">
                    <table className="w-full text-left font-mono text-[10px] tabular-nums">
                      <thead className="bg-[#F8FAFC] text-[#64748B]">
                        <tr>
                          <th className="px-2 py-1">Parametre</th>
                          <th className="px-2 py-1 text-right">Önce</th>
                          <th className="px-2 py-1 text-right">Gradyan</th>
                          <th className="px-2 py-1 text-right">SGD</th>
                          <th className="px-2 py-1 text-right">AdamW</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#E2E5EA]">
                        {inspection.parameterGradSamples.map((p) => (
                          <tr key={p.name}>
                            <td className="px-2 py-1 text-[#111827]">{p.name}</td>
                            <td className="px-2 py-1 text-right">{p.before.toFixed(5)}</td>
                            <td className="px-2 py-1 text-right text-[#1D4ED8]">{p.grad.toFixed(5)}</td>
                            <td className="px-2 py-1 text-right">{p.afterSgd.toFixed(5)}</td>
                            <td className="px-2 py-1 text-right text-[#15803D]">{p.afterAdamW.toFixed(5)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            </>
          )}
        </div>
      )}

      {/* 3. SFT & DPO */}
      {tab === 'posttrain' && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <div className="space-y-3 rounded-lg border border-[#E2E5EA] bg-white p-4">
            <div className="flex items-center gap-2 text-sm font-semibold text-[#111827]">
              <Cpu className="h-4 w-4 text-[#15803D]" />
              <span>Supervised Fine-Tuning (SFT — Yanıt Maskeli Kayıp)</span>
            </div>
            <p className="text-xs text-[#64748B]">
              Kayıp yalnızca yanıt token’larında hesaplanır; istem (prompt) token’larının gradyanı maskelenir.
            </p>
            <label className="block text-xs font-medium text-[#374151]">
              <span className="mb-1 block">İstem (Prompt)</span>
              <input
                type="text"
                value={sftPrompt}
                onChange={(e) => setSftPrompt(e.target.value)}
                className="w-full rounded border border-[#CBD5E1] px-2.5 py-1.5 text-xs"
              />
            </label>
            <label className="block text-xs font-medium text-[#374151]">
              <span className="mb-1 block">Hedef Yanıt</span>
              <input
                type="text"
                value={sftResponse}
                onChange={(e) => setSftResponse(e.target.value)}
                className="w-full rounded border border-[#CBD5E1] px-2.5 py-1.5 text-xs"
              />
            </label>
            <div className="flex items-center justify-between gap-2">
              <label className="flex items-center gap-1.5 text-xs text-[#475569]">
                <span>Adım:</span>
                <input
                  type="number"
                  min={1}
                  max={40}
                  value={sftSteps}
                  onChange={(e) => setSftSteps(Math.max(1, Math.min(40, Number(e.target.value) || 1)))}
                  className="w-14 rounded border border-[#CBD5E1] px-1.5 py-1 font-mono text-xs tabular-nums"
                />
              </label>
              <button
                type="button"
                disabled={busy}
                onClick={() => void handleRunSft()}
                className="rounded-md bg-[#15803D] px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-[#166534] disabled:opacity-50"
              >
                SFT Çalıştır
              </button>
            </div>
            <div className="max-h-40 divide-y divide-[#E2E5EA] overflow-y-auto rounded border border-[#E2E5EA] text-[11px]">
              {(status?.sftExamples ?? []).map((ex) => (
                <div key={ex.id} className="px-2.5 py-1.5">
                  <span className="font-semibold text-[#111827]">{ex.prompt}</span>{' '}
                  <span className="font-mono text-[#15803D]">→ {ex.response}</span>
                </div>
              ))}
            </div>
          </div>

          <div className="space-y-3 rounded-lg border border-[#E2E5EA] bg-white p-4">
            <div className="flex items-center gap-2 text-sm font-semibold text-[#111827]">
              <Sparkles className="h-4 w-4 text-[#D97706]" />
              <span>Tercih Optimizasyonu (RLHF / DPO-Benzeri)</span>
            </div>
            <p className="text-xs text-[#64748B]">
              <code>L_DPO = −log σ(β · [log π(chosen|x) − log π(rejected|x)])</code> gradyanı uygulanır.
            </p>
            <label className="block text-xs font-medium text-[#374151]">
              <span className="mb-1 block">İstem</span>
              <input
                type="text"
                value={dpoPrompt}
                onChange={(e) => setDpoPrompt(e.target.value)}
                className="w-full rounded border border-[#CBD5E1] px-2.5 py-1.5 text-xs"
              />
            </label>
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
              <label className="block text-xs font-medium text-[#15803D]">
                <span className="mb-1 block">Tercih Edilen (Chosen)</span>
                <input
                  type="text"
                  value={dpoChosen}
                  onChange={(e) => setDpoChosen(e.target.value)}
                  className="w-full rounded border border-[#86EFAC] bg-[#F0FDF4] px-2.5 py-1.5 text-xs text-[#166534]"
                />
              </label>
              <label className="block text-xs font-medium text-[#991B1B]">
                <span className="mb-1 block">Reddedilen (Rejected)</span>
                <input
                  type="text"
                  value={dpoRejected}
                  onChange={(e) => setDpoRejected(e.target.value)}
                  className="w-full rounded border border-[#FCA5A5] bg-[#FEF2F2] px-2.5 py-1.5 text-xs text-[#991B1B]"
                />
              </label>
            </div>
            <div className="flex items-center justify-between gap-2">
              <label className="flex items-center gap-1.5 text-xs text-[#475569]">
                <span>β:</span>
                <input
                  type="number"
                  step={0.1}
                  min={0.05}
                  max={2.0}
                  value={dpoBeta}
                  onChange={(e) => setDpoBeta(Math.max(0.05, Math.min(2, Number(e.target.value) || 0.5)))}
                  className="w-16 rounded border border-[#CBD5E1] px-1.5 py-1 font-mono text-xs tabular-nums"
                />
              </label>
              <button
                type="button"
                disabled={busy}
                onClick={() => void handleRunDpo()}
                className="rounded-md bg-[#D97706] px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-[#B45309] disabled:opacity-50"
              >
                DPO Adımı Uygula
              </button>
            </div>

            {lastDpo && (
              <div className="space-y-1 rounded-md border border-[#E2E5EA] bg-[#FAFBFD] p-3 font-mono text-[11px] tabular-nums">
                <div>
                  log π(chosen): {lastDpo.chosenLogProbBefore.toFixed(4)} →{' '}
                  <b className="text-[#15803D]">{lastDpo.chosenLogProbAfter.toFixed(4)}</b>
                </div>
                <div>
                  log π(rejected): {lastDpo.rejectedLogProbBefore.toFixed(4)} →{' '}
                  <b className="text-[#991B1B]">{lastDpo.rejectedLogProbAfter.toFixed(4)}</b>
                </div>
                <div className="font-bold text-[#1D4ED8]">
                  Margin (chosen − rejected): {lastDpo.marginBefore.toFixed(4)} → {lastDpo.marginAfter.toFixed(4)}
                  {' · '}DPO Loss: {lastDpo.dpoLoss.toFixed(4)}
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* İleri Matematik (45× MoE · FlashAttention-2 · Ring+ZeRO-2 · GRPO · MinHash) */}
      {tab === 'frontier' && (
        <TransformerFrontierPanel onStatusUpdated={loadStatus} onNotice={setNotice} />
      )}

      {/* 4. Sayısal Mikro Laboratuvar */}
      {tab === 'micro' && <TransformerMicroLab />}

      {/* 5. Tam Teknik Rehber (1–9) */}
      {tab === 'guide' && <TransformerReference />}
    </div>
  );
}
