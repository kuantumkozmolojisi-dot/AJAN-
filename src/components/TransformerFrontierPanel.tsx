import { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  Cpu,
  Database,
  Layers,
  Play,
  Server,
  ShieldCheck,
  Sparkles,
  Trash2,
} from 'lucide-react';
import { fetchJsonSafe } from '../lib/safeFetch';

interface MoeParamBreakdown {
  embeddingAndHead: number;
  attention: number;
  normsAndRouter: number;
  sharedExperts: number;
  routedExpertsTotal: number;
  routedExpertsActivePerToken: number;
  total: number;
  activePerToken: number;
  activeRatioPct: number;
}

interface MoeStatusSnapshot {
  initialized: boolean;
  cfg: {
    presetId: 'moe-64m' | 'moe-205m-45x';
    dModel: number;
    nHeads: number;
    nKvHeads: number;
    headDim: number;
    nLayers: number;
    nExperts: number;
    topK: number;
    dFFExpert: number;
    dFFShared: number;
    maxSeqLen: number;
  } | null;
  vocabSize: number;
  totalParameters: number;
  activeParametersPerToken: number;
  parameterCountExactMatch: boolean;
  breakdown: MoeParamBreakdown | null;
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
    id: 'moe-64m' | 'moe-205m-45x';
    label: string;
    totalParams: number;
    activeParams: number;
    maxSeqLen: number;
    paramMultiplierVsFrontier: number;
    contextMultiplierVsFrontier: number;
    breakdown: MoeParamBreakdown;
  }>;
}

interface MoeGradCheckResponse {
  checks: Array<{
    name: string;
    analytical: number;
    numerical: number;
    absError: number;
    relError: number;
  }>;
  maxAbsError: number;
  maxRelError: number;
  cosineSimilarity: number;
}

interface FlashVerifyResponse {
  equivalence: {
    seqLen: number;
    maxForwardDiff: number;
    maxDqDiff: number;
    maxDkDiff: number;
    maxDvDiff: number;
    flashBytes: number;
    denseBytes: number;
    memorySavedPct: number;
  };
  longContext: {
    seqLen: number;
    contextMultiplierVs256: number;
    dModel: number;
    nHeads: number;
    nKvHeads: number;
    windowSize: number;
    tileCount: number;
    outputBytes: number;
    flashWorkspaceBytes: number;
    flashBytesAllocated: number;
    denseMatrixBytes: number;
    denseEquivalentBytes: number;
    workspaceSavingPct: number;
    memorySavedPct: number;
    durationMs: number;
    rssMb: number;
  };
}

interface MoeTrainResponse {
  stepsRun: number;
  optimizer: string;
  lossBefore: number;
  lossAfter: number;
  auxLossLast: number;
  routerEntropyLast: number;
  orthoErrorLast: number | null;
  tokensPerSec: number;
  durationMs: number;
  chinchilla: {
    chinchillaOptimalTokens: number;
    estimatedFlops6ND: number;
    h100ClusterDaysEstimate: number;
    localCpuDaysEstimate: number;
    honestHardwareNote: string;
  };
  shardReport: {
    shardFiles: string[];
    totalSequencesPacked: number;
    totalTokensPacked: number;
    paddingWastePct: number;
    diskBytes: number;
  } | null;
  status: MoeStatusSnapshot;
}

interface RingZero2Response {
  stepsRun: number;
  workersUsed: number;
  ringRoundsPerStep: number;
  ringBytesSentTotal: number;
  ringBytesPerWorker: number;
  paramServerRootBottleneckBytes: number;
  naiveAllToAllTotalBytes: number;
  naiveAllReduceBytesEquivalent: number;
  bandwidthSavingPct: number;
  bottleneckBandwidthSavingPct: number;
  totalClusterSavingVsAllToAllPct: number;
  zero2OptimizerBytesPerWorker: number;
  fullAdamOptimizerBytes: number;
  optimizerMemorySavingPct: number;
  lossBefore: number;
  lossAfter: number;
  valLossAfter: number | null;
  ringCommMs: number;
  computeMs: number;
  durationMs: number;
}

interface ClusterPlanResponse {
  honestLocalNote: string;
  clusterSpec: {
    numGpus: number;
    usedGpus: number;
    idleGpus: number;
    dpSize: number;
    tpSize: number;
    ppSize: number;
    zeroStage: number;
    totalVramTb: number;
  };
  analytics: {
    weightMemoryGb: number;
    gradMemoryGb: number;
    optimizerMemoryGb: number;
    activationMemoryGb: number;
    memoryPerGpuGb: number;
    fitsInVram: boolean;
    pipelineBubbleFraction: number;
    estimatedH100DaysForTargetTokens: number;
    ringAllReduceLatencyMsPerStep: number;
    effectiveMfuPct: number;
    achievedTflopsPerGpu: number;
  };
  pytorchFsdp2Script: string;
}

interface CurateCorpusResponse {
  dedup: {
    inputCount: number;
    uniqueCount: number;
    duplicatesRemoved: number;
    dedupRatioPct: number;
    domainHistogram: Record<string, number>;
  };
  shardReport: {
    shardFiles: string[];
    totalSequencesPacked: number;
    totalTokensPacked: number;
    paddingWastePct: number;
    diskBytes: number;
  };
  chinchilla: {
    chinchillaOptimalTokens: number;
    h100ClusterDaysEstimate: number;
    localCpuDaysEstimate: number;
    honestHardwareNote: string;
  };
  samplePerDomain: Record<string, string[]>;
  appliedToActiveModel: boolean;
}

interface RewardTrainResponse {
  stepsRun: number;
  lossBefore: number;
  lossAfter: number;
  pairAccuracyAfter: number;
  marginBefore: number;
  marginAfter: number;
  pairsUsed: number;
}

interface GrpoResponse {
  prompt: string;
  groupSize: number;
  betaKl: number;
  clipEps: number;
  meanRewardBefore: number;
  meanRewardAfter: number;
  meanKlDiv: number;
  gradNorm: number;
  candidates: Array<{
    candidateIndex: number;
    generatedText: string;
    generatedTokens: number;
    verifiableScore: number;
    btScore: number;
    totalReward: number;
    advantage: number;
    meanKl: number;
  }>;
  durationMs: number;
}

interface Props {
  onStatusUpdated: () => Promise<void>;
  onNotice: (n: { kind: 'ok' | 'err'; text: string } | null) => void;
}

function formatBytes(bytes: number): string {
  if (bytes >= 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${bytes} B`;
}

export function TransformerFrontierPanel({ onStatusUpdated, onNotice }: Props) {
  const [busy, setBusy] = useState(false);

  // 1. 45x Sparse MoE & FlashAttention-2 State
  const [moeStatus, setMoeStatus] = useState<MoeStatusSnapshot | null>(null);
  const [moePreset, setMoePreset] = useState<'moe-64m' | 'moe-205m-45x'>('moe-205m-45x');
  const [moeSteps, setMoeSteps] = useState(2);
  const [moeLr, setMoeLr] = useState(0.002);
  const [useMuon, setUseMuon] = useState(true);
  const [usePackedShards, setUsePackedShards] = useState(true);
  const [flashSeqLen, setFlashSeqLen] = useState(11520);
  const [flashRes, setFlashRes] = useState<FlashVerifyResponse | null>(null);
  const [moeTrainRes, setMoeTrainRes] = useState<MoeTrainResponse | null>(null);
  const [moeGradRes, setMoeGradRes] = useState<MoeGradCheckResponse | null>(null);

  // 2. Ring All-Reduce + ZeRO-2 & 3D Cluster State
  const [ringSteps, setRingSteps] = useState(3);
  const [ringWorkers, setRingWorkers] = useState(2);
  const [ringCkpt, setRingCkpt] = useState(false);
  const [ringRes, setRingRes] = useState<RingZero2Response | null>(null);

  const [clusterGpus, setClusterGpus] = useState(64);
  const [clusterVram, setClusterVram] = useState(80);
  const [clusterTp, setClusterTp] = useState(4);
  const [clusterPp, setClusterPp] = useState(2);
  const [clusterZero, setClusterZero] = useState<1 | 2 | 3>(2);
  const [clusterParamsB, setClusterParamsB] = useState(7);
  const [clusterTokensB, setClusterTokensB] = useState(140);
  const [clusterPlan, setClusterPlan] = useState<ClusterPlanResponse | null>(null);

  // 3. 7-Domain Corpus + MinHash + Binary Shards State
  const [applyCuratedToModel, setApplyCuratedToModel] = useState(false);
  const [curateRes, setCurateRes] = useState<CurateCorpusResponse | null>(null);

  // 4. Bradley-Terry RM + DeepSeek-R1 GRPO State
  const [btRes, setBtRes] = useState<RewardTrainResponse | null>(null);
  const [grpoPrompt, setGrpoPrompt] = useState("Türkiye'nin başkenti");
  const [grpoHint, setGrpoHint] = useState('Ankara');
  const [grpoGroupSize, setGrpoGroupSize] = useState(4);
  const [grpoBetaKl, setGrpoBetaKl] = useState(0.08);
  const [grpoRes, setGrpoRes] = useState<GrpoResponse | null>(null);

  const loadMoeStatus = useCallback(async () => {
    try {
      const { data } = await fetchJsonSafe<MoeStatusSnapshot>('/api/transformer/moe/status');
      setMoeStatus(data);
    } catch {
      // ignore initial polling error
    }
  }, []);

  useEffect(() => {
    void loadMoeStatus();
  }, [loadMoeStatus]);

  const runFlashVerify = async () => {
    setBusy(true);
    onNotice(null);
    try {
      const { data: parsed } = await fetchJsonSafe<FlashVerifyResponse>('/api/transformer/flash-verify', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ seqLen: flashSeqLen }),
      });
      setFlashRes(parsed);
      onNotice({
        kind: 'ok',
        text: `FlashAttention-2 doğrulandı: ${parsed.longContext.seqLen.toLocaleString('tr-TR')} token (pencere W=${parsed.longContext.windowSize}) çalışma alanı %${parsed.longContext.workspaceSavingPct} / toplam %${parsed.longContext.memorySavedPct} bellek tasarrufu, denklem farkı ${parsed.equivalence.maxForwardDiff.toExponential(2)}.`,
      });
    } catch (err) {
      onNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Hata oluştu.' });
    } finally {
      setBusy(false);
    }
  };

  const handleInitMoe = async () => {
    setBusy(true);
    onNotice(null);
    try {
      const { data: st } = await fetchJsonSafe<MoeStatusSnapshot>('/api/transformer/moe/init', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ presetId: moePreset }),
      });
      setMoeStatus(st);
      const presetLabel =
        st.availablePresets.find((p) => p.id === (st.cfg?.presetId ?? moePreset))?.label ?? moePreset;
      onNotice({
        kind: 'ok',
        text: `${presetLabel} Float32Array ile belleğe alındı: ${st.totalParameters.toLocaleString('tr-TR')} toplam (${st.paramMultiplierVsFrontier256}×), ${st.contextMultiplierVsFrontier256}× bağlam (${st.weightMemoryMb} MB).`,
      });
    } catch (err) {
      onNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Hata oluştu.' });
    } finally {
      setBusy(false);
    }
  };

  const handleReleaseMoe = async () => {
    setBusy(true);
    onNotice(null);
    try {
      const { data } = await fetchJsonSafe<{ status: MoeStatusSnapshot }>('/api/transformer/moe/release', {
        method: 'POST',
      });
      setMoeStatus(data.status);
      onNotice({ kind: 'ok', text: 'Aktif Sparse MoE ağırlıkları bellekten serbest bırakıldı.' });
    } catch (err) {
      onNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Hata oluştu.' });
    } finally {
      setBusy(false);
    }
  };

  const handleTrainMoe = async () => {
    setBusy(true);
    onNotice(null);
    try {
      const { data: parsed } = await fetchJsonSafe<MoeTrainResponse>('/api/transformer/moe/train', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          presetId: moePreset,
          steps: moeSteps,
          lr: moeLr,
          useMuon,
          usePackedShards,
        }),
      });
      setMoeTrainRes(parsed);
      setMoeStatus(parsed.status);
      onNotice({
        kind: 'ok',
        text: `${parsed.stepsRun} Sparse MoE adımı (${parsed.optimizer}) tamamlandı — Kayıp: ${parsed.lossBefore.toFixed(4)} → ${parsed.lossAfter.toFixed(4)}.`,
      });
    } catch (err) {
      onNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Hata oluştu.' });
    } finally {
      setBusy(false);
    }
  };

  const handleVerifyMoeGrads = async () => {
    setBusy(true);
    onNotice(null);
    try {
      const { data } = await fetchJsonSafe<MoeGradCheckResponse>('/api/transformer/moe/verify-gradients', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ epsilon: 1e-5 }),
      });
      setMoeGradRes(data);
      onNotice({
        kind: data.maxAbsError < 1e-4 ? 'ok' : 'err',
        text: `Sparse MoE Float64 sonlu fark doğrulaması: maks |hata|=${data.maxAbsError.toExponential(2)} · kosinüs=${data.cosineSimilarity}.`,
      });
    } catch (err) {
      onNotice({ kind: 'err', text: err instanceof Error ? err.message : 'MoE gradyan doğrulaması başarısız.' });
    } finally {
      setBusy(false);
    }
  };

  const handleRunRingZero2 = async () => {
    setBusy(true);
    onNotice(null);
    try {
      const { data: parsed } = await fetchJsonSafe<RingZero2Response>('/api/transformer/train-ring-zero2', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          steps: ringSteps,
          lr: 0.002,
          numWorkers: ringWorkers,
          microBatchSize: 2,
          gradientCheckpointing: ringCkpt,
        }),
      });
      setRingRes(parsed);
      await onStatusUpdated();
      onNotice({
        kind: 'ok',
        text: `Ring All-Reduce + ZeRO-2 (${parsed.workersUsed} worker) tamamlandı — Optimizatör belleği %${parsed.optimizerMemorySavingPct} azaldı, darboğaz bant tasarrufu %${parsed.bottleneckBandwidthSavingPct}, kayıp: ${parsed.lossBefore.toFixed(4)} → ${parsed.lossAfter.toFixed(4)}.`,
      });
    } catch (err) {
      onNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Hata oluştu.' });
    } finally {
      setBusy(false);
    }
  };

  const handleClusterPlan = async () => {
    setBusy(true);
    onNotice(null);
    try {
      const { data } = await fetchJsonSafe<ClusterPlanResponse>('/api/transformer/cluster-plan', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          numGpus: clusterGpus,
          gpuVramGb: clusterVram,
          tp: clusterTp,
          pp: clusterPp,
          zeroStage: clusterZero,
          microBatchesPerStep: 16,
          targetParamsBillion: clusterParamsB,
          targetTokensBillion: clusterTokensB,
        }),
      });
      setClusterPlan(data);
    } catch (err) {
      onNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Hata oluştu.' });
    } finally {
      setBusy(false);
    }
  };

  const handleCurateCorpus = async () => {
    setBusy(true);
    onNotice(null);
    try {
      const { data: parsed } = await fetchJsonSafe<CurateCorpusResponse>('/api/transformer/curate-corpus', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          applyToActiveModel: applyCuratedToModel,
          targetMerges: 96,
          jaccardThreshold: 0.72,
        }),
      });
      setCurateRes(parsed);
      if (parsed.appliedToActiveModel) await onStatusUpdated();
      onNotice({
        kind: 'ok',
        text: `MinHash-LSH (${parsed.dedup.duplicatesRemoved} kopya temizlendi, ${parsed.dedup.uniqueCount} benzersiz örnek) & %${parsed.shardReport.paddingWastePct} padding atıklı ikili disk shard hazır.`,
      });
    } catch (err) {
      onNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Hata oluştu.' });
    } finally {
      setBusy(false);
    }
  };

  const handleTrainRewardModel = async () => {
    setBusy(true);
    onNotice(null);
    try {
      const { data: parsed } = await fetchJsonSafe<RewardTrainResponse>('/api/transformer/reward-train', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ steps: 12, lr: 0.08 }),
      });
      setBtRes(parsed);
      onNotice({
        kind: 'ok',
        text: `Bradley-Terry Ödül Modeli (${parsed.stepsRun} adım) güncellendi: Kayıp ${parsed.lossBefore.toFixed(4)} → ${parsed.lossAfter.toFixed(4)}, Doğruluk %${(parsed.pairAccuracyAfter * 100).toFixed(0)}.`,
      });
    } catch (err) {
      onNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Hata oluştu.' });
    } finally {
      setBusy(false);
    }
  };

  const handleRunGrpo = async () => {
    setBusy(true);
    onNotice(null);
    try {
      const { data: parsed } = await fetchJsonSafe<GrpoResponse>('/api/transformer/grpo', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          prompt: grpoPrompt,
          expectedHint: grpoHint.trim() || undefined,
          groupSize: grpoGroupSize,
          maxNewTokens: 8,
          betaKl: grpoBetaKl,
          clipEps: 0.2,
          lr: 0.004,
        }),
      });
      setGrpoRes(parsed);
      await onStatusUpdated();
      onNotice({
        kind: 'ok',
        text: `DeepSeek-R1 GRPO (${parsed.groupSize} aday, Schulman KL=${parsed.meanKlDiv.toFixed(4)}) tamamlandı — Ortalama ödül: ${parsed.meanRewardBefore.toFixed(4)} → ${parsed.meanRewardAfter.toFixed(4)}.`,
      });
    } catch (err) {
      onNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Hata oluştu.' });
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-4">
      {/* 1. FlashAttention-2 O(T) & 45x+ Sparse MoE (211.7M+ Param, 11.520 Bağlam) */}
      <div className="rounded-lg border border-[#E2E5EA] bg-white p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <div className="flex items-center gap-2 text-sm font-semibold text-[#111827]">
              <Layers className="h-4 w-4 text-[#1D4ED8]" />
              <span>1. FlashAttention-2 O(T) &amp; 45×+ Sparse SwiGLU-MoE (Adafactor Rank-1 + Muon)</span>
            </div>
            <p className="mt-0.5 text-xs text-[#64748B]">
              Float32Array ağırlık + Top-2 seyrek uzman gradyanı + 5 adımlı Newton-Schulz matris ortogonalizasyonuyla{' '}
              <b>211.7M+ parametre</b> ve <b>11.520 token (45×)</b> bağlam bellek taşmadan CPU’da çalışır.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={busy}
              onClick={() => void handleInitMoe()}
              className="inline-flex items-center gap-1.5 rounded-md bg-[#0F172A] px-3 py-1.5 text-xs font-semibold text-white hover:bg-[#1E293B] disabled:opacity-50"
            >
              <Cpu className="h-3.5 w-3.5" />
              <span>MoE Yükle ({moePreset === 'moe-205m-45x' ? '211.7M · 45×' : '64M'})</span>
            </button>
            <button
              type="button"
              disabled={busy}
              onClick={() => void handleTrainMoe()}
              className="inline-flex items-center gap-1.5 rounded-md bg-[#1D4ED8] px-3 py-1.5 text-xs font-semibold text-white hover:bg-[#1E40AF] disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5" />
              <span>MoE Eğit ({moeSteps})</span>
            </button>
            <button
              type="button"
              disabled={busy}
              onClick={() => void handleVerifyMoeGrads()}
              className="inline-flex items-center gap-1.5 rounded-md border border-[#15803D] bg-[#F0FDF4] px-3 py-1.5 text-xs font-semibold text-[#166534] hover:bg-[#DCFCE7] disabled:opacity-50"
            >
              <ShieldCheck className="h-3.5 w-3.5" />
              <span>MoE Gradyan Doğrula (Float64)</span>
            </button>
            {moeStatus?.initialized && (
              <button
                type="button"
                disabled={busy}
                onClick={() => void handleReleaseMoe()}
                className="inline-flex items-center gap-1 rounded-md border border-[#CBD5E1] bg-white px-2.5 py-1.5 text-xs font-medium text-[#475569] hover:bg-[#F8FAFC] disabled:opacity-50"
              >
                <Trash2 className="h-3.5 w-3.5" />
                <span>RAM Boşalt</span>
              </button>
            )}
          </div>
        </div>

        {/* Presets & Controls */}
        <div className="mt-3 grid grid-cols-2 gap-2.5 sm:grid-cols-6">
          <label className="col-span-2 text-[11px] font-medium text-[#475569]">
            <span className="mb-1 block">Sparse MoE Ölçek Profili</span>
            <select
              value={moePreset}
              onChange={(e) => setMoePreset(e.target.value as 'moe-64m' | 'moe-205m-45x')}
              className="w-full rounded border border-[#CBD5E1] bg-white px-2 py-1 text-xs"
            >
              <option value="moe-205m-45x">45× Ölçek: 384d · 12L · 38 Uzman (211.7M+ param, 11.520 ctx)</option>
              <option value="moe-64m">Orta Ölçek: 256d · 8L · 32 Uzman (64M param, 4.096 ctx)</option>
            </select>
          </label>
          <label className="text-[11px] font-medium text-[#475569]">
            <span className="mb-1 block">MoE Adım</span>
            <input
              type="number"
              min={1}
              max={12}
              value={moeSteps}
              onChange={(e) => setMoeSteps(Math.max(1, Math.min(12, Number(e.target.value) || 2)))}
              className="w-full rounded border border-[#CBD5E1] px-2 py-1 font-mono text-xs tabular-nums"
            />
          </label>
          <label className="text-[11px] font-medium text-[#475569]">
            <span className="mb-1 block">WSD Tepe LR</span>
            <input
              type="number"
              step={0.001}
              min={0.0005}
              max={0.05}
              value={moeLr}
              onChange={(e) => setMoeLr(Math.max(0.0005, Math.min(0.05, Number(e.target.value) || 0.004)))}
              className="w-full rounded border border-[#CBD5E1] px-2 py-1 font-mono text-xs tabular-nums"
            />
          </label>
          <label className="flex items-center gap-1.5 pt-4 text-xs text-[#334155]">
            <input type="checkbox" checked={useMuon} onChange={(e) => setUseMuon(e.target.checked)} />
            <span>Muon (Newton-Schulz)</span>
          </label>
          <label className="flex items-center gap-1.5 pt-4 text-xs text-[#334155]">
            <input type="checkbox" checked={usePackedShards} onChange={(e) => setUsePackedShards(e.target.checked)} />
            <span>Disk Packed Shards</span>
          </label>
        </div>

        {/* Active MoE Status Row */}
        {moeStatus && (
          <div className="mt-3 space-y-2 rounded-md border border-[#E2E5EA] bg-[#FAFBFD] p-3 font-mono text-[11px] tabular-nums">
            <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-5">
              <div>
                <div className="text-[10px] text-[#64748B]">Toplam / Aktif Param</div>
                <div className="font-bold text-[#111827]">
                  {moeStatus.initialized
                    ? `${(moeStatus.totalParameters / 1e6).toFixed(2)}M / ${(moeStatus.activeParametersPerToken / 1e6).toFixed(2)}M`
                    : 'Belleğe Yüklenmedi'}
                </div>
              </div>
              <div>
                <div className="text-[10px] text-[#64748B]">Kapasite &amp; Aktif %</div>
                <div className="font-bold text-[#15803D]">
                  {moeStatus.initialized
                    ? `${moeStatus.paramMultiplierVsFrontier256}× · %${moeStatus.sparsityActiveRatioPct} (${moeStatus.parameterCountExactMatch ? 'Tam Eşit ✓' : 'Tahmini'})`
                    : `V=${moeStatus.vocabSize}`}
                </div>
              </div>
              <div>
                <div className="text-[10px] text-[#64748B]">Ağırlık / Adafactor State</div>
                <div className="font-bold text-[#1D4ED8]">
                  {moeStatus.initialized ? `${moeStatus.weightMemoryMb} MB / ${moeStatus.optimizerMemoryMb} MB` : '0 MB'}
                </div>
              </div>
              <div>
                <div className="text-[10px] text-[#64748B]">Son Kayıp / Aux / Entropi</div>
                <div className="font-bold text-[#111827]">
                  {moeStatus.lastLoss !== null ? `${moeStatus.lastLoss.toFixed(4)} / ${moeStatus.lastAuxLoss} / ${moeStatus.lastRouterEntropy}` : '—'}
                </div>
              </div>
              <div>
                <div className="text-[10px] text-[#64748B]">Süreç RSS Belleği</div>
                <div className="font-bold text-[#475569]">{moeStatus.processRssMb} MB</div>
              </div>
            </div>
            {moeStatus.breakdown && (
              <div className="flex flex-wrap gap-3 border-t border-[#E2E5EA] pt-1.5 text-[10px] text-[#475569]">
                <span>Emb+Head: {(moeStatus.breakdown.embeddingAndHead / 1e6).toFixed(2)}M</span>
                <span>Attn(GQA): {(moeStatus.breakdown.attention / 1e6).toFixed(2)}M</span>
                <span>Shared: {(moeStatus.breakdown.sharedExperts / 1e6).toFixed(2)}M</span>
                <span>Routed Toplam: {(moeStatus.breakdown.routedExpertsTotal / 1e6).toFixed(2)}M</span>
                <span>Routed Aktif/tok: {(moeStatus.breakdown.routedExpertsActivePerToken / 1e6).toFixed(2)}M</span>
              </div>
            )}
          </div>
        )}

        {/* FlashAttention-2 O(T) 11.520 Token Kernel Check */}
        <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-md border border-[#E2E5EA] bg-[#FAFBFD] p-3">
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <ShieldCheck className="h-4 w-4 text-[#15803D]" />
            <span className="font-semibold text-[#111827]">FlashAttention-2 Online-Softmax Doğrulama (O(T) Bellek):</span>
            <input
              type="number"
              min={256}
              max={11520}
              step={256}
              value={flashSeqLen}
              onChange={(e) => setFlashSeqLen(Math.max(256, Math.min(11520, Number(e.target.value) || 11520)))}
              className="w-24 rounded border border-[#CBD5E1] bg-white px-2 py-0.5 font-mono text-xs tabular-nums"
            />
            <span className="text-[11px] text-[#64748B]">token ({(flashSeqLen / 256).toFixed(1)}× bağlam)</span>
          </div>
          <button
            type="button"
            disabled={busy}
            onClick={() => void runFlashVerify()}
            className="rounded-md border border-[#15803D] bg-[#F0FDF4] px-3 py-1.5 text-xs font-semibold text-[#166534] hover:bg-[#DCFCE7] disabled:opacity-50"
          >
            FlashAttention-2 O(T) Doğrula &amp; Ölç
          </button>
        </div>

        {flashRes && (
          <div className="mt-2 grid grid-cols-2 gap-2 rounded-md border border-[#BBF7D0] bg-[#F0FDF4] p-2.5 font-mono text-[11px] tabular-nums sm:grid-cols-4">
            <div>
              Forward / dQ / dK / dV Fark:{' '}
              <b className="text-[#166534]">
                {Math.max(
                  flashRes.equivalence.maxForwardDiff,
                  flashRes.equivalence.maxDqDiff,
                  flashRes.equivalence.maxDkDiff,
                  flashRes.equivalence.maxDvDiff
                ).toExponential(2)}
              </b>
            </div>
            <div>
              Uzun Bağlam (W={flashRes.longContext.windowSize}):{' '}
              <b>{flashRes.longContext.seqLen.toLocaleString('tr-TR')}</b> ({flashRes.longContext.contextMultiplierVs256}×)
            </div>
            <div>
              Çalışma Alanı: <b>{formatBytes(flashRes.longContext.flashWorkspaceBytes)}</b> vs{' '}
              {formatBytes(flashRes.longContext.denseMatrixBytes)} (Çıktı O: {formatBytes(flashRes.longContext.outputBytes)})
            </div>
            <div>
              Çalışma Alanı / Toplam Kazanç:{' '}
              <b className="text-[#15803D]">
                %{flashRes.longContext.workspaceSavingPct} / %{flashRes.longContext.memorySavedPct}
              </b>{' '}
              ({flashRes.longContext.durationMs} ms)
            </div>
          </div>
        )}

        {moeGradRes && (
          <div className="mt-2 rounded-md border border-[#BBF7D0] bg-[#FAFBFD] p-2.5">
            <div className="mb-1.5 font-mono text-[11px] font-semibold text-[#111827]">
              Sparse MoE + FlashAttention-2 + Switch Aux + Router Merkezi Sonlu Fark Doğrulaması (Float64) — Maks |Hata|:{' '}
              <span className="text-[#15803D]">{moeGradRes.maxAbsError.toExponential(2)}</span> · Maks Bağıl:{' '}
              <span className="text-[#1D4ED8]">{moeGradRes.maxRelError.toExponential(2)}</span> · Kosinüs:{' '}
              <span className="text-[#15803D]">{moeGradRes.cosineSimilarity}</span>
            </div>
            <div className="max-h-40 overflow-y-auto rounded border border-[#E2E5EA] bg-white">
              <table className="w-full text-left font-mono text-[10px] tabular-nums">
                <thead className="sticky top-0 bg-[#F8FAFC] text-[#64748B]">
                  <tr>
                    <th className="px-2 py-1">Ağırlık</th>
                    <th className="px-2 py-1 text-right">Analitik</th>
                    <th className="px-2 py-1 text-right">Sayısal</th>
                    <th className="px-2 py-1 text-right">|Hata|</th>
                    <th className="px-2 py-1 text-right">Bağıl</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#E2E5EA]">
                  {moeGradRes.checks.map((c) => (
                    <tr key={c.name}>
                      <td className="px-2 py-1 text-[#111827]">{c.name}</td>
                      <td className="px-2 py-1 text-right">{c.analytical.toFixed(8)}</td>
                      <td className="px-2 py-1 text-right">{c.numerical.toFixed(8)}</td>
                      <td className="px-2 py-1 text-right text-[#15803D]">{c.absError.toExponential(2)}</td>
                      <td className="px-2 py-1 text-right text-[#1D4ED8]">{c.relError.toExponential(2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {moeTrainRes && (
          <div className="mt-2 grid grid-cols-2 gap-2 rounded-md border border-[#BFDBFE] bg-[#EFF6FF] p-2.5 font-mono text-[11px] tabular-nums sm:grid-cols-4">
            <div>
              Kayıp: <b>{moeTrainRes.lossBefore.toFixed(4)} → {moeTrainRes.lossAfter.toFixed(4)}</b>
            </div>
            <div>
              Muon Ortho Hata: <b>{moeTrainRes.orthoErrorLast !== null ? moeTrainRes.orthoErrorLast.toExponential(2) : 'kapalı'}</b>
            </div>
            <div>
              Hız: <b>{moeTrainRes.tokensPerSec} tok/s</b> ({moeTrainRes.durationMs} ms)
            </div>
            <div>
              Chinchilla (6ND): <b>{(moeTrainRes.chinchilla.chinchillaOptimalTokens / 1e9).toFixed(2)}B</b> optimal token
            </div>
          </div>
        )}
      </div>

      {/* 2. Ring All-Reduce + ZeRO-Stage-2 & 3D Küme Planlayıcı */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="space-y-3 rounded-lg border border-[#E2E5EA] bg-white p-4">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-sm font-semibold text-[#111827]">
              <Server className="h-4 w-4 text-[#1D4ED8]" />
              <span>2a. Gerçek Ring All-Reduce + ZeRO-Stage-2</span>
            </div>
            <button
              type="button"
              disabled={busy}
              onClick={() => void handleRunRingZero2()}
              className="inline-flex items-center gap-1 rounded-md bg-[#0F172A] px-3 py-1.5 text-xs font-semibold text-white hover:bg-[#1E293B] disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5" />
              <span>Ring + ZeRO-2 Çalıştır</span>
            </button>
          </div>
          <p className="text-xs text-[#64748B]">
            Node.js <code>worker_threads</code> doğrudan <code>MessageChannel</code> halkası üzerinde <code>W−1</code> Scatter-Reduce + parçalı AdamW (her işçide yalnız <code>1/W</code> durum) + <code>W−1</code> All-Gather uygular.
          </p>
          <div className="grid grid-cols-3 gap-2">
            <label className="text-[11px] font-medium text-[#475569]">
              <span className="mb-1 block">Adım</span>
              <input
                type="number"
                min={1}
                max={16}
                value={ringSteps}
                onChange={(e) => setRingSteps(Math.max(1, Math.min(16, Number(e.target.value) || 3)))}
                className="w-full rounded border border-[#CBD5E1] px-2 py-1 font-mono text-xs tabular-nums"
              />
            </label>
            <label className="text-[11px] font-medium text-[#475569]">
              <span className="mb-1 block">İşçi (W=2..4)</span>
              <input
                type="number"
                min={2}
                max={4}
                value={ringWorkers}
                onChange={(e) => setRingWorkers(Math.max(2, Math.min(4, Number(e.target.value) || 2)))}
                className="w-full rounded border border-[#CBD5E1] px-2 py-1 font-mono text-xs tabular-nums"
              />
            </label>
            <label className="flex items-center gap-1.5 pt-4 text-xs text-[#334155]">
              <input type="checkbox" checked={ringCkpt} onChange={(e) => setRingCkpt(e.target.checked)} />
              <span>Ckpt</span>
            </label>
          </div>

          {ringRes && (
            <div className="space-y-1 rounded-md border border-[#E2E5EA] bg-[#FAFBFD] p-3 font-mono text-[11px] tabular-nums">
              <div>
                Kayıp: <b>{ringRes.lossBefore.toFixed(4)} → {ringRes.lossAfter.toFixed(4)}</b> ({ringRes.workersUsed} işçi, {ringRes.ringRoundsPerStep} halka turu/adım)
              </div>
              <div>
                ZeRO-2 Optimizatör / İşçi: <b className="text-[#15803D]">{formatBytes(ringRes.zero2OptimizerBytesPerWorker)}</b> vs Tam AdamW{' '}
                {formatBytes(ringRes.fullAdamOptimizerBytes)} (<b>%{ringRes.optimizerMemorySavingPct} tasarruf</b>)
              </div>
              <div>
                İşçi Başına Ring: <b>{formatBytes(ringRes.ringBytesPerWorker)}</b> vs Param-Sunucu Kökü{' '}
                {formatBytes(ringRes.paramServerRootBottleneckBytes)} (<b>%{ringRes.bottleneckBandwidthSavingPct} darboğaz tasarrufu</b>)
              </div>
              <div>
                Küme Toplamı: <b>{formatBytes(ringRes.ringBytesSentTotal)}</b> vs All-to-All{' '}
                {formatBytes(ringRes.naiveAllToAllTotalBytes)} (%{ringRes.totalClusterSavingVsAllToAllPct} · {ringRes.ringCommMs} ms)
              </div>
            </div>
          )}
        </div>

        {/* 2b. Dış GPU Kümesi 3D Paralellik Roofline & PyTorch FSDP2 Üreticisi */}
        <div className="space-y-3 rounded-lg border border-[#E2E5EA] bg-white p-4">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-sm font-semibold text-[#111827]">
              <Activity className="h-4 w-4 text-[#D97706]" />
              <span>2b. Dış GPU Kümesi (3D TP/PP/DP &amp; PyTorch FSDP2)</span>
            </div>
            <button
              type="button"
              disabled={busy}
              onClick={() => void handleClusterPlan()}
              className="rounded-md bg-[#D97706] px-3 py-1.5 text-xs font-semibold text-white hover:bg-[#B45309] disabled:opacity-50"
            >
              Küme Analizi + Betik Üret
            </button>
          </div>
          <div className="grid grid-cols-3 gap-2 sm:grid-cols-6">
            <label className="text-[11px] font-medium text-[#475569]">
              <span className="mb-1 block">GPU</span>
              <input
                type="number"
                min={1}
                max={4096}
                value={clusterGpus}
                onChange={(e) => setClusterGpus(Math.max(1, Number(e.target.value) || 64))}
                className="w-full rounded border border-[#CBD5E1] px-1.5 py-1 font-mono text-xs tabular-nums"
              />
            </label>
            <label className="text-[11px] font-medium text-[#475569]">
              <span className="mb-1 block">VRAM(GB)</span>
              <input
                type="number"
                min={16}
                max={192}
                value={clusterVram}
                onChange={(e) => setClusterVram(Math.max(16, Number(e.target.value) || 80))}
                className="w-full rounded border border-[#CBD5E1] px-1.5 py-1 font-mono text-xs tabular-nums"
              />
            </label>
            <label className="text-[11px] font-medium text-[#475569]">
              <span className="mb-1 block">TP</span>
              <input
                type="number"
                min={1}
                max={8}
                value={clusterTp}
                onChange={(e) => setClusterTp(Math.max(1, Math.min(8, Number(e.target.value) || 4)))}
                className="w-full rounded border border-[#CBD5E1] px-1.5 py-1 font-mono text-xs tabular-nums"
              />
            </label>
            <label className="text-[11px] font-medium text-[#475569]">
              <span className="mb-1 block">PP</span>
              <input
                type="number"
                min={1}
                max={16}
                value={clusterPp}
                onChange={(e) => setClusterPp(Math.max(1, Math.min(16, Number(e.target.value) || 2)))}
                className="w-full rounded border border-[#CBD5E1] px-1.5 py-1 font-mono text-xs tabular-nums"
              />
            </label>
            <label className="text-[11px] font-medium text-[#475569]">
              <span className="mb-1 block">ZeRO</span>
              <select
                value={clusterZero}
                onChange={(e) => setClusterZero(Number(e.target.value) as 1 | 2 | 3)}
                className="w-full rounded border border-[#CBD5E1] bg-white px-1 py-1 font-mono text-xs"
              >
                <option value={1}>Z1</option>
                <option value={2}>Z2</option>
                <option value={3}>Z3</option>
              </select>
            </label>
            <label className="text-[11px] font-medium text-[#475569]">
              <span className="mb-1 block">Param(B)/Tok(B)</span>
              <div className="flex gap-1">
                <input
                  type="number"
                  step={0.5}
                  min={0.1}
                  value={clusterParamsB}
                  onChange={(e) => setClusterParamsB(Math.max(0.1, Number(e.target.value) || 7))}
                  className="w-1/2 rounded border border-[#CBD5E1] px-1 py-1 font-mono text-xs tabular-nums"
                />
                <input
                  type="number"
                  min={1}
                  value={clusterTokensB}
                  onChange={(e) => setClusterTokensB(Math.max(1, Number(e.target.value) || 140))}
                  className="w-1/2 rounded border border-[#CBD5E1] px-1 py-1 font-mono text-xs tabular-nums"
                />
              </div>
            </label>
          </div>

          {clusterPlan && (
            <div className="space-y-2">
              <div className="rounded border border-[#FDE68A] bg-[#FFFBEB] px-2.5 py-1.5 text-[11px] text-[#92400E]">
                {clusterPlan.honestLocalNote}
              </div>
              <div className="grid grid-cols-2 gap-2 rounded-md border border-[#E2E5EA] bg-[#FAFBFD] p-2.5 font-mono text-[11px] tabular-nums sm:grid-cols-3">
                <div>
                  GPU Bellek: <b className={clusterPlan.analytics.fitsInVram ? 'text-[#15803D]' : 'text-[#991B1B]'}>{clusterPlan.analytics.memoryPerGpuGb} GB</b>
                </div>
                <div>
                  Kullanılan GPU: <b>{clusterPlan.clusterSpec.usedGpus}/{clusterPlan.clusterSpec.numGpus}</b> (DP={clusterPlan.clusterSpec.dpSize})
                </div>
                <div>
                  H100 Gün / TFLOP: <b>{clusterPlan.analytics.estimatedH100DaysForTargetTokens}g</b> ({clusterPlan.analytics.achievedTflopsPerGpu})
                </div>
                <div>
                  W / G / Opt (GB): <b>{clusterPlan.analytics.weightMemoryGb} / {clusterPlan.analytics.gradMemoryGb} / {clusterPlan.analytics.optimizerMemoryGb}</b>
                </div>
                <div>
                  Aktivasyon (GB): <b>{clusterPlan.analytics.activationMemoryGb} GB</b>
                </div>
                <div>
                  MFU / Bubble: <b>%{clusterPlan.analytics.effectiveMfuPct}</b> / {clusterPlan.analytics.pipelineBubbleFraction}
                </div>
              </div>
              <pre className="max-h-32 overflow-auto rounded border border-[#E2E5EA] bg-[#0F172A] p-2.5 font-mono text-[10px] text-[#E2E8F0]">
                {clusterPlan.pytorchFsdp2Script}
              </pre>
            </div>
          )}
        </div>
      </div>

      {/* 3. 7 Alanlı Çok-Boyutlu Külliyat + MinHash-LSH + İkili Disk Shard */}
      <div className="rounded-lg border border-[#E2E5EA] bg-white p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <div className="flex items-center gap-2 text-sm font-semibold text-[#111827]">
              <Database className="h-4 w-4 text-[#15803D]" />
              <span>3. 7 Alanlı Külliyat Kürasyonu, MinHash-LSH (k=4 Shingle) &amp; Sıfır-Padding İkili Disk Shard</span>
            </div>
            <p className="mt-0.5 text-xs text-[#64748B]">
              Türkçe bilgi, matematik/türev, kod, zincirleme akıl yürütme, çeviri, ChatML diyalog ve JSON alanlarını sentezler; MinHash-LSH ile yakın kopyaları eler ve <code>.bin</code> shardlara paketler.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-3">
            <label className="flex items-center gap-1.5 text-xs text-[#334155]">
              <input
                type="checkbox"
                checked={applyCuratedToModel}
                onChange={(e) => setApplyCuratedToModel(e.target.checked)}
              />
              <span>Aktif modele uygula</span>
            </label>
            <button
              type="button"
              disabled={busy}
              onClick={() => void handleCurateCorpus()}
              className="rounded-md bg-[#15803D] px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-[#166534] disabled:opacity-50"
            >
              Kürasyon + MinHash + Disk Shard
            </button>
          </div>
        </div>

        {curateRes && (
          <div className="mt-3 space-y-2">
            <div className="grid grid-cols-2 gap-2 rounded-md border border-[#E2E5EA] bg-[#FAFBFD] p-3 font-mono text-[11px] tabular-nums sm:grid-cols-4">
              <div>
                Girdi → Temiz: <b>{curateRes.dedup.inputCount} → {curateRes.dedup.uniqueCount}</b> ({curateRes.dedup.duplicatesRemoved} kopya elendi)
              </div>
              <div>
                Paketlenen Blok: <b>{curateRes.shardReport.totalSequencesPacked}</b> ({curateRes.shardReport.totalTokensPacked} token)
              </div>
              <div>
                Padding Atığı: <b className="text-[#15803D]">%{curateRes.shardReport.paddingWastePct}</b> ({curateRes.shardReport.shardFiles.length} .bin shard)
              </div>
              <div>
                Chinchilla Hedefi: <b>{(curateRes.chinchilla.chinchillaOptimalTokens / 1e6).toFixed(1)}M tok</b>
              </div>
            </div>
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-4">
              {Object.entries(curateRes.dedup.domainHistogram).map(([domain, count]) => (
                <div key={domain} className="rounded border border-[#E2E5EA] bg-[#FAFBFD] p-2 text-[11px]">
                  <div className="font-mono font-semibold text-[#111827]">
                    {domain} <span className="text-[#1D4ED8]">({count})</span>
                  </div>
                  <div className="mt-1 truncate text-[#475569]">{curateRes.samplePerDomain[domain]?.[0] ?? ''}</div>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* 4. Bradley-Terry Ödül Modeli + DeepSeek-R1 GRPO Hizalama */}
      <div className="rounded-lg border border-[#E2E5EA] bg-white p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <div className="flex items-center gap-2 text-sm font-semibold text-[#111827]">
              <Sparkles className="h-4 w-4 text-[#7C3AED]" />
              <span>4. Bradley-Terry Ödül Modeli &amp; DeepSeek-R1 Tarzı GRPO Hizalama (Schulman Unbiased KL)</span>
            </div>
            <p className="mt-0.5 text-xs text-[#64748B]">
              Grup içi G adet aday yanıt üretir, doğrulanabilir + BT ödülüyle grup avantajını{' '}
              <code>Âᵢ = (rᵢ − μ)/σ</code> hesaplar ve kırpılmış GRPO + Schulman KL geri yayılımıyla politikayı günceller.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={busy}
              onClick={() => void handleTrainRewardModel()}
              className="rounded-md border border-[#7C3AED] bg-[#F5F3FF] px-3 py-1.5 text-xs font-semibold text-[#6D28D9] hover:bg-[#EDE9FE] disabled:opacity-50"
            >
              Bradley-Terry Ödül Modelini Eğit
            </button>
            <button
              type="button"
              disabled={busy}
              onClick={() => void handleRunGrpo()}
              className="rounded-md bg-[#7C3AED] px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-[#6D28D9] disabled:opacity-50"
            >
              GRPO Adımı Çalıştır (G={grpoGroupSize})
            </button>
          </div>
        </div>

        <div className="mt-3 grid grid-cols-1 gap-2.5 sm:grid-cols-4">
          <label className="text-[11px] font-medium text-[#475569]">
            <span className="mb-1 block">GRPO İstem</span>
            <input
              type="text"
              value={grpoPrompt}
              onChange={(e) => setGrpoPrompt(e.target.value)}
              className="w-full rounded border border-[#CBD5E1] px-2 py-1 text-xs"
            />
          </label>
          <label className="text-[11px] font-medium text-[#475569]">
            <span className="mb-1 block">Doğrulanabilir İpucu (Hint)</span>
            <input
              type="text"
              value={grpoHint}
              onChange={(e) => setGrpoHint(e.target.value)}
              className="w-full rounded border border-[#CBD5E1] px-2 py-1 text-xs"
            />
          </label>
          <label className="text-[11px] font-medium text-[#475569]">
            <span className="mb-1 block">Grup Boyutu (4–8)</span>
            <input
              type="number"
              min={4}
              max={8}
              value={grpoGroupSize}
              onChange={(e) => setGrpoGroupSize(Math.max(4, Math.min(8, Number(e.target.value) || 4)))}
              className="w-full rounded border border-[#CBD5E1] px-2 py-1 font-mono text-xs tabular-nums"
            />
          </label>
          <label className="text-[11px] font-medium text-[#475569]">
            <span className="mb-1 block">KL Katsayısı (β)</span>
            <input
              type="number"
              step={0.02}
              min={0.01}
              max={1}
              value={grpoBetaKl}
              onChange={(e) => setGrpoBetaKl(Math.max(0.01, Math.min(1, Number(e.target.value) || 0.08)))}
              className="w-full rounded border border-[#CBD5E1] px-2 py-1 font-mono text-xs tabular-nums"
            />
          </label>
        </div>

        {btRes && (
          <div className="mt-2 rounded border border-[#DDD6FE] bg-[#F5F3FF] px-3 py-2 font-mono text-[11px] tabular-nums text-[#5B21B6]">
            Bradley-Terry RM: Kayıp <b>{btRes.lossBefore.toFixed(4)} → {btRes.lossAfter.toFixed(4)}</b> · Margin{' '}
            <b>{btRes.marginBefore.toFixed(4)} → {btRes.marginAfter.toFixed(4)}</b> · Doğruluk{' '}
            <b>%{(btRes.pairAccuracyAfter * 100).toFixed(0)}</b> ({btRes.pairsUsed} çift)
          </div>
        )}

        {grpoRes && (
          <div className="mt-3 space-y-2">
            <div className="grid grid-cols-2 gap-2 rounded-md border border-[#E2E5EA] bg-[#FAFBFD] p-2.5 font-mono text-[11px] tabular-nums sm:grid-cols-4">
              <div>
                Ortalama Ödül: <b>{grpoRes.meanRewardBefore.toFixed(4)} → {grpoRes.meanRewardAfter.toFixed(4)}</b>
              </div>
              <div>
                Ortalama Schulman KL: <b>{grpoRes.meanKlDiv.toFixed(5)}</b>
              </div>
              <div>
                Gradyan Normu: <b>{grpoRes.gradNorm.toFixed(4)}</b>
              </div>
              <div>
                Süre: <b>{grpoRes.durationMs} ms</b>
              </div>
            </div>
            <div className="overflow-x-auto rounded border border-[#E2E5EA]">
              <table className="w-full text-left font-mono text-[11px] tabular-nums">
                <thead className="bg-[#F8FAFC] text-[#64748B]">
                  <tr>
                    <th className="px-2 py-1">Aday</th>
                    <th className="px-2 py-1">Üretilen Metin</th>
                    <th className="px-2 py-1 text-right">Doğrulama</th>
                    <th className="px-2 py-1 text-right">BT Puan</th>
                    <th className="px-2 py-1 text-right">Toplam Ödül</th>
                    <th className="px-2 py-1 text-right">Avantaj (Âᵢ)</th>
                    <th className="px-2 py-1 text-right">KL</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#E2E5EA]">
                  {grpoRes.candidates.map((c) => (
                    <tr key={c.candidateIndex}>
                      <td className="px-2 py-1 text-[#475569]">#{c.candidateIndex + 1}</td>
                      <td className="max-w-[240px] truncate px-2 py-1 text-[#111827]">{JSON.stringify(c.generatedText)}</td>
                      <td className="px-2 py-1 text-right">{c.verifiableScore.toFixed(3)}</td>
                      <td className="px-2 py-1 text-right">{c.btScore.toFixed(3)}</td>
                      <td className="px-2 py-1 text-right font-semibold">{c.totalReward.toFixed(4)}</td>
                      <td className={`px-2 py-1 text-right font-semibold ${c.advantage >= 0 ? 'text-[#15803D]' : 'text-[#991B1B]'}`}>
                        {c.advantage >= 0 ? '+' : ''}{c.advantage.toFixed(3)}
                      </td>
                      <td className="px-2 py-1 text-right text-[#64748B]">{c.meanKl.toFixed(4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
