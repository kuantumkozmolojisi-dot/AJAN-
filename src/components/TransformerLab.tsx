import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Activity,
  CheckCircle2,
  Cpu,
  Layers,
  Play,
  RotateCcw,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import { TransformerMicroLab } from './TransformerMicroLab';
import { TransformerReference } from './TransformerReference';

type LabTab = 'train' | 'inspect' | 'posttrain' | 'micro' | 'guide';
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
  perplexity: number;
  gradNorm: number;
  lr: number;
  tokensProcessed: number;
  createdAt: string;
}

interface TransformerStatus {
  apiDependency: 'none';
  architecture: string;
  config: {
    dModel: number;
    nHeads: number;
    headDim: number;
    nLayers: number;
    dFF: number;
    maxSeqLen: number;
    normEps: number;
    ropeBase: number;
  };
  vocabSize: number;
  totalParameters: number;
  step: number;
  totalTokensTrained: number;
  currentLoss: number;
  currentPerplexity: number;
  lastGradNorm: number;
  lastOptimizer: OptimizerKind;
  lastLr: number;
  corpusSentences: string[];
  bpeMerges: BpeMergeRule[];
  sftExamples: Array<{ id: number; prompt: string; response: string; createdAt: string }>;
  preferenceExamples: Array<{ id: number; prompt: string; chosen: string; rejected: string; createdAt: string }>;
  history: HistoryPoint[];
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

interface GradCheckResult {
  checks: Array<{ name: string; analytical: number; numerical: number; absError: number }>;
  maxAbsError: number;
}

interface GenerateResult {
  prompt: string;
  generatedText: string;
  fullText: string;
  trace: Array<{
    pos: number;
    chosenToken: string;
    chosenId: number;
    chosenProb: number;
    topCandidates: Array<{ token: string; tokenId: number; logit: number; prob: number }>;
  }>;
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
  const height = 210;
  const padL = 48;
  const padR = 16;
  const padT = 16;
  const padB = 28;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;

  const { pathD, maxLoss, minLoss } = useMemo(() => {
    if (history.length === 0) return { pathD: '', maxLoss: 5, minLoss: 0 };
    const vals = history.map((h) => h.loss);
    const maxL = Math.max(0.5, ...vals);
    const minL = Math.max(0, Math.min(...vals) * 0.9);
    const span = Math.max(0.1, maxL - minL);
    const xStep = history.length > 1 ? innerW / (history.length - 1) : 0;
    const pts = history.map((h, i) => {
      const x = history.length > 1 ? padL + i * xStep : padL + innerW / 2;
      const y = padT + innerH * (1 - (h.loss - minL) / span);
      return `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
    });
    return { pathD: pts.join(' '), maxLoss: maxL, minLoss: minL };
  }, [history, innerW, innerH]);

  if (history.length === 0) {
    return (
      <div className="flex h-[210px] items-center justify-center rounded-md border border-[#E2E5EA] bg-[#FAFBFD] text-xs text-[#64748B]">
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
        aria-label="Cross-Entropy Kayıp Eğrisi"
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
        {history.length > 1 && <path d={pathD} fill="none" stroke="#1D4ED8" strokeWidth="2.2" />}
        {history.map((h, i) => {
          const span = Math.max(0.1, maxLoss - minLoss);
          const xStep = history.length > 1 ? innerW / (history.length - 1) : 0;
          const x = history.length > 1 ? padL + i * xStep : padL + innerW / 2;
          const y = padT + innerH * (1 - (h.loss - minLoss) / span);
          const color = h.stage === 'sft' ? '#15803D' : h.stage === 'dpo' ? '#D97706' : '#1D4ED8';
          return <circle key={`${h.step}-${i}`} cx={x} cy={y} r="3" fill={color} />;
        })}
      </svg>
      <div className="mt-1.5 flex flex-wrap gap-4 text-[11px] text-[#475569]">
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-2 w-2 rounded-full bg-[#1D4ED8]" /> Pretrain (Cross-Entropy)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-2 w-2 rounded-full bg-[#15803D]" /> SFT (Yanıt Maskeli)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-2 w-2 rounded-full bg-[#D97706]" /> DPO (Tercih Kaybı)
        </span>
      </div>
    </div>
  );
}

export function TransformerLab() {
  const [tab, setTab] = useState<LabTab>('train');
  const [status, setStatus] = useState<TransformerStatus | null>(null);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<{ kind: 'ok' | 'err'; text: string } | null>(null);

  // Eğitim ayarları
  const [steps, setSteps] = useState(20);
  const [lr, setLr] = useState(0.025);
  const [optimizer, setOptimizer] = useState<OptimizerKind>('adamw');
  const [weightDecay, setWeightDecay] = useState(0.01);
  const [batchSize, setBatchSize] = useState(4);
  const [corpusDraft, setCorpusDraft] = useState('');

  // Üretim
  const [genPrompt, setGenPrompt] = useState("Türkiye'nin başkenti");
  const [genMaxTokens, setGenMaxTokens] = useState(12);
  const [genTemp, setGenTemp] = useState(0.25);
  const [genTopK, setGenTopK] = useState(4);
  const [genResult, setGenResult] = useState<GenerateResult | null>(null);

  // İnceleme & Gradyan doğrulama
  const [inspectText, setInspectText] = useState("Türkiye'nin başkenti Ankara'dır.");
  const [inspection, setInspection] = useState<InspectionReport | null>(null);
  const [gradCheck, setGradCheck] = useState<GradCheckResult | null>(null);

  // SFT & DPO
  const [sftPrompt, setSftPrompt] = useState("Türkiye'nin başkenti");
  const [sftResponse, setSftResponse] = useState(" Ankara'dır.");
  const [sftSteps, setSftSteps] = useState(10);
  const [dpoPrompt, setDpoPrompt] = useState("Türkiye'nin başkenti");
  const [dpoChosen, setDpoChosen] = useState(" Ankara'dır.");
  const [dpoRejected, setDpoRejected] = useState(" Paris'tir.");
  const [dpoBeta, setDpoBeta] = useState(0.5);
  const [lastDpo, setLastDpo] = useState<DpoResult | null>(null);

  const loadStatus = useCallback(async () => {
    try {
      const res = await fetch('/api/transformer/status');
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Transformer durumu alınamadı.');
      const st = data as TransformerStatus;
      setStatus(st);
      setCorpusDraft((prev) => (prev ? prev : st.corpusSentences.join('\n')));
    } catch (err) {
      setNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Bağlantı hatası.' });
    }
  }, []);

  const runInspect = useCallback(async (text?: string) => {
    const target = (text ?? inspectText).trim() || "Türkiye'nin başkenti Ankara'dır.";
    setBusy(true);
    try {
      const res = await fetch('/api/transformer/inspect', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: target, probeLr: lr }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'İnceleme başarısız.');
      setInspection(data as InspectionReport);
    } catch (err) {
      setNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Hata oluştu.' });
    } finally {
      setBusy(false);
    }
  }, [inspectText, lr]);

  useEffect(() => {
    void loadStatus();
    void runInspect("Türkiye'nin başkenti Ankara'dır.");
  }, [loadStatus]);

  const handleTrain = async () => {
    setBusy(true);
    setNotice(null);
    try {
      const res = await fetch('/api/transformer/train', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ steps, lr, optimizer, weightDecay, batchSize }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Eğitim başarısız.');
      setStatus(data.status as TransformerStatus);
      setNotice({
        kind: 'ok',
        text: `${data.stepsRun} ${optimizer.toUpperCase()} adımı tamamlandı: Kayıp ${data.lossBefore.toFixed(4)} → ${data.lossAfter.toFixed(4)} (Perplexity: ${data.perplexityAfter}).`,
      });
    } catch (err) {
      setNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Hata oluştu.' });
    } finally {
      setBusy(false);
    }
  };

  const handleRebuildCorpus = async () => {
    const lines = corpusDraft
      .split('\n')
      .map((l) => l.trim())
      .filter((l) => l.length >= 2);
    if (lines.length === 0) {
      setNotice({ kind: 'err', text: 'En az bir eğitim cümlesi girin.' });
      return;
    }
    setBusy(true);
    setNotice(null);
    try {
      const res = await fetch('/api/transformer/corpus', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ lines, targetMerges: 44 }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Külliyat güncellenemedi.');
      setStatus(data as TransformerStatus);
      setNotice({
        kind: 'ok',
        text: `BPE sözlüğü yeniden oluşturuldu (${data.vocabSize} token, ${data.totalParameters.toLocaleString('tr-TR')} parametre).`,
      });
      void runInspect(lines[0]);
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
      const res = await fetch('/api/transformer/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          prompt: genPrompt,
          maxNewTokens: genMaxTokens,
          temperature: genTemp,
          topK: genTopK,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Üretim başarısız.');
      setGenResult(data as GenerateResult);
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
      const res = await fetch('/api/transformer/verify-gradients', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ epsilon: 1e-5 }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Gradyan testi başarısız.');
      const gc = data as GradCheckResult;
      setGradCheck(gc);
      setNotice({
        kind: gc.maxAbsError < 1e-3 ? 'ok' : 'err',
        text: `Analitik vs sayısal gradyan kontrolü tamamlandı (maks mutlak hata: ${gc.maxAbsError.toExponential(2)}).`,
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
      const res = await fetch('/api/transformer/sft', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt: sftPrompt, response: sftResponse, steps: sftSteps, lr: 0.015 }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'SFT başarısız.');
      setStatus(data.status as TransformerStatus);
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
      const res = await fetch('/api/transformer/dpo', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          prompt: dpoPrompt,
          chosen: dpoChosen,
          rejected: dpoRejected,
          beta: dpoBeta,
          lr: 0.02,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'DPO başarısız.');
      const resDpo = data as DpoResult;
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

  const handleReset = async () => {
    setBusy(true);
    setNotice(null);
    try {
      const res = await fetch('/api/transformer/reset', { method: 'POST' });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Sıfırlama başarısız.');
      const st = data as TransformerStatus;
      setStatus(st);
      setCorpusDraft(st.corpusSentences.join('\n'));
      setGenResult(null);
      setLastDpo(null);
      setNotice({ kind: 'ok', text: 'Transformer sıfırdan başlangıç ağırlıklarıyla yeniden kuruldu.' });
      void runInspect("Türkiye'nin başkenti Ankara'dır.");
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
          <div className="text-[11px] font-medium text-[#64748B]">Mimari</div>
          <div className="mt-1 font-mono text-sm font-bold text-[#111827]">
            {status ? `${status.config.nLayers}L · ${status.config.nHeads}H · d=${status.config.dModel}` : '…'}
          </div>
          <div className="mt-0.5 text-[10px] text-[#64748B]">BPE + RoPE + Pre-LN</div>
        </div>
        <div className="rounded-lg border border-[#E2E5EA] bg-white p-3">
          <div className="text-[11px] font-medium text-[#64748B]">Parametre Sayısı</div>
          <div className="mt-1 font-mono text-lg font-bold tabular-nums text-[#111827]">
            {status ? status.totalParameters.toLocaleString('tr-TR') : '…'}
          </div>
          <div className="mt-0.5 text-[10px] text-[#64748B]">Sözlük: {status?.vocabSize ?? '…'} token</div>
        </div>
        <div className="rounded-lg border border-[#E2E5EA] bg-white p-3">
          <div className="text-[11px] font-medium text-[#64748B]">Eğitim Adımı</div>
          <div className="mt-1 font-mono text-lg font-bold tabular-nums text-[#1D4ED8]">
            {status?.step ?? 0}
          </div>
          <div className="mt-0.5 text-[10px] text-[#64748B]">{status?.totalTokensTrained ?? 0} token</div>
        </div>
        <div className="rounded-lg border border-[#E2E5EA] bg-white p-3">
          <div className="text-[11px] font-medium text-[#64748B]">Cross-Entropy Kaybı</div>
          <div className="mt-1 font-mono text-lg font-bold tabular-nums text-[#D97706]">
            {status ? status.currentLoss.toFixed(4) : '…'}
          </div>
          <div className="mt-0.5 text-[10px] text-[#64748B]">
            Opt: {status?.lastOptimizer.toUpperCase() ?? 'ADAMW'}
          </div>
        </div>
        <div className="rounded-lg border border-[#E2E5EA] bg-white p-3">
          <div className="text-[11px] font-medium text-[#64748B]">Perplexity (exp L)</div>
          <div className="mt-1 font-mono text-lg font-bold tabular-nums text-[#15803D]">
            {status ? status.currentPerplexity.toFixed(2) : '…'}
          </div>
          <div className="mt-0.5 text-[10px] text-[#64748B]">‖g‖: {status?.lastGradNorm.toFixed(3) ?? '0.000'}</div>
        </div>
        <div className="rounded-lg border border-[#E2E5EA] bg-white p-3">
          <div className="text-[11px] font-medium text-[#64748B]">Harici API</div>
          <div className="mt-1 font-mono text-sm font-bold text-[#15803D]">0 (Saf TS)</div>
          <div className="mt-0.5 text-[10px] text-[#64748B]">SQLite kalıcı</div>
        </div>
      </div>

      {/* Alt Sekmeler */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#E2E5EA]">
        <div className="flex flex-wrap items-center gap-1">
          {(
            [
              { id: 'train', label: 'Canlı Eğitim & Üretim' },
              { id: 'inspect', label: 'Adım Adım Matris İnceleme' },
              { id: 'posttrain', label: 'SFT & Tercih (RLHF/DPO)' },
              { id: 'micro', label: 'Sayısal Mikro Laboratuvar' },
              { id: 'guide', label: 'Tam Teknik Rehber (1–9)' },
            ] as Array<{ id: LabTab; label: string }>
          ).map((t) => (
            <button
              key={t.id}
              type="button"
              onClick={() => setTab(t.id)}
              className={`border-b-2 px-3 py-2 text-xs font-semibold transition-colors ${
                tab === t.id
                  ? 'border-[#1D4ED8] text-[#1D4ED8]'
                  : 'border-transparent text-[#475569] hover:text-[#111827]'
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
          className="mb-1 inline-flex items-center gap-1 rounded border border-[#CBD5E1] bg-white px-2.5 py-1 text-[11px] font-medium text-[#475569] hover:bg-[#F8FAFC] disabled:opacity-50"
        >
          <RotateCcw className="h-3 w-3" />
          <span>Modeli Sıfırla</span>
        </button>
      </div>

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
            <div className="rounded-lg border border-[#E2E5EA] bg-white p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2 text-sm font-semibold text-[#111827]">
                  <Activity className="h-4 w-4 text-[#1D4ED8]" />
                  <span>Gerçek Pretraining &amp; Kayıp Eğrisi</span>
                </div>
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => void handleTrain()}
                  className="inline-flex items-center gap-1.5 rounded-md bg-[#1D4ED8] px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-[#1E40AF] disabled:opacity-50"
                >
                  <Play className="h-3.5 w-3.5" />
                  <span>{busy ? 'Eğitiliyor…' : `${steps} Adım Eğit (${optimizer.toUpperCase()})`}</span>
                </button>
              </div>

              <div className="mt-3 grid grid-cols-2 gap-2.5 sm:grid-cols-5">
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
                  <span className="mb-1 block">Öğrenme Oranı (η)</span>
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
                  <span className="mb-1 block">Weight Decay (λ)</span>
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
                  <span className="mb-1 block">Mini-Batch</span>
                  <input
                    type="number"
                    min={1}
                    max={16}
                    value={batchSize}
                    onChange={(e) => setBatchSize(Math.max(1, Math.min(16, Number(e.target.value) || 1)))}
                    className="w-full rounded border border-[#CBD5E1] px-2 py-1 font-mono text-xs tabular-nums"
                  />
                </label>
              </div>

              <div className="mt-3">
                <LossCurveSvg history={status?.history ?? []} />
              </div>
            </div>

            {/* Autoregressive Çıkarım */}
            <div className="rounded-lg border border-[#E2E5EA] bg-white p-4">
              <div className="flex items-center gap-2 text-sm font-semibold text-[#111827]">
                <Sparkles className="h-4 w-4 text-[#1D4ED8]" />
                <span>Autoregressive Metin Üretimi (Inference)</span>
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
                    max={24}
                    value={genMaxTokens}
                    onChange={(e) => setGenMaxTokens(Math.max(1, Math.min(24, Number(e.target.value) || 1)))}
                    className="w-12 rounded border border-[#CBD5E1] px-1.5 py-1 font-mono text-xs tabular-nums"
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
                    max={20}
                    value={genTopK}
                    onChange={(e) => setGenTopK(Math.max(1, Math.min(20, Number(e.target.value) || 4)))}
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
                <div className="mt-3 space-y-3">
                  <div className="rounded-md border border-[#DBEAFE] bg-[#EFF6FF] p-3 text-sm text-[#1E3A8A]">
                    <span className="font-semibold">{genResult.prompt}</span>
                    <span className="bg-[#DBEAFE] px-0.5 font-mono text-[#1D4ED8]">
                      {genResult.generatedText}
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

          {/* Sağ Panel: Külliyat */}
          <div className="space-y-4">
            <div className="rounded-lg border border-[#E2E5EA] bg-white p-4">
              <h3 className="text-sm font-semibold text-[#111827]">Eğitim Külliyatı (BPE Kaynağı)</h3>
              <p className="mt-0.5 text-[11px] text-[#64748B]">
                Her satır bir eğitim cümlesidir. Değiştirdiğinizde BPE sözlüğü ve ağırlıklar sıfırdan kurulur.
              </p>
              <textarea
                rows={12}
                value={corpusDraft}
                onChange={(e) => setCorpusDraft(e.target.value)}
                className="mt-2.5 w-full rounded-md border border-[#CBD5E1] p-2.5 font-mono text-xs leading-relaxed focus:border-[#1D4ED8] focus:outline-none"
              />
              <button
                type="button"
                disabled={busy}
                onClick={() => void handleRebuildCorpus()}
                className="mt-2.5 w-full rounded-md border border-[#1D4ED8] bg-white px-3 py-1.5 text-xs font-semibold text-[#1D4ED8] hover:bg-[#EFF6FF] disabled:opacity-50"
              >
                Külliyatı Kaydet &amp; BPE Sözlüğünü Yeniden Kur
              </button>
            </div>

            <div className="rounded-lg border border-[#E2E5EA] bg-white p-4">
              <h3 className="text-sm font-semibold text-[#111827]">Öğrenilen İlk BPE Kuralları</h3>
              <div className="mt-2 max-h-48 overflow-y-auto rounded border border-[#E2E5EA]">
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
                <div className="mb-2 flex items-center gap-2 text-xs font-semibold text-[#111827]">
                  <CheckCircle2 className="h-4 w-4 text-[#15803D]" />
                  <span>
                    Merkezi Sonlu Fark Doğrulaması (ε = 1e-5) — Maks Mutlak Hata:{' '}
                    <code className="text-[#15803D]">{gradCheck.maxAbsError.toExponential(3)}</code>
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
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#E2E5EA]">
                      {gradCheck.checks.map((c) => (
                        <tr key={c.name}>
                          <td className="py-1 text-[#111827]">{c.name}</td>
                          <td className="py-1 text-right">{c.analytical.toFixed(8)}</td>
                          <td className="py-1 text-right">{c.numerical.toFixed(8)}</td>
                          <td className="py-1 text-right text-[#15803D]">{c.absError.toExponential(2)}</td>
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
                    Adım 4a: RoPE (cos/sin) ve Pre-LayerNorm İstatistikleri
                  </h4>
                  <div className="max-h-56 overflow-y-auto rounded border border-[#E2E5EA]">
                    <table className="w-full text-left font-mono text-[10px] tabular-nums">
                      <thead className="sticky top-0 bg-[#F8FAFC] text-[#64748B]">
                        <tr>
                          <th className="px-2 py-1">Pos</th>
                          <th className="px-2 py-1">cos(mθ)</th>
                          <th className="px-2 py-1">sin(mθ)</th>
                          <th className="px-2 py-1">LN μ</th>
                          <th className="px-2 py-1">LN σ²</th>
                          <th className="px-2 py-1">‖x_in‖→‖x_out‖</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#E2E5EA]">
                        {inspection.layer0.ln1Stats.map((ln, idx) => {
                          const rp = inspection.ropePreview[idx];
                          const rn = inspection.layer0.residualNorms[idx];
                          return (
                            <tr key={ln.pos}>
                              <td className="px-2 py-1 text-[#111827]">{ln.pos}:{ln.token}</td>
                              <td className="px-2 py-1">{rp?.cos.toFixed(3) ?? '-'}</td>
                              <td className="px-2 py-1">{rp?.sin.toFixed(3) ?? '-'}</td>
                              <td className="px-2 py-1">{ln.mean.toFixed(3)}</td>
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
                  Adım 4b: Layer 0, Head 0 — Causal Multi-Head Attention Ağırlıkları Softmax(QKᵀ/√dₖ)
                </h4>
                <p className="mb-2.5 text-[11px] text-[#64748B]">
                  Üst üçgendeki tüm hücreler Causal Mask nedeniyle kesin olarak 0.000’dır (gelecek token sızıntısı yok).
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

      {/* 4. Sayısal Mikro Laboratuvar */}
      {tab === 'micro' && <TransformerMicroLab />}

      {/* 5. Tam Teknik Rehber (1–9) */}
      {tab === 'guide' && <TransformerReference />}
    </div>
  );
}
