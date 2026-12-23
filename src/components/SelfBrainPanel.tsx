import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  Brain,
  Download,
  RefreshCw,
  RotateCcw,
  Search,
  Sparkles,
  Trash2,
  Upload,
} from 'lucide-react';
import type {
  BrainEvolutionRunRecord,
  BrainFixRuleRecord,
  BrainPredictionCandidate,
  BrainPreferenceRecord,
  BrainRecalledEpisode,
  BrainStatusSnapshot,
} from '../../shared/contracts';
import { TransformerLab } from './TransformerLab';

type BrainSubTab = 'transformer' | 'overview' | 'query' | 'teach' | 'memory';
type LangOption = 'HTML' | 'JavaScript' | 'TypeScript' | 'Python' | 'SQL';

interface QueryResponse {
  answer: string;
  generation: number;
  topCandidates: BrainPredictionCandidate[];
  recalled: BrainRecalledEpisode[];
  matchingFixRules: BrainFixRuleRecord[];
  preferences: BrainPreferenceRecord[];
}

interface EvolveResponse extends BrainEvolutionRunRecord {
  valLossAfter: number;
  status: BrainStatusSnapshot;
}

const ARCHETYPE_OPTIONS = [
  'pathfinder-lab',
  'portfolio-lab',
  'wave-signal-lab',
  'physics-3d-sim',
  'chart-studio',
  'regex-lab',
  'encoding-studio',
  'generator-app',
  'markdown-studio',
  'color-studio',
  'canvas-draw-app',
  'audio-synth-app',
  'storefront-app',
  'landing-app',
  'kanban-app',
  'todo-app',
  'budget-tracker',
  'timer-app',
  'calculator-app',
  'notes-app',
  'quiz-app',
  'converter-app',
  'form-app',
  'custom-crud-app',
  'universal-web-tool',
  'custom-taught',
  'cart-pricing',
  'validator',
  'auth-utils',
  'data-structures',
  'algorithms',
  'csv-json',
  'stats-utils',
  'sql-schema',
];

function EvolutionChart({ runs }: { runs: BrainEvolutionRunRecord[] }) {
  const width = 760;
  const height = 220;
  const padL = 44;
  const padR = 16;
  const padT = 16;
  const padB = 30;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;

  const { accPath, lossPath, maxLoss } = useMemo(() => {
    if (runs.length === 0) return { accPath: '', lossPath: '', maxLoss: 1 };
    const mLoss = Math.max(0.5, ...runs.map((r) => Math.max(r.trainLossBefore, r.trainLossAfter)));
    const xStep = runs.length > 1 ? innerW / (runs.length - 1) : 0;

    const accPts = runs.map((r, i) => {
      const x = runs.length > 1 ? padL + i * xStep : padL + innerW / 2;
      const y = padT + innerH * (1 - Math.max(0, Math.min(1, r.valAccuracyAfter)));
      return `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
    });

    const lossPts = runs.map((r, i) => {
      const x = runs.length > 1 ? padL + i * xStep : padL + innerW / 2;
      const y = padT + innerH * (1 - Math.max(0, Math.min(1, r.trainLossAfter / mLoss)));
      return `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
    });

    return {
      accPath: accPts.join(' '),
      lossPath: lossPts.join(' '),
      maxLoss: mLoss,
    };
  }, [runs, innerW, innerH]);

  if (runs.length === 0) {
    return (
      <div className="flex h-[220px] items-center justify-center rounded-md border border-[#E2E5EA] bg-[#FAFBFD] text-xs text-[#64748B]">
        Henüz evrim kaydı yok.
      </div>
    );
  }

  return (
    <div className="overflow-x-auto">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full min-w-[480px] rounded-md border border-[#E2E5EA] bg-[#FAFBFD]"
        role="img"
        aria-label="Eğitim kaybı ve doğrulama doğruluğu eğrisi"
      >
        {[0, 0.25, 0.5, 0.75, 1].map((t) => {
          const y = padT + innerH * (1 - t);
          return (
            <g key={t}>
              <line x1={padL} y1={y} x2={width - padR} y2={y} stroke="#E2E5EA" strokeWidth="1" />
              <text x={padL - 8} y={y + 4} textAnchor="end" fontSize="10" fill="#64748B">
                {Math.round(t * 100)}%
              </text>
            </g>
          );
        })}

        {runs.length > 1 && (
          <>
            <path d={accPath} fill="none" stroke="#1D4ED8" strokeWidth="2.2" />
            <path d={lossPath} fill="none" stroke="#D97706" strokeWidth="2" strokeDasharray="5 3" />
          </>
        )}

        {runs.map((r, i) => {
          const xStep = runs.length > 1 ? innerW / (runs.length - 1) : 0;
          const x = runs.length > 1 ? padL + i * xStep : padL + innerW / 2;
          const accY = padT + innerH * (1 - Math.max(0, Math.min(1, r.valAccuracyAfter)));
          const lossY = padT + innerH * (1 - Math.max(0, Math.min(1, r.trainLossAfter / maxLoss)));
          return (
            <g key={r.id}>
              <circle cx={x} cy={accY} r="3.5" fill="#1D4ED8" />
              <circle cx={x} cy={lossY} r="3" fill="#D97706" />
              <text x={x} y={height - 10} textAnchor="middle" fontSize="10" fill="#64748B">
                G{r.generation}
              </text>
            </g>
          );
        })}
      </svg>
      <div className="mt-2 flex flex-wrap items-center gap-4 text-[11px] text-[#475569]">
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-0.5 w-4 bg-[#1D4ED8]" /> Doğrulama Doğruluğu (%)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-0.5 w-4 border-t-2 border-dashed border-[#D97706]" />
          Çapraz-Entropi Kaybı (normalize, üst: {maxLoss.toFixed(2)})
        </span>
      </div>
    </div>
  );
}

export function SelfBrainPanel() {
  const [subTab, setSubTab] = useState<BrainSubTab>('transformer');
  const [status, setStatus] = useState<BrainStatusSnapshot | null>(null);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<{ kind: 'ok' | 'err'; text: string } | null>(null);

  // Evrim parametreleri
  const [epochs, setEpochs] = useState(8);
  const [mutations, setMutations] = useState(16);
  const [lastRun, setLastRun] = useState<EvolveResponse | null>(null);

  // Sorgulama
  const [queryText, setQueryText] = useState('İnteraktif A* ve Dijkstra yol bulma görselleştirici');
  const [queryResult, setQueryResult] = useState<QueryResponse | null>(null);

  // Sıfırdan öğretme
  const [teachPrompt, setTeachPrompt] = useState('');
  const [teachTitle, setTeachTitle] = useState('');
  const [teachLang, setTeachLang] = useState<LangOption>('HTML');
  const [teachArchetype, setTeachArchetype] = useState('custom-taught');
  const [teachCode, setTeachCode] = useState('');
  const [teachRuleId, setTeachRuleId] = useState('');
  const [teachBefore, setTeachBefore] = useState('');
  const [teachAfter, setTeachAfter] = useState('');
  const [teachDesc, setTeachDesc] = useState('');
  const [confirmReset, setConfirmReset] = useState(false);

  const fileInputRef = useRef<HTMLInputElement>(null);

  const fetchStatus = useCallback(async () => {
    setLoading(true);
    try {
      const res = await fetch('/api/brain/status');
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Yerel zeka durumu okunamadı.');
      setStatus(data as BrainStatusSnapshot);
    } catch (err) {
      setNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Bağlantı hatası.' });
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void fetchStatus();
  }, [fetchStatus]);

  const handleEvolve = async () => {
    setBusy(true);
    setNotice(null);
    try {
      const res = await fetch('/api/brain/evolve', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ epochs, mutationsPerCycle: mutations }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Öz-evrim çalıştırılamadı.');
      const evolved = data as EvolveResponse;
      setLastRun(evolved);
      setStatus(evolved.status);
      setNotice({ kind: 'ok', text: evolved.notes });
    } catch (err) {
      setNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Hata oluştu.' });
    } finally {
      setBusy(false);
    }
  };

  const handleQuery = async () => {
    if (queryText.trim().length < 2) return;
    setBusy(true);
    setNotice(null);
    try {
      const res = await fetch('/api/brain/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt: queryText.trim(), topK: 6 }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Sorgu başarısız.');
      setQueryResult(data as QueryResponse);
    } catch (err) {
      setNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Hata oluştu.' });
    } finally {
      setBusy(false);
    }
  };

  const handleTeach = async () => {
    if (teachPrompt.trim().length < 3) {
      setNotice({ kind: 'err', text: 'Öğretilecek istek en az 3 karakter olmalıdır.' });
      return;
    }
    setBusy(true);
    setNotice(null);
    try {
      const payload: Record<string, unknown> = {
        prompt: teachPrompt.trim(),
        archetype: teachArchetype.trim() || 'custom-taught',
        language: teachLang,
      };
      if (teachTitle.trim()) payload.title = teachTitle.trim();
      if (teachCode.trim()) payload.code = teachCode;
      if (teachRuleId.trim() && teachBefore.trim() && teachDesc.trim()) {
        payload.fixRule = {
          ruleId: teachRuleId.trim(),
          beforePattern: teachBefore,
          afterPattern: teachAfter,
          description: teachDesc.trim(),
        };
      }

      const res = await fetch('/api/brain/teach', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Öğretme başarısız.');
      setStatus(data.status as BrainStatusSnapshot);
      const beforePct = Math.round((data.confidenceBefore ?? 0) * 100);
      const afterPct = Math.round((data.confidenceAfter ?? 0) * 100);
      setNotice({
        kind: 'ok',
        text: `Kalıcı olarak öğrenildi: "${teachLang} / ${teachArchetype}" olasılığı %${beforePct} → %${afterPct} yükseldi.`,
      });
      setTeachPrompt('');
      setTeachTitle('');
      setTeachCode('');
      setTeachRuleId('');
      setTeachBefore('');
      setTeachAfter('');
      setTeachDesc('');
    } catch (err) {
      setNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Hata oluştu.' });
    } finally {
      setBusy(false);
    }
  };

  const handleDeleteEpisode = async (id: string) => {
    setBusy(true);
    setNotice(null);
    try {
      const res = await fetch(`/api/brain/episodes/${encodeURIComponent(id)}`, {
        method: 'DELETE',
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Silme başarısız.');
      setStatus(data.status as BrainStatusSnapshot);
      setNotice({ kind: 'ok', text: 'Hafıza kaydı silindi.' });
    } catch (err) {
      setNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Hata oluştu.' });
    } finally {
      setBusy(false);
    }
  };

  const handleExport = async () => {
    try {
      const res = await fetch('/api/brain/export');
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Dışa aktarma başarısız.');
      const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `yerel-zeka-gen-${status?.generation ?? 1}.json`;
      a.click();
      URL.revokeObjectURL(url);
      setNotice({ kind: 'ok', text: 'Yerel zeka hafıza yedeği indirildi.' });
    } catch (err) {
      setNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Hata oluştu.' });
    }
  };

  const handleImportFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setBusy(true);
    setNotice(null);
    try {
      const text = await file.text();
      const json = JSON.parse(text);
      const res = await fetch('/api/brain/import', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(json),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'İçe aktarma başarısız.');
      setStatus(data.status as BrainStatusSnapshot);
      setNotice({
        kind: 'ok',
        text: `${data.importedEpisodes} hafıza kaydı ve ${data.importedRules} onarım kuralı başarıyla yüklendi.`,
      });
    } catch (err) {
      setNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Geçersiz JSON dosyası.' });
    } finally {
      setBusy(false);
      e.target.value = '';
    }
  };

  const handleReset = async () => {
    setBusy(true);
    setNotice(null);
    try {
      const res = await fetch('/api/brain/reset', { method: 'POST' });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Sıfırlama başarısız.');
      setStatus(data as BrainStatusSnapshot);
      setConfirmReset(false);
      setLastRun(null);
      setNotice({ kind: 'ok', text: 'Yerel zeka çekirdek müfredatla sıfırdan yeniden başlatıldı.' });
    } catch (err) {
      setNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Hata oluştu.' });
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-5">
      {/* Üst Başlık ve Kontrol */}
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-[#E2E5EA] pb-4">
        <div>
          <div className="flex items-center gap-2">
            <Brain className="h-5 w-5 text-[#1D4ED8]" />
            <h1 className="font-display text-xl font-bold tracking-tight text-[#111827]">
              Sıfırdan GPT Transformer &amp; Öz-Evrimleşen Zeka
            </h1>
          </div>
          <p className="mt-1 text-sm text-[#475569]">
            BPE, RoPE, Multi-Head Causal Attention, analitik Backpropagation, AdamW, SFT ve DPO
            matematiğini saf TypeScript + SQLite üzerinde gerçek zamanlı çalıştırır.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span className="border border-[#E2E5EA] bg-white px-2.5 py-1.5 text-xs font-mono text-[#15803D]">
            API: %0 (Tam Bağımsız)
          </span>
          <button
            type="button"
            disabled={loading || busy}
            onClick={() => void fetchStatus()}
            className="inline-flex items-center gap-1.5 rounded-md border border-[#CBD5E1] bg-white px-3 py-1.5 text-xs font-medium text-[#374151] hover:bg-[#F8FAFC] disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
            <span>Yenile</span>
          </button>
          <button
            type="button"
            disabled={busy || !status}
            onClick={() => void handleEvolve()}
            className="inline-flex items-center gap-1.5 rounded-md bg-[#1D4ED8] px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-[#1E40AF] disabled:opacity-50"
          >
            <Sparkles className="h-3.5 w-3.5" />
            <span>{busy ? 'Evrim Çalışıyor…' : 'Öz-Evrim Döngüsü Çalıştır'}</span>
          </button>
        </div>
      </div>

      {notice && (
        <div
          className={`rounded-md border px-3.5 py-2.5 text-xs ${
            notice.kind === 'ok'
              ? 'border-[#BBF7D0] bg-[#F0FDF4] text-[#166534]'
              : 'border-[#FECACA] bg-[#FEF2F2] text-[#991B1B]'
          }`}
        >
          {notice.text}
        </div>
      )}

      {/* Alt Sekmeler */}
      <div className="flex flex-wrap items-center gap-1 border-b border-[#E2E5EA]">
        {(
          [
            { id: 'transformer', label: 'Transformer (GPT + Matematik)' },
            { id: 'overview', label: 'Kod Öz-Evrimi' },
            { id: 'query', label: 'Hafıza Sorgula & Test' },
            { id: 'teach', label: 'Kod Becerisi Öğret' },
            { id: 'memory', label: 'Hafıza, Kurallar & Yedek' },
          ] as Array<{ id: BrainSubTab; label: string }>
        ).map((tab) => {
          const active = subTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              onClick={() => setSubTab(tab.id)}
              className={`border-b-2 px-3.5 py-2 text-xs font-semibold transition-colors ${
                active
                  ? 'border-[#1D4ED8] text-[#1D4ED8]'
                  : 'border-transparent text-[#475569] hover:text-[#111827]'
              }`}
            >
              {tab.label}
            </button>
          );
        })}
      </div>

      {subTab === 'transformer' ? (
        <TransformerLab />
      ) : !status ? (
        <div className="rounded-lg border border-[#E2E5EA] bg-white p-8 text-center text-sm text-[#64748B]">
          Yerel zeka verileri yükleniyor…
        </div>
      ) : (
        <>
          {/* Temel Metrik Şeridi */}
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
            <div className="rounded-lg border border-[#E2E5EA] bg-white p-3.5">
              <div className="text-[11px] font-medium text-[#64748B]">Nesil</div>
              <div className="mt-1 font-mono text-xl font-bold tabular-nums text-[#111827]">
                G{status.generation}
              </div>
              <div className="mt-0.5 text-[11px] text-[#64748B]">{status.classCount} nöron sınıfı</div>
            </div>
            <div className="rounded-lg border border-[#E2E5EA] bg-white p-3.5">
              <div className="text-[11px] font-medium text-[#64748B]">Doğrulama Doğruluğu</div>
              <div className="mt-1 font-mono text-xl font-bold tabular-nums text-[#1D4ED8]">
                %{Math.round(status.valAccuracy * 100)}
              </div>
              <div className="mt-0.5 text-[11px] text-[#64748B]">
                Kayıp: {status.trainLoss.toFixed(3)}
              </div>
            </div>
            <div className="rounded-lg border border-[#E2E5EA] bg-white p-3.5">
              <div className="text-[11px] font-medium text-[#64748B]">A1 Kıyaslama</div>
              <div className="mt-1 font-mono text-xl font-bold tabular-nums text-[#15803D]">
                %{Math.round(status.a1BenchmarkPassRate * 100)}
              </div>
              <div className="mt-0.5 text-[11px] text-[#64748B]">Sıfır bulgu oranı</div>
            </div>
            <div className="rounded-lg border border-[#E2E5EA] bg-white p-3.5">
              <div className="text-[11px] font-medium text-[#64748B]">Epizodik Hafıza</div>
              <div className="mt-1 font-mono text-xl font-bold tabular-nums text-[#111827]">
                {status.totalEpisodes}
              </div>
              <div className="mt-0.5 text-[11px] text-[#64748B]">
                {status.taughtEpisodes} özel öğretilmiş
              </div>
            </div>
            <div className="rounded-lg border border-[#E2E5EA] bg-white p-3.5">
              <div className="text-[11px] font-medium text-[#64748B]">Onarım Kuralı</div>
              <div className="mt-1 font-mono text-xl font-bold tabular-nums text-[#111827]">
                {status.learnedFixRules}
              </div>
              <div className="mt-0.5 text-[11px] text-[#64748B]">Bayesçi güven</div>
            </div>
            <div className="rounded-lg border border-[#E2E5EA] bg-white p-3.5">
              <div className="text-[11px] font-medium text-[#64748B]">Eğitim Adımı</div>
              <div className="mt-1 font-mono text-xl font-bold tabular-nums text-[#111827]">
                {status.totalSamplesTrained}
              </div>
              <div className="mt-0.5 text-[11px] text-[#64748B]">
                +{status.positiveFeedbackCount} / -{status.negativeFeedbackCount} puan
              </div>
            </div>
          </div>

          {subTab === 'overview' && (
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
              <div className="space-y-4 rounded-lg border border-[#E2E5EA] bg-white p-4 lg:col-span-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2 text-sm font-semibold text-[#111827]">
                    <Activity className="h-4 w-4 text-[#1D4ED8]" />
                    <span>Eğitim ve Öz-Evrim Grafiği</span>
                  </div>
                  <div className="flex flex-wrap items-center gap-3 text-xs text-[#475569]">
                    <label className="flex items-center gap-1.5">
                      <span>Epoch:</span>
                      <input
                        type="number"
                        min={1}
                        max={30}
                        value={epochs}
                        onChange={(e) => setEpochs(Math.max(1, Math.min(30, Number(e.target.value) || 1)))}
                        className="w-14 rounded border border-[#CBD5E1] px-1.5 py-0.5 font-mono text-xs tabular-nums"
                      />
                    </label>
                    <label className="flex items-center gap-1.5">
                      <span>Mutasyon:</span>
                      <input
                        type="number"
                        min={4}
                        max={40}
                        value={mutations}
                        onChange={(e) => setMutations(Math.max(4, Math.min(40, Number(e.target.value) || 4)))}
                        className="w-14 rounded border border-[#CBD5E1] px-1.5 py-0.5 font-mono text-xs tabular-nums"
                      />
                    </label>
                  </div>
                </div>

                <EvolutionChart runs={status.evolutionRuns} />

                {lastRun && (
                  <div className="rounded-md border border-[#E2E5EA] bg-[#FAFBFD] p-3 text-xs text-[#334155]">
                    <div className="font-semibold text-[#111827]">Son Evrim Turu Sonucu</div>
                    <p className="mt-1">{lastRun.notes}</p>
                    <div className="mt-2 flex flex-wrap gap-4 font-mono text-[11px] text-[#475569]">
                      <span>Örnek: {lastRun.samplesTrained}</span>
                      <span>Mutasyon: {lastRun.mutationsTested}</span>
                      <span>
                        A1 Temiz: {lastRun.a1CleanCount}/{lastRun.a1TotalCount}
                      </span>
                      <span>{lastRun.promoted ? 'Nesil Yükseltildi' : 'Mevcut Korundu'}</span>
                    </div>
                  </div>
                )}

                <div>
                  <h3 className="mb-2 text-xs font-semibold text-[#111827]">Evrim Geçmişi</h3>
                  <div className="max-h-56 overflow-y-auto rounded-md border border-[#E2E5EA]">
                    <table className="w-full text-left text-xs">
                      <thead className="sticky top-0 bg-[#F8FAFC] text-[11px] text-[#64748B]">
                        <tr>
                          <th className="px-3 py-2 font-medium">Nesil</th>
                          <th className="px-3 py-2 font-medium">Kayıp</th>
                          <th className="px-3 py-2 font-medium">Doğruluk</th>
                          <th className="px-3 py-2 font-medium">A1 Test</th>
                          <th className="px-3 py-2 font-medium">Durum</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#E2E5EA] font-mono tabular-nums">
                        {[...status.evolutionRuns].reverse().map((r) => (
                          <tr key={r.id}>
                            <td className="px-3 py-2 font-semibold text-[#111827]">G{r.generation}</td>
                            <td className="px-3 py-2 text-[#475569]">
                              {r.trainLossBefore.toFixed(3)} → {r.trainLossAfter.toFixed(3)}
                            </td>
                            <td className="px-3 py-2 text-[#1D4ED8]">
                              %{Math.round(r.valAccuracyAfter * 100)}
                            </td>
                            <td className="px-3 py-2 text-[#15803D]">
                              {r.a1CleanCount}/{r.a1TotalCount}
                            </td>
                            <td className="px-3 py-2 font-sans text-[11px] text-[#475569]">
                              {r.promoted ? 'Onaylandı' : 'Korundu'}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>

              <div className="space-y-4">
                <div className="rounded-lg border border-[#E2E5EA] bg-white p-4">
                  <h3 className="text-sm font-semibold text-[#111827]">Öğrenilen Kullanıcı Tercihleri</h3>
                  <p className="mt-0.5 text-[11px] text-[#64748B]">
                    Olumlu geri bildirim ve tekrar eden isteklerden çıkarılır.
                  </p>
                  {status.preferences.length === 0 ? (
                    <p className="mt-3 text-xs text-[#64748B]">
                      Henüz güçlü bir tercih öğrenilmedi. Kod geliştirme ekranında çıktıları oylayın.
                    </p>
                  ) : (
                    <div className="mt-3 divide-y divide-[#E2E5EA]">
                      {status.preferences.map((pref) => (
                        <div key={pref.key} className="flex items-center justify-between py-2 text-xs">
                          <div>
                            <div className="font-mono font-medium text-[#111827]">{pref.key}</div>
                            <div className="text-[11px] text-[#64748B]">Değer: {pref.value}</div>
                          </div>
                          <span className="font-mono text-xs tabular-nums text-[#1D4ED8]">
                            {pref.score.toFixed(2)} ({pref.evidenceCount})
                          </span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                <div className="rounded-lg border border-[#E2E5EA] bg-white p-4">
                  <h3 className="text-sm font-semibold text-[#111827]">En Güçlü Nöron Sınıfları</h3>
                  <div className="mt-2.5 max-h-64 space-y-2 overflow-y-auto">
                    {status.topClasses.map((cls) => (
                      <div
                        key={`${cls.language}-${cls.archetype}`}
                        className="flex items-center justify-between border-b border-[#F1F5F9] pb-1.5 text-xs"
                      >
                        <div className="min-w-0">
                          <div className="truncate font-mono font-medium text-[#111827]">
                            {cls.archetype}
                          </div>
                          <div className="text-[11px] text-[#64748B]">{cls.language}</div>
                        </div>
                        <div className="text-right font-mono text-[11px] tabular-nums text-[#475569]">
                          <div>{cls.sampleCount} örnek</div>
                          <div>‖w‖ {cls.avgWeightNorm.toFixed(2)}</div>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          )}

          {subTab === 'query' && (
            <div className="space-y-4 rounded-lg border border-[#E2E5EA] bg-white p-4">
              <div>
                <label className="text-sm font-semibold text-[#111827]">
                  Sinir Ağı &amp; Epizodik Hafıza Sorgusu
                </label>
                <p className="mt-0.5 text-xs text-[#64748B]">
                  Herhangi bir istek yazın; yerel modelin softmax olasılıklarını, en yakın hafıza
                  eşleşmelerini (kosinüs + BM25) ve eşleşen onarım kurallarını canlı görün.
                </p>
              </div>
              <div className="flex flex-wrap gap-2">
                <input
                  type="text"
                  value={queryText}
                  onChange={(e) => setQueryText(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') void handleQuery();
                  }}
                  placeholder="Örn: Fourier spektrum osiloskop veya özel öğrettiğiniz bir beceri..."
                  className="min-w-[240px] flex-1 rounded-md border border-[#CBD5E1] px-3 py-2 text-sm text-[#111827] focus:border-[#1D4ED8] focus:outline-none"
                />
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => void handleQuery()}
                  className="inline-flex items-center gap-1.5 rounded-md bg-[#0F172A] px-4 py-2 text-xs font-semibold text-white hover:bg-[#1E293B] disabled:opacity-50"
                >
                  <Search className="h-3.5 w-3.5" />
                  <span>Sorgula</span>
                </button>
              </div>

              {queryResult && (
                <div className="space-y-4 pt-2">
                  <div className="rounded-md border border-[#DBEAFE] bg-[#EFF6FF] p-3 text-xs text-[#1E3A8A]">
                    {queryResult.answer}
                  </div>

                  <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                    <div>
                      <h4 className="mb-2 text-xs font-semibold text-[#111827]">
                        Softmax Sınıf Olasılıkları
                      </h4>
                      <div className="space-y-2">
                        {queryResult.topCandidates.map((c) => {
                          const pct = Math.round(c.probability * 100);
                          return (
                            <div key={`${c.language}-${c.archetype}`} className="text-xs">
                              <div className="mb-0.5 flex justify-between font-mono">
                                <span className="text-[#111827]">
                                  {c.language} / {c.archetype}
                                </span>
                                <span className="tabular-nums text-[#1D4ED8]">%{pct}</span>
                              </div>
                              <div className="h-2 w-full overflow-hidden rounded bg-[#E2E5EA]">
                                <div
                                  className="h-full bg-[#1D4ED8]"
                                  style={{ width: `${Math.max(2, pct)}%` }}
                                />
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    </div>

                    <div>
                      <h4 className="mb-2 text-xs font-semibold text-[#111827]">
                        En Yakın Hafıza Eşleşmeleri (RAG)
                      </h4>
                      <div className="space-y-2">
                        {queryResult.recalled.map((ep) => (
                          <div
                            key={ep.id}
                            className="rounded-md border border-[#E2E5EA] bg-[#FAFBFD] p-2.5 text-xs"
                          >
                            <div className="flex items-center justify-between gap-2">
                              <span className="font-semibold text-[#111827]">{ep.title}</span>
                              <span className="font-mono text-[11px] tabular-nums text-[#15803D]">
                                %{Math.round(ep.score * 100)}
                              </span>
                            </div>
                            <p className="mt-0.5 line-clamp-2 text-[11px] text-[#475569]">
                              {ep.prompt}
                            </p>
                            <div className="mt-1 flex flex-wrap gap-3 font-mono text-[10px] text-[#64748B]">
                              <span>
                                {ep.language}/{ep.archetype}
                              </span>
                              <span>cos:{ep.cosineScore.toFixed(2)}</span>
                              <span>bm25:{ep.bm25Score.toFixed(2)}</span>
                              <span>kaynak:{ep.source}</span>
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}

          {subTab === 'teach' && (
            <div className="rounded-lg border border-[#E2E5EA] bg-white p-4">
              <h3 className="text-sm font-semibold text-[#111827]">
                Sıfırdan Bilgi, Beceri ve Kod Öğret
              </h3>
              <p className="mt-0.5 text-xs text-[#64748B]">
                Eklediğiniz her örnek anında SQLite hafızasına yazılır ve sinir ağı ağırlıkları
                gerçek SGD adımlarıyla güncellenir. Kod eklerseniz benzer isteklerde doğrudan geri
                çağrılır.
              </p>

              <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-3">
                <div className="md:col-span-3">
                  <label className="mb-1 block text-xs font-medium text-[#374151]">
                    Örnek İstek (Prompt)
                  </label>
                  <input
                    type="text"
                    value={teachPrompt}
                    onChange={(e) => setTeachPrompt(e.target.value)}
                    placeholder="Örn: DNA dizilim analizi ve GC oranı hesaplayan laboratuvar yap"
                    className="w-full rounded-md border border-[#CBD5E1] px-3 py-2 text-sm focus:border-[#1D4ED8] focus:outline-none"
                  />
                </div>

                <div>
                  <label className="mb-1 block text-xs font-medium text-[#374151]">Başlık</label>
                  <input
                    type="text"
                    value={teachTitle}
                    onChange={(e) => setTeachTitle(e.target.value)}
                    placeholder="Örn: DNA Analiz Paneli"
                    className="w-full rounded-md border border-[#CBD5E1] px-3 py-2 text-sm focus:border-[#1D4ED8] focus:outline-none"
                  />
                </div>

                <div>
                  <label className="mb-1 block text-xs font-medium text-[#374151]">Hedef Dil</label>
                  <select
                    value={teachLang}
                    onChange={(e) => setTeachLang(e.target.value as LangOption)}
                    className="w-full rounded-md border border-[#CBD5E1] bg-white px-3 py-2 text-sm focus:border-[#1D4ED8] focus:outline-none"
                  >
                    <option value="HTML">HTML</option>
                    <option value="JavaScript">JavaScript</option>
                    <option value="TypeScript">TypeScript</option>
                    <option value="Python">Python</option>
                    <option value="SQL">SQL</option>
                  </select>
                </div>

                <div>
                  <label className="mb-1 block text-xs font-medium text-[#374151]">
                    Sınıf / Arketip
                  </label>
                  <input
                    list="brain-archetypes"
                    value={teachArchetype}
                    onChange={(e) => setTeachArchetype(e.target.value)}
                    className="w-full rounded-md border border-[#CBD5E1] px-3 py-2 font-mono text-sm focus:border-[#1D4ED8] focus:outline-none"
                  />
                  <datalist id="brain-archetypes">
                    {ARCHETYPE_OPTIONS.map((a) => (
                      <option key={a} value={a} />
                    ))}
                  </datalist>
                </div>

                <div className="md:col-span-3">
                  <label className="mb-1 block text-xs font-medium text-[#374151]">
                    Özel Kod Şablonu (İsteğe bağlı — yüksek eşleşmede doğrudan geri çağrılır)
                  </label>
                  <textarea
                    rows={5}
                    value={teachCode}
                    onChange={(e) => setTeachCode(e.target.value)}
                    placeholder="<!doctype html>..."
                    className="w-full rounded-md border border-[#CBD5E1] p-2.5 font-mono text-xs focus:border-[#1D4ED8] focus:outline-none"
                  />
                </div>
              </div>

              <div className="mt-4 border-t border-[#E2E5EA] pt-4">
                <div className="mb-2 text-xs font-semibold text-[#111827]">
                  İsteğe Bağlı: Yeni Otomatik Onarım Kuralı Öğret
                </div>
                <div className="grid grid-cols-1 gap-2.5 md:grid-cols-4">
                  <input
                    type="text"
                    value={teachRuleId}
                    onChange={(e) => setTeachRuleId(e.target.value)}
                    placeholder="Kural ID (ör: safe-json)"
                    className="rounded-md border border-[#CBD5E1] px-2.5 py-1.5 font-mono text-xs"
                  />
                  <input
                    type="text"
                    value={teachBefore}
                    onChange={(e) => setTeachBefore(e.target.value)}
                    placeholder="Hatalı kalıp (ör: var x =)"
                    className="rounded-md border border-[#CBD5E1] px-2.5 py-1.5 font-mono text-xs"
                  />
                  <input
                    type="text"
                    value={teachAfter}
                    onChange={(e) => setTeachAfter(e.target.value)}
                    placeholder="Güvenli karşılığı (ör: const x =)"
                    className="rounded-md border border-[#CBD5E1] px-2.5 py-1.5 font-mono text-xs"
                  />
                  <input
                    type="text"
                    value={teachDesc}
                    onChange={(e) => setTeachDesc(e.target.value)}
                    placeholder="Kısa açıklama"
                    className="rounded-md border border-[#CBD5E1] px-2.5 py-1.5 text-xs"
                  />
                </div>
              </div>

              <div className="mt-4 flex justify-end">
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => void handleTeach()}
                  className="inline-flex items-center gap-1.5 rounded-md bg-[#1D4ED8] px-4 py-2 text-xs font-semibold text-white hover:bg-[#1E40AF] disabled:opacity-50"
                >
                  <Sparkles className="h-3.5 w-3.5" />
                  <span>Sinir Ağına ve Hafızaya Öğret</span>
                </button>
              </div>
            </div>
          )}

          {subTab === 'memory' && (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-[#E2E5EA] bg-white p-4">
                <div>
                  <h3 className="text-sm font-semibold text-[#111827]">
                    Hafıza Yedeği ve Kontrolü
                  </h3>
                  <p className="text-xs text-[#64748B]">
                    Tüm öğrenilmiş kayıtlar yerel SQLite dosyasında tutulur; JSON olarak taşıyabilir
                    veya sıfırdan başlatabilirsiniz.
                  </p>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={() => void handleExport()}
                    className="inline-flex items-center gap-1.5 rounded-md border border-[#CBD5E1] bg-white px-3 py-1.5 text-xs font-medium text-[#374151] hover:bg-[#F8FAFC]"
                  >
                    <Download className="h-3.5 w-3.5" />
                    <span>JSON Dışa Aktar</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => fileInputRef.current?.click()}
                    className="inline-flex items-center gap-1.5 rounded-md border border-[#CBD5E1] bg-white px-3 py-1.5 text-xs font-medium text-[#374151] hover:bg-[#F8FAFC]"
                  >
                    <Upload className="h-3.5 w-3.5" />
                    <span>JSON İçe Aktar</span>
                  </button>
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="application/json,.json"
                    onChange={(e) => void handleImportFile(e)}
                    className="hidden"
                  />
                  {!confirmReset ? (
                    <button
                      type="button"
                      onClick={() => setConfirmReset(true)}
                      className="inline-flex items-center gap-1.5 rounded-md border border-[#FECACA] bg-white px-3 py-1.5 text-xs font-medium text-[#991B1B] hover:bg-[#FEF2F2]"
                    >
                      <RotateCcw className="h-3.5 w-3.5" />
                      <span>Sıfırla</span>
                    </button>
                  ) : (
                    <div className="inline-flex items-center gap-1.5">
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => void handleReset()}
                        className="rounded-md bg-[#991B1B] px-3 py-1.5 text-xs font-semibold text-white"
                      >
                        Onayla
                      </button>
                      <button
                        type="button"
                        onClick={() => setConfirmReset(false)}
                        className="rounded-md border border-[#CBD5E1] bg-white px-2.5 py-1.5 text-xs"
                      >
                        Vazgeç
                      </button>
                    </div>
                  )}
                </div>
              </div>

              <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                <div className="rounded-lg border border-[#E2E5EA] bg-white p-4">
                  <h4 className="mb-2 text-sm font-semibold text-[#111827]">
                    Son Epizodik Hafıza Kayıtları
                  </h4>
                  <div className="max-h-96 divide-y divide-[#E2E5EA] overflow-y-auto">
                    {status.recentEpisodes.map((ep) => (
                      <div key={ep.id} className="flex items-start justify-between gap-2 py-2.5 text-xs">
                        <div className="min-w-0">
                          <div className="font-semibold text-[#111827]">{ep.title}</div>
                          <div className="mt-0.5 line-clamp-2 text-[11px] text-[#475569]">
                            {ep.prompt}
                          </div>
                          <div className="mt-1 flex flex-wrap gap-2 font-mono text-[10px] text-[#64748B]">
                            <span>
                              {ep.language}/{ep.archetype}
                            </span>
                            <span>kaynak:{ep.source}</span>
                            <span>puan:{ep.userRating}</span>
                            {ep.hasCustomCode && <span className="text-[#1D4ED8]">kod var</span>}
                          </div>
                        </div>
                        <button
                          type="button"
                          disabled={busy}
                          onClick={() => void handleDeleteEpisode(ep.id)}
                          aria-label={`${ep.title} kaydını sil`}
                          className="shrink-0 rounded p-1 text-[#94A3B8] hover:bg-[#FEF2F2] hover:text-[#991B1B]"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="rounded-lg border border-[#E2E5EA] bg-white p-4">
                  <h4 className="mb-2 text-sm font-semibold text-[#111827]">
                    Bayesçi Otomatik Onarım Kuralları
                  </h4>
                  <div className="max-h-96 divide-y divide-[#E2E5EA] overflow-y-auto">
                    {status.fixRules.map((rule) => (
                      <div key={rule.id} className="py-2.5 text-xs">
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-mono font-semibold text-[#111827]">
                            {rule.language} · {rule.ruleId}
                          </span>
                          <span className="font-mono text-[11px] tabular-nums text-[#15803D]">
                            %{Math.round(rule.confidence * 100)} güven
                          </span>
                        </div>
                        <p className="mt-0.5 text-[11px] text-[#475569]">{rule.description}</p>
                        <div className="mt-1 font-mono text-[10px] text-[#64748B]">
                          <span className="text-[#991B1B]">{rule.beforePattern}</span> →{' '}
                          <span className="text-[#15803D]">{rule.afterPattern}</span>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}
