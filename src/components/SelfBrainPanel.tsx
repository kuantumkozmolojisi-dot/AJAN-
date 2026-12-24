import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  Cpu,
  Download,
  FlaskConical,
  GitBranch,
  Layers,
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
import { TransformerLab, type TransformerLabSection } from './TransformerLab';
import { fetchJsonSafe } from '../lib/safeFetch';

type BrainModule = 'live' | 'gpt' | 'frontier' | 'posttrain' | 'lab' | 'evolution';
type EvolutionSubView = 'overview' | 'query' | 'teach' | 'memory';
type LangOption = 'HTML' | 'JavaScript' | 'TypeScript' | 'Python' | 'SQL';

interface OpenConceptItem {
  id: string;
  inputText: string;
  answerText: string;
  category: string;
  trainedCount: number;
  lastLoss: number;
  createdAt: string;
  updatedAt: string;
}

interface OpenTeachResponse {
  concept: OpenConceptItem;
  lossBefore: number;
  lossAfter: number;
  similarityBefore: number;
  similarityAfter: number;
  paraphraseSimBefore?: number;
  paraphraseSimAfter?: number;
  neuralWeightDelta?: number;
  stepsRun: number;
  totalConcepts: number;
  transformerSync: {
    stepsRun: number;
    vocabSizeAfter: number;
    newTokensAdded: number;
    unkCount: number;
    targetLossBefore: number;
    targetLossAfter: number;
    heldOutLossBefore?: number;
    heldOutLossAfter?: number;
    tokenAccuracyBefore?: number;
    tokenAccuracyAfter?: number;
    weightDeltaNorm?: number;
    generatedPreview: string;
  } | null;
  status: BrainStatusSnapshot;
}

interface OpenAskConceptCandidate extends OpenConceptItem {
  score: number;
  neuralSimilarity: number;
  denseNeuralSimilarity?: number;
}

interface OpenAskResponse {
  query: string;
  known: boolean;
  source: 'open-concept' | 'code-intelligence' | 'unknown';
  confidence: number;
  answer: string;
  matchedConcept: OpenAskConceptCandidate | null;
  conceptCandidates: OpenAskConceptCandidate[];
  codeFallback: {
    language: string;
    archetype: string;
    probability: number;
    recalledCount: number;
  } | null;
  gptContinuation: string | null;
}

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

const RAIL_MODULES: Array<{
  id: BrainModule;
  label: string;
  shortLabel: string;
  icon: typeof Sparkles;
}> = [
  { id: 'live', label: 'Canlı Öğrenme', shortLabel: 'Canlı Öğrenme', icon: Sparkles },
  { id: 'gpt', label: 'GPT Eğitim', shortLabel: 'GPT Eğitim', icon: Cpu },
  { id: 'frontier', label: 'İleri Matematik', shortLabel: 'MoE & Flash', icon: Layers },
  { id: 'posttrain', label: 'SFT & DPO', shortLabel: 'SFT & DPO', icon: GitBranch },
  { id: 'lab', label: 'Matris & Mikro Lab', shortLabel: 'Laboratuvar', icon: FlaskConical },
  { id: 'evolution', label: 'Öz-Evrim & Yedek', shortLabel: 'Öz-Evrim', icon: Activity },
];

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
      <div className="flex h-[220px] items-center justify-center rounded-lg border border-[#E2E8F0] bg-[#F8FAFC] text-xs text-[#64748B]">
        Henüz evrim kaydı yok.
      </div>
    );
  }

  return (
    <div className="overflow-x-auto">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full min-w-[460px] rounded-lg border border-[#E2E8F0] bg-[#F8FAFC]"
        role="img"
        aria-label="Eğitim kaybı ve doğrulama doğruluğu eğrisi"
      >
        {[0, 0.25, 0.5, 0.75, 1].map((t) => {
          const y = padT + innerH * (1 - t);
          return (
            <g key={t}>
              <line x1={padL} y1={y} x2={width - padR} y2={y} stroke="#E2E8F0" strokeWidth="1" />
              <text x={padL - 8} y={y + 4} textAnchor="end" fontSize="10" fill="#64748B">
                {Math.round(t * 100)}%
              </text>
            </g>
          );
        })}

        {runs.length > 1 && (
          <>
            <path d={accPath} fill="none" stroke="#2563EB" strokeWidth="2.2" />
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
              <circle cx={x} cy={accY} r="3.5" fill="#2563EB" />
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
          <span className="inline-block h-0.5 w-4 bg-[#2563EB]" /> Doğrulama Doğruluğu
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-0.5 w-4 border-t-2 border-dashed border-[#D97706]" />
          Kayıp (üst: {maxLoss.toFixed(2)})
        </span>
      </div>
    </div>
  );
}

export function SelfBrainPanel() {
  const [module, setModule] = useState<BrainModule>('live');
  const [labSection, setLabSection] = useState<TransformerLabSection>('inspect');
  const [evoView, setEvoView] = useState<EvolutionSubView>('overview');

  const [status, setStatus] = useState<BrainStatusSnapshot | null>(null);
  const [loading, setLoading] = useState(false);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<{ kind: 'ok' | 'err'; text: string } | null>(null);

  // Evrim parametreleri
  const [epochs, setEpochs] = useState(8);
  const [mutations, setMutations] = useState(16);
  const [lastRun, setLastRun] = useState<EvolveResponse | null>(null);

  // Kod zekası sorgulama
  const [queryText, setQueryText] = useState('İnteraktif A* ve Dijkstra yol bulma görselleştirici');
  const [queryResult, setQueryResult] = useState<QueryResponse | null>(null);

  // Özel kod becerisi öğretme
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

  // Canlı Açık Uçlu Kavram Öğret & Genelleme Testi
  const [openConcepts, setOpenConcepts] = useState<OpenConceptItem[]>([]);
  const [openTeachInput, setOpenTeachInput] = useState('');
  const [openTeachAnswer, setOpenTeachAnswer] = useState('');
  const [openTeachCategory, setOpenTeachCategory] = useState('genel');
  const [openTeachSteps, setOpenTeachSteps] = useState(8);
  const [openSyncGpt, setOpenSyncGpt] = useState(true);
  const [openTeachResult, setOpenTeachResult] = useState<OpenTeachResponse | null>(null);
  const [openAskQuery, setOpenAskQuery] = useState('');
  const [openAskResult, setOpenAskResult] = useState<OpenAskResponse | null>(null);

  const fileInputRef = useRef<HTMLInputElement>(null);

  const fetchConcepts = useCallback(async () => {
    try {
      const { data } = await fetchJsonSafe<{ concepts: OpenConceptItem[] }>('/api/brain/concepts');
      setOpenConcepts(data.concepts ?? []);
    } catch {
      // keep existing UI clean until explicit retry
    }
  }, []);

  const fetchStatus = useCallback(async () => {
    setLoading(true);
    try {
      const { data } = await fetchJsonSafe<BrainStatusSnapshot>('/api/brain/status');
      setStatus(data);
    } catch (err) {
      setNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Bağlantı hatası.' });
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (module === 'live') {
      void fetchConcepts();
      return;
    }
    if (module === 'evolution' && !status) {
      void fetchStatus();
    }
  }, [module, status, fetchConcepts, fetchStatus]);

  const handleOpenTeach = async () => {
    if (!openTeachInput.trim() || !openTeachAnswer.trim()) {
      setNotice({ kind: 'err', text: 'Kavram girdisi ve öğrenilecek yanıt boş olamaz.' });
      return;
    }
    setBusy(true);
    setNotice(null);
    try {
      const { data } = await fetchJsonSafe<OpenTeachResponse>('/api/brain/teach-open', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          input: openTeachInput.trim(),
          answer: openTeachAnswer.trim(),
          category: openTeachCategory.trim() || 'genel',
          steps: openTeachSteps,
          syncTransformer: openSyncGpt,
        }),
      });
      setOpenTeachResult(data);
      setStatus(data.status);
      await fetchConcepts();
      setNotice({
        kind: 'ok',
        text: `Gerçek gradyan inişi tamamlandı: Kayıp ${data.lossBefore.toFixed(3)} → ${data.lossAfter.toFixed(3)} · Görülmemiş parafraz ${(data.paraphraseSimBefore ?? 0).toFixed(2)} → ${(data.paraphraseSimAfter ?? 0).toFixed(2)} · ||ΔW||₂=${(data.neuralWeightDelta ?? 0).toFixed(3)}.`,
      });
    } catch (err) {
      setNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Öğretme başarısız.' });
    } finally {
      setBusy(false);
    }
  };

  const handleOpenAsk = async (overrideQuery?: string) => {
    const q = (overrideQuery ?? openAskQuery).trim();
    if (!q) return;
    setBusy(true);
    setNotice(null);
    try {
      const { data } = await fetchJsonSafe<OpenAskResponse>('/api/brain/ask-open', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: q, includeGpt: true }),
      });
      setOpenAskResult(data);
    } catch (err) {
      setNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Sorgu başarısız.' });
    } finally {
      setBusy(false);
    }
  };

  const handleDeleteOpenConcept = async (id: string) => {
    setBusy(true);
    setNotice(null);
    try {
      const { data } = await fetchJsonSafe<{ deleted: boolean; concepts: OpenConceptItem[] }>(
        `/api/brain/concepts/${encodeURIComponent(id)}`,
        { method: 'DELETE' }
      );
      setOpenConcepts(data.concepts ?? []);
      setNotice({ kind: 'ok', text: 'Kavram hafızadan silindi.' });
    } catch (err) {
      setNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Silme başarısız.' });
    } finally {
      setBusy(false);
    }
  };

  const handleEvolve = async () => {
    setBusy(true);
    setNotice(null);
    try {
      const { data: evolved } = await fetchJsonSafe<EvolveResponse>('/api/brain/evolve', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ epochs, mutationsPerCycle: mutations }),
      });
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
      const { data } = await fetchJsonSafe<QueryResponse>('/api/brain/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt: queryText.trim(), topK: 6 }),
      });
      setQueryResult(data);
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

      const { data } = await fetchJsonSafe<{
        status: BrainStatusSnapshot;
        confidenceBefore?: number;
        confidenceAfter?: number;
      }>('/api/brain/teach', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      setStatus(data.status);
      const beforePct = Math.round((data.confidenceBefore ?? 0) * 100);
      const afterPct = Math.round((data.confidenceAfter ?? 0) * 100);
      setNotice({
        kind: 'ok',
        text: `Kalıcı olarak öğrenildi: "${teachLang} / ${teachArchetype}" olasılığı %${beforePct} → %${afterPct}.`,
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
      const { data } = await fetchJsonSafe<{ status: BrainStatusSnapshot }>(
        `/api/brain/episodes/${encodeURIComponent(id)}`,
        { method: 'DELETE' }
      );
      setStatus(data.status);
      setNotice({ kind: 'ok', text: 'Hafıza kaydı silindi.' });
    } catch (err) {
      setNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Hata oluştu.' });
    } finally {
      setBusy(false);
    }
  };

  const handleExport = async () => {
    try {
      const { data } = await fetchJsonSafe<unknown>('/api/brain/export');
      const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `yerel-zeka-gen-${status?.generation ?? 1}.json`;
      a.click();
      URL.revokeObjectURL(url);
      setNotice({ kind: 'ok', text: 'Hafıza yedeği indirildi.' });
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
      const { data } = await fetchJsonSafe<{
        status: BrainStatusSnapshot;
        importedEpisodes: number;
        importedRules: number;
      }>('/api/brain/import', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(json),
      });
      setStatus(data.status);
      setNotice({
        kind: 'ok',
        text: `${data.importedEpisodes} kayıt ve ${data.importedRules} kural yüklendi.`,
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
      const { data } = await fetchJsonSafe<BrainStatusSnapshot>('/api/brain/reset', { method: 'POST' });
      setStatus(data);
      setConfirmReset(false);
      setLastRun(null);
      setOpenConcepts([]);
      setOpenTeachResult(null);
      setOpenAskResult(null);
      setNotice({ kind: 'ok', text: 'Yerel zeka sıfırdan yeniden başlatıldı.' });
    } catch (err) {
      setNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Hata oluştu.' });
    } finally {
      setBusy(false);
    }
  };

  const activeTransformerTab: TransformerLabSection =
    module === 'gpt'
      ? 'train'
      : module === 'frontier'
      ? 'frontier'
      : module === 'posttrain'
      ? 'posttrain'
      : labSection;

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-[232px_minmax(0,1fr)] items-start">
      {/* Birleşik Sol Ray (Desktop) */}
      <aside className="hidden lg:flex lg:sticky lg:top-20 flex-col gap-5 rounded-xl border border-[#E2E8F0] bg-white p-3.5">
        <div className="px-2 pt-1">
          <div className="font-display text-sm font-bold text-[#0F172A]">Öğrenme Merkezi</div>
          <p className="mt-0.5 text-[11px] leading-relaxed text-[#64748B]">
            %0 API · 2-katmanlı SiLU MLP + GPT Transformer + SQLite
          </p>
        </div>

        <nav className="flex flex-col gap-1" aria-label="Öğrenme modülleri">
          {RAIL_MODULES.map((item) => {
            const Icon = item.icon;
            const active = module === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => {
                  setNotice(null);
                  setModule(item.id);
                }}
                className={`flex items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-[13px] font-medium transition-colors ${
                  active
                    ? 'bg-[#EFF6FF] text-[#2563EB]'
                    : 'text-[#475569] hover:bg-[#F8FAFC] hover:text-[#0F172A]'
                }`}
              >
                <Icon className="h-4 w-4 shrink-0" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="border-t border-[#E2E8F0] pt-3 px-2 space-y-1.5 text-[11px] text-[#64748B]">
          <div className="flex items-center justify-between font-mono tabular-nums">
            <span>Öğrenilen Kavram</span>
            <span className="font-semibold text-[#0F172A]">{openConcepts.length}</span>
          </div>
          <div className="flex items-center justify-between font-mono tabular-nums">
            <span>Donanım</span>
            <span className="text-[#475569]">Yerel CPU · GPU Yok</span>
          </div>
        </div>
      </aside>

      {/* Mobil Yatay Tek Satır Modül Şeridi */}
      <div className="no-scrollbar flex items-center gap-1 overflow-x-auto border-b border-[#E2E8F0] pb-1 lg:hidden">
        {RAIL_MODULES.map((item) => {
          const active = module === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => {
                setNotice(null);
                setModule(item.id);
              }}
              className={`whitespace-nowrap shrink-0 border-b-2 px-3 py-2 text-xs font-semibold transition-colors ${
                active
                  ? 'border-[#2563EB] text-[#2563EB]'
                  : 'border-transparent text-[#64748B]'
              }`}
            >
              {item.shortLabel}
            </button>
          );
        })}
      </div>

      {/* Ana İçerik Alanı */}
      <div className="min-w-0 space-y-5">
        {notice && (
          <div
            className={`rounded-xl border px-4 py-2.5 text-xs ${
              notice.kind === 'ok'
                ? 'border-[#BBF7D0] bg-[#F0FDF4] text-[#166534]'
                : 'border-[#FECACA] bg-[#FEF2F2] text-[#991B1B]'
            }`}
          >
            {notice.text}
          </div>
        )}

        {/* MODÜL 1: CANLI ÖĞRENME & GENELLEME KANITI (Varsayılan Açılış Ekranı) */}
        {module === 'live' && (
          <div className="space-y-5">
            <div className="flex flex-wrap items-end justify-between gap-3">
              <div>
                <h1 className="font-display text-2xl font-bold tracking-tight text-[#0F172A]">
                  Gerçek Öğrenme &amp; Genelleme
                </h1>
                <p className="mt-1 text-sm text-[#475569]">
                  Birebir arama kestirmesi yok: her kavram 2-katmanlı SiLU sinir ağı ve GPT ağırlıklarına
                  gerçek gradyan inişiyle yazılır, görülmemiş parafraz üzerinde ölçülür.
                </p>
              </div>
              <button
                type="button"
                onClick={() => void fetchConcepts()}
                className="inline-flex items-center gap-1.5 rounded-lg border border-[#CBD5E1] bg-white px-3 py-1.5 text-xs font-medium text-[#334155] hover:bg-[#F8FAFC]"
              >
                <RefreshCw className="h-3.5 w-3.5" />
                <span>Yenile</span>
              </button>
            </div>

            <div className="grid grid-cols-1 gap-5 xl:grid-cols-2 items-start">
              {/* Sol: Canlı Öğret + Canlı Sor */}
              <div className="space-y-5">
                <section className="rounded-xl border border-[#E2E8F0] bg-white p-5 space-y-4">
                  <div>
                    <h2 className="font-display text-base font-semibold text-[#0F172A]">
                      Ağırlıklara Canlı Öğret
                    </h2>
                    <p className="mt-0.5 text-xs text-[#64748B]">
                      Kontrastlı SiLU MLP backpropagation + dinamik 0 &lt;UNK&gt; BPE + deneyim tekrarı.
                    </p>
                  </div>

                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                    <label className="sm:col-span-2 text-xs font-medium text-[#334155]">
                      <span className="mb-1 block">Kavram veya Soru</span>
                      <input
                        type="text"
                        value={openTeachInput}
                        onChange={(e) => setOpenTeachInput(e.target.value)}
                        placeholder="Örn: kuantum dolanıklık nedir"
                        className="w-full rounded-lg border border-[#CBD5E1] bg-white px-3 py-2 text-sm text-[#0F172A] focus:border-[#2563EB] focus:outline-none"
                      />
                    </label>
                    <label className="text-xs font-medium text-[#334155]">
                      <span className="mb-1 block">Alan</span>
                      <input
                        type="text"
                        value={openTeachCategory}
                        onChange={(e) => setOpenTeachCategory(e.target.value)}
                        placeholder="fizik / bilim"
                        className="w-full rounded-lg border border-[#CBD5E1] bg-white px-3 py-2 text-sm text-[#0F172A] focus:border-[#2563EB] focus:outline-none"
                      />
                    </label>
                    <label className="sm:col-span-3 text-xs font-medium text-[#334155]">
                      <span className="mb-1 block">Öğretilecek Yanıt / Bilgi</span>
                      <textarea
                        rows={3}
                        value={openTeachAnswer}
                        onChange={(e) => setOpenTeachAnswer(e.target.value)}
                        placeholder="Örn: İki parçacığın durumlarının mesafeden bağımsız birbirine bağlı kalmasıdır."
                        className="w-full rounded-lg border border-[#CBD5E1] bg-white p-3 text-sm text-[#0F172A] focus:border-[#2563EB] focus:outline-none"
                      />
                    </label>
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
                    <div className="flex flex-wrap items-center gap-4 text-xs text-[#475569]">
                      <label className="flex items-center gap-1.5">
                        <span>Adım</span>
                        <input
                          type="number"
                          min={2}
                          max={24}
                          value={openTeachSteps}
                          onChange={(e) => setOpenTeachSteps(Math.max(2, Math.min(24, Number(e.target.value) || 8)))}
                          className="w-14 rounded-md border border-[#CBD5E1] px-2 py-1 font-mono text-xs tabular-nums"
                        />
                      </label>
                      <label className="inline-flex cursor-pointer items-center gap-2 text-[#334155]">
                        <input
                          type="checkbox"
                          checked={openSyncGpt}
                          onChange={(e) => setOpenSyncGpt(e.target.checked)}
                          className="h-3.5 w-3.5 accent-[#2563EB]"
                        />
                        <span>GPT ağırlıklarını senkron eğit</span>
                      </label>
                    </div>

                    <button
                      type="button"
                      disabled={busy || !openTeachInput.trim() || !openTeachAnswer.trim()}
                      onClick={() => void handleOpenTeach()}
                      className="inline-flex items-center gap-1.5 rounded-lg bg-[#2563EB] px-4 py-2 text-xs font-semibold text-white hover:bg-[#1D4ED8] disabled:opacity-50"
                    >
                      <Sparkles className="h-3.5 w-3.5" />
                      <span>{busy ? 'Eğitiliyor…' : 'Eğit & Kaydet'}</span>
                    </button>
                  </div>
                </section>

                <section className="rounded-xl border border-[#E2E8F0] bg-white p-5 space-y-3">
                  <div>
                    <h2 className="font-display text-base font-semibold text-[#0F172A]">
                      Sor &amp; Genellemeyi Test Et
                    </h2>
                    <p className="mt-0.5 text-xs text-[#64748B]">
                      Kelimelerin yerini değiştirerek sorun. Öğretilmeyen girdilerde dürüstçe reddeder.
                    </p>
                  </div>

                  <div className="flex flex-wrap gap-2">
                    <input
                      type="text"
                      value={openAskQuery}
                      onChange={(e) => setOpenAskQuery(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter') void handleOpenAsk();
                      }}
                      placeholder="Örn: dolanıklık kuantum özeti"
                      className="min-w-[200px] flex-1 rounded-lg border border-[#CBD5E1] bg-white px-3 py-2 text-sm text-[#0F172A] focus:border-[#2563EB] focus:outline-none"
                    />
                    <button
                      type="button"
                      disabled={busy || !openAskQuery.trim()}
                      onClick={() => void handleOpenAsk()}
                      className="inline-flex items-center gap-1.5 rounded-lg bg-[#0F172A] px-4 py-2 text-xs font-semibold text-white hover:bg-[#1E293B] disabled:opacity-50"
                    >
                      <Search className="h-3.5 w-3.5" />
                      <span>Test Et</span>
                    </button>
                  </div>

                  {openAskResult && (
                    <div
                      className={`rounded-lg border p-3.5 text-xs space-y-2 ${
                        openAskResult.source === 'open-concept'
                          ? 'border-[#BBF7D0] bg-[#F0FDF4] text-[#14532D]'
                          : openAskResult.source === 'code-intelligence'
                          ? 'border-[#BFDBFE] bg-[#EFF6FF] text-[#1E3A8A]'
                          : 'border-[#FDE68A] bg-[#FFFBEB] text-[#78350F]'
                      }`}
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px] font-semibold">
                        <span>
                          {openAskResult.source === 'open-concept'
                            ? '2-Katmanlı Sinirsel Kavram'
                            : openAskResult.source === 'code-intelligence'
                            ? 'Kod Zekası'
                            : 'Open-Set Reddi (Öğretilmedi)'}
                        </span>
                        <span className="tabular-nums">
                          Skor %{Math.round(openAskResult.confidence * 100)}
                          {openAskResult.matchedConcept?.denseNeuralSimilarity !== undefined &&
                            ` · MLP ${(openAskResult.matchedConcept.denseNeuralSimilarity * 100).toFixed(0)}% · Proto ${(openAskResult.matchedConcept.neuralSimilarity * 100).toFixed(0)}%`}
                        </span>
                      </div>
                      <p className="text-sm leading-relaxed">{openAskResult.answer}</p>
                      {openAskResult.gptContinuation && (
                        <div className="border-t border-black/10 pt-2 font-mono text-[11px] text-[#334155]">
                          <span className="font-sans font-semibold text-[#0F172A]">GPT Devamı: </span>
                          {openAskResult.gptContinuation}
                        </div>
                      )}
                    </div>
                  )}
                </section>
              </div>

              {/* Sağ: Gerçek Öğrenme Telemetrisi (Kanıt Ekranı) */}
              <section className="rounded-xl border border-[#E2E8F0] bg-white p-5 space-y-4">
                <div>
                  <h2 className="font-display text-base font-semibold text-[#0F172A]">
                    Gerçek Öğrenme Kanıtı
                  </h2>
                  <p className="mt-0.5 text-xs text-[#64748B]">
                    Son eğitim turunun ağırlık değişimi, görülmemiş parafraz skoru ve token doğruluğu.
                  </p>
                </div>

                {!openTeachResult ? (
                  <div className="rounded-lg border border-dashed border-[#CBD5E1] bg-[#F8FAFC] px-4 py-10 text-center text-xs leading-relaxed text-[#64748B]">
                    Soldaki formdan bir kavram eğitildiğinde kayıp düşüşü, görülmemiş parafraz
                    genellemesi ve ağırlık hareketi (<span className="font-mono">||ΔW||₂</span>) burada canlı ölçülür.
                  </div>
                ) : (
                  <div className="space-y-4">
                    <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
                      <div className="border-b border-[#E2E8F0] pb-2.5">
                        <div className="text-[11px] text-[#64748B]">Kontrast Kaybı</div>
                        <div className="mt-1 font-mono text-sm font-bold tabular-nums text-[#2563EB]">
                          {openTeachResult.lossBefore.toFixed(3)} → {openTeachResult.lossAfter.toFixed(3)}
                        </div>
                      </div>
                      <div className="border-b border-[#E2E8F0] pb-2.5">
                        <div className="text-[11px] text-[#64748B]">Görülmemiş Parafraz</div>
                        <div className="mt-1 font-mono text-sm font-bold tabular-nums text-[#15803D]">
                          {openTeachResult.paraphraseSimBefore !== undefined && openTeachResult.paraphraseSimAfter !== undefined
                            ? `${openTeachResult.paraphraseSimBefore.toFixed(2)} → ${openTeachResult.paraphraseSimAfter.toFixed(2)}`
                            : '—'}
                        </div>
                      </div>
                      <div className="border-b border-[#E2E8F0] pb-2.5">
                        <div className="text-[11px] text-[#64748B]">MLP Ağırlık ||ΔW||₂</div>
                        <div className="mt-1 font-mono text-sm font-bold tabular-nums text-[#0F172A]">
                          {openTeachResult.neuralWeightDelta !== undefined
                            ? openTeachResult.neuralWeightDelta.toFixed(4)
                            : '—'}
                        </div>
                      </div>
                      <div className="border-b border-[#E2E8F0] pb-2.5">
                        <div className="text-[11px] text-[#64748B]">GPT Hedef Kaybı</div>
                        <div className="mt-1 font-mono text-sm font-bold tabular-nums text-[#2563EB]">
                          {openTeachResult.transformerSync
                            ? `${openTeachResult.transformerSync.targetLossBefore.toFixed(3)} → ${openTeachResult.transformerSync.targetLossAfter.toFixed(3)}`
                            : 'Kapalı'}
                        </div>
                      </div>
                      <div className="border-b border-[#E2E8F0] pb-2.5">
                        <div className="text-[11px] text-[#64748B]">GPT Parafraz Kaybı</div>
                        <div className="mt-1 font-mono text-sm font-bold tabular-nums text-[#0F172A]">
                          {openTeachResult.transformerSync?.heldOutLossBefore !== undefined &&
                          openTeachResult.transformerSync?.heldOutLossAfter !== undefined
                            ? `${openTeachResult.transformerSync.heldOutLossBefore.toFixed(3)} → ${openTeachResult.transformerSync.heldOutLossAfter.toFixed(3)}`
                            : '—'}
                        </div>
                      </div>
                      <div className="border-b border-[#E2E8F0] pb-2.5">
                        <div className="text-[11px] text-[#64748B]">Token Doğruluğu</div>
                        <div className="mt-1 font-mono text-sm font-bold tabular-nums text-[#15803D]">
                          {openTeachResult.transformerSync?.tokenAccuracyBefore !== undefined &&
                          openTeachResult.transformerSync?.tokenAccuracyAfter !== undefined
                            ? `%${(openTeachResult.transformerSync.tokenAccuracyBefore * 100).toFixed(1)} → %${(openTeachResult.transformerSync.tokenAccuracyAfter * 100).toFixed(1)}`
                            : '—'}
                        </div>
                      </div>
                    </div>

                    {openTeachResult.transformerSync && (
                      <div className="space-y-1.5 text-xs text-[#334155]">
                        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 font-mono text-[11px] text-[#64748B] tabular-nums">
                          <span>Sözlük {openTeachResult.transformerSync.vocabSizeAfter}</span>
                          <span>·</span>
                          <span>+{openTeachResult.transformerSync.newTokensAdded} token</span>
                          <span>·</span>
                          <span>UNK {openTeachResult.transformerSync.unkCount}</span>
                          <span>·</span>
                          <span>
                            GPT ||Δθ||₂ {(openTeachResult.transformerSync.weightDeltaNorm ?? 0).toFixed(3)}
                          </span>
                        </div>
                        <div className="rounded-lg bg-[#F8FAFC] px-3 py-2 font-mono text-[11px] text-[#0F172A]">
                          <span className="font-sans font-medium text-[#64748B]">Üretim: </span>
                          {openTeachResult.transformerSync.generatedPreview}
                        </div>
                      </div>
                    )}
                  </div>
                )}

                <div className="border-t border-[#E2E8F0] pt-4">
                  <div className="mb-2 flex items-center justify-between">
                    <h3 className="text-xs font-semibold text-[#0F172A]">
                      Öğretilen Kavramlar ({openConcepts.length})
                    </h3>
                  </div>
                  {openConcepts.length === 0 ? (
                    <p className="text-xs text-[#64748B]">Henüz kayıtlı kavram yok.</p>
                  ) : (
                    <div className="max-h-72 divide-y divide-[#F1F5F9] overflow-y-auto">
                      {openConcepts.map((c) => (
                        <div key={c.id} className="flex items-start justify-between gap-3 py-2.5 text-xs">
                          <div className="min-w-0">
                            <div className="font-semibold text-[#0F172A]">{c.inputText}</div>
                            <p className="mt-0.5 line-clamp-2 text-[#475569]">{c.answerText}</p>
                            <div className="mt-1 font-mono text-[10px] text-[#64748B] tabular-nums">
                              {c.category} · loss {c.lastLoss.toFixed(3)} · ×{c.trainedCount}
                            </div>
                          </div>
                          <div className="flex shrink-0 items-center gap-1.5">
                            <button
                              type="button"
                              onClick={() => {
                                setOpenAskQuery(c.inputText);
                                void handleOpenAsk(c.inputText);
                              }}
                              className="rounded-md border border-[#CBD5E1] px-2 py-1 text-[11px] font-medium text-[#2563EB] hover:bg-[#EFF6FF]"
                            >
                              Sor
                            </button>
                            <button
                              type="button"
                              disabled={busy}
                              onClick={() => void handleDeleteOpenConcept(c.id)}
                              aria-label={`${c.inputText} kavramını sil`}
                              className="rounded-md p-1 text-[#94A3B8] hover:bg-[#FEF2F2] hover:text-[#991B1B]"
                            >
                              <Trash2 className="h-3.5 w-3.5" />
                            </button>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </section>
            </div>
          </div>
        )}

        {/* MODÜL 2–5: Birleşik TransformerLab (Tek Seviyeli Kontrol) */}
        {(module === 'gpt' || module === 'frontier' || module === 'posttrain' || module === 'lab') && (
          <div className="space-y-4">
            {module === 'lab' && (
              <div className="no-scrollbar flex items-center gap-1 overflow-x-auto border-b border-[#E2E8F0]">
                {(
                  [
                    { id: 'inspect', label: 'Matris İnceleme' },
                    { id: 'micro', label: 'Sayısal Mikro Lab' },
                    { id: 'benchmark', label: 'Ölçekleme Benchmarkı' },
                    { id: 'guide', label: 'Teknik Rehber' },
                  ] as Array<{ id: TransformerLabSection; label: string }>
                ).map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => setLabSection(item.id)}
                    className={`whitespace-nowrap shrink-0 border-b-2 px-3 py-2 text-xs font-semibold transition-colors ${
                      labSection === item.id
                        ? 'border-[#2563EB] text-[#2563EB]'
                        : 'border-transparent text-[#64748B] hover:text-[#0F172A]'
                    }`}
                  >
                    {item.label}
                  </button>
                ))}
              </div>
            )}

            <TransformerLab externalTab={activeTransformerTab} hideInternalTabs />
          </div>
        )}

        {/* MODÜL 6: Kod Öz-Evrimi, Beceri Öğretimi ve SQLite Yedek */}
        {module === 'evolution' && (
          <div className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h1 className="font-display text-xl font-bold text-[#0F172A]">
                  Kod Öz-Evrimi &amp; Hafıza
                </h1>
                <p className="mt-0.5 text-xs text-[#64748B]">
                  A1–A7 geri bildirimlerinden öğrenen nöro-sembolik sınıflandırıcı, epizodik hafıza ve onarım kuralları.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  disabled={loading || busy}
                  onClick={() => void fetchStatus()}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-[#CBD5E1] bg-white px-3 py-1.5 text-xs font-medium text-[#334155] hover:bg-[#F8FAFC] disabled:opacity-50"
                >
                  <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
                  <span>Yenile</span>
                </button>
                <button
                  type="button"
                  disabled={busy || !status}
                  onClick={() => void handleEvolve()}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-[#2563EB] px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-[#1D4ED8] disabled:opacity-50"
                >
                  <Sparkles className="h-3.5 w-3.5" />
                  <span>{busy ? 'Çalışıyor…' : 'Öz-Evrim Çalıştır'}</span>
                </button>
              </div>
            </div>

            <div className="no-scrollbar flex items-center gap-1 overflow-x-auto border-b border-[#E2E8F0]">
              {(
                [
                  { id: 'overview', label: 'Evrim Grafiği' },
                  { id: 'query', label: 'Sınıf Sorgula' },
                  { id: 'teach', label: 'Kod Becerisi Öğret' },
                  { id: 'memory', label: 'Kayıtlar & Yedek' },
                ] as Array<{ id: EvolutionSubView; label: string }>
              ).map((t) => (
                <button
                  key={t.id}
                  type="button"
                  onClick={() => setEvoView(t.id)}
                  className={`whitespace-nowrap shrink-0 border-b-2 px-3 py-2 text-xs font-semibold transition-colors ${
                    evoView === t.id
                      ? 'border-[#2563EB] text-[#2563EB]'
                      : 'border-transparent text-[#64748B] hover:text-[#0F172A]'
                  }`}
                >
                  {t.label}
                </button>
              ))}
            </div>

            {!status ? (
              <div className="flex flex-col items-center justify-center gap-3 rounded-xl border border-[#E2E8F0] bg-white p-8 text-center text-sm text-[#64748B]">
                <span>{loading ? 'Evrim verileri yükleniyor…' : 'Durum verisi alınamadı.'}</span>
                {!loading && (
                  <button
                    type="button"
                    onClick={() => void fetchStatus()}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-[#CBD5E1] bg-white px-3 py-1.5 text-xs font-semibold text-[#0F172A]"
                  >
                    <RefreshCw className="h-3.5 w-3.5" />
                    <span>Tekrar Dene</span>
                  </button>
                )}
              </div>
            ) : (
              <>
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
                  <div className="rounded-xl border border-[#E2E8F0] bg-white p-3.5">
                    <div className="text-[11px] text-[#64748B]">Nesil</div>
                    <div className="mt-1 font-mono text-lg font-bold tabular-nums text-[#0F172A]">G{status.generation}</div>
                    <div className="text-[10px] text-[#64748B]">{status.classCount} sınıf</div>
                  </div>
                  <div className="rounded-xl border border-[#E2E8F0] bg-white p-3.5">
                    <div className="text-[11px] text-[#64748B]">Val Doğruluk</div>
                    <div className="mt-1 font-mono text-lg font-bold tabular-nums text-[#2563EB]">
                      %{Math.round(status.valAccuracy * 100)}
                    </div>
                    <div className="text-[10px] text-[#64748B]">Kayıp {status.trainLoss.toFixed(3)}</div>
                  </div>
                  <div className="rounded-xl border border-[#E2E8F0] bg-white p-3.5">
                    <div className="text-[11px] text-[#64748B]">A1 Kıyaslama</div>
                    <div className="mt-1 font-mono text-lg font-bold tabular-nums text-[#15803D]">
                      %{Math.round(status.a1BenchmarkPassRate * 100)}
                    </div>
                    <div className="text-[10px] text-[#64748B]">Temiz oran</div>
                  </div>
                  <div className="rounded-xl border border-[#E2E8F0] bg-white p-3.5">
                    <div className="text-[11px] text-[#64748B]">Epizodik</div>
                    <div className="mt-1 font-mono text-lg font-bold tabular-nums text-[#0F172A]">{status.totalEpisodes}</div>
                    <div className="text-[10px] text-[#64748B]">{status.taughtEpisodes} özel</div>
                  </div>
                  <div className="rounded-xl border border-[#E2E8F0] bg-white p-3.5">
                    <div className="text-[11px] text-[#64748B]">Onarım Kuralı</div>
                    <div className="mt-1 font-mono text-lg font-bold tabular-nums text-[#0F172A]">{status.learnedFixRules}</div>
                    <div className="text-[10px] text-[#64748B]">Bayesçi</div>
                  </div>
                  <div className="rounded-xl border border-[#E2E8F0] bg-white p-3.5">
                    <div className="text-[11px] text-[#64748B]">Örnek Adımı</div>
                    <div className="mt-1 font-mono text-lg font-bold tabular-nums text-[#0F172A]">{status.totalSamplesTrained}</div>
                    <div className="text-[10px] text-[#64748B]">+{status.positiveFeedbackCount} / -{status.negativeFeedbackCount}</div>
                  </div>
                </div>

                {evoView === 'overview' && (
                  <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
                    <div className="space-y-4 rounded-xl border border-[#E2E8F0] bg-white p-4 lg:col-span-2">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="text-sm font-semibold text-[#0F172A]">Eğitim &amp; Evrim Eğrisi</div>
                        <div className="flex items-center gap-3 text-xs text-[#475569]">
                          <label className="flex items-center gap-1.5">
                            <span>Epoch</span>
                            <input
                              type="number"
                              min={1}
                              max={30}
                              value={epochs}
                              onChange={(e) => setEpochs(Math.max(1, Math.min(30, Number(e.target.value) || 1)))}
                              className="w-14 rounded-md border border-[#CBD5E1] px-1.5 py-0.5 font-mono text-xs tabular-nums"
                            />
                          </label>
                          <label className="flex items-center gap-1.5">
                            <span>Mutasyon</span>
                            <input
                              type="number"
                              min={4}
                              max={40}
                              value={mutations}
                              onChange={(e) => setMutations(Math.max(4, Math.min(40, Number(e.target.value) || 4)))}
                              className="w-14 rounded-md border border-[#CBD5E1] px-1.5 py-0.5 font-mono text-xs tabular-nums"
                            />
                          </label>
                        </div>
                      </div>
                      <EvolutionChart runs={status.evolutionRuns} />
                      {lastRun && (
                        <div className="rounded-lg bg-[#F8FAFC] p-3 text-xs text-[#334155]">
                          {lastRun.notes} · A1: {lastRun.a1CleanCount}/{lastRun.a1TotalCount}
                        </div>
                      )}
                      <div className="max-h-56 overflow-y-auto rounded-lg border border-[#E2E8F0]">
                        <table className="w-full text-left text-xs">
                          <thead className="sticky top-0 bg-[#F8FAFC] text-[11px] text-[#64748B]">
                            <tr>
                              <th className="px-3 py-2 font-medium">Nesil</th>
                              <th className="px-3 py-2 font-medium">Kayıp</th>
                              <th className="px-3 py-2 font-medium">Doğruluk</th>
                              <th className="px-3 py-2 font-medium">A1</th>
                              <th className="px-3 py-2 font-medium">Durum</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-[#F1F5F9] font-mono tabular-nums">
                            {[...status.evolutionRuns].reverse().map((r) => (
                              <tr key={r.id}>
                                <td className="px-3 py-2 font-semibold text-[#0F172A]">G{r.generation}</td>
                                <td className="px-3 py-2 text-[#475569]">
                                  {r.trainLossBefore.toFixed(3)} → {r.trainLossAfter.toFixed(3)}
                                </td>
                                <td className="px-3 py-2 text-[#2563EB]">%{Math.round(r.valAccuracyAfter * 100)}</td>
                                <td className="px-3 py-2 text-[#15803D]">{r.a1CleanCount}/{r.a1TotalCount}</td>
                                <td className="px-3 py-2 font-sans text-[11px] text-[#475569]">
                                  {r.promoted ? 'Onaylandı' : 'Korundu'}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>

                    <div className="space-y-4">
                      <div className="rounded-xl border border-[#E2E8F0] bg-white p-4">
                        <h3 className="text-sm font-semibold text-[#0F172A]">Kullanıcı Tercihleri</h3>
                        {status.preferences.length === 0 ? (
                          <p className="mt-2 text-xs text-[#64748B]">Henüz kayıtlı tercih yok.</p>
                        ) : (
                          <div className="mt-2 divide-y divide-[#F1F5F9]">
                            {status.preferences.map((p) => (
                              <div key={p.key} className="flex items-center justify-between py-2 text-xs">
                                <div>
                                  <div className="font-mono text-[#0F172A]">{p.key}</div>
                                  <div className="text-[11px] text-[#64748B]">{p.value}</div>
                                </div>
                                <span className="font-mono tabular-nums text-[#2563EB]">
                                  {p.score.toFixed(2)} ({p.evidenceCount})
                                </span>
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                      <div className="rounded-xl border border-[#E2E8F0] bg-white p-4">
                        <h3 className="text-sm font-semibold text-[#0F172A]">Güçlü Nöron Sınıfları</h3>
                        <div className="mt-2 max-h-64 divide-y divide-[#F1F5F9] overflow-y-auto">
                          {status.topClasses.map((cls) => (
                            <div key={`${cls.language}-${cls.archetype}`} className="flex items-center justify-between py-2 text-xs">
                              <div className="min-w-0">
                                <div className="truncate font-mono font-medium text-[#0F172A]">{cls.archetype}</div>
                                <div className="text-[11px] text-[#64748B]">{cls.language}</div>
                              </div>
                              <div className="text-right font-mono text-[11px] tabular-nums text-[#475569]">
                                {cls.sampleCount} · ‖w‖ {cls.avgWeightNorm.toFixed(2)}
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                    </div>
                  </div>
                )}

                {evoView === 'query' && (
                  <div className="space-y-4 rounded-xl border border-[#E2E8F0] bg-white p-5">
                    <div className="flex flex-wrap gap-2">
                      <input
                        type="text"
                        value={queryText}
                        onChange={(e) => setQueryText(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter') void handleQuery();
                        }}
                        className="min-w-[220px] flex-1 rounded-lg border border-[#CBD5E1] px-3 py-2 text-sm focus:border-[#2563EB] focus:outline-none"
                      />
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => void handleQuery()}
                        className="inline-flex items-center gap-1.5 rounded-lg bg-[#0F172A] px-4 py-2 text-xs font-semibold text-white"
                      >
                        <Search className="h-3.5 w-3.5" />
                        <span>Sorgula</span>
                      </button>
                    </div>
                    {queryResult && (
                      <div className="space-y-4">
                        <div className="rounded-lg border border-[#BFDBFE] bg-[#EFF6FF] p-3 text-xs text-[#1E3A8A]">
                          {queryResult.answer}
                        </div>
                        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                          <div className="space-y-2">
                            <h4 className="text-xs font-semibold text-[#0F172A]">Softmax Olasılıkları</h4>
                            {queryResult.topCandidates.map((c) => {
                              const pct = Math.round(c.probability * 100);
                              return (
                                <div key={`${c.language}-${c.archetype}`} className="text-xs">
                                  <div className="mb-0.5 flex justify-between font-mono">
                                    <span>{c.language} / {c.archetype}</span>
                                    <span className="tabular-nums text-[#2563EB]">%{pct}</span>
                                  </div>
                                  <div className="h-1.5 w-full overflow-hidden rounded bg-[#E2E8F0]">
                                    <div className="h-full bg-[#2563EB]" style={{ width: `${Math.max(2, pct)}%` }} />
                                  </div>
                                </div>
                              );
                            })}
                          </div>
                          <div className="space-y-2">
                            <h4 className="text-xs font-semibold text-[#0F172A]">Yakın Hafıza Kayıtları</h4>
                            {queryResult.recalled.map((ep) => (
                              <div key={ep.id} className="rounded-lg border border-[#E2E8F0] p-2.5 text-xs">
                                <div className="flex justify-between gap-2 font-semibold text-[#0F172A]">
                                  <span>{ep.title}</span>
                                  <span className="font-mono text-[#15803D]">%{Math.round(ep.score * 100)}</span>
                                </div>
                                <div className="mt-0.5 font-mono text-[10px] text-[#64748B]">
                                  {ep.language}/{ep.archetype} · cos {ep.cosineScore.toFixed(2)} · bm25 {ep.bm25Score.toFixed(2)}
                                </div>
                              </div>
                            ))}
                          </div>
                        </div>
                      </div>
                    )}
                  </div>
                )}

                {evoView === 'teach' && (
                  <div className="space-y-4 rounded-xl border border-[#E2E8F0] bg-white p-5">
                    <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
                      <input
                        type="text"
                        value={teachPrompt}
                        onChange={(e) => setTeachPrompt(e.target.value)}
                        placeholder="Örnek istek (ör: DNA dizilim analizi laboratuvarı)"
                        className="md:col-span-3 rounded-lg border border-[#CBD5E1] px-3 py-2 text-sm"
                      />
                      <input
                        type="text"
                        value={teachTitle}
                        onChange={(e) => setTeachTitle(e.target.value)}
                        placeholder="Başlık"
                        className="rounded-lg border border-[#CBD5E1] px-3 py-2 text-sm"
                      />
                      <select
                        value={teachLang}
                        onChange={(e) => setTeachLang(e.target.value as LangOption)}
                        className="rounded-lg border border-[#CBD5E1] bg-white px-3 py-2 text-sm"
                      >
                        <option value="HTML">HTML</option>
                        <option value="JavaScript">JavaScript</option>
                        <option value="TypeScript">TypeScript</option>
                        <option value="Python">Python</option>
                        <option value="SQL">SQL</option>
                      </select>
                      <input
                        list="brain-archetypes"
                        value={teachArchetype}
                        onChange={(e) => setTeachArchetype(e.target.value)}
                        className="rounded-lg border border-[#CBD5E1] px-3 py-2 font-mono text-sm"
                      />
                      <datalist id="brain-archetypes">
                        {ARCHETYPE_OPTIONS.map((a) => (
                          <option key={a} value={a} />
                        ))}
                      </datalist>
                      <textarea
                        rows={4}
                        value={teachCode}
                        onChange={(e) => setTeachCode(e.target.value)}
                        placeholder="Özel kod şablonu (isteğe bağlı)"
                        className="md:col-span-3 rounded-lg border border-[#CBD5E1] p-2.5 font-mono text-xs"
                      />
                    </div>
                    <div className="grid grid-cols-1 gap-2.5 border-t border-[#E2E8F0] pt-3 md:grid-cols-4">
                      <input
                        type="text"
                        value={teachRuleId}
                        onChange={(e) => setTeachRuleId(e.target.value)}
                        placeholder="Kural ID"
                        className="rounded-lg border border-[#CBD5E1] px-2.5 py-1.5 font-mono text-xs"
                      />
                      <input
                        type="text"
                        value={teachBefore}
                        onChange={(e) => setTeachBefore(e.target.value)}
                        placeholder="Hatalı kalıp"
                        className="rounded-lg border border-[#CBD5E1] px-2.5 py-1.5 font-mono text-xs"
                      />
                      <input
                        type="text"
                        value={teachAfter}
                        onChange={(e) => setTeachAfter(e.target.value)}
                        placeholder="Güvenli karşılık"
                        className="rounded-lg border border-[#CBD5E1] px-2.5 py-1.5 font-mono text-xs"
                      />
                      <input
                        type="text"
                        value={teachDesc}
                        onChange={(e) => setTeachDesc(e.target.value)}
                        placeholder="Açıklama"
                        className="rounded-lg border border-[#CBD5E1] px-2.5 py-1.5 text-xs"
                      />
                    </div>
                    <div className="flex justify-end">
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => void handleTeach()}
                        className="inline-flex items-center gap-1.5 rounded-lg bg-[#2563EB] px-4 py-2 text-xs font-semibold text-white hover:bg-[#1D4ED8] disabled:opacity-50"
                      >
                        <Sparkles className="h-3.5 w-3.5" />
                        <span>Beceriyi Öğret</span>
                      </button>
                    </div>
                  </div>
                )}

                {evoView === 'memory' && (
                  <div className="space-y-4">
                    <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#E2E8F0] bg-white p-4">
                      <div className="text-xs text-[#475569]">SQLite yerel yedeği dışa/içe aktar veya sıfırla.</div>
                      <div className="flex flex-wrap items-center gap-2">
                        <button
                          type="button"
                          onClick={() => void handleExport()}
                          className="inline-flex items-center gap-1.5 rounded-lg border border-[#CBD5E1] bg-white px-3 py-1.5 text-xs font-medium"
                        >
                          <Download className="h-3.5 w-3.5" />
                          <span>Dışa Aktar</span>
                        </button>
                        <button
                          type="button"
                          onClick={() => fileInputRef.current?.click()}
                          className="inline-flex items-center gap-1.5 rounded-lg border border-[#CBD5E1] bg-white px-3 py-1.5 text-xs font-medium"
                        >
                          <Upload className="h-3.5 w-3.5" />
                          <span>İçe Aktar</span>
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
                            className="inline-flex items-center gap-1.5 rounded-lg border border-[#FECACA] px-3 py-1.5 text-xs font-medium text-[#991B1B]"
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
                              className="rounded-lg bg-[#991B1B] px-3 py-1.5 text-xs font-semibold text-white"
                            >
                              Onayla
                            </button>
                            <button
                              type="button"
                              onClick={() => setConfirmReset(false)}
                              className="rounded-lg border border-[#CBD5E1] px-2.5 py-1.5 text-xs"
                            >
                              Vazgeç
                            </button>
                          </div>
                        )}
                      </div>
                    </div>

                    <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                      <div className="rounded-xl border border-[#E2E8F0] bg-white p-4">
                        <h4 className="mb-2 text-sm font-semibold text-[#0F172A]">Epizodik Kayıtlar</h4>
                        <div className="max-h-96 divide-y divide-[#F1F5F9] overflow-y-auto">
                          {status.recentEpisodes.map((ep) => (
                            <div key={ep.id} className="flex items-start justify-between gap-2 py-2.5 text-xs">
                              <div className="min-w-0">
                                <div className="font-semibold text-[#0F172A]">{ep.title}</div>
                                <div className="mt-0.5 line-clamp-2 text-[11px] text-[#475569]">{ep.prompt}</div>
                                <div className="mt-1 font-mono text-[10px] text-[#64748B]">
                                  {ep.language}/{ep.archetype} · {ep.source} · puan {ep.userRating}
                                </div>
                              </div>
                              <button
                                type="button"
                                disabled={busy}
                                onClick={() => void handleDeleteEpisode(ep.id)}
                                className="shrink-0 rounded p-1 text-[#94A3B8] hover:text-[#991B1B]"
                                aria-label={`${ep.title} kaydını sil`}
                              >
                                <Trash2 className="h-3.5 w-3.5" />
                              </button>
                            </div>
                          ))}
                        </div>
                      </div>

                      <div className="rounded-xl border border-[#E2E8F0] bg-white p-4">
                        <h4 className="mb-2 text-sm font-semibold text-[#0F172A]">Onarım Kuralları</h4>
                        <div className="max-h-96 divide-y divide-[#F1F5F9] overflow-y-auto">
                          {status.fixRules.map((rule) => (
                            <div key={rule.id} className="py-2.5 text-xs">
                              <div className="flex items-center justify-between gap-2 font-mono">
                                <span className="font-semibold text-[#0F172A]">{rule.language} · {rule.ruleId}</span>
                                <span className="tabular-nums text-[#15803D]">%{Math.round(rule.confidence * 100)}</span>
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
        )}
      </div>
    </div>
  );
}
