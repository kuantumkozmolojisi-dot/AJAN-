import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowRight,
  Cpu,
  Database,
  Download,
  Globe,
  Layers,
  MessageSquare,
  RefreshCw,
  RotateCcw,
  Search,
  Sparkles,
  Trash2,
  Upload,
} from 'lucide-react';
import type {
  BrainEvolutionRunRecord,
  BrainStatusSnapshot,
} from '../../shared/contracts';
import { TransformerLab } from './TransformerLab';
import { FrontierLab } from './FrontierLab';
import { NextGenChatPanel } from './NextGenChatPanel';
import { LearningCenterPanel } from './LearningCenterPanel';
import { fetchJsonSafe } from '../lib/safeFetch';

type WorkspaceTab = 'center' | 'chat' | 'learn' | 'frontier' | 'gpt' | 'memory';
type TeachMode = 'text' | 'qa';
type LangOption = 'HTML' | 'JavaScript' | 'TypeScript' | 'Python' | 'SQL';

interface KnowledgeFactItem {
  id: string;
  subject: string;
  subjectNorm: string;
  relation: string;
  object: string;
  objectNorm: string;
  confidence: number;
  evidenceText: string;
  updatedAt: string;
}

interface InferredFactItem {
  subject: string;
  relation: string;
  object: string;
  hops: number;
  confidence: number;
  chain: string[];
}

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

interface LearnTextResponse {
  factsLearned: KnowledgeFactItem[];
  inferredFacts: InferredFactItem[];
  conceptsUpdated: number;
  totalFacts: number;
  totalConcepts: number;
  durationMs: number;
  summary: string;
  status: BrainStatusSnapshot;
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
  factsLearned?: KnowledgeFactItem[];
  inferredFactsCount?: number;
  durationMs?: number;
  status: BrainStatusSnapshot;
}

interface OpenAskResponse {
  query: string;
  known: boolean;
  source: 'open-concept' | 'code-intelligence' | 'unknown';
  reasoningMode?: 'inferred' | 'composed' | 'recalled' | 'code' | 'unknown';
  reasoningChain?: string[];
  matchedFacts?: InferredFactItem[];
  relatedConcepts?: Array<{ inputText: string; category: string; similarity: number }>;
  confidence: number;
  answer: string;
  durationMs?: number;
  gptContinuation: string | null;
}

interface EvolveResponse extends BrainEvolutionRunRecord {
  valLossAfter: number;
  status: BrainStatusSnapshot;
}

const RELATION_LABEL: Record<string, string> = {
  IS_A: 'türüdür',
  HAS_PROPERTY: 'özelliği',
  CONTAINS: 'içerir',
  CAUSES: 'etkisi',
  HAS_PART: 'parçası',
  USED_FOR: 'amacı',
  LOCATED_IN: 'konumu',
  DEPENDS_ON: 'bağımlı',
  GENERAL: 'bilgi',
};

const MODE_LABEL: Record<string, string> = {
  inferred: 'Çıkarım',
  composed: 'Sentez',
  recalled: 'Hatırlama',
  code: 'Kod Zekası',
  unknown: 'Öğretilmedi',
};

const SAMPLE_PARAGRAPH =
  'Elma kırmızı ve tatlı bir meyvedir. Armut yeşil ve tatlı bir meyvedir. Meyveler vitamin içerir. Vitamin bağışıklığı güçlendirir.';

const QUICK_PROBES = [
  'Elma bağışıklığı güçlendirir mi?',
  'Elma ve armut ortak özelliği ne?',
  'Kırmızı meyve hangisi?',
  'Elma ne içerir?',
  'Elma mavi mi?',
];

export function SelfBrainPanel() {
  const [tab, setTab] = useState<WorkspaceTab>('center');
  const [teachMode, setTeachMode] = useState<TeachMode>('text');

  // State
  const [status, setStatus] = useState<BrainStatusSnapshot | null>(null);
  const [facts, setFacts] = useState<KnowledgeFactItem[]>([]);
  const [concepts, setConcepts] = useState<OpenConceptItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Free text learn
  const [freeText, setFreeText] = useState('');
  const [textCategory, setTextCategory] = useState('');
  const [syncGpt, setSyncGpt] = useState(false);
  const [teaching, setTeaching] = useState(false);
  const [lastLearnMsg, setLastLearnMsg] = useState<string | null>(null);
  const [lastInferredPreview, setLastInferredPreview] = useState<InferredFactItem[]>([]);
  const [lastTeachMetrics, setLastTeachMetrics] = useState<OpenTeachResponse | null>(null);

  // Q->A learn
  const [qaInput, setQaInput] = useState('');
  const [qaAnswer, setQaAnswer] = useState('');
  const [qaCategory, setQaCategory] = useState('genel');

  // Ask & Reasoning
  const [query, setQuery] = useState('');
  const [asking, setAsking] = useState(false);
  const [includeGptOnAsk, setIncludeGptOnAsk] = useState(false);
  const [askResult, setAskResult] = useState<OpenAskResponse | null>(null);
  const [factFilter, setFactFilter] = useState('');

  // Code Memory & Evolution
  const [evolving, setEvolving] = useState(false);
  const [evolveNotice, setEvolveNotice] = useState<string | null>(null);
  const [codePrompt, setCodePrompt] = useState('');
  const [codeArch, setCodeArch] = useState('universal-web-tool');
  const [codeLang, setCodeLang] = useState<LangOption>('JavaScript');
  const [codeBody, setCodeBody] = useState('');
  const [savingCode, setSavingCode] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const loadAll = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [stRes, cRes, fRes] = await Promise.all([
        fetchJsonSafe<BrainStatusSnapshot>('/api/brain/status'),
        fetchJsonSafe<{ concepts: OpenConceptItem[] }>('/api/brain/concepts'),
        fetchJsonSafe<{ facts: KnowledgeFactItem[] }>('/api/brain/facts'),
      ]);
      setStatus(stRes.data);
      setConcepts(cRes.data.concepts ?? []);
      setFacts(fRes.data.facts ?? []);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Veriler yüklenemedi.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  const refreshLists = useCallback(async () => {
    const [cRes, fRes] = await Promise.all([
      fetchJsonSafe<{ concepts: OpenConceptItem[] }>('/api/brain/concepts'),
      fetchJsonSafe<{ facts: KnowledgeFactItem[] }>('/api/brain/facts'),
    ]);
    setConcepts(cRes.data.concepts ?? []);
    setFacts(fRes.data.facts ?? []);
  }, []);

  const handleLearnText = async (overrideText?: string) => {
    const text = (overrideText ?? freeText).trim();
    if (text.length < 3 || teaching) return;
    setTeaching(true);
    setError(null);
    setLastTeachMetrics(null);
    try {
      const { data: res } = await fetchJsonSafe<LearnTextResponse>('/api/brain/learn-text', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          text,
          category: textCategory.trim() || undefined,
          steps: 6,
          syncTransformer: syncGpt,
        }),
      });
      setStatus(res.status);
      setLastLearnMsg(`${res.summary} (${res.durationMs} ms)`);
      setLastInferredPreview(res.inferredFacts ?? []);
      if (!overrideText) setFreeText('');
      await refreshLists();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Metin öğrenilemedi.');
    } finally {
      setTeaching(false);
    }
  };

  const handleTeachQa = async () => {
    const input = qaInput.trim();
    const answer = qaAnswer.trim();
    if (!input || !answer || teaching) return;
    setTeaching(true);
    setError(null);
    setLastInferredPreview([]);
    try {
      const { data: res } = await fetchJsonSafe<OpenTeachResponse>('/api/brain/teach-open', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          input,
          answer,
          category: qaCategory.trim() || 'genel',
          steps: 8,
          syncTransformer: syncGpt,
        }),
      });
      setStatus(res.status);
      setLastTeachMetrics(res);
      const factCount = res.factsLearned?.length ?? 0;
      const ms = res.durationMs ?? 0;
      setLastLearnMsg(
        `Öğrenildi${factCount > 0 ? ` · ${factCount} bilgi bağı çıkarıldı` : ''}${res.inferredFactsCount ? ` · ${res.inferredFactsCount} dolaylı çıkarım` : ''} (${ms} ms)`
      );
      setQaInput('');
      setQaAnswer('');
      await refreshLists();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Kavram öğretilemedi.');
    } finally {
      setTeaching(false);
    }
  };

  const handleAsk = async (overrideQuery?: string) => {
    const q = (overrideQuery ?? query).trim();
    if (!q || asking) return;
    if (overrideQuery) setQuery(overrideQuery);
    setAsking(true);
    setError(null);
    try {
      const { data: res } = await fetchJsonSafe<OpenAskResponse>('/api/brain/ask-open', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query: q,
          includeGpt: includeGptOnAsk,
        }),
      });
      setAskResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Sorgu yanıtlanamadı.');
    } finally {
      setAsking(false);
    }
  };

  const handleDeleteFact = async (id: string) => {
    try {
      const { data: res } = await fetchJsonSafe<{ facts: KnowledgeFactItem[] }>(`/api/brain/facts/${encodeURIComponent(id)}`, {
        method: 'DELETE',
      });
      setFacts(res.facts ?? []);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Bilgi bağı silinemedi.');
    }
  };

  const handleDeleteConcept = async (id: string) => {
    try {
      const { data: res } = await fetchJsonSafe<{ concepts: OpenConceptItem[]; facts: KnowledgeFactItem[] }>(
        `/api/brain/concepts/${encodeURIComponent(id)}`,
        { method: 'DELETE' }
      );
      setConcepts(res.concepts ?? []);
      setFacts(res.facts ?? []);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Kavram silinemedi.');
    }
  };

  const handleDeleteEpisode = async (id: string) => {
    try {
      const { data: res } = await fetchJsonSafe<{ status: BrainStatusSnapshot }>(
        `/api/brain/episodes/${encodeURIComponent(id)}`,
        { method: 'DELETE' }
      );
      setStatus(res.status);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Örnek silinemedi.');
    }
  };

  const handleEvolve = async () => {
    setEvolving(true);
    setError(null);
    setEvolveNotice(null);
    try {
      const { data: res } = await fetchJsonSafe<EvolveResponse>('/api/brain/evolve', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ epochs: 12, mutations: 6 }),
      });
      setStatus(res.status);
      setEvolveNotice(
        `Nesil ${res.generation} tamamlandı · Doğrulama doğruluğu %${Math.round(res.valAccuracyAfter * 100)} · Kayıp ${res.trainLossAfter.toFixed(3)}`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Eğitim döngüsü başarısız.');
    } finally {
      setEvolving(false);
    }
  };

  const handleSaveCodeMemory = async () => {
    if (!codePrompt.trim() || savingCode) return;
    setSavingCode(true);
    setError(null);
    try {
      const { data: res } = await fetchJsonSafe<{ status: BrainStatusSnapshot }>('/api/brain/teach', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          prompt: codePrompt.trim(),
          title: codePrompt.trim().slice(0, 48),
          archetype: codeArch.trim() || 'universal-web-tool',
          language: codeLang,
          code: codeBody,
        }),
      });
      setStatus(res.status);
      setCodePrompt('');
      setCodeBody('');
      setEvolveNotice('Kod kalıbı hafızaya kaydedildi ve ağ güncellendi.');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Kod kalıbı kaydedilemedi.');
    } finally {
      setSavingCode(false);
    }
  };

  const handleExport = async () => {
    try {
      const { data: snapshot } = await fetchJsonSafe<Record<string, unknown>>('/api/brain/export');
      const blob = new Blob([JSON.stringify(snapshot, null, 2)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `oz-zeka-yedek-nesil-${status?.generation ?? 1}.json`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Yedek dışa aktarılamadı.');
    }
  };

  const handleImportFile = async (file: File | undefined) => {
    if (!file) return;
    setError(null);
    try {
      const text = await file.text();
      const parsed = JSON.parse(text) as Record<string, unknown>;
      const { data: res } = await fetchJsonSafe<{ status: BrainStatusSnapshot }>('/api/brain/import', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(parsed),
      });
      setStatus(res.status);
      setEvolveNotice('Yedek dosyası içe aktarıldı.');
      await refreshLists();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Yedek dosyası geçersiz.');
    }
  };

  const handleReset = async () => {
    setError(null);
    try {
      const { data: res } = await fetchJsonSafe<{ status: BrainStatusSnapshot }>('/api/brain/reset', {
        method: 'POST',
      });
      setStatus(res.status);
      setFacts([]);
      setConcepts([]);
      setAskResult(null);
      setLastLearnMsg('Hafıza sıfırlandı.');
      setLastInferredPreview([]);
      setLastTeachMetrics(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Sıfırlama başarısız.');
    }
  };

  const filteredFacts = useMemo(() => {
    const q = factFilter.trim().toLocaleLowerCase('tr-TR');
    if (!q) return facts;
    return facts.filter(
      (f) =>
        f.subject.toLocaleLowerCase('tr-TR').includes(q) ||
        f.object.toLocaleLowerCase('tr-TR').includes(q) ||
        (RELATION_LABEL[f.relation] ?? f.relation).includes(q)
    );
  }, [facts, factFilter]);

  return (
    <div className="mx-auto w-full max-w-[1280px] space-y-6 px-4 py-5 sm:px-6">
      {/* Üst Başlık ve Sade Gezinme */}
      <header className="flex flex-col gap-4 border-b border-[#E2E8F0] pb-4 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="text-[22px] font-semibold tracking-tight text-[#0F172A]">
            Gerçek Öğrenme Merkezi
          </h1>
          <p className="mt-1 text-[13px] text-[#64748B] tabular-nums">
            Nesil {status?.generation ?? 1} · {facts.length} bilgi bağı · {concepts.length} kavram · API’siz yerel çıkarım
          </p>
        </div>

        <nav className="flex flex-wrap items-center gap-1 rounded-lg border border-[#E2E8F0] bg-[#F8FAFC] p-1">
          <button
            type="button"
            onClick={() => setTab('center')}
            className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 text-[13px] font-medium transition-colors ${
              tab === 'center'
                ? 'bg-white text-[#0F172A] shadow-sm'
                : 'text-[#64748B] hover:text-[#0F172A]'
            }`}
          >
            <Globe className="h-3.5 w-3.5" />
            Learning Center
          </button>
          <button
            type="button"
            onClick={() => setTab('chat')}
            className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 text-[13px] font-medium transition-colors ${
              tab === 'chat'
                ? 'bg-white text-[#0F172A] shadow-sm'
                : 'text-[#64748B] hover:text-[#0F172A]'
            }`}
          >
            <MessageSquare className="h-3.5 w-3.5" />
            Sohbet &amp; Öğren
          </button>
          <button
            type="button"
            onClick={() => setTab('learn')}
            className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 text-[13px] font-medium transition-colors ${
              tab === 'learn'
                ? 'bg-white text-[#0F172A] shadow-sm'
                : 'text-[#64748B] hover:text-[#0F172A]'
            }`}
          >
            <Sparkles className="h-3.5 w-3.5" />
            Bilgi Ağı
          </button>
          <button
            type="button"
            onClick={() => setTab('frontier')}
            className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 text-[13px] font-medium transition-colors ${
              tab === 'frontier'
                ? 'bg-white text-[#0F172A] shadow-sm'
                : 'text-[#64748B] hover:text-[#0F172A]'
            }`}
          >
            <Layers className="h-3.5 w-3.5" />
            İleri Motorlar
          </button>
          <button
            type="button"
            onClick={() => setTab('gpt')}
            className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 text-[13px] font-medium transition-colors ${
              tab === 'gpt'
                ? 'bg-white text-[#0F172A] shadow-sm'
                : 'text-[#64748B] hover:text-[#0F172A]'
            }`}
          >
            <Cpu className="h-3.5 w-3.5" />
            GPT &amp; Lab
          </button>
          <button
            type="button"
            onClick={() => setTab('memory')}
            className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 text-[13px] font-medium transition-colors ${
              tab === 'memory'
                ? 'bg-white text-[#0F172A] shadow-sm'
                : 'text-[#64748B] hover:text-[#0F172A]'
            }`}
          >
            <Database className="h-3.5 w-3.5" />
            Hafıza &amp; Yedek
          </button>
        </nav>
      </header>

      {error && (
        <div className="rounded-lg border border-[#FECACA] bg-[#FEF2F2] px-4 py-2.5 text-[13px] text-[#991B1B]">
          {error}
        </div>
      )}

      {/* TAB -1: AUTONOMOUS REAL LEARNING CENTER */}
      {tab === 'center' && (
        <LearningCenterPanel onKnowledgeChanged={() => void refreshLists()} />
      )}

      {/* TAB 0: YENİ NESİL SOHBET & SÜREKLİ ÖĞRENME */}
      {tab === 'chat' && (
        <NextGenChatPanel onKnowledgeChanged={() => void refreshLists()} />
      )}

      {/* TAB 1: BİLGİ AĞI */}
      {tab === 'learn' && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            {/* Sol: Öğret */}
            <section className="space-y-4 rounded-xl border border-[#E2E8F0] bg-white p-5 lg:col-span-6">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-[15px] font-semibold text-[#0F172A]">Bilgi Öğret</h2>
                <div className="flex items-center gap-1 text-[12px]">
                  <button
                    type="button"
                    onClick={() => setTeachMode('text')}
                    className={`rounded-md px-2.5 py-1 font-medium transition-colors ${
                      teachMode === 'text'
                        ? 'bg-[#0F172A] text-white'
                        : 'text-[#64748B] hover:bg-[#F1F5F9] hover:text-[#0F172A]'
                    }`}
                  >
                    Serbest Metin
                  </button>
                  <button
                    type="button"
                    onClick={() => setTeachMode('qa')}
                    className={`rounded-md px-2.5 py-1 font-medium transition-colors ${
                      teachMode === 'qa'
                        ? 'bg-[#0F172A] text-white'
                        : 'text-[#64748B] hover:bg-[#F1F5F9] hover:text-[#0F172A]'
                    }`}
                  >
                    Soru → Cevap
                  </button>
                </div>
              </div>

              {teachMode === 'text' ? (
                <div className="space-y-3">
                  <textarea
                    value={freeText}
                    onChange={(e) => setFreeText(e.target.value)}
                    rows={4}
                    placeholder="Soru-cevap yazmadan doğrudan bilgi cümleleri yazın. Örn: Elma kırmızı ve tatlı bir meyvedir. Meyveler vitamin içerir. Vitamin bağışıklığı güçlendirir."
                    className="w-full resize-y rounded-lg border border-[#CBD5E1] bg-white px-3.5 py-2.5 text-[14px] leading-relaxed text-[#0F172A] placeholder:text-[#94A3B8] focus:border-[#0F172A] focus:outline-none"
                  />
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div className="flex flex-wrap items-center gap-3">
                      <input
                        type="text"
                        value={textCategory}
                        onChange={(e) => setTextCategory(e.target.value)}
                        placeholder="Kategori (isteğe bağlı)"
                        className="w-40 rounded-lg border border-[#E2E8F0] px-2.5 py-1.5 text-[12px] text-[#0F172A] placeholder:text-[#94A3B8] focus:border-[#0F172A] focus:outline-none"
                      />
                      <button
                        type="button"
                        onClick={() => setFreeText(SAMPLE_PARAGRAPH)}
                        className="text-[12px] font-medium text-[#475569] underline decoration-[#CBD5E1] underline-offset-4 hover:text-[#0F172A]"
                      >
                        Örnek yükle
                      </button>
                    </div>
                    <button
                      type="button"
                      disabled={teaching || freeText.trim().length < 3}
                      onClick={() => void handleLearnText()}
                      className="rounded-lg bg-[#0F172A] px-4 py-2 text-[13px] font-medium text-white transition-colors hover:bg-[#1E293B] disabled:opacity-45"
                    >
                      {teaching ? 'Öğreniliyor…' : 'Hemen Öğret'}
                    </button>
                  </div>
                </div>
              ) : (
                <div className="space-y-3">
                  <input
                    type="text"
                    value={qaInput}
                    onChange={(e) => setQaInput(e.target.value)}
                    placeholder="Kavram veya soru (ör. Elma nedir?)"
                    className="w-full rounded-lg border border-[#CBD5E1] px-3.5 py-2 text-[14px] text-[#0F172A] placeholder:text-[#94A3B8] focus:border-[#0F172A] focus:outline-none"
                  />
                  <textarea
                    value={qaAnswer}
                    onChange={(e) => setQaAnswer(e.target.value)}
                    rows={3}
                    placeholder="Açıklama (ör. Kırmızı ve tatlı bir meyvedir.)"
                    className="w-full resize-y rounded-lg border border-[#CBD5E1] px-3.5 py-2 text-[14px] text-[#0F172A] placeholder:text-[#94A3B8] focus:border-[#0F172A] focus:outline-none"
                  />
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <input
                      type="text"
                      value={qaCategory}
                      onChange={(e) => setQaCategory(e.target.value)}
                      placeholder="Kategori"
                      className="w-36 rounded-lg border border-[#E2E8F0] px-2.5 py-1.5 text-[12px] text-[#0F172A] focus:border-[#0F172A] focus:outline-none"
                    />
                    <button
                      type="button"
                      disabled={teaching || !qaInput.trim() || !qaAnswer.trim()}
                      onClick={() => void handleTeachQa()}
                      className="rounded-lg bg-[#0F172A] px-4 py-2 text-[13px] font-medium text-white transition-colors hover:bg-[#1E293B] disabled:opacity-45"
                    >
                      {teaching ? 'Eğitiliyor…' : 'Kavramı Öğret'}
                    </button>
                  </div>
                </div>
              )}

              <label className="flex cursor-pointer items-center gap-2 pt-1 text-[12px] text-[#64748B]">
                <input
                  type="checkbox"
                  checked={syncGpt}
                  onChange={(e) => setSyncGpt(e.target.checked)}
                  className="h-3.5 w-3.5 rounded border-[#CBD5E1] accent-[#0F172A]"
                />
                Ayrıca GPT ağırlıklarına aktar (daha yavaş)
              </label>

              {lastLearnMsg && (
                <div className="space-y-2 border-t border-[#F1F5F9] pt-3">
                  <p className="text-[13px] font-medium text-[#0F172A] tabular-nums">{lastLearnMsg}</p>
                  {lastInferredPreview.length > 0 && (
                    <div className="space-y-1 text-[12px] text-[#475569]">
                      <p className="font-medium text-[#0F172A]">Kendiliğinden türetilen yeni bilgiler:</p>
                      <ul className="space-y-1">
                        {lastInferredPreview.slice(0, 4).map((inf, idx) => (
                          <li key={`${inf.subject}-${inf.object}-${idx}`} className="flex items-center gap-1.5">
                            <ArrowRight className="h-3 w-3 shrink-0 text-[#059669]" />
                            <span>
                              <strong className="font-medium text-[#0F172A]">{inf.subject}</strong> → {inf.object}
                              <span className="ml-1.5 text-[#94A3B8]">({inf.hops + 1} adım)</span>
                            </span>
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}
                  {lastTeachMetrics && (
                    <details className="text-[12px] text-[#64748B]">
                      <summary className="cursor-pointer select-none font-medium text-[#475569] hover:text-[#0F172A]">
                        Ölçüm detayları
                      </summary>
                      <p className="mt-1.5 tabular-nums">
                        Kayıp: {lastTeachMetrics.lossBefore.toFixed(3)} → {lastTeachMetrics.lossAfter.toFixed(3)} ·
                        Parafraz: {(lastTeachMetrics.paraphraseSimBefore ?? 0).toFixed(3)} →{' '}
                        {(lastTeachMetrics.paraphraseSimAfter ?? 0).toFixed(3)} ·
                        ||ΔW||₂: {(lastTeachMetrics.neuralWeightDelta ?? 0).toFixed(3)}
                      </p>
                    </details>
                  )}
                </div>
              )}
            </section>

            {/* Sağ: Sor & Çıkarım */}
            <section className="space-y-4 rounded-xl border border-[#E2E8F0] bg-white p-5 lg:col-span-6">
              <div className="flex items-center justify-between gap-2">
                <h2 className="text-[15px] font-semibold text-[#0F172A]">Sor &amp; Çıkarım Test Et</h2>
                <label className="flex cursor-pointer items-center gap-1.5 text-[12px] text-[#64748B]">
                  <input
                    type="checkbox"
                    checked={includeGptOnAsk}
                    onChange={(e) => setIncludeGptOnAsk(e.target.checked)}
                    className="h-3.5 w-3.5 rounded border-[#CBD5E1] accent-[#0F172A]"
                  />
                  GPT devamı
                </label>
              </div>

              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  void handleAsk();
                }}
                className="flex gap-2"
              >
                <div className="relative flex-1">
                  <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-[#94A3B8]" />
                  <input
                    type="text"
                    value={query}
                    onChange={(e) => setQuery(e.target.value)}
                    placeholder="Soru sorun (evet/hayır, karşılaştırma, renk, etki…)"
                    className="w-full rounded-lg border border-[#CBD5E1] py-2 pl-9 pr-3 text-[14px] text-[#0F172A] placeholder:text-[#94A3B8] focus:border-[#0F172A] focus:outline-none"
                  />
                </div>
                <button
                  type="submit"
                  disabled={asking || !query.trim()}
                  className="shrink-0 rounded-lg bg-[#0F172A] px-4 py-2 text-[13px] font-medium text-white transition-colors hover:bg-[#1E293B] disabled:opacity-45"
                >
                  {asking ? '…' : 'Sor'}
                </button>
              </form>

              <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[12px] text-[#64748B]">
                <span>Hızlı test:</span>
                {QUICK_PROBES.map((probe) => (
                  <button
                    key={probe}
                    type="button"
                    onClick={() => void handleAsk(probe)}
                    className="text-left text-[#475569] underline decoration-[#E2E8F0] underline-offset-4 transition-colors hover:text-[#0F172A] hover:decoration-[#0F172A]"
                  >
                    {probe}
                  </button>
                ))}
              </div>

              {askResult ? (
                <div className="space-y-3 rounded-lg border border-[#E2E8F0] bg-[#F8FAFC] p-4">
                  <div className="flex flex-wrap items-center justify-between gap-2 text-[12px] tabular-nums">
                    <span
                      className={`font-semibold ${
                        askResult.known
                          ? askResult.reasoningMode === 'inferred' || askResult.reasoningMode === 'composed'
                            ? 'text-[#047857]'
                            : 'text-[#0F172A]'
                          : 'text-[#B45309]'
                      }`}
                    >
                      {MODE_LABEL[askResult.reasoningMode ?? (askResult.known ? 'recalled' : 'unknown')]}
                      {' · '}%{Math.round(askResult.confidence * 100)}
                    </span>
                    {askResult.durationMs !== undefined && (
                      <span className="text-[#64748B]">{askResult.durationMs} ms</span>
                    )}
                  </div>

                  <p className="text-[14px] leading-relaxed text-[#0F172A]">{askResult.answer}</p>

                  {askResult.reasoningChain && askResult.reasoningChain.length > 0 && (
                    <div className="space-y-1 border-t border-[#E2E8F0] pt-2.5 text-[12px] text-[#475569]">
                      <p className="font-medium text-[#0F172A]">Akıl yürütme zinciri</p>
                      <ol className="space-y-0.5 pl-4 list-decimal">
                        {askResult.reasoningChain.map((step, i) => (
                          <li key={`${step}-${i}`}>{step}</li>
                        ))}
                      </ol>
                    </div>
                  )}

                  {askResult.relatedConcepts && askResult.relatedConcepts.length > 0 && (
                    <div className="border-t border-[#E2E8F0] pt-2.5 text-[12px] text-[#64748B] tabular-nums">
                      <span className="font-medium text-[#475569]">Yakın kavramlar: </span>
                      {askResult.relatedConcepts.map((rc, i) => (
                        <span key={`${rc.inputText}-${i}`}>
                          {i > 0 && ' · '}
                          <button
                            type="button"
                            onClick={() => void handleAsk(`${rc.inputText} nedir?`)}
                            className="hover:text-[#0F172A] hover:underline"
                          >
                            {rc.inputText} ({Math.round(rc.similarity * 100)}%)
                          </button>
                        </span>
                      ))}
                    </div>
                  )}

                  {askResult.gptContinuation && (
                    <div className="border-t border-[#E2E8F0] pt-2.5 text-[12px] text-[#64748B]">
                      <span className="font-medium text-[#475569]">GPT devamı: </span>
                      {askResult.gptContinuation}
                    </div>
                  )}
                </div>
              ) : (
                <div className="rounded-lg border border-dashed border-[#CBD5E1] px-4 py-6 text-center text-[13px] text-[#64748B]">
                  Bir paragraf öğretin ve dolaylı sorular sorarak çıkarım zincirini canlı görün.
                </div>
              )}
            </section>
          </div>

          {/* Alt: Öğrenilen Bilgi Ağı */}
          <section className="rounded-xl border border-[#E2E8F0] bg-white p-5">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-[15px] font-semibold text-[#0F172A]">Öğrenilen Bilgi Ağı</h2>
                <p className="text-[12px] text-[#64748B] tabular-nums">
                  {loading ? 'Yükleniyor…' : `${filteredFacts.length} bağlantı gösteriliyor`}
                </p>
              </div>
              <div className="flex items-center gap-2">
                <input
                  type="text"
                  value={factFilter}
                  onChange={(e) => setFactFilter(e.target.value)}
                  placeholder="Bağlantı ara…"
                  className="w-44 rounded-lg border border-[#E2E8F0] px-3 py-1.5 text-[12px] text-[#0F172A] placeholder:text-[#94A3B8] focus:border-[#0F172A] focus:outline-none"
                />
                <button
                  type="button"
                  onClick={() => void loadAll()}
                  title="Yenile"
                  className="rounded-lg border border-[#E2E8F0] p-1.5 text-[#64748B] hover:bg-[#F8FAFC] hover:text-[#0F172A]"
                >
                  <RefreshCw className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>

            {filteredFacts.length > 0 ? (
              <div className="overflow-x-auto">
                <table className="w-full min-w-[520px] border-collapse text-left text-[13px]">
                  <thead>
                    <tr className="border-b border-[#E2E8F0] text-[12px] font-medium text-[#64748B]">
                      <th className="py-2 pr-4">Özne</th>
                      <th className="py-2 pr-4">İlişki</th>
                      <th className="py-2 pr-4">Nesne / Değer</th>
                      <th className="py-2 text-right">İşlem</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#F1F5F9]">
                    {filteredFacts.slice(0, 60).map((f) => (
                      <tr key={f.id} className="hover:bg-[#F8FAFC]">
                        <td className="py-2 pr-4 font-medium text-[#0F172A]">
                          <button
                            type="button"
                            onClick={() => void handleAsk(`${f.subject} nedir?`)}
                            className="hover:underline"
                          >
                            {f.subject}
                          </button>
                        </td>
                        <td className="py-2 pr-4 text-[#64748B]">{RELATION_LABEL[f.relation] ?? f.relation}</td>
                        <td className="py-2 pr-4 text-[#334155]">{f.object}</td>
                        <td className="py-2 text-right">
                          <button
                            type="button"
                            onClick={() => void handleDeleteFact(f.id)}
                            title="Sil"
                            className="rounded p-1 text-[#94A3B8] hover:bg-[#FEF2F2] hover:text-[#DC2626]"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="flex flex-col items-center justify-center gap-2 py-8 text-center">
                <p className="text-[13px] text-[#64748B]">Henüz yapısal bilgi bağı yok.</p>
                <button
                  type="button"
                  onClick={() => void handleLearnText(SAMPLE_PARAGRAPH)}
                  className="text-[13px] font-medium text-[#0F172A] underline underline-offset-4 hover:text-[#475569]"
                >
                  Örnek elma-armut-vitamin bilgisini öğret
                </button>
              </div>
            )}

            {concepts.length > 0 && (
              <details className="mt-4 border-t border-[#F1F5F9] pt-3">
                <summary className="cursor-pointer select-none text-[12px] font-medium text-[#64748B] hover:text-[#0F172A] tabular-nums">
                  Kaydedilen kavram vektörleri ({concepts.length})
                </summary>
                <div className="mt-3 divide-y divide-[#F1F5F9]">
                  {concepts.slice(0, 30).map((c) => (
                    <div key={c.id} className="flex items-start justify-between gap-3 py-2 text-[12px]">
                      <div className="min-w-0">
                        <p className="truncate font-medium text-[#0F172A]">
                          {c.inputText}{' '}
                          <span className="font-normal text-[#94A3B8]">· {c.category}</span>
                        </p>
                        <p className="truncate text-[#64748B]">{c.answerText}</p>
                      </div>
                      <button
                        type="button"
                        onClick={() => void handleDeleteConcept(c.id)}
                        className="shrink-0 rounded p-1 text-[#94A3B8] hover:bg-[#FEF2F2] hover:text-[#DC2626]"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  ))}
                </div>
              </details>
            )}
          </section>
        </div>
      )}

      {/* TAB 2: İLERİ MOTORLAR (16 Algoritma) */}
      {tab === 'frontier' && (
        <div className="rounded-xl border border-[#E2E8F0] bg-[#F8FAFC] p-4 sm:p-5">
          <FrontierLab />
        </div>
      )}

      {/* TAB 3: GPT & LABORATUVAR */}
      {tab === 'gpt' && (
        <div className="rounded-xl border border-[#E2E8F0] bg-white p-2 sm:p-4">
          <TransformerLab />
        </div>
      )}

      {/* TAB 3: KOD HAFIZASI & YEDEK */}
      {tab === 'memory' && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <section className="space-y-4 rounded-xl border border-[#E2E8F0] bg-white p-5 lg:col-span-5">
            <h2 className="text-[15px] font-semibold text-[#0F172A]">Eğitim &amp; Yedek</h2>
            <div className="grid grid-cols-2 gap-3 text-[13px] tabular-nums">
              <div className="rounded-lg border border-[#F1F5F9] bg-[#F8FAFC] p-3">
                <p className="text-[11px] text-[#64748B]">Doğrulama Doğruluğu</p>
                <p className="mt-0.5 text-[18px] font-semibold text-[#0F172A]">
                  %{Math.round((status?.valAccuracy ?? 0) * 100)}
                </p>
              </div>
              <div className="rounded-lg border border-[#F1F5F9] bg-[#F8FAFC] p-3">
                <p className="text-[11px] text-[#64748B]">Eğitim Kaybı</p>
                <p className="mt-0.5 text-[18px] font-semibold text-[#0F172A]">
                  {(status?.trainLoss ?? 0).toFixed(3)}
                </p>
              </div>
              <div className="rounded-lg border border-[#F1F5F9] bg-[#F8FAFC] p-3">
                <p className="text-[11px] text-[#64748B]">Kod Örnekleri</p>
                <p className="mt-0.5 text-[18px] font-semibold text-[#0F172A]">
                  {status?.totalEpisodes ?? 0}
                </p>
              </div>
              <div className="rounded-lg border border-[#F1F5F9] bg-[#F8FAFC] p-3">
                <p className="text-[11px] text-[#64748B]">Onarım Kuralları</p>
                <p className="mt-0.5 text-[18px] font-semibold text-[#0F172A]">
                  {status?.learnedFixRules ?? 0}
                </p>
              </div>
            </div>

            {evolveNotice && (
              <p className="text-[13px] font-medium text-[#047857] tabular-nums">{evolveNotice}</p>
            )}

            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                disabled={evolving}
                onClick={() => void handleEvolve()}
                className="rounded-lg bg-[#0F172A] px-3.5 py-2 text-[13px] font-medium text-white hover:bg-[#1E293B] disabled:opacity-45"
              >
                {evolving ? 'Eğitiliyor…' : 'Öz-Evrim Çalıştır'}
              </button>
              <button
                type="button"
                onClick={() => void handleExport()}
                className="flex items-center gap-1.5 rounded-lg border border-[#E2E8F0] px-3 py-2 text-[13px] font-medium text-[#334155] hover:bg-[#F8FAFC]"
              >
                <Download className="h-3.5 w-3.5" />
                Yedek Al
              </button>
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="flex items-center gap-1.5 rounded-lg border border-[#E2E8F0] px-3 py-2 text-[13px] font-medium text-[#334155] hover:bg-[#F8FAFC]"
              >
                <Upload className="h-3.5 w-3.5" />
                Yükle
              </button>
              <button
                type="button"
                onClick={() => void handleReset()}
                className="flex items-center gap-1.5 rounded-lg border border-[#FECACA] px-3 py-2 text-[13px] font-medium text-[#B91C1C] hover:bg-[#FEF2F2]"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Sıfırla
              </button>
              <input
                ref={fileInputRef}
                type="file"
                accept="application/json"
                className="hidden"
                onChange={(e) => {
                  void handleImportFile(e.target.files?.[0]);
                  e.target.value = '';
                }}
              />
            </div>
          </section>

          <section className="space-y-4 rounded-xl border border-[#E2E8F0] bg-white p-5 lg:col-span-7">
            <h2 className="text-[15px] font-semibold text-[#0F172A]">Kod Kalıbı Öğret</h2>
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <input
                type="text"
                value={codePrompt}
                onChange={(e) => setCodePrompt(e.target.value)}
                placeholder="Ne üretmeli?"
                className="sm:col-span-2 rounded-lg border border-[#CBD5E1] px-3 py-2 text-[13px] text-[#0F172A] focus:border-[#0F172A] focus:outline-none"
              />
              <select
                value={codeLang}
                onChange={(e) => setCodeLang(e.target.value as LangOption)}
                className="rounded-lg border border-[#CBD5E1] bg-white px-3 py-2 text-[13px] text-[#0F172A] focus:border-[#0F172A] focus:outline-none"
              >
                <option value="JavaScript">JavaScript</option>
                <option value="TypeScript">TypeScript</option>
                <option value="Python">Python</option>
                <option value="SQL">SQL</option>
                <option value="HTML">HTML</option>
              </select>
            </div>
            <div className="flex gap-2">
              <input
                type="text"
                value={codeArch}
                onChange={(e) => setCodeArch(e.target.value)}
                placeholder="Arketip (ör. rest-api)"
                className="flex-1 rounded-lg border border-[#E2E8F0] px-3 py-1.5 text-[12px] text-[#0F172A] focus:border-[#0F172A] focus:outline-none"
              />
              <button
                type="button"
                disabled={savingCode || !codePrompt.trim()}
                onClick={() => void handleSaveCodeMemory()}
                className="rounded-lg bg-[#0F172A] px-3.5 py-1.5 text-[13px] font-medium text-white hover:bg-[#1E293B] disabled:opacity-45"
              >
                Kaydet
              </button>
            </div>
            <textarea
              value={codeBody}
              onChange={(e) => setCodeBody(e.target.value)}
              rows={3}
              placeholder="İsteğe bağlı örnek kod…"
              className="w-full resize-y rounded-lg border border-[#CBD5E1] px-3 py-2 font-mono text-[12px] text-[#0F172A] focus:border-[#0F172A] focus:outline-none"
            />

            {status?.recentEpisodes && status.recentEpisodes.length > 0 && (
              <div className="border-t border-[#F1F5F9] pt-3">
                <p className="mb-2 text-[12px] font-medium text-[#64748B]">Son kayıtlı kod örnekleri</p>
                <div className="max-h-48 divide-y divide-[#F1F5F9] overflow-y-auto">
                  {status.recentEpisodes.slice(0, 15).map((ep) => (
                    <div key={ep.id} className="flex items-center justify-between gap-2 py-2 text-[12px]">
                      <div className="min-w-0">
                        <p className="truncate font-medium text-[#0F172A]">{ep.title}</p>
                        <p className="truncate text-[#64748B]">
                          {ep.language} · {ep.archetype}
                        </p>
                      </div>
                      <button
                        type="button"
                        onClick={() => void handleDeleteEpisode(ep.id)}
                        className="rounded p-1 text-[#94A3B8] hover:bg-[#FEF2F2] hover:text-[#DC2626]"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </section>
        </div>
      )}
    </div>
  );
}
