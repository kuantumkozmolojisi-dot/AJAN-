import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Activity,
  ArrowRight,
  GitBranch,
  Link2,
  Pause,
  Play,
  Plus,
  RotateCcw,
  Send,
  ThumbsDown,
  ThumbsUp,
  Zap,
} from 'lucide-react';
import { fetchJsonSafe } from '../lib/safeFetch';

interface TurnItem {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  kind: 'teach' | 'correction' | 'analogy' | 'answer' | 'unknown';
  activeTopic: string | null;
  reasoningMode: string | null;
  confidence: number | null;
  groundedness: number | null;
  hallucinationRisk: number | null;
  reasoningChain: string[];
  factsLearnedCount: number;
  inferredCount: number;
  loraDeltaNorm: number | null;
  feedback: 'positive' | 'negative' | null;
  durationMs: number;
}

interface DeepLogicPreview {
  resolved: boolean;
  verdict: string;
  confidence: number;
  fallacyCheck: { hasFallacyRisk: boolean; note: string };
  deep?: {
    reasoningMode: string;
    hypothesisStatus: string;
    bestProof?: { hops: number; netPolarity: number; explanation: string } | null;
    competingTension?: { explanation: string } | null;
    modusTollens?: { explanation: string } | null;
  };
}

interface UnifiedEvidence {
  turnId: string;
  kind: 'teach' | 'correction' | 'analogy' | 'answer' | 'discover' | 'unknown';
  content: string;
  rawConfidence: number;
  calibratedConfidence: number;
  noisyOrEvidence: number;
  credibleInterval: { ciLow: number; ciHigh: number };
  logicResult?: DeepLogicPreview | null;
  wordLinks: Array<{ word: string; weight: number; relation: string }>;
  factsLearned: number;
  logicRulesAdded: number;
  derivedAdded: number;
  newTopicsQueued: string[];
  reasoningSteps: string[];
  durationMs: number;
}

interface UnifiedState {
  sessionId: string;
  chat: {
    turns: TurnItem[];
    activeTopic: string | null;
    factsCount: number;
    preferencePairsCount: number;
    loraSteps: number;
    latestBenchmark: {
      accuracyBefore: number;
      accuracyAfter: number;
      groundednessAfter: number;
      hallucinationRiskAfter: number;
      durationMs: number;
    } | null;
  };
  learning: {
    config: {
      schedulerEnabled: boolean;
      targetPerHour: number;
      allowLiveWeb: boolean;
    };
    isVercelRuntime: boolean;
    schedulerActive: boolean;
    intervalSeconds: number;
    itemsLearnedLastHour: number;
    totalItemsLearned: number;
    pendingTopicsCount: number;
    totalWordConnections: number;
    totalLogicRules: number;
    derivedLogicRules: number;
    contradictionsCount: number;
    topConnectedWords: Array<{ word: string; degree: number; strength: number }>;
    recentItems: Array<{
      id: string;
      title: string;
      domain: string;
      sourceMode: string;
      factsExtracted: number;
      connectionsAdded: number;
      logicRulesAdded: number;
    }>;
  };
  math: {
    calibration: {
      sampleCount: number;
      brierScore: number;
      reliability?: number;
      resolution?: number;
      uncertainty?: number;
      ece: number;
      temperature: number;
      accuracy: number;
      accuracyCi?: { ciLow: number; ciHigh: number };
    };
    consistencyRatio: number;
    closureGain: number;
    avgNodeDegree: number;
    spectralEntropy: number;
    leadingEigenvalue: number;
    betaPriorAlpha: number;
    betaPriorBeta: number;
    vocabSize: number;
    edgeCount: number;
    baseRules: number;
    derivedRules: number;
    contradictionsCount: number;
  };
}

interface WordBridge {
  from: string;
  to: string;
  connected: boolean;
  hops: number;
  explanation: string;
}

const STARTERS = [
  'Egzersiz stresi azaltır. Stres odaklanmayı azaltır.',
  'Egzersiz odaklanmayı artırır mı?',
  'Odaklanma başarıyı gerektirir. Başarı olmazsa?',
  'Elma kırmızı bir meyvedir. Meyveler vitamin içerir.',
  'Araştır: Critical thinking',
];

const LOGIC_MODE_LABEL: Record<string, string> = {
  modus_tollens: 'Modus Tollens',
  signed_causal_chain: 'İşaretli Nedensel Zincir',
  syllogism: 'Tasım (Silogizm)',
  multi_hop_deduction: 'Çok Adımlı Çıkarım',
  causal_tension: 'Nedensel Gerilim',
  counterfactual: 'Karşı-Olgusal',
};

const KIND_LABEL: Record<string, string> = {
  teach: 'Öğrenildi',
  correction: 'Düzeltildi',
  analogy: 'Analoji',
  answer: 'Çıkarım',
  discover: 'Keşif',
  unknown: 'Belirsiz',
};

export function UnifiedMindPanel({ onKnowledgeChanged }: { onKnowledgeChanged?: () => void }) {
  const [state, setState] = useState<UnifiedState | null>(null);
  const [evidenceMap, setEvidenceMap] = useState<Record<string, UnifiedEvidence>>({});
  const [input, setInput] = useState('');
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Compact side tools inside the single hub
  const [newTopic, setNewTopic] = useState('');
  const [bridgeFrom, setBridgeFrom] = useState('');
  const [bridgeTo, setBridgeTo] = useState('');
  const [bridge, setBridge] = useState<WordBridge | null>(null);
  const [mathAudit, setMathAudit] = useState<{
    allPassed: boolean;
    passedCount: number;
    totalChecks: number;
    maxRelativeError: number;
    durationMs: number;
  } | null>(null);
  const [auditing, setAuditing] = useState(false);
  const [logicQuery, setLogicQuery] = useState('');
  const [logicCheck, setLogicCheck] = useState<DeepLogicPreview | null>(null);
  const [logicBusy, setLogicBusy] = useState(false);
  const bottomRef = useRef<HTMLDivElement | null>(null);

  const loadState = useCallback(async () => {
    try {
      const { data } = await fetchJsonSafe<UnifiedState>('/api/unified/state?sessionId=default');
      setState(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Birleşik zeka durumu yüklenemedi.');
    }
  }, []);

  useEffect(() => {
    void loadState();
  }, [loadState]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [state?.chat.turns.length]);

  const handleSend = async (overrideMsg?: string) => {
    const message = (overrideMsg ?? input).trim();
    if (!message || busy) return;
    if (!overrideMsg) setInput('');
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const { data } = await fetchJsonSafe<{ evidence: UnifiedEvidence; state: UnifiedState }>(
        '/api/unified/think',
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ message, sessionId: 'default' }),
        }
      );
      setState(data.state);
      setEvidenceMap((prev) => ({ ...prev, [data.evidence.turnId]: data.evidence }));
      if (data.evidence.kind === 'discover') {
        setNotice(data.evidence.content);
      }
      onKnowledgeChanged?.();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'İşlem başarısız.');
    } finally {
      setBusy(false);
    }
  };

  const handleFeedback = async (turn: TurnItem, verdict: 'positive' | 'negative') => {
    setError(null);
    const ev = evidenceMap[turn.id];
    try {
      const { data } = await fetchJsonSafe<{
        loraDeltaNorm: number;
        dpoLossBefore: number;
        dpoLossAfter: number;
        calibration: { brierScore: number; ece: number; temperature: number };
        state: UnifiedState;
      }>('/api/unified/feedback', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          turnId: turn.id,
          verdict,
          predictedConfidence: ev?.rawConfidence ?? turn.confidence ?? 0.72,
          sessionId: 'default',
        }),
      });
      setState(data.state);
      setNotice(
        `Geri bildirim işlendi · Brier ${data.calibration.brierScore.toFixed(3)} · ECE ${data.calibration.ece.toFixed(3)} · T=${data.calibration.temperature.toFixed(2)} · ||ΔLoRA||=${data.loraDeltaNorm.toFixed(3)}`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Geri bildirim kaydedilemedi.');
    }
  };

  const handleToggleAuto = async () => {
    if (!state) return;
    setBusy(true);
    setError(null);
    try {
      await fetchJsonSafe('/api/learning-center/config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ schedulerEnabled: !state.learning.config.schedulerEnabled }),
      });
      await loadState();
      setNotice(
        !state.learning.config.schedulerEnabled
          ? `Otomatik öğrenme aktif (${state.learning.config.targetPerHour}/saat).`
          : 'Otomatik öğrenme duraklatıldı.'
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Otomasyon ayarı güncellenemedi.');
    } finally {
      setBusy(false);
    }
  };

  const handlePullCycle = async (count = 5) => {
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const { data } = await fetchJsonSafe<{
        cycle: {
          processed: number;
          liveWebCount: number;
          fallbackCount: number;
          factsAdded: number;
          wordConnectionsAdded: number;
          logicRulesAdded: number;
          newTopicsDiscovered: number;
        };
      }>('/api/learning-center/run-cycle', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ count, respectQuota: false }),
      });
      await loadState();
      onKnowledgeChanged?.();
      const c = data.cycle;
      setNotice(
        `+${c.processed} veri (${c.liveWebCount} canlı, ${c.fallbackCount} yedek) · +${c.factsAdded} bağ · +${c.wordConnectionsAdded} SPPMI kelime ilişkisi · +${c.logicRulesAdded} mantık kuralı · ${c.newTopicsDiscovered} yeni konu keşfedildi.`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Veri çekme döngüsü başarısız.');
    } finally {
      setBusy(false);
    }
  };

  const handleStrengthen = async () => {
    setBusy(true);
    setError(null);
    try {
      const { data } = await fetchJsonSafe<{
        logic: { derivedAdded: number; totalRules: number; contradictionsFound: number };
        state: UnifiedState;
      }>('/api/unified/strengthen', { method: 'POST' });
      setState(data.state);
      setNotice(
        `Mantık güçlendirildi · +${data.logic.derivedAdded} yeni türetilen kural (toplam ${data.logic.totalRules}, çelişki: ${data.logic.contradictionsFound}).`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Mantık güçlendirme başarısız.');
    } finally {
      setBusy(false);
    }
  };

  const handleBenchmark = async () => {
    setBusy(true);
    setError(null);
    try {
      const { data } = await fetchJsonSafe<{
        run: {
          accuracyBefore: number;
          accuracyAfter: number;
          groundednessAfter: number;
          hallucinationRiskAfter: number;
        };
        state: UnifiedState;
      }>('/api/unified/benchmark', { method: 'POST' });
      setState(data.state);
      onKnowledgeChanged?.();
      setNotice(
        `Held-out doğrulama: %${Math.round(data.run.accuracyBefore * 100)} → %${Math.round(data.run.accuracyAfter * 100)} · Dayanaklılık %${Math.round(data.run.groundednessAfter * 100)} · Halüsinasyon riski %${Math.round(data.run.hallucinationRiskAfter * 100)}`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Test çalıştırılamadı.');
    } finally {
      setBusy(false);
    }
  };

  const handleAddTopic = async () => {
    const topic = newTopic.trim();
    if (topic.length < 2) return;
    try {
      await fetchJsonSafe('/api/learning-center/topics', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ topic, domain: 'Keşif' }),
      });
      setNewTopic('');
      await loadState();
      setNotice(`"${topic}" otomatik keşif kuyruğuna eklendi.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Konu eklenemedi.');
    }
  };

  const handleBridge = async () => {
    if (!bridgeFrom.trim() || !bridgeTo.trim()) return;
    try {
      const { data } = await fetchJsonSafe<WordBridge>('/api/learning-center/word-bridge', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ from: bridgeFrom.trim(), to: bridgeTo.trim() }),
      });
      setBridge(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Kelime köprüsü hesaplanamadı.');
    }
  };

  const handleMathAudit = async () => {
    setAuditing(true);
    setError(null);
    try {
      const { data } = await fetchJsonSafe<{
        allPassed: boolean;
        passedCount: number;
        totalChecks: number;
        maxRelativeError: number;
        durationMs: number;
      }>('/api/unified/math-audit');
      setMathAudit(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Matematik doğrulama çalıştırılamadı.');
    } finally {
      setAuditing(false);
    }
  };

  const handleLogicCheck = async () => {
    const q = logicQuery.trim();
    if (q.length < 3) return;
    setLogicBusy(true);
    setError(null);
    try {
      const { data } = await fetchJsonSafe<DeepLogicPreview>('/api/unified/logic-check', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: q }),
      });
      setLogicCheck(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Mantık analizi çalıştırılamadı.');
    } finally {
      setLogicBusy(false);
    }
  };

  const handleLogicCheck = async () => {
    const q = logicQuery.trim();
    if (q.length < 3) return;
    setLogicBusy(true);
    setError(null);
    try {
      const { data } = await fetchJsonSafe<DeepLogicPreview>('/api/unified/logic-check', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: q }),
      });
      setLogicCheck(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Mantık analizi çalıştırılamadı.');
    } finally {
      setLogicBusy(false);
    }
  };

  const handleClear = async () => {
    try {
      const { data } = await fetchJsonSafe<UnifiedState>('/api/unified/session?sessionId=default', {
        method: 'DELETE',
      });
      setState(data);
      setEvidenceMap({});
      setNotice(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Oturum temizlenemedi.');
    }
  };

  const hourlyTarget = state?.learning.config.targetPerHour ?? 50;
  const hourlyCount = state?.learning.itemsLearnedLastHour ?? 0;
  const hourlyPct = Math.min(100, Math.round((hourlyCount / Math.max(1, hourlyTarget)) * 100));

  return (
    <div className="space-y-4">
      {/* Tek Merkez Durum ve Hızlı Kontrol Şeridi */}
      <section className="space-y-3 rounded-xl border border-[#E2E8F0] bg-white p-4 sm:p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-baseline gap-x-5 gap-y-1 text-[12px] text-[#64748B] tabular-nums">
            <span>
              <strong className="text-[15px] font-semibold text-[#0F172A]">{state?.chat.factsCount ?? 0}</strong> bilgi bağı
            </span>
            <span>
              <strong className="text-[15px] font-semibold text-[#0F172A]">{state?.learning.totalLogicRules ?? 0}</strong> mantık kuralı
              {(state?.learning.derivedLogicRules ?? 0) > 0 && (
                <span className="ml-1 text-[#047857]">(+{state?.learning.derivedLogicRules} türetilen)</span>
              )}
            </span>
            <span>
              <strong className="text-[15px] font-semibold text-[#0F172A]">{state?.learning.totalWordConnections ?? 0}</strong> SPPMI kelime bağı
            </span>
            <span>
              <strong className="text-[15px] font-semibold text-[#0F172A]">
                {hourlyCount}/{hourlyTarget}
              </strong>{' '}
              saatlik otomasyon
            </span>
            <span>
              Tutarlılık{' '}
              <strong className="font-semibold text-[#0F172A]">
                %{Math.round((state?.math.consistencyRatio ?? 1) * 100)}
              </strong>
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={busy || !state}
              onClick={() => void handleToggleAuto()}
              className={`flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-[12px] font-medium transition-colors disabled:opacity-45 ${
                state?.learning.config.schedulerEnabled
                  ? 'border-[#047857] bg-[#ECFDF5] text-[#065F46]'
                  : 'border-[#CBD5E1] bg-white text-[#0F172A] hover:bg-[#F8FAFC]'
              }`}
            >
              {state?.learning.config.schedulerEnabled ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
              {state?.learning.config.schedulerEnabled ? 'Otomasyonu Duraklat' : '50/saat Otomatik'}
            </button>

            <button
              type="button"
              disabled={busy}
              onClick={() => void handlePullCycle(5)}
              className="flex items-center gap-1.5 rounded-lg bg-[#0F172A] px-3 py-1.5 text-[12px] font-medium text-white hover:bg-[#1E293B] disabled:opacity-45"
            >
              <Zap className="h-3.5 w-3.5" />
              {busy ? 'Çalışıyor…' : '5 Veri Çek & Öğren'}
            </button>

            <button
              type="button"
              disabled={busy}
              onClick={() => void handleStrengthen()}
              className="flex items-center gap-1.5 rounded-lg border border-[#E2E8F0] px-2.5 py-1.5 text-[12px] font-medium text-[#334155] hover:bg-[#F8FAFC] disabled:opacity-45"
            >
              <GitBranch className="h-3.5 w-3.5" />
              Mantığı Güçlendir
            </button>

            <button
              type="button"
              disabled={busy}
              onClick={() => void handleBenchmark()}
              className="flex items-center gap-1.5 rounded-lg border border-[#E2E8F0] px-2.5 py-1.5 text-[12px] font-medium text-[#334155] hover:bg-[#F8FAFC] disabled:opacity-45"
            >
              <Activity className="h-3.5 w-3.5" />
              Test Et
            </button>
          </div>
        </div>

        <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#F1F5F9]">
          <div className="h-full rounded-full bg-[#0F172A] transition-all duration-300" style={{ width: `${hourlyPct}%` }} />
        </div>
      </section>

      {error && (
        <div className="rounded-lg border border-[#FECACA] bg-[#FEF2F2] px-4 py-2 text-[12px] text-[#991B1B]">
          {error}
        </div>
      )}
      {notice && (
        <div className="rounded-lg border border-[#A7F3D0] bg-[#ECFDF5] px-4 py-2 text-[12px] font-medium text-[#065F46] tabular-nums">
          {notice}
        </div>
      )}

      {/* Ana Birleşik Alan: Sol Akış + Sağ Kompakt Mantık/Matematik/Keşif Paneli */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        {/* SOL: Tek Birleşik Düşünme & Öğrenme Akışı */}
        <section className="flex min-h-[460px] max-h-[600px] flex-col rounded-xl border border-[#E2E8F0] bg-white lg:col-span-8">
          <div className="flex items-center justify-between border-b border-[#F1F5F9] px-4 py-2.5 text-[12px] text-[#64748B]">
            <span>
              Tek Giriş: Öğret, sor, analoji kur, düzelt veya <strong className="text-[#0F172A]">“Araştır: Konu”</strong> yaz
            </span>
            <button
              type="button"
              onClick={() => void handleClear()}
              title="Konuşmayı temizle"
              className="rounded p-1 hover:bg-[#F8FAFC] hover:text-[#0F172A]"
            >
              <RotateCcw className="h-3.5 w-3.5" />
            </button>
          </div>

          <div className="flex-1 space-y-4 overflow-y-auto p-4">
            {!state || state.chat.turns.length === 0 ? (
              <div className="flex h-full flex-col items-center justify-center gap-2 py-12 text-center">
                <h2 className="text-[16px] font-semibold text-[#0F172A]">
                  Öğrenme, Mantık ve Düşünme Tek Merkezde
                </h2>
                <p className="max-w-md text-[13px] leading-relaxed text-[#64748B]">
                  Yazdığınız her bilgi aynı anda bilgi çizgesini, SPPMI kelime ağını, mantık kurallarını ve
                  kalibrasyon istatistiklerini günceller.
                </p>
              </div>
            ) : (
              state.chat.turns.map((turn) => {
                const ev = evidenceMap[turn.id];
                const shownConf = ev?.calibratedConfidence ?? turn.confidence;
                const steps = ev?.reasoningSteps ?? turn.reasoningChain;
                return (
                  <div
                    key={turn.id}
                    className={`flex ${turn.role === 'user' ? 'justify-end' : 'justify-start'}`}
                  >
                    <div
                      className={`max-w-[90%] rounded-xl px-4 py-3 text-[14px] leading-relaxed sm:max-w-[82%] ${
                        turn.role === 'user'
                          ? 'bg-[#0F172A] text-white'
                          : 'border border-[#E2E8F0] bg-[#F8FAFC] text-[#0F172A]'
                      }`}
                    >
                      <p className="whitespace-pre-wrap">{turn.role === 'assistant' ? (ev?.content ?? turn.content) : turn.content}</p>

                      {turn.role === 'assistant' && (
                        <div className="mt-2 space-y-1.5 border-t border-[#E2E8F0] pt-2 text-[11.5px] text-[#64748B] tabular-nums">
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <span>
                              {KIND_LABEL[ev?.kind ?? turn.kind] ?? 'Yanıt'}
                              {ev?.logicResult?.deep?.reasoningMode && LOGIC_MODE_LABEL[ev.logicResult.deep.reasoningMode]
                                ? ` · ${LOGIC_MODE_LABEL[ev.logicResult.deep.reasoningMode]}`
                                : ''}
                              {shownConf !== null && shownConf !== undefined ? ` · Güven %${Math.round(shownConf * 100)}` : ''}
                              {ev?.credibleInterval
                                ? ` [%${Math.round(ev.credibleInterval.ciLow * 100)}–${Math.round(ev.credibleInterval.ciHigh * 100)}]`
                                : ''}
                              {` · ${turn.durationMs} ms`}
                            </span>
                            <div className="flex items-center gap-1">
                              <button
                                type="button"
                                onClick={() => void handleFeedback(turn, 'positive')}
                                title="Doğru (DPO/LoRA + Brier/ECE kalibrasyon)"
                                className={`rounded p-1 ${
                                  turn.feedback === 'positive' ? 'text-[#047857]' : 'text-[#94A3B8] hover:text-[#047857]'
                                }`}
                              >
                                <ThumbsUp className="h-3.5 w-3.5" />
                              </button>
                              <button
                                type="button"
                                onClick={() => void handleFeedback(turn, 'negative')}
                                title="Hatalı (DPO/LoRA + Brier/ECE kalibrasyon)"
                                className={`rounded p-1 ${
                                  turn.feedback === 'negative' ? 'text-[#B91C1C]' : 'text-[#94A3B8] hover:text-[#B91C1C]'
                                }`}
                              >
                                <ThumbsDown className="h-3.5 w-3.5" />
                              </button>
                            </div>
                          </div>

                          {steps.length > 0 && (
                            <details>
                              <summary className="cursor-pointer select-none font-medium text-[#475569] hover:text-[#0F172A]">
                                Birleşik mantık &amp; matematik izi ({steps.length})
                              </summary>
                              <ol className="mt-1 list-decimal space-y-0.5 pl-4 text-[#334155]">
                                {steps.map((s, i) => (
                                  <li key={i}>{s}</li>
                                ))}
                              </ol>
                            </details>
                          )}
                        </div>
                      )}
                    </div>
                  </div>
                );
              })
            )}
            <div ref={bottomRef} />
          </div>

          <div className="space-y-2 border-t border-[#E2E8F0] p-3">
            <div className="flex flex-wrap gap-x-3 gap-y-1 text-[11px] text-[#64748B]">
              {STARTERS.map((s) => (
                <button
                  key={s}
                  type="button"
                  onClick={() => void handleSend(s)}
                  className="text-left underline decoration-[#E2E8F0] underline-offset-4 hover:text-[#0F172A] hover:decoration-[#0F172A]"
                >
                  {s.length > 42 ? `${s.slice(0, 42)}…` : s}
                </button>
              ))}
            </div>
            <form
              onSubmit={(e) => {
                e.preventDefault();
                void handleSend();
              }}
              className="flex gap-2"
            >
              <input
                type="text"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                placeholder="Bilgi öğret, soru sor, düzelt veya araştır…"
                className="flex-1 rounded-lg border border-[#CBD5E1] px-3.5 py-2.5 text-[14px] text-[#0F172A] placeholder:text-[#94A3B8] focus:border-[#0F172A] focus:outline-none"
              />
              <button
                type="submit"
                disabled={busy || !input.trim()}
                className="flex shrink-0 items-center gap-1.5 rounded-lg bg-[#0F172A] px-4 py-2.5 text-[13px] font-medium text-white hover:bg-[#1E293B] disabled:opacity-45"
              >
                <Send className="h-3.5 w-3.5" />
                Gönder
              </button>
            </form>
          </div>
        </section>

        {/* SAĞ: Matematiksel Kalibrasyon, Kelime Köprüsü & Keşif Kuyruğu */}
        <aside className="space-y-4 lg:col-span-4">
          {/* Matematiksel Güven & Spektral Sağlık */}
          <section className="space-y-2.5 rounded-xl border border-[#E2E8F0] bg-white p-4">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-[13px] font-semibold text-[#0F172A]">Matematik &amp; Kalibrasyon</h3>
              <button
                type="button"
                disabled={auditing}
                onClick={() => void handleMathAudit()}
                className="rounded-md border border-[#CBD5E1] px-2 py-0.5 text-[11px] font-medium text-[#334155] hover:border-[#0F172A] hover:text-[#0F172A] disabled:opacity-45"
              >
                {auditing ? 'Denetleniyor…' : 'Doğrula'}
              </button>
            </div>
            <div className="grid grid-cols-2 gap-2.5 text-[12px] tabular-nums">
              <div className="rounded-lg border border-[#F1F5F9] bg-[#F8FAFC] p-2.5">
                <p className="text-[11px] text-[#64748B]">Brier / ECE</p>
                <p className="mt-0.5 text-[14px] font-semibold text-[#0F172A]">
                  {state?.math.calibration.sampleCount
                    ? `${state.math.calibration.brierScore.toFixed(3)} / ${state.math.calibration.ece.toFixed(3)}`
                    : '—'}
                </p>
              </div>
              <div className="rounded-lg border border-[#F1F5F9] bg-[#F8FAFC] p-2.5">
                <p className="text-[11px] text-[#64748B]">Platt Sıcaklık (T)</p>
                <p className="mt-0.5 text-[14px] font-semibold text-[#0F172A]">
                  {(state?.math.calibration.temperature ?? 1).toFixed(2)}
                </p>
              </div>
              <div className="rounded-lg border border-[#F1F5F9] bg-[#F8FAFC] p-2.5">
                <p className="text-[11px] text-[#64748B]">Spektral Entropi</p>
                <p className="mt-0.5 text-[14px] font-semibold text-[#0F172A]">
                  {(state?.math.spectralEntropy ?? 0).toFixed(3)}
                </p>
              </div>
              <div className="rounded-lg border border-[#F1F5F9] bg-[#F8FAFC] p-2.5">
                <p className="text-[11px] text-[#64748B]">Çıkarım Kazancı</p>
                <p className="mt-0.5 text-[14px] font-semibold text-[#0F172A]">
                  ×{(state?.math.closureGain ?? 0).toFixed(2)}
                </p>
              </div>
            </div>
            {state?.math.calibration.sampleCount ? (
              <p className="text-[11px] text-[#475569] tabular-nums">
                Murphy Rel {(state.math.calibration.reliability ?? 0).toFixed(3)} · Res {(state.math.calibration.resolution ?? 0).toFixed(3)} · Wilson %95 [{Math.round((state.math.calibration.accuracyCi?.ciLow ?? 0) * 100)}–{Math.round((state.math.calibration.accuracyCi?.ciHigh ?? 1) * 100)}%]
              </p>
            ) : null}
            {mathAudit && (
              <p
                className={`text-[11px] font-medium tabular-nums ${
                  mathAudit.allPassed ? 'text-[#065F46]' : 'text-[#991B1B]'
                }`}
              >
                İnvaryant testi: {mathAudit.passedCount}/{mathAudit.totalChecks} geçti · maks hata {mathAudit.maxRelativeError.toExponential(1)} · {mathAudit.durationMs.toFixed(1)} ms
              </p>
            )}
            <p className="text-[11px] text-[#64748B] tabular-nums">
              SPPMI α=0.75 · Beta({state?.math.betaPriorAlpha ?? 1.5}, {state?.math.betaPriorBeta ?? 1}) · λ₁={(state?.math.leadingEigenvalue ?? 0).toFixed(2)} · LoRA adım: {state?.chat.loraSteps ?? 0}
            </p>
          </section>

          {/* Derin Mantık & Hipotez Kontrolü */}
          <section className="space-y-2.5 rounded-xl border border-[#E2E8F0] bg-white p-4">
            <h3 className="flex items-center gap-1.5 text-[13px] font-semibold text-[#0F172A]">
              <GitBranch className="h-3.5 w-3.5 text-[#64748B]" />
              Derin Mantık Analizi
            </h3>
            <div className="flex gap-1.5">
              <input
                type="text"
                value={logicQuery}
                onChange={(e) => setLogicQuery(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') {
                    e.preventDefault();
                    void handleLogicCheck();
                  }
                }}
                placeholder="Hipotez, karşı-olgusal veya koşul…"
                className="flex-1 rounded-md border border-[#CBD5E1] px-2.5 py-1.5 text-[12px] focus:border-[#0F172A] focus:outline-none"
              />
              <button
                type="button"
                disabled={logicBusy || logicQuery.trim().length < 3}
                onClick={() => void handleLogicCheck()}
                className="shrink-0 rounded-md bg-[#0F172A] px-2.5 py-1.5 text-[12px] font-medium text-white disabled:opacity-45"
              >
                {logicBusy ? '…' : 'Sına'}
              </button>
            </div>
            {logicCheck && (
              <div className="space-y-1 rounded-lg border border-[#F1F5F9] bg-[#F8FAFC] p-2.5 text-[11.5px] leading-relaxed">
                <p className="font-medium text-[#0F172A]">
                  {logicCheck.deep?.reasoningMode && LOGIC_MODE_LABEL[logicCheck.deep.reasoningMode]
                    ? `${LOGIC_MODE_LABEL[logicCheck.deep.reasoningMode]} · `
                    : ''}
                  Güven %{Math.round(logicCheck.confidence * 100)}
                  {logicCheck.deep?.bestProof ? ` · ${logicCheck.deep.bestProof.hops} adım` : ''}
                </p>
                <p className="text-[#334155]">{logicCheck.verdict}</p>
                {logicCheck.fallacyCheck.hasFallacyRisk && (
                  <p className="font-medium text-[#B45309]">{logicCheck.fallacyCheck.note}</p>
                )}
              </div>
            )}
          </section>

          {/* Derin Mantık & Hipotez Kontrolü */}
          <section className="space-y-2.5 rounded-xl border border-[#E2E8F0] bg-white p-4">
            <h3 className="flex items-center gap-1.5 text-[13px] font-semibold text-[#0F172A]">
              <GitBranch className="h-3.5 w-3.5 text-[#64748B]" />
              Derin Mantık Analizi
            </h3>
            <div className="flex gap-1.5">
              <input
                type="text"
                value={logicQuery}
                onChange={(e) => setLogicQuery(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') {
                    e.preventDefault();
                    void handleLogicCheck();
                  }
                }}
                placeholder="Hipotez, karşı-olgusal veya koşul…"
                className="flex-1 rounded-md border border-[#CBD5E1] px-2.5 py-1.5 text-[12px] focus:border-[#0F172A] focus:outline-none"
              />
              <button
                type="button"
                disabled={logicBusy || logicQuery.trim().length < 3}
                onClick={() => void handleLogicCheck()}
                className="shrink-0 rounded-md bg-[#0F172A] px-2.5 py-1.5 text-[12px] font-medium text-white disabled:opacity-45"
              >
                {logicBusy ? '…' : 'Sına'}
              </button>
            </div>
            {logicCheck && (
              <div className="space-y-1 rounded-lg border border-[#F1F5F9] bg-[#F8FAFC] p-2.5 text-[11.5px] leading-relaxed">
                <p className="font-medium text-[#0F172A]">
                  {logicCheck.deep?.reasoningMode && LOGIC_MODE_LABEL[logicCheck.deep.reasoningMode]
                    ? `${LOGIC_MODE_LABEL[logicCheck.deep.reasoningMode]} · `
                    : ''}
                  Güven %{Math.round(logicCheck.confidence * 100)}
                  {logicCheck.deep?.bestProof ? ` · ${logicCheck.deep.bestProof.hops} adım` : ''}
                </p>
                <p className="text-[#334155]">{logicCheck.verdict}</p>
                {logicCheck.fallacyCheck.hasFallacyRisk && (
                  <p className="font-medium text-[#B45309]">{logicCheck.fallacyCheck.note}</p>
                )}
              </div>
            )}
          </section>

          {/* Kelime Köprüsü (SPPMI BFS) */}
          <section className="space-y-2.5 rounded-xl border border-[#E2E8F0] bg-white p-4">
            <h3 className="flex items-center gap-1.5 text-[13px] font-semibold text-[#0F172A]">
              <Link2 className="h-3.5 w-3.5 text-[#64748B]" />
              Kelime Köprüsü
            </h3>
            <div className="flex items-center gap-1.5">
              <input
                type="text"
                value={bridgeFrom}
                onChange={(e) => setBridgeFrom(e.target.value)}
                placeholder="Kelime A"
                className="w-full rounded-md border border-[#CBD5E1] px-2.5 py-1.5 text-[12px] focus:border-[#0F172A] focus:outline-none"
              />
              <ArrowRight className="h-3.5 w-3.5 shrink-0 text-[#94A3B8]" />
              <input
                type="text"
                value={bridgeTo}
                onChange={(e) => setBridgeTo(e.target.value)}
                placeholder="Kelime B"
                className="w-full rounded-md border border-[#CBD5E1] px-2.5 py-1.5 text-[12px] focus:border-[#0F172A] focus:outline-none"
              />
              <button
                type="button"
                onClick={() => void handleBridge()}
                className="shrink-0 rounded-md bg-[#0F172A] px-2.5 py-1.5 text-[12px] font-medium text-white"
              >
                Bağla
              </button>
            </div>
            {bridge && (
              <p className={`text-[12px] ${bridge.connected ? 'text-[#065F46]' : 'text-[#B45309]'}`}>
                {bridge.explanation}
              </p>
            )}
            {state && state.learning.topConnectedWords.length > 0 && (
              <div className="flex flex-wrap gap-1 pt-1">
                {state.learning.topConnectedWords.slice(0, 8).map((w) => (
                  <button
                    key={w.word}
                    type="button"
                    onClick={() => (!bridgeFrom ? setBridgeFrom(w.word) : setBridgeTo(w.word))}
                    className="rounded border border-[#E2E8F0] bg-[#F8FAFC] px-1.5 py-0.5 text-[11px] text-[#334155] hover:border-[#0F172A]"
                  >
                    {w.word}
                  </button>
                ))}
              </div>
            )}
          </section>

          {/* Otomatik Keşif Kuyruğu Ekleme */}
          <section className="space-y-2.5 rounded-xl border border-[#E2E8F0] bg-white p-4">
            <div className="flex items-center justify-between text-[13px]">
              <h3 className="font-semibold text-[#0F172A]">Keşif Kuyruğu</h3>
              <span className="text-[11px] text-[#64748B] tabular-nums">
                {state?.learning.pendingTopicsCount ?? 0} bekliyor
              </span>
            </div>
            <div className="flex gap-1.5">
              <input
                type="text"
                value={newTopic}
                onChange={(e) => setNewTopic(e.target.value)}
                placeholder="Araştırılacak konu ekle…"
                className="flex-1 rounded-md border border-[#CBD5E1] px-2.5 py-1.5 text-[12px] focus:border-[#0F172A] focus:outline-none"
              />
              <button
                type="button"
                disabled={newTopic.trim().length < 2}
                onClick={() => void handleAddTopic()}
                className="flex items-center gap-1 rounded-md border border-[#0F172A] px-2.5 py-1.5 text-[12px] font-medium text-[#0F172A] hover:bg-[#F8FAFC] disabled:opacity-45"
              >
                <Plus className="h-3 w-3" />
                Ekle
              </button>
            </div>
            {state && state.learning.recentItems.length > 0 && (
              <ul className="divide-y divide-[#F1F5F9] text-[12px]">
                {state.learning.recentItems.slice(0, 4).map((it) => (
                  <li key={it.id} className="flex items-center justify-between gap-2 py-1.5">
                    <span className="truncate font-medium text-[#0F172A]">{it.title}</span>
                    <span className="shrink-0 text-[10.5px] text-[#64748B] tabular-nums">
                      +{it.factsExtracted} bağ · +{it.connectionsAdded} SPPMI
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </section>
        </aside>
      </div>
    </div>
  );
}
