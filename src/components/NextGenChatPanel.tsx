import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Activity,
  RotateCcw,
  Send,
  ThumbsDown,
  ThumbsUp,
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
  rerankedSources: Array<{ text: string; score: number }>;
  factsLearnedCount: number;
  inferredCount: number;
  loraDeltaNorm: number | null;
  feedback: 'positive' | 'negative' | null;
  durationMs: number;
}

interface BenchmarkItem {
  query: string;
  category: string;
  expected: string;
  beforePassed: boolean;
  afterPassed: boolean;
  afterAnswer: string;
  reasoningMode: string;
  groundedness: number;
}

interface BenchmarkRun {
  id: number;
  accuracyBefore: number;
  accuracyAfter: number;
  groundednessBefore: number;
  groundednessAfter: number;
  hallucinationRiskBefore: number;
  hallucinationRiskAfter: number;
  clusteringSeparation: number;
  factsCountAfter: number;
  loraSteps: number;
  durationMs: number;
  items: BenchmarkItem[];
}

interface NextGenState {
  sessionId: string;
  turns: TurnItem[];
  activeTopic: string | null;
  factsCount: number;
  conceptsCount: number;
  preferencePairsCount: number;
  positiveFeedbackCount: number;
  negativeFeedbackCount: number;
  loraSteps: number;
  loraNorm: number;
  lastDpoLoss: number | null;
  latestBenchmark: BenchmarkRun | null;
}

const STARTERS = [
  'Elma kırmızı ve tatlı bir meyvedir. Meyveler vitamin içerir. Vitamin bağışıklığı güçlendirir.',
  'Peki o bağışıklığı güçlendirir mi?',
  'Armut da elma gibi meyvedir.',
  'Hayır, elma kırmızı değil yeşildir.',
];

const MODE_TR: Record<string, string> = {
  inferred: 'Çıkarım',
  composed: 'Sentez',
  recalled: 'Hatırlama',
  code: 'Kod',
  unknown: 'Öğretilmedi',
};

export function NextGenChatPanel({ onKnowledgeChanged }: { onKnowledgeChanged?: () => void }) {
  const [state, setState] = useState<NextGenState | null>(null);
  const [input, setInput] = useState('');
  const [sending, setSending] = useState(false);
  const [benchmarking, setBenchmarking] = useState(false);
  const [showBenchmark, setShowBenchmark] = useState(false);
  const [feedbackNotice, setFeedbackNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);

  const loadState = useCallback(async () => {
    try {
      const { data } = await fetchJsonSafe<NextGenState>('/api/nextgen/state?sessionId=default');
      setState(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Sohbet durumu yüklenemedi.');
    }
  }, []);

  useEffect(() => {
    void loadState();
  }, [loadState]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [state?.turns.length]);

  const handleSend = async (overrideMsg?: string) => {
    const message = (overrideMsg ?? input).trim();
    if (!message || sending) return;
    if (!overrideMsg) setInput('');
    setSending(true);
    setError(null);
    setFeedbackNotice(null);
    try {
      const { data } = await fetchJsonSafe<{ state: NextGenState }>('/api/nextgen/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message, sessionId: 'default' }),
      });
      setState(data.state);
      onKnowledgeChanged?.();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Mesaj işlenemedi.');
    } finally {
      setSending(false);
    }
  };

  const handleFeedback = async (turnId: string, verdict: 'positive' | 'negative') => {
    setError(null);
    try {
      const { data } = await fetchJsonSafe<{
        loraDeltaNorm: number;
        dpoLossBefore: number;
        dpoLossAfter: number;
        state: NextGenState;
      }>('/api/nextgen/feedback', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ turnId, verdict, sessionId: 'default' }),
      });
      setState(data.state);
      setFeedbackNotice(
        `Geri bildirim işlendi · DPO kaybı ${data.dpoLossBefore.toFixed(3)} → ${data.dpoLossAfter.toFixed(3)} · ||ΔLoRA|| = ${data.loraDeltaNorm.toFixed(3)}`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Geri bildirim kaydedilemedi.');
    }
  };

  const handleBenchmark = async () => {
    setBenchmarking(true);
    setError(null);
    setFeedbackNotice(null);
    try {
      const { data } = await fetchJsonSafe<{ run: BenchmarkRun; state: NextGenState }>(
        '/api/nextgen/benchmark',
        { method: 'POST' }
      );
      setState(data.state);
      setShowBenchmark(true);
      onKnowledgeChanged?.();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Doğrulama testi başarısız.');
    } finally {
      setBenchmarking(false);
    }
  };

  const handleClearSession = async () => {
    try {
      const { data } = await fetchJsonSafe<NextGenState>('/api/nextgen/session?sessionId=default', {
        method: 'DELETE',
      });
      setState(data);
      setFeedbackNotice(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Sohbet temizlenemedi.');
    }
  };

  const bench = state?.latestBenchmark ?? null;

  return (
    <div className="space-y-4">
      {/* Üst Özet ve Gerçek Veri Doğrulama Çubuğu */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#E2E8F0] bg-white px-4 py-3">
        <p className="text-[12px] text-[#64748B] tabular-nums">
          {state?.factsCount ?? 0} bilgi bağı · {state?.preferencePairsCount ?? 0} tercih çifti ·{' '}
          {state?.loraSteps ?? 0} LoRA adımı
          {state?.activeTopic ? ` · Aktif konu: ${state.activeTopic}` : ''}
        </p>
        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={benchmarking}
            onClick={() => void handleBenchmark()}
            className="flex items-center gap-1.5 rounded-lg bg-[#0F172A] px-3 py-1.5 text-[12px] font-medium text-white transition-colors hover:bg-[#1E293B] disabled:opacity-45"
          >
            <Activity className="h-3.5 w-3.5" />
            {benchmarking ? 'Ölçülüyor…' : 'Gerçek Veri Testi'}
          </button>
          {bench && (
            <button
              type="button"
              onClick={() => setShowBenchmark((v) => !v)}
              className="rounded-lg border border-[#E2E8F0] px-2.5 py-1.5 text-[12px] font-medium text-[#475569] hover:bg-[#F8FAFC]"
            >
              {showBenchmark ? 'Testi Gizle' : `Sonuç (%${Math.round(bench.accuracyAfter * 100)})`}
            </button>
          )}
          <button
            type="button"
            onClick={() => void handleClearSession()}
            title="Sohbeti temizle"
            className="rounded-lg border border-[#E2E8F0] p-1.5 text-[#64748B] hover:bg-[#F8FAFC] hover:text-[#0F172A]"
          >
            <RotateCcw className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-lg border border-[#FECACA] bg-[#FEF2F2] px-4 py-2 text-[12px] text-[#991B1B]">
          {error}
        </div>
      )}

      {feedbackNotice && (
        <p className="px-1 text-[12px] font-medium text-[#047857] tabular-nums">{feedbackNotice}</p>
      )}

      {/* Gerçek Dünya Held-Out Doğrulama Özeti */}
      {showBenchmark && bench && (
        <section className="space-y-3 rounded-xl border border-[#E2E8F0] bg-white p-4">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <h2 className="text-[14px] font-semibold text-[#0F172A]">
              Çok Alanlı Held-Out Öğrenme Kanıtı
            </h2>
            <span className="text-[12px] text-[#64748B] tabular-nums">{bench.durationMs} ms</span>
          </div>

          <div className="grid grid-cols-2 gap-3 text-[12px] tabular-nums sm:grid-cols-4">
            <div className="rounded-lg border border-[#F1F5F9] bg-[#F8FAFC] p-2.5">
              <p className="text-[#64748B]">Doğruluk</p>
              <p className="mt-0.5 text-[15px] font-semibold text-[#0F172A]">
                %{Math.round(bench.accuracyBefore * 100)} → %{Math.round(bench.accuracyAfter * 100)}
              </p>
            </div>
            <div className="rounded-lg border border-[#F1F5F9] bg-[#F8FAFC] p-2.5">
              <p className="text-[#64748B]">Dayanaklılık</p>
              <p className="mt-0.5 text-[15px] font-semibold text-[#0F172A]">
                %{Math.round(bench.groundednessBefore * 100)} → %{Math.round(bench.groundednessAfter * 100)}
              </p>
            </div>
            <div className="rounded-lg border border-[#F1F5F9] bg-[#F8FAFC] p-2.5">
              <p className="text-[#64748B]">Halüsinasyon Riski</p>
              <p className="mt-0.5 text-[15px] font-semibold text-[#0F172A]">
                %{Math.round(bench.hallucinationRiskBefore * 100)} → %{Math.round(bench.hallucinationRiskAfter * 100)}
              </p>
            </div>
            <div className="rounded-lg border border-[#F1F5F9] bg-[#F8FAFC] p-2.5">
              <p className="text-[#64748B]">Kümeleme Ayrımı</p>
              <p className="mt-0.5 text-[15px] font-semibold text-[#0F172A]">
                {bench.clusteringSeparation >= 0 ? '+' : ''}{bench.clusteringSeparation.toFixed(3)}
              </p>
            </div>
          </div>

          <div className="max-h-56 divide-y divide-[#F1F5F9] overflow-y-auto text-[12px]">
            {bench.items.map((item, i) => (
              <div key={i} className="flex items-start justify-between gap-3 py-1.5">
                <div className="min-w-0">
                  <p className="font-medium text-[#0F172A]">
                    {item.query} <span className="font-normal text-[#94A3B8]">· {item.category}</span>
                  </p>
                  <p className="truncate text-[#64748B]">{item.afterAnswer}</p>
                </div>
                <span className={`shrink-0 font-medium ${item.afterPassed ? 'text-[#047857]' : 'text-[#B91C1C]'}`}>
                  {item.beforePassed ? '✓' : '×'} → {item.afterPassed ? 'geçti' : 'kaldı'}
                </span>
              </div>
            ))}
          </div>
        </section>
      )}

      {/* Konuşma Akışı */}
      <section className="flex min-h-[380px] max-h-[540px] flex-col rounded-xl border border-[#E2E8F0] bg-white">
        <div className="flex-1 space-y-4 overflow-y-auto p-4 sm:p-5">
          {!state || state.turns.length === 0 ? (
            <div className="flex h-full flex-col items-center justify-center gap-3 py-10 text-center">
              <h2 className="text-[16px] font-semibold text-[#0F172A]">
                Konuşarak Öğrenen Yeni Nesil Hafıza
              </h2>
              <p className="max-w-lg text-[13px] leading-relaxed text-[#64748B]">
                Serbest bilgi yazın, zamirle takip sorusu sorun (“Peki o ne içerir?”), analoji kurun
                (“Armut da elma gibi meyvedir.”) veya yanlış bir bilgiyi düzeltin (“Hayır, elma kırmızı değil yeşildir.”).
              </p>
            </div>
          ) : (
            state.turns.map((turn) => (
              <div
                key={turn.id}
                className={`flex ${turn.role === 'user' ? 'justify-end' : 'justify-start'}`}
              >
                <div
                  className={`max-w-[88%] rounded-xl px-4 py-3 text-[14px] leading-relaxed sm:max-w-[78%] ${
                    turn.role === 'user'
                      ? 'bg-[#0F172A] text-white'
                      : 'border border-[#E2E8F0] bg-[#F8FAFC] text-[#0F172A]'
                  }`}
                >
                  <p className="whitespace-pre-wrap">{turn.content}</p>

                  {turn.role === 'assistant' && (
                    <div className="mt-2.5 space-y-2 border-t border-[#E2E8F0] pt-2 text-[12px] text-[#64748B] tabular-nums">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span>
                          {MODE_TR[turn.reasoningMode ?? (turn.kind === 'unknown' ? 'unknown' : 'recalled')]}
                          {turn.confidence !== null ? ` · %${Math.round(turn.confidence * 100)}` : ''}
                          {turn.groundedness !== null ? ` · Dayanak %${Math.round(turn.groundedness * 100)}` : ''}
                          {` · ${turn.durationMs} ms`}
                        </span>

                        <div className="flex items-center gap-1">
                          <button
                            type="button"
                            onClick={() => void handleFeedback(turn.id, 'positive')}
                            title="Doğru (DPO + LoRA olumlu güncelleme)"
                            className={`rounded p-1 transition-colors ${
                              turn.feedback === 'positive'
                                ? 'text-[#047857]'
                                : 'text-[#94A3B8] hover:text-[#047857]'
                            }`}
                          >
                            <ThumbsUp className="h-3.5 w-3.5" />
                          </button>
                          <button
                            type="button"
                            onClick={() => void handleFeedback(turn.id, 'negative')}
                            title="Hatalı (DPO + LoRA olumsuz güncelleme)"
                            className={`rounded p-1 transition-colors ${
                              turn.feedback === 'negative'
                                ? 'text-[#B91C1C]'
                                : 'text-[#94A3B8] hover:text-[#B91C1C]'
                            }`}
                          >
                            <ThumbsDown className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      </div>

                      {(turn.reasoningChain.length > 0 || turn.rerankedSources.length > 0) && (
                        <details>
                          <summary className="cursor-pointer select-none font-medium text-[#475569] hover:text-[#0F172A]">
                            Akıl yürütme ve doğrulama
                          </summary>
                          <div className="mt-1.5 space-y-1">
                            {turn.reasoningChain.length > 0 && (
                              <ol className="list-decimal space-y-0.5 pl-4">
                                {turn.reasoningChain.map((s, idx) => (
                                  <li key={idx}>{s}</li>
                                ))}
                              </ol>
                            )}
                            {turn.rerankedSources.length > 0 && (
                              <p className="pt-1 text-[11px] text-[#64748B]">
                                Yeniden sıralanan kaynaklar:{' '}
                                {turn.rerankedSources.map((rs) => `(${rs.score.toFixed(2)})`).join(' ')}
                              </p>
                            )}
                          </div>
                        </details>
                      )}
                    </div>
                  )}
                </div>
              </div>
            ))
          )}
          <div ref={bottomRef} />
        </div>

        {/* Mesaj Yazma Alanı */}
        <div className="space-y-2 border-t border-[#E2E8F0] p-3 sm:p-4">
          <div className="flex flex-wrap gap-x-3 gap-y-1 text-[11px] text-[#64748B]">
            {STARTERS.map((s) => (
              <button
                key={s}
                type="button"
                onClick={() => void handleSend(s)}
                className="text-left underline decoration-[#E2E8F0] underline-offset-4 transition-colors hover:text-[#0F172A] hover:decoration-[#0F172A]"
              >
                {s.length > 46 ? `${s.slice(0, 46)}…` : s}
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
              placeholder="Öğret, takip sorusu sor, analoji kur veya düzelt…"
              className="flex-1 rounded-lg border border-[#CBD5E1] px-3.5 py-2.5 text-[14px] text-[#0F172A] placeholder:text-[#94A3B8] focus:border-[#0F172A] focus:outline-none"
            />
            <button
              type="submit"
              disabled={sending || !input.trim()}
              className="flex shrink-0 items-center gap-1.5 rounded-lg bg-[#0F172A] px-4 py-2.5 text-[13px] font-medium text-white transition-colors hover:bg-[#1E293B] disabled:opacity-45"
            >
              <Send className="h-3.5 w-3.5" />
              {sending ? '…' : 'Gönder'}
            </button>
          </form>
        </div>
      </section>
    </div>
  );
}
