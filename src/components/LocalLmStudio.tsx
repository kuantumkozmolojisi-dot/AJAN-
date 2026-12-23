import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Brain,
  GitBranch,
  Layers,
  MessageSquare,
  RotateCcw,
  Send,
  Sparkles,
} from 'lucide-react';

interface Neighbor {
  word: string;
  similarity: number;
  category: string;
  count: number;
}

interface NextWordCandidate {
  word: string;
  probability: number;
  count: number;
  order: 2 | 3;
}

interface LmStatus {
  apiDependency: 'none';
  embeddingDim: number;
  hiddenDim: number;
  vocabSize: number;
  totalTokensSeen: number;
  categoryCount: number;
  conceptCount: number;
  edgeCount: number;
  sentenceCount: number;
  mlpTrainLoss: number;
  mlpAccuracy: number;
  perplexity: number;
  epochsCompleted: number;
  lastTrainedAt: string | null;
  categories: Array<{ id: string; label: string; sampleCount: number }>;
  embeddingMap2D: Array<{
    word: string;
    x: number;
    y: number;
    category: string;
    count: number;
  }>;
  topConcepts: Array<{
    name: string;
    category: string;
    label: string;
    summary: string;
    edgeCount: number;
  }>;
  recentEdges: Array<{
    subject: string;
    predicate: string;
    object: string;
    weight: number;
    source: string;
  }>;
  pendingConcept: string | null;
}

interface ChatResponse {
  reply: string;
  detectedCategory: string;
  detectedCategoryLabel: string;
  confidence: number;
  categoryProbs: Array<{ category: string; label: string; probability: number }>;
  recognizedWords: Array<{
    word: string;
    raw: string;
    known: boolean;
    role: string;
    category: string;
    neighbors: Neighbor[];
  }>;
  unknownWords: string[];
  relatedFacts: Array<{ subject: string; predicate: string; object: string; weight: number }>;
  nextWordPredictions: NextWordCandidate[];
  learnedUpdate: {
    newWords: string[];
    extractedFacts: Array<{ subject: string; predicate: string; object: string }>;
    embeddingUpdates: number;
    mlpUpdated: boolean;
    lmUpdated: boolean;
    categoryBefore?: string;
    categoryAfter?: string;
    confidenceBefore?: number;
    confidenceAfter?: number;
  };
  pendingConcept: string | null;
  status: LmStatus;
}

interface ChatMessage {
  id: string;
  sender: 'user' | 'ai';
  text: string;
  meta?: Omit<ChatResponse, 'reply' | 'status'>;
}

const CAT_COLORS: Record<string, string> = {
  sohbet_selamlasma: '#1D4ED8',
  soru_bilgi: '#0F766E',
  ogretme_tanim: '#7C3AED',
  duygu_ifade: '#DB2777',
  meyve_yiyecek: '#15803D',
  hayvan_canli: '#B45309',
  nesne_esya: '#475569',
  yazilim_kod: '#0F172A',
  matematik_bilim: '#0369A1',
  genel_sohbet: '#64748B',
};

const QUICK_TESTS = [
  'merhaba nasılsın naber',
  'elma',
  'elma bir meyvedir',
  'armut bir meyvedir',
  'elma ile armut benzer mi?',
  'neler biliyorsun?',
];

function EmbeddingMapSvg({
  points,
}: {
  points: LmStatus['embeddingMap2D'];
}) {
  const width = 760;
  const height = 300;
  const pad = 34;

  const coords = useMemo(() => {
    return points.map((p) => ({
      ...p,
      cx: pad + ((p.x + 1) / 2) * (width - pad * 2),
      cy: pad + ((1 - p.y) / 2) * (height - pad * 2),
      color: CAT_COLORS[p.category] ?? '#475569',
    }));
  }, [points]);

  if (coords.length === 0) {
    return (
      <div className="flex h-[300px] items-center justify-center rounded-md border border-[#E2E5EA] bg-[#FAFBFD] text-xs text-[#64748B]">
        Vektör uzayı henüz boş.
      </div>
    );
  }

  return (
    <div className="overflow-x-auto">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full min-w-[520px] rounded-md border border-[#E2E5EA] bg-[#FAFBFD]"
        role="img"
        aria-label="64 boyutlu kelime gömme uzayı 2B PCA haritası"
      >
        <line x1={pad} y1={height / 2} x2={width - pad} y2={height / 2} stroke="#E2E5EA" strokeDasharray="4 4" />
        <line x1={width / 2} y1={pad} x2={width / 2} y2={height - pad} stroke="#E2E5EA" strokeDasharray="4 4" />
        {coords.map((pt) => (
          <g key={pt.word}>
            <circle
              cx={pt.cx}
              cy={pt.cy}
              r={Math.min(7, 3.2 + Math.log2(pt.count + 1))}
              fill={pt.color}
              fillOpacity="0.82"
            />
            <text
              x={pt.cx + 7}
              y={pt.cy + 3}
              fontSize="10"
              fill="#1E293B"
              fontFamily="ui-monospace, SFMono-Regular, monospace"
            >
              {pt.word}
            </text>
          </g>
        ))}
      </svg>
      <div className="mt-2 flex flex-wrap gap-3 text-[11px] text-[#475569]">
        {[
          ['sohbet_selamlasma', 'Konuşma'],
          ['meyve_yiyecek', 'Meyve / Yiyecek'],
          ['hayvan_canli', 'Hayvan / Canlı'],
          ['duygu_ifade', 'Duygu'],
          ['yazilim_kod', 'Yazılım'],
          ['matematik_bilim', 'Bilim'],
        ].map(([k, lbl]) => (
          <span key={k} className="inline-flex items-center gap-1.5">
            <span
              className="inline-block h-2.5 w-2.5 rounded-full"
              style={{ backgroundColor: CAT_COLORS[k] }}
            />
            {lbl}
          </span>
        ))}
      </div>
    </div>
  );
}

export function LocalLmStudio() {
  const [mode, setMode] = useState<'chat' | 'space'>('chat');
  const [status, setStatus] = useState<LmStatus | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([
    {
      id: 'welcome',
      sender: 'ai',
      text: 'Merhaba! Ben tamamen API’siz, kendi 64 boyutlu kelime vektörleriyle (Skip-Gram), çok katmanlı sinir ağıyla (MLP) ve bilgi grafiğiyle sıfırdan öğrenen yerel bir yapay zekayım. Bana "merhaba nasılsın naber" gibi konuşma kelimeleri yazabilir, "elma" gibi tek kelimeler sorabilir veya "elma bir meyvedir" diyerek istediğin her şeyi öğretebilirsin.',
    },
  ]);
  const [input, setInput] = useState('');
  const [categoryOverride, setCategoryOverride] = useState('');
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<{ kind: 'ok' | 'err'; text: string } | null>(null);

  // Uzay / Toplu eğitim araçları
  const [corpusText, setCorpusText] = useState(
    'elma bir meyvedir.\narmut bir meyvedir.\nmuz tatlı bir meyvedir.\nelma ve armut sağlıklı yiyecektir.\nkedi evcil bir hayvandır.\nköpek sadık bir hayvandır.'
  );
  const [relA, setRelA] = useState('elma');
  const [relB, setRelB] = useState('armut');
  const [relOut, setRelOut] = useState<{
    cosineSimilarity: number;
    sharedConcepts: string[];
    explanation: string;
  } | null>(null);
  const [nextPrompt, setNextPrompt] = useState('merhaba');
  const [nextOut, setNextOut] = useState<NextWordCandidate[]>([]);
  const [confirmReset, setConfirmReset] = useState(false);

  const endRef = useRef<HTMLDivElement>(null);

  const fetchStatus = useCallback(async () => {
    try {
      const res = await fetch('/api/lm/status');
      const data = await res.json();
      if (res.ok) setStatus(data as LmStatus);
    } catch {
      // Sessiz geç
    }
  }, []);

  useEffect(() => {
    void fetchStatus();
  }, [fetchStatus]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages.length]);

  const sendChat = async (forcedText?: string) => {
    const text = (forcedText ?? input).trim();
    if (!text || busy) return;
    setBusy(true);
    setNotice(null);
    if (!forcedText) setInput('');

    const userMsg: ChatMessage = {
      id: `u-${Date.now()}-${Math.random().toString(16).slice(2, 6)}`,
      sender: 'user',
      text,
    };
    setMessages((prev) => [...prev, userMsg]);

    try {
      const payload: Record<string, string> = { message: text };
      if (categoryOverride) payload.category = categoryOverride;

      const res = await fetch('/api/lm/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = (await res.json()) as ChatResponse & { error?: string };
      if (!res.ok) throw new Error(data.error || 'Sohbet yanıtı alınamadı.');

      setStatus(data.status);
      setMessages((prev) => [
        ...prev,
        {
          id: `a-${Date.now()}-${Math.random().toString(16).slice(2, 6)}`,
          sender: 'ai',
          text: data.reply,
          meta: {
            detectedCategory: data.detectedCategory,
            detectedCategoryLabel: data.detectedCategoryLabel,
            confidence: data.confidence,
            categoryProbs: data.categoryProbs,
            recognizedWords: data.recognizedWords,
            unknownWords: data.unknownWords,
            relatedFacts: data.relatedFacts,
            nextWordPredictions: data.nextWordPredictions,
            learnedUpdate: data.learnedUpdate,
            pendingConcept: data.pendingConcept,
          },
        },
      ]);
      setCategoryOverride('');
    } catch (err) {
      setNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Bağlantı hatası.' });
    } finally {
      setBusy(false);
    }
  };

  const handleTeachCorpus = async () => {
    if (corpusText.trim().length < 3) return;
    setBusy(true);
    setNotice(null);
    try {
      const res = await fetch('/api/lm/teach-text', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: corpusText, epochs: 8 }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Eğitim başarısız.');
      setStatus(data.status as LmStatus);
      setNotice({
        kind: 'ok',
        text: `${data.sentencesAdded} cümle okundu, ${data.newWords} yeni kelime ve ${data.factsLearned} bilgi bağı öğrenildi (MLP doğruluk: %${Math.round(data.mlpAccuracy * 100)}, perplexity: ${data.perplexity}).`,
      });
    } catch (err) {
      setNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Hata oluştu.' });
    } finally {
      setBusy(false);
    }
  };

  const handleConsolidate = async () => {
    setBusy(true);
    setNotice(null);
    try {
      const res = await fetch('/api/lm/consolidate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ epochs: 12 }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Pekiştirme başarısız.');
      setStatus(data.status as LmStatus);
      setNotice({
        kind: 'ok',
        text: `${data.epochsRun} epoch Skip-Gram + MLP geri yayılım tamamlandı: kayıp ${Number(data.lossBefore).toFixed(3)} → ${Number(data.lossAfter).toFixed(3)}, doğruluk %${Math.round(data.accuracyAfter * 100)}, perplexity ${data.perplexity}.`,
      });
    } catch (err) {
      setNotice({ kind: 'err', text: err instanceof Error ? err.message : 'Hata oluştu.' });
    } finally {
      setBusy(false);
    }
  };

  const handleRelation = async () => {
    if (!relA.trim() || !relB.trim()) return;
    try {
      const res = await fetch('/api/lm/relation', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ wordA: relA.trim(), wordB: relB.trim() }),
      });
      const data = await res.json();
      if (res.ok) setRelOut(data);
    } catch {
      // ignore
    }
  };

  const handleNextWord = async () => {
    if (!nextPrompt.trim()) return;
    try {
      const res = await fetch('/api/lm/predict-next', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt: nextPrompt.trim() }),
      });
      const data = await res.json();
      if (res.ok) setNextOut(data.candidates || []);
    } catch {
      // ignore
    }
  };

  const handleReset = async () => {
    setBusy(true);
    try {
      const res = await fetch('/api/lm/reset', { method: 'POST' });
      const data = await res.json();
      if (res.ok) {
        setStatus(data as LmStatus);
        setConfirmReset(false);
        setMessages([
          {
            id: 'reset',
            sender: 'ai',
            text: 'Bellek çekirdek duruma sıfırlandı. Şimdi bana yeniden istediğin her şeyi sıfırdan öğretebilirsin!',
          },
        ]);
        setNotice({ kind: 'ok', text: 'Yerel dil modeli ve 64B vektör uzayı sıfırlandı.' });
      }
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-4">
      {/* Metrik Şeridi */}
      {status && (
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
          <div className="rounded-lg border border-[#E2E5EA] bg-white p-3">
            <div className="text-[11px] text-[#64748B]">Kelime Dağarcığı</div>
            <div className="mt-0.5 font-mono text-lg font-bold tabular-nums text-[#111827]">
              {status.vocabSize}
            </div>
            <div className="text-[10px] text-[#64748B]">{status.totalTokensSeen} toplam geçiş</div>
          </div>
          <div className="rounded-lg border border-[#E2E5EA] bg-white p-3">
            <div className="text-[11px] text-[#64748B]">Embedding Uzayı</div>
            <div className="mt-0.5 font-mono text-lg font-bold tabular-nums text-[#1D4ED8]">
              {status.embeddingDim}B
            </div>
            <div className="text-[10px] text-[#64748B]">Skip-Gram SGNS</div>
          </div>
          <div className="rounded-lg border border-[#E2E5EA] bg-white p-3">
            <div className="text-[11px] text-[#64748B]">MLP Doğruluk</div>
            <div className="mt-0.5 font-mono text-lg font-bold tabular-nums text-[#15803D]">
              %{Math.round(status.mlpAccuracy * 100)}
            </div>
            <div className="text-[10px] text-[#64748B]">Kayıp: {status.mlpTrainLoss.toFixed(3)}</div>
          </div>
          <div className="rounded-lg border border-[#E2E5EA] bg-white p-3">
            <div className="text-[11px] text-[#64748B]">Dil Modeli (PP)</div>
            <div className="mt-0.5 font-mono text-lg font-bold tabular-nums text-[#111827]">
              {status.perplexity}
            </div>
            <div className="text-[10px] text-[#64748B]">Düşük = daha iyi</div>
          </div>
          <div className="rounded-lg border border-[#E2E5EA] bg-white p-3">
            <div className="text-[11px] text-[#64748B]">Bilgi Grafiği</div>
            <div className="mt-0.5 font-mono text-lg font-bold tabular-nums text-[#111827]">
              {status.conceptCount} / {status.edgeCount}
            </div>
            <div className="text-[10px] text-[#64748B]">Kavram / Bağlantı</div>
          </div>
          <div className="rounded-lg border border-[#E2E5EA] bg-white p-3">
            <div className="text-[11px] text-[#64748B]">Eğitim Epoch</div>
            <div className="mt-0.5 font-mono text-lg font-bold tabular-nums text-[#111827]">
              {status.epochsCompleted}
            </div>
            <div className="text-[10px] text-[#15803D]">API Bağımlılığı: %0</div>
          </div>
        </div>
      )}

      {/* Görünüm Geçişi + Pekiştirme */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="inline-flex rounded-md border border-[#CBD5E1] bg-white p-0.5 text-xs">
          <button
            type="button"
            onClick={() => setMode('chat')}
            className={`inline-flex items-center gap-1.5 rounded px-3 py-1.5 font-semibold ${
              mode === 'chat' ? 'bg-[#0F172A] text-white' : 'text-[#475569] hover:text-[#111827]'
            }`}
          >
            <MessageSquare className="h-3.5 w-3.5" />
            <span>Canlı Sohbet &amp; Öğrenme</span>
          </button>
          <button
            type="button"
            onClick={() => setMode('space')}
            className={`inline-flex items-center gap-1.5 rounded px-3 py-1.5 font-semibold ${
              mode === 'space' ? 'bg-[#0F172A] text-white' : 'text-[#475569] hover:text-[#111827]'
            }`}
          >
            <Layers className="h-3.5 w-3.5" />
            <span>Kavram Uzayı &amp; Toplu Eğitim</span>
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={busy}
            onClick={() => void handleConsolidate()}
            className="inline-flex items-center gap-1.5 rounded-md bg-[#1D4ED8] px-3 py-1.5 text-xs font-semibold text-white hover:bg-[#1E40AF] disabled:opacity-50"
          >
            <Sparkles className="h-3.5 w-3.5" />
            <span>Ağı Pekiştir (Skip-Gram + Backprop)</span>
          </button>
          {!confirmReset ? (
            <button
              type="button"
              onClick={() => setConfirmReset(true)}
              className="inline-flex items-center gap-1.5 rounded-md border border-[#FECACA] bg-white px-2.5 py-1.5 text-xs text-[#991B1B] hover:bg-[#FEF2F2]"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              <span>Sıfırla</span>
            </button>
          ) : (
            <div className="inline-flex items-center gap-1">
              <button
                type="button"
                onClick={() => void handleReset()}
                className="rounded-md bg-[#991B1B] px-2.5 py-1.5 text-xs font-semibold text-white"
              >
                Onayla
              </button>
              <button
                type="button"
                onClick={() => setConfirmReset(false)}
                className="rounded-md border border-[#CBD5E1] bg-white px-2 py-1.5 text-xs"
              >
                Vazgeç
              </button>
            </div>
          )}
        </div>
      </div>

      {notice && (
        <div
          className={`rounded-md border px-3 py-2 text-xs ${
            notice.kind === 'ok'
              ? 'border-[#BBF7D0] bg-[#F0FDF4] text-[#166534]'
              : 'border-[#FECACA] bg-[#FEF2F2] text-[#991B1B]'
          }`}
        >
          {notice.text}
        </div>
      )}

      {mode === 'chat' ? (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
          {/* Sol: Canlı Sohbet Penceresi */}
          <div className="flex flex-col rounded-lg border border-[#E2E5EA] bg-white lg:col-span-2">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#E2E5EA] px-4 py-2.5">
              <div className="flex items-center gap-2 text-xs font-semibold text-[#111827]">
                <Brain className="h-4 w-4 text-[#1D4ED8]" />
                <span>Sıfırdan Öğrenen Yerel Zeka Sohbeti</span>
              </div>
              {status?.pendingConcept && (
                <span className="font-mono text-[11px] text-[#B45309]">
                  Tanım bekleniyor: &quot;{status.pendingConcept}&quot;
                </span>
              )}
            </div>

            <div className="flex flex-wrap gap-1.5 border-b border-[#F1F5F9] bg-[#FAFBFD] px-4 py-2">
              {QUICK_TESTS.map((qt) => (
                <button
                  key={qt}
                  type="button"
                  disabled={busy}
                  onClick={() => void sendChat(qt)}
                  className="rounded border border-[#CBD5E1] bg-white px-2 py-1 text-[11px] text-[#334155] hover:border-[#1D4ED8] hover:text-[#1D4ED8]"
                >
                  {qt}
                </button>
              ))}
            </div>

            <div className="max-h-[420px] min-h-[300px] flex-1 space-y-3 overflow-y-auto p-4">
              {messages.map((m) => (
                <div
                  key={m.id}
                  className={`flex flex-col ${m.sender === 'user' ? 'items-end' : 'items-start'}`}
                >
                  <div
                    className={`max-w-[88%] rounded-lg px-3.5 py-2.5 text-sm leading-relaxed ${
                      m.sender === 'user'
                        ? 'bg-[#0F172A] text-white'
                        : 'border border-[#E2E5EA] bg-[#FAFBFD] text-[#111827]'
                    }`}
                  >
                    {m.text}
                  </div>
                  {m.meta && (
                    <div className="mt-1.5 w-full max-w-[88%] space-y-1.5 rounded-md border border-[#E2E5EA] bg-white p-2.5 text-[11px] text-[#475569]">
                      <div className="flex flex-wrap items-center justify-between gap-2 font-mono">
                        <span className="font-semibold text-[#1D4ED8]">
                          {m.meta.detectedCategoryLabel} (%{Math.round(m.meta.confidence * 100)})
                        </span>
                        <span className="text-[#64748B]">
                          +{m.meta.learnedUpdate.embeddingUpdates} vektör ·{' '}
                          {m.meta.learnedUpdate.newWords.length > 0
                            ? `${m.meta.learnedUpdate.newWords.length} yeni kelime`
                            : 'bilinen kelimeler'}
                          {m.meta.learnedUpdate.mlpUpdated ? ' · MLP güncellendi' : ''}
                        </span>
                      </div>

                      {m.meta.learnedUpdate.extractedFacts.length > 0 && (
                        <div className="font-mono text-[10px] text-[#15803D]">
                          Grafiğe eklendi:{' '}
                          {m.meta.learnedUpdate.extractedFacts
                            .map((f) => `(${f.subject} → ${f.object})`)
                            .join(', ')}
                        </div>
                      )}

                      {m.meta.recognizedWords.length > 0 && (
                        <div className="flex flex-wrap gap-1.5 pt-0.5">
                          {m.meta.recognizedWords.slice(0, 8).map((rw, idx) => (
                            <span
                              key={`${rw.word}-${idx}`}
                              className={`border px-1.5 py-0.5 font-mono text-[10px] ${
                                rw.known
                                  ? 'border-[#CBD5E1] bg-[#F8FAFC] text-[#334155]'
                                  : 'border-[#FDE68A] bg-[#FEFCE8] text-[#92400E]'
                              }`}
                            >
                              {rw.raw}: {rw.role}
                            </span>
                          ))}
                        </div>
                      )}

                      {m.meta.nextWordPredictions.length > 0 && (
                        <div className="font-mono text-[10px] text-[#64748B]">
                          Sonraki kelime tahmini:{' '}
                          {m.meta.nextWordPredictions
                            .slice(0, 4)
                            .map((n) => `${n.word} (%${Math.round(n.probability * 100)})`)
                            .join(' · ')}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              ))}
              <div ref={endRef} />
            </div>

            <div className="border-t border-[#E2E5EA] p-3">
              <div className="flex flex-wrap gap-2">
                <input
                  type="text"
                  value={input}
                  onChange={(e) => setInput(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') void sendChat();
                  }}
                  placeholder={
                    status?.pendingConcept
                      ? `"${status.pendingConcept}" nedir? Tek cümle yaz...`
                      : 'Yaz veya öğret: "merhaba nasılsın", "elma", "elma bir meyvedir"...'
                  }
                  className="min-w-[200px] flex-1 rounded-md border border-[#CBD5E1] px-3 py-2 text-sm text-[#111827] focus:border-[#1D4ED8] focus:outline-none"
                />
                <select
                  value={categoryOverride}
                  onChange={(e) => setCategoryOverride(e.target.value)}
                  aria-label="İsteğe bağlı kategori etiketi"
                  className="rounded-md border border-[#CBD5E1] bg-white px-2.5 py-2 text-xs text-[#334155]"
                >
                  <option value="">Otomatik kategori</option>
                  {status?.categories.map((c) => (
                    <option key={c.id} value={c.id}>
                      {c.label}
                    </option>
                  ))}
                  <option value="meyve_yiyecek">Meyve / Yiyecek</option>
                  <option value="hayvan_canli">Hayvan / Canlı</option>
                  <option value="nesne_esya">Nesne / Günlük Kavram</option>
                </select>
                <button
                  type="button"
                  disabled={busy || !input.trim()}
                  onClick={() => void sendChat()}
                  className="inline-flex items-center gap-1.5 rounded-md bg-[#1D4ED8] px-4 py-2 text-xs font-semibold text-white hover:bg-[#1E40AF] disabled:opacity-50"
                >
                  <Send className="h-3.5 w-3.5" />
                  <span>Gönder</span>
                </button>
              </div>
            </div>
          </div>

          {/* Sağ: Canlı Bilgi Grafiği */}
          <div className="space-y-4">
            <div className="rounded-lg border border-[#E2E5EA] bg-white p-4">
              <div className="mb-2 flex items-center gap-1.5 text-sm font-semibold text-[#111827]">
                <GitBranch className="h-4 w-4 text-[#1D4ED8]" />
                <span>Öğrenilen Son Bağlantılar</span>
              </div>
              <div className="max-h-72 space-y-1.5 overflow-y-auto text-xs">
                {status?.recentEdges.map((e, idx) => (
                  <div
                    key={`${e.subject}-${e.predicate}-${e.object}-${idx}`}
                    className="border-b border-[#F1F5F9] pb-1.5 font-mono text-[11px]"
                  >
                    <span className="font-semibold text-[#111827]">{e.subject}</span>{' '}
                    <span className="text-[#1D4ED8]">[{e.predicate}]</span>{' '}
                    <span className="text-[#334155]">{e.object}</span>
                    <span className="ml-2 text-[10px] text-[#94A3B8]">w:{e.weight.toFixed(1)}</span>
                  </div>
                ))}
              </div>
            </div>

            <div className="rounded-lg border border-[#E2E5EA] bg-white p-4">
              <h4 className="mb-2 text-sm font-semibold text-[#111827]">Bilinen Kavramlar</h4>
              <div className="max-h-56 divide-y divide-[#F1F5F9] overflow-y-auto text-xs">
                {status?.topConcepts.map((c) => (
                  <div key={c.name} className="py-1.5">
                    <div className="flex items-center justify-between">
                      <span className="font-mono font-semibold text-[#111827]">{c.name}</span>
                      <span className="text-[10px] text-[#64748B]">{c.label}</span>
                    </div>
                    {c.summary && (
                      <div className="mt-0.5 line-clamp-1 text-[11px] text-[#475569]">
                        {c.summary}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      ) : (
        <div className="space-y-4">
          <div className="rounded-lg border border-[#E2E5EA] bg-white p-4">
            <h3 className="text-sm font-semibold text-[#111827]">
              64 Boyutlu Vektör Uzayı (Canlı 2B PCA İzdüşümü)
            </h3>
            <p className="mb-3 mt-0.5 text-xs text-[#64748B]">
              Aynı bağlamda geçen kelimeler (ör. merhaba–nasılsın–naber veya elma–armut) Skip-Gram
              eğitimiyle bu uzayda gerçekten birbirine yaklaşır.
            </p>
            {status && <EmbeddingMapSvg points={status.embeddingMap2D} />}
          </div>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            {/* Toplu Metin Öğretici */}
            <div className="rounded-lg border border-[#E2E5EA] bg-white p-4">
              <h4 className="text-sm font-semibold text-[#111827]">Toplu Metin Öğretici (Corpus)</h4>
              <p className="mt-0.5 text-xs text-[#64748B]">
                İstediğin paragraf veya bilgi cümlelerini yapıştır; her satırdan kavram çıkarır,
                vektörleri, MLP katmanlarını ve N-gram dil modelini sıfırdan günceller.
              </p>
              <textarea
                rows={5}
                value={corpusText}
                onChange={(e) => setCorpusText(e.target.value)}
                className="mt-2.5 w-full rounded-md border border-[#CBD5E1] p-2.5 text-xs focus:border-[#1D4ED8] focus:outline-none"
              />
              <button
                type="button"
                disabled={busy}
                onClick={() => void handleTeachCorpus()}
                className="mt-2 inline-flex items-center gap-1.5 rounded-md bg-[#0F172A] px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-[#1E293B] disabled:opacity-50"
              >
                <Sparkles className="h-3.5 w-3.5" />
                <span>Metni Oku ve Ağda Eğit</span>
              </button>
            </div>

            {/* İlişki Ölçer + Sonraki Kelime Tahmini */}
            <div className="space-y-4">
              <div className="rounded-lg border border-[#E2E5EA] bg-white p-4">
                <h4 className="text-sm font-semibold text-[#111827]">
                  İki Kelime İlişkisi (64B Kosinüs + Grafik)
                </h4>
                <div className="mt-2 flex flex-wrap gap-2">
                  <input
                    type="text"
                    value={relA}
                    onChange={(e) => setRelA(e.target.value)}
                    placeholder="Kelime 1"
                    className="w-28 flex-1 rounded-md border border-[#CBD5E1] px-2.5 py-1.5 text-xs"
                  />
                  <input
                    type="text"
                    value={relB}
                    onChange={(e) => setRelB(e.target.value)}
                    placeholder="Kelime 2"
                    className="w-28 flex-1 rounded-md border border-[#CBD5E1] px-2.5 py-1.5 text-xs"
                  />
                  <button
                    type="button"
                    onClick={() => void handleRelation()}
                    className="rounded-md bg-[#1D4ED8] px-3 py-1.5 text-xs font-semibold text-white"
                  >
                    Ölç
                  </button>
                </div>
                {relOut && (
                  <p className="mt-2 rounded border border-[#E2E5EA] bg-[#FAFBFD] p-2 text-xs text-[#334155]">
                    {relOut.explanation}
                  </p>
                )}
              </div>

              <div className="rounded-lg border border-[#E2E5EA] bg-white p-4">
                <h4 className="text-sm font-semibold text-[#111827]">
                  Sonraki Kelime Tahmini (Bigram / Trigram LM)
                </h4>
                <div className="mt-2 flex gap-2">
                  <input
                    type="text"
                    value={nextPrompt}
                    onChange={(e) => setNextPrompt(e.target.value)}
                    placeholder="Örn: merhaba"
                    className="flex-1 rounded-md border border-[#CBD5E1] px-2.5 py-1.5 text-xs"
                  />
                  <button
                    type="button"
                    onClick={() => void handleNextWord()}
                    className="rounded-md bg-[#0F172A] px-3 py-1.5 text-xs font-semibold text-white"
                  >
                    Tahmin Et
                  </button>
                </div>
                {nextOut.length > 0 && (
                  <div className="mt-2 flex flex-wrap gap-2 font-mono text-[11px]">
                    {nextOut.map((c) => (
                      <span
                        key={c.word}
                        className="border border-[#CBD5E1] bg-[#FAFBFD] px-2 py-0.5 text-[#111827]"
                      >
                        {c.word} ({Math.round(c.probability * 100)}% · {c.order}-gram)
                      </span>
                    ))}
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
