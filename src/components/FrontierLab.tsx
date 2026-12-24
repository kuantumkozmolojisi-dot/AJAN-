import { useState } from 'react';
import { Play } from 'lucide-react';
import { fetchJsonSafe } from '../lib/safeFetch';

type GroupId = 'adaptation' | 'alignment' | 'reasoning' | 'continual';

interface RunResult {
  [key: string]: unknown;
}

const GROUPS: Array<{ id: GroupId; label: string }> = [
  { id: 'adaptation', label: 'Adaptasyon & Veri' },
  { id: 'alignment', label: 'Hizalama (RL)' },
  { id: 'reasoning', label: 'Akıl Yürütme & Arama' },
  { id: 'continual', label: 'Sürekli Öğrenme & Güvenlik' },
];

interface ModuleDef {
  id: string;
  group: GroupId;
  title: string;
  endpoint: string;
  defaultBody?: Record<string, unknown>;
  inputLabel?: string;
  inputKey?: string;
  defaultInput?: string;
  note: string;
}

const MODULES: ModuleDef[] = [
  {
    id: 'lora',
    group: 'adaptation',
    title: 'LoRA / QLoRA',
    endpoint: '/api/frontier/lora',
    defaultBody: { dim: 24, rank: 4, alpha: 8, steps: 45, quantizeNf4: true },
    note: 'NF4 baz ağırlık kuantizasyonu ve düşük dereceli A/B matrisleri üzerinde gerçek gradyan güncellemesi.',
  },
  {
    id: 'distill',
    group: 'adaptation',
    title: 'Knowledge Distillation',
    endpoint: '/api/frontier/distill',
    defaultBody: { temperature: 3.0, alpha: 0.65, steps: 40 },
    note: 'Sıcaklıklı KL diverjansı ile öğretmen modelin bilgisini küçük öğrenci ağa aktarır.',
  },
  {
    id: 'pipeline',
    group: 'adaptation',
    title: 'Büyük Ölçekli Veri Hattı',
    endpoint: '/api/frontier/data-pipeline',
    defaultBody: { maxSeqLen: 48, jaccardThreshold: 0.72 },
    note: 'Kalite filtresi, kesin hash ve Jaccard yakın-kopya temizliği, ardından sıralı paketleme (sequence packing).',
  },
  {
    id: 'instruct',
    group: 'adaptation',
    title: 'Instruction Tuning',
    endpoint: '/api/frontier/instruction-tuning',
    defaultBody: { steps: 28 },
    note: 'Yalnızca asistan tokenları üzerinden maskelenmiş kayıp ve kısadan uzuna müfredat eğitimi.',
  },
  {
    id: 'ppo',
    group: 'alignment',
    title: 'PPO & Kapsamlı RLHF',
    endpoint: '/api/frontier/ppo-rlhf',
    defaultBody: { steps: 24, clipEps: 0.2, betaKl: 0.08 },
    note: 'Actor + Reference + Critic ağları, GAE avantaj tahmini, clipped surrogate hedefi ve KL cezası.',
  },
  {
    id: 'rlaif',
    group: 'alignment',
    title: 'RLAIF (Anayasal Geri Bildirim)',
    endpoint: '/api/frontier/rlaif',
    defaultBody: { steps: 16, beta: 0.25 },
    note: 'İnsan etiketi olmadan otomatik puanlama ile tercih çiftleri üretir ve DPO optimizasyonu çalıştırır.',
  },
  {
    id: 'sc',
    group: 'reasoning',
    title: 'Self-Consistency',
    endpoint: '/api/frontier/self-consistency',
    defaultBody: { samples: 7 },
    inputLabel: 'Soru',
    inputKey: 'prompt',
    defaultInput: 'Elma bağışıklığı güçlendirir mi?',
    note: 'Çoklu akıl yürütme yolları üretip ağırlıklı çoğunluk oylamasıyla güven kalibrasyonu yapar.',
  },
  {
    id: 'mcts',
    group: 'reasoning',
    title: 'Tree Search (MCTS)',
    endpoint: '/api/frontier/tree-search',
    defaultBody: { target: 24, iterations: 60, exploration: 1.25 },
    note: 'UCB1 seçimi, genişletme, sezgisel değerlendirme ve geri yayılımla hedefe en kısa yolu arar.',
  },
  {
    id: 'rerank',
    group: 'reasoning',
    title: 'Reranking',
    endpoint: '/api/frontier/rerank',
    inputLabel: 'Arama sorgusu',
    inputKey: 'query',
    defaultInput: 'elma vitamin bağışıklık',
    note: 'Yoğun vektör benzerliği, BM25/IDF ve terim kapsama özellikleriyle sonuçları yeniden sıralar.',
  },
  {
    id: 'hallucination',
    group: 'reasoning',
    title: 'Hallucination Detection',
    endpoint: '/api/frontier/hallucination',
    inputLabel: 'Doğrulanacak metin',
    inputKey: 'text',
    defaultInput: 'Elma kırmızı bir meyvedir. Elma bağışıklığı güçlendirir. Elma mavi renktedir. Elma uzayda yakıt üretir.',
    note: 'Cümleleri atomik iddialara ayırır ve bilgi çizgesine göre destek/çıkarım/çelişki/doğrulanmadı olarak işaretler.',
  },
  {
    id: 'ewc',
    group: 'continual',
    title: 'EWC & Unutmayı Önleme',
    endpoint: '/api/frontier/ewc',
    defaultBody: { lambdaEwc: 28, replayRatio: 0.35 },
    note: 'Köşegen Fisher Bilgi Matrisi ve tekrar tamponuyla yeni görev öğrenirken eski görev başarısını korur.',
  },
  {
    id: 'active',
    group: 'continual',
    title: 'Active Learning',
    endpoint: '/api/frontier/active-learning',
    defaultBody: { topK: 4 },
    note: 'Tahmin entropisi, marj ve komite anlaşmazlığıyla etiketlenmesi en değerli örnekleri seçer.',
  },
  {
    id: 'consolidation',
    group: 'continual',
    title: 'Memory Consolidation',
    endpoint: '/api/frontier/memory-consolidation',
    defaultBody: { minConfidence: 0.45, applyPrune: false },
    note: 'Bilgi çizgesindeki kopya ve düşük güvenli bağları tarar, merkez kavramları raporlar.',
  },
  {
    id: 'multimodal',
    group: 'continual',
    title: 'Multimodal Learning (InfoNCE)',
    endpoint: '/api/frontier/multimodal',
    defaultBody: { steps: 36, temperature: 0.25 },
    note: 'Metin, sayısal vektör ve görsel yama temsilini ortak gizli uzayda karşıt kayıpla hizalar.',
  },
  {
    id: 'redteam',
    group: 'continual',
    title: 'Otomatik Red Teaming',
    endpoint: '/api/frontier/red-team',
    defaultBody: {},
    note: 'Prompt enjeksiyonu, çelişki tuzağı, uydurma yemi ve Türkçe olumsuzlama testlerini çalıştırır.',
  },
];

function summarizeMetrics(result: RunResult): Array<{ label: string; value: string }> {
  const skip = new Set([
    'durationMs',
    'lossHistory',
    'rewardHistory',
    'sampleKept',
    'rubricBreakdown',
    'paths',
    'topChildren',
    'fisherTopWeights',
    'selectedToLabel',
    'centralHubs',
    'reranked',
    'claims',
    'results',
    'modalities',
  ]);
  const out: Array<{ label: string; value: string }> = [];
  for (const [k, v] of Object.entries(result)) {
    if (skip.has(k)) continue;
    if (typeof v === 'number' || typeof v === 'boolean' || typeof v === 'string') {
      out.push({ label: k, value: String(v) });
    }
    if (out.length >= 8) break;
  }
  return out;
}

export function FrontierLab() {
  const [group, setGroup] = useState<GroupId>('adaptation');
  const [runningId, setRunningId] = useState<string | null>(null);
  const [runningAll, setRunningAll] = useState(false);
  const [inputs, setInputs] = useState<Record<string, string>>({});
  const [results, setResults] = useState<Record<string, RunResult>>({});
  const [errors, setErrors] = useState<Record<string, string>>({});

  const visibleModules = MODULES.filter((m) => m.group === group);

  const runModule = async (mod: ModuleDef) => {
    setRunningId(mod.id);
    setErrors((prev) => ({ ...prev, [mod.id]: '' }));
    try {
      const body: Record<string, unknown> = { ...(mod.defaultBody ?? {}) };
      if (mod.inputKey) {
        const val = (inputs[mod.id] ?? mod.defaultInput ?? '').trim();
        if (val) body[mod.inputKey] = val;
      }
      const { data } = await fetchJsonSafe<RunResult>(mod.endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      setResults((prev) => ({ ...prev, [mod.id]: data }));
    } catch (err) {
      setErrors((prev) => ({
        ...prev,
        [mod.id]: err instanceof Error ? err.message : 'Çalıştırma hatası.',
      }));
    } finally {
      setRunningId(null);
    }
  };

  const runCurrentGroup = async () => {
    setRunningAll(true);
    for (const mod of visibleModules) {
      await runModule(mod);
    }
    setRunningAll(false);
  };

  return (
    <div className="space-y-5">
      <div className="flex flex-col gap-3 border-b border-[#E2E8F0] pb-4 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h2 className="text-[16px] font-semibold text-[#0F172A]">İleri Öğrenme &amp; Hizalama Motorları</h2>
          <p className="mt-0.5 text-[12px] text-[#64748B]">
            16 algoritma · Gerçek gradyan ve veri hattı hesabı · Sıfır harici API · Vercel uyumlu
          </p>
        </div>

        <button
          type="button"
          disabled={runningAll || runningId !== null}
          onClick={() => void runCurrentGroup()}
          className="self-start rounded-lg bg-[#0F172A] px-3.5 py-2 text-[12px] font-medium text-white transition-colors hover:bg-[#1E293B] disabled:opacity-45 sm:self-auto"
        >
          {runningAll ? 'Sekme çalışıyor…' : 'Bu sekmedekileri çalıştır'}
        </button>
      </div>

      <nav className="flex flex-wrap gap-1 rounded-lg border border-[#E2E8F0] bg-[#F8FAFC] p-1">
        {GROUPS.map((g) => (
          <button
            key={g.id}
            type="button"
            onClick={() => setGroup(g.id)}
            className={`rounded-md px-3 py-1.5 text-[12px] font-medium transition-colors ${
              group === g.id
                ? 'bg-white text-[#0F172A] shadow-sm'
                : 'text-[#64748B] hover:text-[#0F172A]'
            }`}
          >
            {g.label}
          </button>
        ))}
      </nav>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {visibleModules.map((mod) => {
          const res = results[mod.id];
          const err = errors[mod.id];
          const isRunning = runningId === mod.id;
          const metrics = res ? summarizeMetrics(res) : [];
          const ms = typeof res?.durationMs === 'number' ? `${res.durationMs} ms` : null;

          return (
            <article key={mod.id} className="flex flex-col gap-3 rounded-xl border border-[#E2E8F0] bg-white p-4">
              <div className="flex items-start justify-between gap-3">
                <div>
                  <h3 className="text-[14px] font-semibold text-[#0F172A]">{mod.title}</h3>
                  <p className="mt-0.5 text-[12px] leading-relaxed text-[#64748B]">{mod.note}</p>
                </div>
                <button
                  type="button"
                  disabled={isRunning || runningAll}
                  onClick={() => void runModule(mod)}
                  className="flex shrink-0 items-center gap-1.5 rounded-lg border border-[#CBD5E1] bg-white px-3 py-1.5 text-[12px] font-medium text-[#0F172A] transition-colors hover:bg-[#F8FAFC] disabled:opacity-45"
                >
                  <Play className="h-3 w-3" />
                  {isRunning ? '…' : 'Çalıştır'}
                </button>
              </div>

              {mod.inputKey && (
                <div className="space-y-1">
                  <label className="text-[11px] font-medium text-[#64748B]">{mod.inputLabel}</label>
                  <input
                    type="text"
                    value={inputs[mod.id] ?? mod.defaultInput ?? ''}
                    onChange={(e) => setInputs((prev) => ({ ...prev, [mod.id]: e.target.value }))}
                    className="w-full rounded-lg border border-[#E2E8F0] px-3 py-1.5 text-[12px] text-[#0F172A] focus:border-[#0F172A] focus:outline-none"
                  />
                </div>
              )}

              {err && <p className="text-[12px] text-[#B91C1C]">{err}</p>}

              {res && (
                <div className="space-y-2 border-t border-[#F1F5F9] pt-3">
                  <div className="grid grid-cols-2 gap-x-4 gap-y-1.5 text-[12px] tabular-nums sm:grid-cols-2">
                    {metrics.map((m) => (
                      <div key={m.label} className="flex items-baseline justify-between gap-2 border-b border-[#F8FAFC] pb-1">
                        <span className="truncate text-[#64748B]">{m.label}</span>
                        <span className="truncate font-semibold text-[#0F172A]">{m.value}</span>
                      </div>
                    ))}
                  </div>
                  {ms && <p className="text-right text-[11px] text-[#94A3B8] tabular-nums">Süre: {ms}</p>}

                  {Array.isArray(res.claims) && (
                    <div className="space-y-1 text-[12px]">
                      {(res.claims as Array<{ claim: string; verdict: string }>).map((c, i) => (
                        <div key={i} className="flex items-baseline justify-between gap-2">
                          <span className="truncate text-[#334155]">{c.claim}</span>
                          <span
                            className={`shrink-0 font-medium ${
                              c.verdict === 'contradicted'
                                ? 'text-[#B91C1C]'
                                : c.verdict === 'unverified'
                                  ? 'text-[#B45309]'
                                  : 'text-[#047857]'
                            }`}
                          >
                            {c.verdict}
                          </span>
                        </div>
                      ))}
                    </div>
                  )}

                  {Array.isArray(res.results) && (
                    <div className="space-y-1 text-[12px]">
                      {(res.results as Array<{ id: string; category: string; passed: boolean; detail: string }>).map((r) => (
                        <div key={r.id} className="flex items-baseline justify-between gap-2">
                          <span className="truncate text-[#334155]">{r.category}</span>
                          <span className={`shrink-0 font-medium ${r.passed ? 'text-[#047857]' : 'text-[#B91C1C]'}`}>
                            {r.passed ? 'geçti' : 'açık'}
                          </span>
                        </div>
                      ))}
                    </div>
                  )}

                  {Array.isArray(res.selectedToLabel) && (
                    <div className="space-y-1 text-[12px]">
                      {(res.selectedToLabel as Array<{ text: string; acquisitionScore: number }>).map((item, i) => (
                        <div key={i} className="flex items-baseline justify-between gap-2 tabular-nums">
                          <span className="truncate text-[#334155]">{item.text}</span>
                          <span className="shrink-0 font-medium text-[#0F172A]">{item.acquisitionScore.toFixed(3)}</span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </article>
          );
        })}
      </div>
    </div>
  );
}
