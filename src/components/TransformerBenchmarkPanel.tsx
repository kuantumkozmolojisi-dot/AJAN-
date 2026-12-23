import { BarChart3, Play } from 'lucide-react';

export interface ScalingBenchmarkPoint {
  label: string;
  corpusScale: number;
  corpusLines: number;
  targetMerges: number;
  maxSeqLen: number;
  bpeTrainMs: number;
  vocabSize: number;
  totalParameters: number;
  tokensPerChar: number;
  valUnkRatePct: number;
  avgSeqLen: number;
  stepTimeMs: number;
  tokensPerSec: number;
  peakHeapMb: number;
}

export interface ScalingBenchmarkRecord {
  id: number;
  createdAt: string;
  corpusScalingExponent: number;
  tokenizerCompressionGainPct: number;
  points: ScalingBenchmarkPoint[];
}

function ScalingChartSvg({ points }: { points: ScalingBenchmarkPoint[] }) {
  const width = 760;
  const height = 220;
  const padL = 52;
  const padR = 56;
  const padT = 20;
  const padB = 34;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;

  if (points.length === 0) return null;

  const maxMs = Math.max(1, ...points.flatMap((p) => [p.bpeTrainMs, p.stepTimeMs]));
  const maxTpc = Math.max(0.2, ...points.map((p) => p.tokensPerChar));
  const minTpc = Math.max(0, Math.min(...points.map((p) => p.tokensPerChar)) * 0.85);
  const tpcSpan = Math.max(0.05, maxTpc - minTpc);

  const xAt = (i: number) =>
    points.length > 1 ? padL + (i / (points.length - 1)) * innerW : padL + innerW / 2;
  const yMs = (v: number) => padT + innerH * (1 - v / maxMs);
  const yTpc = (v: number) => padT + innerH * (1 - (v - minTpc) / tpcSpan);

  const bpePath = points
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${xAt(i).toFixed(1)} ${yMs(p.bpeTrainMs).toFixed(1)}`)
    .join(' ');
  const stepPath = points
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${xAt(i).toFixed(1)} ${yMs(p.stepTimeMs).toFixed(1)}`)
    .join(' ');
  const tpcPath = points
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${xAt(i).toFixed(1)} ${yTpc(p.tokensPerChar).toFixed(1)}`)
    .join(' ');

  return (
    <div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full rounded-md border border-[#E2E5EA] bg-[#FAFBFD]"
        role="img"
        aria-label="Ölçekleme Benchmark Grafiği"
      >
        {[0, 0.25, 0.5, 0.75, 1].map((f) => {
          const y = padT + innerH * (1 - f);
          const msVal = maxMs * f;
          const tpcVal = minTpc + tpcSpan * f;
          return (
            <g key={f}>
              <line x1={padL} y1={y} x2={width - padR} y2={y} stroke="#E2E5EA" strokeWidth="1" />
              <text x={padL - 8} y={y + 4} textAnchor="end" fontSize="10" fill="#475569">
                {msVal.toFixed(0)}ms
              </text>
              <text x={width - padR + 8} y={y + 4} textAnchor="start" fontSize="10" fill="#15803D">
                {tpcVal.toFixed(2)}
              </text>
            </g>
          );
        })}

        {points.map((p, i) => (
          <text
            key={`${p.label}-${i}`}
            x={xAt(i)}
            y={height - 10}
            textAnchor="middle"
            fontSize="10"
            fill="#475569"
          >
            {p.corpusScale}× / {p.targetMerges}m / ctx{p.maxSeqLen}
          </text>
        ))}

        {points.length > 1 && <path d={bpePath} fill="none" stroke="#1D4ED8" strokeWidth="2.2" />}
        {points.length > 1 && <path d={stepPath} fill="none" stroke="#D97706" strokeWidth="2" />}
        {points.length > 1 && (
          <path d={tpcPath} fill="none" stroke="#15803D" strokeWidth="2" strokeDasharray="5 3" />
        )}

        {points.map((p, i) => (
          <g key={`pts-${i}`}>
            <circle cx={xAt(i)} cy={yMs(p.bpeTrainMs)} r="3.5" fill="#1D4ED8" />
            <circle cx={xAt(i)} cy={yMs(p.stepTimeMs)} r="3.5" fill="#D97706" />
            <circle cx={xAt(i)} cy={yTpc(p.tokensPerChar)} r="3.5" fill="#15803D" />
          </g>
        ))}
      </svg>
      <div className="mt-1.5 flex flex-wrap gap-4 text-[11px] text-[#475569]">
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-2 w-2 rounded-full bg-[#1D4ED8]" /> BPE Eğitim Süresi (ms)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-2 w-2 rounded-full bg-[#D97706]" /> Fwd+Bwd+AdamW Adımı (ms)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-0.5 w-3.5 border-t-2 border-dashed border-[#15803D]" /> Held-out Val
          Token/Karakter (sağ eksen)
        </span>
      </div>
    </div>
  );
}

export function TransformerBenchmarkPanel({
  benchmarks,
  busy,
  includeLargeScale,
  onToggleLargeScale,
  onRunBenchmark,
}: {
  benchmarks: ScalingBenchmarkRecord[];
  busy: boolean;
  includeLargeScale: boolean;
  onToggleLargeScale: (next: boolean) => void;
  onRunBenchmark: () => void;
}) {
  const latest = benchmarks[0] ?? null;

  return (
    <div className="space-y-4">
      <div className="rounded-lg border border-[#E2E5EA] bg-white p-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="flex items-center gap-2 text-sm font-semibold text-[#111827]">
              <BarChart3 className="h-4 w-4 text-[#1D4ED8]" />
              <span>Ampirik Tokenizer &amp; Model Ölçekleme Benchmarkı</span>
            </div>
            <p className="mt-0.5 text-xs text-[#64748B]">
              Büyüyen külliyat, BPE merge bütçesi ve bağlam uzunluklarında gerçek süre, sıkıştırma oranı (held-out val),
              UNK oranı ve bellek ölçümü yapılır; sonuçlar SQLite’a kaydedilir.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-3">
            <label className="inline-flex items-center gap-1.5 text-xs text-[#475569]">
              <input
                type="checkbox"
                checked={includeLargeScale}
                onChange={(e) => onToggleLargeScale(e.target.checked)}
                className="rounded border-[#CBD5E1]"
              />
              <span>8× / 160 merge dahil</span>
            </label>
            <button
              type="button"
              disabled={busy}
              onClick={onRunBenchmark}
              className="inline-flex items-center gap-1.5 rounded-md bg-[#1D4ED8] px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-[#1E40AF] disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5" />
              <span>{busy ? 'Ölçülüyor…' : 'Benchmark Çalıştır'}</span>
            </button>
          </div>
        </div>

        {!latest ? (
          <div className="mt-4 rounded-md border border-[#E2E5EA] bg-[#FAFBFD] p-6 text-center text-xs text-[#64748B]">
            Henüz kayıtlı ölçekleme benchmarkı yok. Gerçek BPE ve Transformer adım ölçümleri için yukarıdaki düğmeye basın.
          </div>
        ) : (
          <div className="mt-4 space-y-4">
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              <div className="rounded-md border border-[#E2E5EA] bg-[#FAFBFD] p-3">
                <div className="text-[11px] text-[#64748B]">Log-Log BPE Ölçek Üssü</div>
                <div className="mt-1 font-mono text-base font-bold tabular-nums text-[#1D4ED8]">
                  α = {latest.corpusScalingExponent.toFixed(3)}
                </div>
                <div className="mt-0.5 text-[10px] text-[#64748B]">T(N) ∝ N^α (ampirik)</div>
              </div>
              <div className="rounded-md border border-[#E2E5EA] bg-[#FAFBFD] p-3">
                <div className="text-[11px] text-[#64748B]">Sıkıştırma Kazancı (Val)</div>
                <div className="mt-1 font-mono text-base font-bold tabular-nums text-[#15803D]">
                  %{latest.tokenizerCompressionGainPct.toFixed(1)}
                </div>
                <div className="mt-0.5 text-[10px] text-[#64748B]">Token/karakter düşüşü</div>
              </div>
              <div className="rounded-md border border-[#E2E5EA] bg-[#FAFBFD] p-3">
                <div className="text-[11px] text-[#64748B]">Son Nokta Hızı</div>
                <div className="mt-1 font-mono text-base font-bold tabular-nums text-[#111827]">
                  {latest.points[latest.points.length - 1]?.tokensPerSec.toLocaleString('tr-TR') ?? 0} tok/s
                </div>
                <div className="mt-0.5 text-[10px] text-[#64748B]">
                  ctx={latest.points[latest.points.length - 1]?.maxSeqLen ?? 128}
                </div>
              </div>
              <div className="rounded-md border border-[#E2E5EA] bg-[#FAFBFD] p-3">
                <div className="text-[11px] text-[#64748B]">Son Ölçüm</div>
                <div className="mt-1 font-mono text-xs font-semibold text-[#111827]">
                  #{latest.id} · {new Date(latest.createdAt).toLocaleTimeString('tr-TR')}
                </div>
                <div className="mt-0.5 text-[10px] text-[#64748B]">{latest.points.length} ölçek noktası</div>
              </div>
            </div>

            <ScalingChartSvg points={latest.points} />

            <div className="overflow-x-auto rounded-md border border-[#E2E5EA]">
              <table className="w-full text-left font-mono text-[11px] tabular-nums">
                <thead className="bg-[#F8FAFC] text-[#64748B]">
                  <tr>
                    <th className="px-2.5 py-1.5">Ölçek Konfigürasyonu</th>
                    <th className="px-2.5 py-1.5 text-right">Parametre</th>
                    <th className="px-2.5 py-1.5 text-right">Satır</th>
                    <th className="px-2.5 py-1.5 text-right">Sözlük</th>
                    <th className="px-2.5 py-1.5 text-right">BPE (ms)</th>
                    <th className="px-2.5 py-1.5 text-right">Tok/Kar</th>
                    <th className="px-2.5 py-1.5 text-right">Val UNK%</th>
                    <th className="px-2.5 py-1.5 text-right">Adım (ms)</th>
                    <th className="px-2.5 py-1.5 text-right">Tok/sn</th>
                    <th className="px-2.5 py-1.5 text-right">Heap (MB)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#E2E5EA]">
                  {latest.points.map((p, idx) => (
                    <tr key={`${p.label}-${idx}`}>
                      <td className="px-2.5 py-1.5 font-sans font-medium text-[#111827]">{p.label}</td>
                      <td className="px-2.5 py-1.5 text-right text-[#111827]">{p.totalParameters.toLocaleString('tr-TR')}</td>
                      <td className="px-2.5 py-1.5 text-right text-[#475569]">{p.corpusLines}</td>
                      <td className="px-2.5 py-1.5 text-right">{p.vocabSize}</td>
                      <td className="px-2.5 py-1.5 text-right text-[#1D4ED8]">{p.bpeTrainMs.toFixed(1)}</td>
                      <td className="px-2.5 py-1.5 text-right text-[#15803D]">{p.tokensPerChar.toFixed(3)}</td>
                      <td className="px-2.5 py-1.5 text-right text-[#D97706]">%{p.valUnkRatePct.toFixed(1)}</td>
                      <td className="px-2.5 py-1.5 text-right">{p.stepTimeMs.toFixed(1)}</td>
                      <td className="px-2.5 py-1.5 text-right font-semibold">{p.tokensPerSec}</td>
                      <td className="px-2.5 py-1.5 text-right text-[#475569]">{p.peakHeapMb.toFixed(1)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>

      {benchmarks.length > 1 && (
        <div className="rounded-lg border border-[#E2E5EA] bg-white p-4">
          <h4 className="mb-2 text-xs font-semibold text-[#111827]">Önceki Benchmark Kayıtları (SQLite)</h4>
          <div className="divide-y divide-[#E2E5EA] text-xs font-mono tabular-nums">
            {benchmarks.slice(1).map((b) => (
              <div key={b.id} className="flex flex-wrap items-center justify-between gap-2 py-1.5">
                <span className="text-[#111827]">
                  #{b.id} · {new Date(b.createdAt).toLocaleString('tr-TR')}
                </span>
                <span className="text-[#475569]">
                  α={b.corpusScalingExponent.toFixed(3)} · Sıkıştırma %{b.tokenizerCompressionGainPct.toFixed(1)} ·{' '}
                  {b.points.length} nokta
                </span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
