import { AlertTriangle, CheckCircle2, MinusCircle, ShieldCheck, XCircle } from 'lucide-react';
import type { A4Output, SandboxExecutionSummary } from '../../shared/contracts';

interface TestResultsPanelProps {
  a4Tests: A4Output | null;
  execution: SandboxExecutionSummary | null;
}

function RunStatusLabel({
  status,
}: {
  status: 'passed' | 'failed' | 'timeout' | 'not_run';
}) {
  if (status === 'passed') {
    return (
      <span className="inline-flex items-center gap-1 text-xs font-medium text-[#15803D]">
        <CheckCircle2 className="h-3.5 w-3.5" />
        <span>Geçti</span>
      </span>
    );
  }
  if (status === 'failed') {
    return (
      <span className="inline-flex items-center gap-1 text-xs font-medium text-[#B91C1C]">
        <XCircle className="h-3.5 w-3.5" />
        <span>Başarısız</span>
      </span>
    );
  }
  if (status === 'timeout') {
    return (
      <span className="inline-flex items-center gap-1 text-xs font-medium text-[#B45309]">
        <AlertTriangle className="h-3.5 w-3.5" />
        <span>Zaman Aşımı</span>
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1 text-xs font-medium text-[#64748B]">
      <MinusCircle className="h-3.5 w-3.5" />
      <span>Çalıştırılamadı</span>
    </span>
  );
}

const KIND_LABEL: Record<string, string> = {
  reproduction: 'Hata Yeniden Üretim',
  normal: 'Normal Durum',
  edge: 'Sınır Durumu',
  security: 'Güvenlik',
  regression: 'Regresyon',
};

export function TestResultsPanel({ a4Tests, execution }: TestResultsPanelProps) {
  if (!execution || (execution.results.length === 0 && !a4Tests?.tests.length)) {
    return (
      <section className="rounded-xl border border-[#E2E5EA] bg-white px-6 py-14 text-center">
        <h2 className="font-display text-lg font-semibold text-[#111827]">
          Henüz test sonucu yok
        </h2>
        <p className="mx-auto mt-2 max-w-md text-sm text-[#4B5563]">
          Analiz çalıştırıldığında A4 (Test Tasarım) test senaryolarını üretir ve A5 (Güvenli
          Çalıştırma) desteklenen dillerde izole sunucu ortamında hem orijinal hem düzeltilmiş
          kodu gerçekten çalıştırır.
        </p>
      </section>
    );
  }

  return (
    <div className="flex flex-col gap-5">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[#E2E5EA] pb-4">
        <div>
          <h2 className="font-display text-xl font-semibold tracking-tight text-[#111827]">
            Test Tasarımı ve İzole Çalıştırma Sonuçları
          </h2>
          <p className="mt-1 text-sm text-[#4B5563]">{execution.reason}</p>
        </div>

        <div className="flex flex-wrap items-center gap-4 text-xs font-mono tabular-nums text-[#334155]">
          <span>Ortam: {execution.runtimeName}</span>
          <span className="text-[#CBD5E1]" aria-hidden="true">
            ·
          </span>
          <span>
            Orijinal: {execution.originalPassed} geçti / {execution.originalFailed} başarısız
          </span>
          <span className="text-[#CBD5E1]" aria-hidden="true">
            ·
          </span>
          <span>
            Düzeltilmiş: {execution.fixedPassed} geçti / {execution.fixedFailed} başarısız
          </span>
        </div>
      </div>

      {/* İzolasyon kanıtları */}
      {execution.isolationDetails.length > 0 ? (
        <section className="rounded-xl border border-[#E2E5EA] bg-white px-5 py-4">
          <div className="flex items-center gap-2 text-xs font-semibold text-[#111827]">
            <ShieldCheck className="h-4 w-4 text-[#15803D]" />
            <span>Uygulanan Sunucu Tarafı İzolasyon Önlemleri</span>
          </div>
          <ul className="mt-2 grid grid-cols-1 gap-1.5 text-xs text-[#4B5563] sm:grid-cols-2 lg:grid-cols-3 list-disc pl-4">
            {execution.isolationDetails.map((detail, idx) => (
              <li key={idx}>{detail}</li>
            ))}
          </ul>
        </section>
      ) : (
        <section className="rounded-xl border border-[#FDE68A] bg-[#FFFBEB] px-5 py-3.5 text-xs text-[#92400E]">
          <strong>Çalıştırılamadı:</strong> {execution.reason}
        </section>
      )}

      {/* Test satırları */}
      <div className="flex flex-col gap-4">
        {execution.results.map((res) => {
          const def = a4Tests?.tests.find((t) => t.id === res.testId);
          return (
            <article
              key={res.testId}
              className="overflow-hidden rounded-xl border border-[#E2E5EA] bg-white"
            >
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#E2E5EA] px-5 py-3">
                <div>
                  <div className="flex flex-wrap items-center gap-2 text-xs text-[#64748B]">
                    <span className="font-mono font-medium text-[#334155]">
                      {res.testId}
                    </span>
                    <span aria-hidden="true">·</span>
                    <span>{KIND_LABEL[res.kind] || res.kind}</span>
                    <span aria-hidden="true">·</span>
                    <span className="font-mono tabular-nums">{res.durationMs} ms</span>
                  </div>
                  <h3 className="mt-0.5 text-sm font-semibold text-[#111827]">
                    {res.name}
                  </h3>
                </div>

                <div className="flex items-center gap-4 text-xs">
                  <div className="flex items-center gap-1.5">
                    <span className="text-[#64748B]">Orijinal:</span>
                    <RunStatusLabel status={res.originalStatus} />
                  </div>
                  <div className="flex items-center gap-1.5">
                    <span className="text-[#64748B]">Düzeltilmiş:</span>
                    <RunStatusLabel status={res.fixedStatus} />
                  </div>
                </div>
              </div>

              {def && (
                <div className="border-b border-[#F1F5F9] px-5 py-3 text-xs text-[#4B5563]">
                  <p>{def.description}</p>
                  <p className="mt-1">
                    <strong className="text-[#1F2937]">Beklenen:</strong>{' '}
                    {def.expectedBehavior}
                  </p>
                  <pre className="mt-2 overflow-x-auto rounded-lg bg-[#F8FAFC] p-2.5 font-mono text-[11px] leading-relaxed text-[#1E293B]">
                    {def.code}
                  </pre>
                </div>
              )}

              <div className="grid grid-cols-1 divide-y divide-[#1E293B] bg-[#0F172A] lg:grid-cols-2 lg:divide-x lg:divide-y-0">
                <div className="p-3.5">
                  <div className="mb-1.5 text-[11px] font-medium text-[#94A3B8]">
                    Orijinal Kod Çıktısı
                  </div>
                  <pre className="max-h-36 overflow-auto font-mono text-[11px] leading-relaxed text-[#E2E8F0] whitespace-pre-wrap break-words lab-scroll-dark">
                    {res.originalOutput}
                  </pre>
                </div>
                <div className="p-3.5">
                  <div className="mb-1.5 text-[11px] font-medium text-[#94A3B8]">
                    Düzeltilmiş Kod Çıktısı
                  </div>
                  <pre className="max-h-36 overflow-auto font-mono text-[11px] leading-relaxed text-[#E2E8F0] whitespace-pre-wrap break-words lab-scroll-dark">
                    {res.fixedOutput}
                  </pre>
                </div>
              </div>
            </article>
          );
        })}
      </div>
    </div>
  );
}
