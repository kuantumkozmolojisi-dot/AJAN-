import { useState } from 'react';
import { ChevronDown, ChevronRight } from 'lucide-react';
import type { AgentId, AgentTraceEntry } from '../../shared/contracts';

interface TracePanelProps {
  trace: AgentTraceEntry[];
  retryEvents: Array<{ attempt: number; reasons: string[] }>;
  focusedAgentId: AgentId | null;
}

const STATUS_TEXT: Record<AgentTraceEntry['status'], string> = {
  pending: 'Bekliyor',
  running: 'Çalışıyor',
  completed: 'Tamamlandı',
  warning: 'Uyarı',
  failed: 'Başarısız',
  skipped: 'Atlandı',
};

export function TracePanel({ trace, retryEvents, focusedAgentId }: TracePanelProps) {
  const [expandedStepId, setExpandedStepId] = useState<string | null>(null);
  const [filterAgent, setFilterAgent] = useState<AgentId | 'ALL'>(focusedAgentId ?? 'ALL');

  const visibleTrace =
    filterAgent === 'ALL' ? trace : trace.filter((item) => item.agentId === filterAgent);

  if (trace.length === 0) {
    return (
      <section className="rounded-xl border border-[#E2E5EA] bg-white px-6 py-14 text-center">
        <h2 className="font-display text-lg font-semibold text-[#111827]">
          Henüz ajan iz kaydı yok
        </h2>
        <p className="mx-auto mt-2 max-w-md text-sm text-[#4B5563]">
          Bir analiz çalıştırdığınızda A1’den A7’ye her ajanın girdisi, yapılandırılmış çıktısı,
          süresi, hata durumu ve yeniden deneme kararları burada listelenir.
        </p>
      </section>
    );
  }

  return (
    <div className="flex flex-col gap-5">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[#E2E5EA] pb-4">
        <div>
          <h2 className="font-display text-xl font-semibold tracking-tight text-[#111827]">
            Ajanlar Arası Veri Aktarımı ve Görev Geçmişi
          </h2>
          <p className="mt-1 text-sm text-[#4B5563]">
            Her satır backend üzerindeki gerçek bir ajan adımını ve bir sonraki ajana devrettiği
            doğrulanmış veri paketini gösterir.
          </p>
        </div>

        <select
          aria-label="Ajan filtresi"
          value={filterAgent}
          onChange={(e) => setFilterAgent(e.target.value as AgentId | 'ALL')}
          className="rounded-lg border border-[#CBD5E1] bg-white px-3 py-1.5 text-xs font-medium text-[#111827]"
        >
          <option value="ALL">Tüm Ajanlar ({trace.length})</option>
          {(['A1', 'A2', 'A3', 'A4', 'A5', 'A6', 'A7'] as AgentId[]).map((id) => (
            <option key={id} value={id}>
              {id}
            </option>
          ))}
        </select>
      </div>

      {retryEvents.length > 0 && (
        <section className="rounded-xl border border-[#FDE68A] bg-[#FFFBEB] px-5 py-3.5 text-xs text-[#92400E]">
          <div className="font-semibold">Tetiklenen Yeniden Düzeltme Döngüleri</div>
          <ul className="mt-1.5 space-y-1.5">
            {retryEvents.map((ev, idx) => (
              <li key={idx}>
                <strong>{ev.attempt}. deneme:</strong> {ev.reasons.join(' · ')}
              </li>
            ))}
          </ul>
        </section>
      )}

      <section className="overflow-hidden rounded-xl border border-[#E2E5EA] bg-white divide-y divide-[#E2E5EA]">
        {visibleTrace.map((entry) => {
          const isOpen = expandedStepId === entry.stepId;
          return (
            <div key={entry.stepId}>
              <button
                type="button"
                onClick={() => setExpandedStepId(isOpen ? null : entry.stepId)}
                className="flex w-full items-start justify-between gap-4 px-5 py-3.5 text-left hover:bg-[#F8FAFC]"
              >
                <div className="flex items-start gap-2.5 min-w-0">
                  {isOpen ? (
                    <ChevronDown className="mt-0.5 h-4 w-4 shrink-0 text-[#64748B]" />
                  ) : (
                    <ChevronRight className="mt-0.5 h-4 w-4 shrink-0 text-[#64748B]" />
                  )}
                  <div className="min-w-0">
                    <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 text-xs text-[#64748B]">
                      <span className="font-mono font-semibold text-[#111827]">
                        {entry.agentId}
                      </span>
                      <span aria-hidden="true">·</span>
                      <span className="font-semibold text-[#111827]">{entry.agentName}</span>
                      <span aria-hidden="true">·</span>
                      <span>Deneme #{entry.attempt}</span>
                      <span aria-hidden="true">·</span>
                      <span
                        className={
                          entry.status === 'completed'
                            ? 'font-medium text-[#15803D]'
                            : entry.status === 'failed'
                            ? 'font-medium text-[#B91C1C]'
                            : entry.status === 'warning'
                            ? 'font-medium text-[#B45309]'
                            : 'text-[#64748B]'
                        }
                      >
                        {STATUS_TEXT[entry.status]}
                      </span>
                    </div>
                    <p className="mt-1 text-xs text-[#374151]">
                      <strong>Girdi:</strong> {entry.inputSummary}
                    </p>
                    <p className="mt-0.5 text-xs text-[#111827]">
                      <strong>Çıktı:</strong> {entry.outputSummary}
                    </p>
                    {entry.error && (
                      <p className="mt-1 text-xs font-medium text-[#B91C1C]">
                        Hata: {entry.error}
                      </p>
                    )}
                  </div>
                </div>

                <span className="shrink-0 font-mono text-xs text-[#64748B] tabular-nums">
                  {entry.durationMs} ms
                </span>
              </button>

              {isOpen && (
                <div className="border-t border-[#E2E5EA] bg-[#0F172A] p-4">
                  <div className="mb-2 text-[11px] font-medium text-[#94A3B8]">
                    Devredilen Yapılandırılmış Veri Paketi (JSON)
                  </div>
                  <pre className="max-h-72 overflow-auto font-mono text-[11px] leading-relaxed text-[#E2E8F0] lab-scroll-dark">
                    {JSON.stringify(entry.handoffPayload, null, 2)}
                  </pre>
                </div>
              )}
            </div>
          );
        })}
      </section>
    </div>
  );
}
