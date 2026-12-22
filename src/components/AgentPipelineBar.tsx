import {
  AlertTriangle,
  CheckCircle2,
  Circle,
  Loader2,
  MinusCircle,
  XCircle,
} from 'lucide-react';
import type { AgentId, AgentStatus } from '../../shared/contracts';
import { AGENT_METADATA } from '../../shared/contracts';

export interface LiveAgentCardState {
  id: AgentId;
  status: AgentStatus;
  attempt: number;
  summary: string;
  durationMs: number | null;
}

interface AgentPipelineBarProps {
  agents: LiveAgentCardState[];
  retryCount: number;
  maxRetries: number;
  totalDurationMs: number | null;
  onInspectAgent: (agentId: AgentId) => void;
}

const STATUS_DISPLAY: Record<
  AgentStatus,
  { label: string; colorClass: string }
> = {
  pending: { label: 'Bekliyor', colorClass: 'text-[#64748B]' },
  running: { label: 'Çalışıyor', colorClass: 'text-[#1D4ED8]' },
  completed: { label: 'Tamamlandı', colorClass: 'text-[#15803D]' },
  warning: { label: 'Uyarı', colorClass: 'text-[#B45309]' },
  failed: { label: 'Başarısız', colorClass: 'text-[#B91C1C]' },
  skipped: { label: 'Atlandı', colorClass: 'text-[#64748B]' },
};

function StatusBadge({ status }: { status: AgentStatus }) {
  const cfg = STATUS_DISPLAY[status];
  return (
    <span className={`inline-flex items-center gap-1 text-[11px] font-medium ${cfg.colorClass}`}>
      {status === 'completed' && <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />}
      {status === 'warning' && <AlertTriangle className="h-3.5 w-3.5 shrink-0" />}
      {status === 'failed' && <XCircle className="h-3.5 w-3.5 shrink-0" />}
      {status === 'running' && <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin" />}
      {status === 'skipped' && <MinusCircle className="h-3.5 w-3.5 shrink-0" />}
      {status === 'pending' && <Circle className="h-3 w-3 shrink-0" />}
      <span>{cfg.label}</span>
    </span>
  );
}

export function AgentPipelineBar({
  agents,
  retryCount,
  maxRetries,
  totalDurationMs,
  onInspectAgent,
}: AgentPipelineBarProps) {
  return (
    <section aria-label="7 aşamalı ajan hattı" className="flex flex-col gap-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-[#4B5563]">
        <span className="font-medium text-[#111827]">
          Ajan Çalışma Hattı (A1 → A7)
        </span>
        <span className="font-mono tabular-nums">
          Yeniden deneme: {retryCount}/{maxRetries}
          <span className="mx-2 text-[#CBD5E1]" aria-hidden="true">
            ·
          </span>
          Toplam süre: {totalDurationMs !== null ? `${totalDurationMs} ms` : '—'}
        </span>
      </div>

      <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-4 xl:grid-cols-7">
        {agents.map((agent) => {
          const meta = AGENT_METADATA[agent.id];
          return (
            <button
              key={agent.id}
              type="button"
              onClick={() => onInspectAgent(agent.id)}
              className={`flex flex-col justify-between rounded-xl border bg-white p-3 text-left transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1D4ED8] ${
                agent.status === 'running'
                  ? 'border-[#1D4ED8] bg-[#F8FAFF]'
                  : agent.status === 'failed'
                  ? 'border-[#FCA5A5]'
                  : 'border-[#E2E5EA] hover:border-[#94A3B8]'
              }`}
            >
              <div>
                <div className="flex items-center justify-between gap-1.5">
                  <span className="font-mono text-[11px] font-semibold text-[#334155]">
                    {agent.id}
                    {agent.attempt > 1 ? ` · #${agent.attempt}` : ''}
                  </span>
                  <StatusBadge status={agent.status} />
                </div>
                <div className="mt-1.5 text-xs font-semibold text-[#111827] leading-snug">
                  {meta.name}
                </div>
                <p className="mt-1 line-clamp-2 text-[11px] leading-relaxed text-[#64748B]">
                  {agent.summary}
                </p>
              </div>
              <div className="mt-2.5 border-t border-[#F1F5F9] pt-1.5 flex items-center justify-between text-[11px] font-mono text-[#64748B] tabular-nums">
                <span>İncele</span>
                <span>{agent.durationMs !== null ? `${agent.durationMs} ms` : '—'}</span>
              </div>
            </button>
          );
        })}
      </div>
    </section>
  );
}
