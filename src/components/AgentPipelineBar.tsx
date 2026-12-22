import {
  AlertTriangle,
  CheckCircle2,
  Circle,
  Loader2,
  MinusCircle,
  XCircle,
} from 'lucide-react';
import type { PipelineStepState, PipelineStepStatus } from '../types';

interface AgentPipelineBarProps {
  steps: PipelineStepState[];
}

function StepStatusText({ status }: { status: PipelineStepStatus }) {
  if (status === 'ok') {
    return (
      <span className="inline-flex items-center gap-1.5 text-xs font-medium text-[#15803D]">
        <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
        <span>Tamam</span>
      </span>
    );
  }
  if (status === 'warning') {
    return (
      <span className="inline-flex items-center gap-1.5 text-xs font-medium text-[#B45309]">
        <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
        <span>Uyarı</span>
      </span>
    );
  }
  if (status === 'error') {
    return (
      <span className="inline-flex items-center gap-1.5 text-xs font-medium text-[#B91C1C]">
        <XCircle className="h-3.5 w-3.5 shrink-0" />
        <span>Hata</span>
      </span>
    );
  }
  if (status === 'running') {
    return (
      <span className="inline-flex items-center gap-1.5 text-xs font-medium text-[#1D4ED8]">
        <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin" />
        <span>Çalışıyor</span>
      </span>
    );
  }
  if (status === 'skipped') {
    return (
      <span className="inline-flex items-center gap-1.5 text-xs font-medium text-[#64748B]">
        <MinusCircle className="h-3.5 w-3.5 shrink-0" />
        <span>Atlandı</span>
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1.5 text-xs font-medium text-[#64748B]">
      <Circle className="h-3 w-3 shrink-0" />
      <span>Hazır</span>
    </span>
  );
}

export function AgentPipelineBar({ steps }: AgentPipelineBarProps) {
  return (
    <section
      aria-label="Analiz ajan zinciri"
      className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4"
    >
      {steps.map((step) => (
        <div
          key={step.id}
          className={`flex flex-col justify-between rounded-xl border bg-white px-4 py-3.5 transition-colors ${
            step.status === 'running'
              ? 'border-[#1D4ED8]'
              : step.status === 'error'
              ? 'border-[#FCA5A5]'
              : 'border-[#E2E5EA]'
          }`}
        >
          <div>
            <div className="flex items-center justify-between gap-2">
              <span className="font-mono text-xs font-medium text-[#475569]">
                {step.code}
              </span>
              <StepStatusText status={step.status} />
            </div>
            <h3 className="mt-2 text-sm font-semibold text-[#111827]">
              {step.name}
            </h3>
            <p className="mt-0.5 text-xs text-[#64748B]">{step.summary}</p>
          </div>
          <div className="mt-3 flex items-center justify-between border-t border-[#F1F5F9] pt-2 text-[11px] text-[#64748B]">
            <span className="truncate">{step.role}</span>
            <span className="shrink-0 font-mono tabular-nums ml-2">
              {step.durationMs !== null ? `${step.durationMs} ms` : '—'}
            </span>
          </div>
        </div>
      ))}
    </section>
  );
}
