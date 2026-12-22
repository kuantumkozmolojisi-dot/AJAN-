import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Circle,
  Loader2,
  RotateCcw,
  XCircle,
} from 'lucide-react';
import type {
  AgentNodeDef,
  BinaryPacket,
  ExecutionLogEntry,
  NodeStatus,
  ScenarioId,
} from '../types';

interface FlowStageProps {
  scenarioId: ScenarioId;
  onScenarioChange: (id: ScenarioId) => void;
  nodes: AgentNodeDef[];
  packets: BinaryPacket[];
  logs: ExecutionLogEntry[];
  selectedAgentId: string;
  onSelectAgent: (id: string) => void;
  onInspectPacket: (packetId: string) => void;
  isAnimating: boolean;
  errorCount: number;
  warningCount: number;
  faultCount: number;
  onClearFaults: () => void;
  onResetScenario: () => void;
}

function StatusLabel({ status }: { status: NodeStatus }) {
  if (status === 'ok') {
    return (
      <span className="inline-flex items-center gap-1.5 text-xs font-medium text-[#15803D]">
        <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
        <span>Başarılı</span>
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
  return (
    <span className="inline-flex items-center gap-1.5 text-xs font-medium text-[#64748B]">
      <Circle className="h-3 w-3 shrink-0" />
      <span>Hazır</span>
    </span>
  );
}

export function FlowStage({
  scenarioId,
  onScenarioChange,
  nodes,
  packets,
  logs,
  selectedAgentId,
  onSelectAgent,
  onInspectPacket,
  isAnimating,
  errorCount,
  warningCount,
  faultCount,
  onClearFaults,
  onResetScenario,
}: FlowStageProps) {
  return (
    <div className="flex flex-col gap-6 min-w-0">
      {/* Senaryo seçici ve özet çubuğu */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[#E2E5EA] pb-4">
        <div
          className="inline-flex items-center gap-1 rounded-lg bg-[#E9ECF1] p-1"
          role="tablist"
          aria-label="Senaryo seçimi"
        >
          <button
            type="button"
            role="tab"
            aria-selected={scenarioId === 'apple'}
            onClick={() => onScenarioChange('apple')}
            className={`whitespace-nowrap shrink-0 rounded-md px-3.5 py-1.5 text-sm font-medium transition-colors ${
              scenarioId === 'apple'
                ? 'bg-white text-[#111827] shadow-xs'
                : 'text-[#4B5563] hover:text-[#111827]'
            }`}
          >
            Elma Bilgi Zinciri
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={scenarioId === 'code_terminal'}
            onClick={() => onScenarioChange('code_terminal')}
            className={`whitespace-nowrap shrink-0 rounded-md px-3.5 py-1.5 text-sm font-medium transition-colors ${
              scenarioId === 'code_terminal'
                ? 'bg-white text-[#111827] shadow-xs'
                : 'text-[#4B5563] hover:text-[#111827]'
            }`}
          >
            Kod ve Terminal Zinciri
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-4 text-xs text-[#4B5563] tabular-nums">
          <span>
            {nodes.length} ajan
            <span className="mx-2 text-[#CBD5E1]" aria-hidden="true">
              ·
            </span>
            {packets.length} paket
            <span className="mx-2 text-[#CBD5E1]" aria-hidden="true">
              ·
            </span>
            {errorCount} hata
            <span className="mx-2 text-[#CBD5E1]" aria-hidden="true">
              ·
            </span>
            {warningCount} uyarı
          </span>
          {faultCount > 0 && (
            <button
              type="button"
              onClick={onClearFaults}
              className="whitespace-nowrap shrink-0 font-medium text-[#B91C1C] underline underline-offset-2 hover:text-[#991B1B]"
            >
              {faultCount} bit bozulmasını temizle
            </button>
          )}
          <button
            type="button"
            onClick={onResetScenario}
            className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 font-medium text-[#374151] hover:text-[#111827]"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            <span>Varsayılana Dön</span>
          </button>
        </div>
      </div>

      {/* Etkileşimli Ajan Akış Diyagramı */}
      <section className="rounded-xl border border-[#E2E5EA] bg-white p-5 sm:p-6">
        <div className="mb-5 flex flex-wrap items-baseline justify-between gap-2">
          <div>
            <h2 className="font-display text-lg font-semibold tracking-tight text-[#111827]">
              {scenarioId === 'apple'
                ? 'Soru, Bilgi ve Denetim Akışı'
                : 'Kod Üretimi, Terminal Aktarımı ve Çalıştırma Akışı'}
            </h2>
            <p className="mt-1 text-sm text-[#4B5563]">
              Kurallarını ve ürettiği çıktıyı düzenlemek için herhangi bir ajana tıklayın.
            </p>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-3 xl:grid-cols-1 xl:gap-4">
          <div className="flex flex-col items-stretch gap-3 lg:flex-row lg:items-stretch lg:gap-0">
            {nodes.map((node, index) => {
              const isSelected = node.id === selectedAgentId;
              const outgoingPacket = packets.find((p) => p.fromAgentId === node.id);

              return (
                <div key={node.id} className="flex flex-1 flex-col lg:flex-row lg:items-center min-w-0">
                  <button
                    type="button"
                    onClick={() => onSelectAgent(node.id)}
                    className={`flex w-full flex-1 flex-col justify-between rounded-lg p-4 text-left transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1D4ED8] ${
                      isSelected
                        ? 'border border-[#1D4ED8] bg-[#F8FAFF]'
                        : 'border border-[#E2E5EA] bg-[#FAFBFD] hover:border-[#94A3B8] hover:bg-white'
                    }`}
                  >
                    <div>
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-mono text-xs font-medium text-[#475569]">
                          {node.code}
                        </span>
                        <StatusLabel status={isAnimating ? 'running' : node.status} />
                      </div>
                      <h3 className="mt-2.5 text-sm font-semibold text-[#111827]">
                        {node.name}
                      </h3>
                      <p className="mt-1 text-xs leading-relaxed text-[#4B5563]">
                        {node.role}
                      </p>
                    </div>

                    <div className="mt-4 flex items-center justify-between gap-2 border-t border-[#E2E5EA] pt-2.5 text-xs text-[#64748B] tabular-nums">
                      <span className="truncate">{node.summary}</span>
                      <span className="shrink-0 font-mono">
                        {node.durationMs !== null ? `${node.durationMs} ms` : '—'}
                      </span>
                    </div>
                  </button>

                  {index < nodes.length - 1 && (
                    <div className="flex items-center justify-center py-1 lg:w-12 lg:shrink-0 lg:flex-col lg:px-1 lg:py-0">
                      <button
                        type="button"
                        onClick={() => {
                          if (outgoingPacket) onInspectPacket(outgoingPacket.id);
                        }}
                        title={
                          outgoingPacket
                            ? `${outgoingPacket.label} paketinin 1-0 kodlarını incele`
                            : 'Veri geçişi'
                        }
                        className={`group flex items-center gap-1 rounded px-1.5 py-1 text-[11px] font-mono transition-colors lg:flex-col ${
                          outgoingPacket && !outgoingPacket.isIntegrityValid
                            ? 'text-[#B91C1C] hover:bg-[#FEF2F2]'
                            : 'text-[#64748B] hover:bg-[#EFF6FF] hover:text-[#1D4ED8]'
                        }`}
                      >
                        <ArrowRight className="h-4 w-4 rotate-90 lg:rotate-0" />
                        <span className="whitespace-nowrap">1-0</span>
                      </button>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      </section>

      {/* İletilen 1-0 Paket Özeti */}
      <section className="rounded-xl border border-[#E2E5EA] bg-white">
        <div className="flex items-center justify-between border-b border-[#E2E5EA] px-5 py-3.5">
          <h3 className="font-display text-base font-semibold text-[#111827]">
            İletilen Veri Paketleri
          </h3>
          <span className="text-xs text-[#64748B]">
            Bitleri incelemek veya bozma testi yapmak için satıra tıklayın
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead>
              <tr className="border-b border-[#E2E5EA] text-xs font-medium text-[#64748B]">
                <th className="px-5 py-2.5">Paket</th>
                <th className="px-4 py-2.5 text-right">Boyut</th>
                <th className="px-4 py-2.5 font-mono">Checksum</th>
                <th className="px-4 py-2.5">Bütünlük</th>
                <th className="px-5 py-2.5 text-right">İşlem</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#F1F5F9]">
              {packets.map((pkt) => (
                <tr key={pkt.id} className="hover:bg-[#F8FAFC]">
                  <td className="px-5 py-3 font-medium text-[#111827]">{pkt.label}</td>
                  <td className="px-4 py-3 text-right font-mono text-xs text-[#475569] tabular-nums">
                    {pkt.transmittedBytes.length} byte
                  </td>
                  <td className="px-4 py-3 font-mono text-xs text-[#475569] tabular-nums">
                    0x{pkt.transmittedChecksum}
                    {!pkt.isIntegrityValid && (
                      <span className="ml-2 text-[#B91C1C]">
                        (beklenen 0x{pkt.originalChecksum})
                      </span>
                    )}
                  </td>
                  <td className="px-4 py-3 text-xs">
                    {pkt.isIntegrityValid ? (
                      <span className="inline-flex items-center gap-1.5 font-medium text-[#15803D]">
                        <CheckCircle2 className="h-3.5 w-3.5" />
                        Doğrulandı
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1.5 font-medium text-[#B91C1C]">
                        <XCircle className="h-3.5 w-3.5" />
                        Bit Bozuk ({pkt.corruptedBitPositions.length})
                      </span>
                    )}
                  </td>
                  <td className="px-5 py-3 text-right">
                    <button
                      type="button"
                      onClick={() => onInspectPacket(pkt.id)}
                      className="whitespace-nowrap shrink-0 text-xs font-medium text-[#1D4ED8] hover:text-[#1E40AF] hover:underline"
                    >
                      1-0 Aç
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Çalıştırma Günlüğü */}
      <section className="rounded-xl border border-[#E2E5EA] bg-white">
        <div className="flex items-center justify-between border-b border-[#E2E5EA] px-5 py-3.5">
          <h3 className="font-display text-base font-semibold text-[#111827]">
            Adım Adım Çalışma Günlüğü
          </h3>
          <span className="font-mono text-xs text-[#64748B] tabular-nums">
            {logs.length} kayıt
          </span>
        </div>

        <ol className="divide-y divide-[#F1F5F9]">
          {logs.map((entry) => (
            <li
              key={entry.id}
              className="flex flex-col gap-1 px-5 py-3.5 sm:flex-row sm:items-start sm:justify-between sm:gap-4"
            >
              <div className="min-w-0">
                <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-[#64748B]">
                  <span className="font-mono font-medium text-[#334155]">
                    {String(entry.stepIndex).padStart(2, '0')}
                  </span>
                  <span aria-hidden="true">·</span>
                  <span className="font-semibold text-[#111827]">{entry.agentName}</span>
                  <span aria-hidden="true">·</span>
                  <StatusLabel status={entry.status} />
                </div>
                <p className="mt-1 text-sm text-[#1F2937]">{entry.message}</p>
                {entry.detail && (
                  <p className="mt-0.5 text-xs text-[#64748B] break-words">{entry.detail}</p>
                )}
              </div>
              <span className="shrink-0 font-mono text-xs text-[#64748B] tabular-nums">
                {entry.timestamp}
              </span>
            </li>
          ))}
        </ol>
      </section>
    </div>
  );
}
