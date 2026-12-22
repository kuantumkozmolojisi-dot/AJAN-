import { useMemo, useState } from 'react';
import { Check, Copy } from 'lucide-react';
import { computeLineDiff } from '../engine/diffEngine';

interface PatchChange {
  findingId: string;
  description: string;
  lineRange: string;
  rationale: string;
}

interface DiffViewerProps {
  originalCode: string;
  fixedCode: string;
  patchChanges?: PatchChange[];
  onApplyFixedCode: () => void;
}

export function DiffViewer({
  originalCode,
  fixedCode,
  patchChanges = [],
  onApplyFixedCode,
}: DiffViewerProps) {
  const [copied, setCopied] = useState(false);

  const diffLines = useMemo(
    () => computeLineDiff(originalCode, fixedCode || originalCode),
    [originalCode, fixedCode]
  );

  const addedCount = diffLines.filter((d) => d.type === 'added').length;
  const removedCount = diffLines.filter((d) => d.type === 'removed').length;

  const handleCopy = async () => {
    if (!fixedCode) return;
    try {
      await navigator.clipboard.writeText(fixedCode);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  if (!fixedCode) {
    return (
      <section className="rounded-xl border border-[#E2E5EA] bg-white px-6 py-14 text-center">
        <h2 className="font-display text-lg font-semibold text-[#111827]">
          Henüz düzeltilmiş kod üretilmedi
        </h2>
        <p className="mx-auto mt-2 max-w-md text-sm text-[#4B5563]">
          Analiz çalıştırıldığında A3 (Çözüm Geliştirme) en küçük güvenli yamayı üretir ve satır
          bazlı farklar burada gösterilir.
        </p>
      </section>
    );
  }

  return (
    <div className="flex flex-col gap-5">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[#E2E5EA] pb-4">
        <div>
          <h2 className="font-display text-xl font-semibold tracking-tight text-[#111827]">
            Satır Bazlı Kod Karşılaştırması
          </h2>
          <p className="mt-1 text-xs text-[#4B5563] font-mono tabular-nums">
            <span className="text-[#B91C1C]">-{removedCount} silinen</span>
            <span className="mx-2 text-[#CBD5E1]" aria-hidden="true">
              ·
            </span>
            <span className="text-[#15803D]">+{addedCount} eklenen</span>
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={handleCopy}
            className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-[#CBD5E1] bg-white px-3.5 py-2 text-xs font-medium text-[#111827] hover:bg-[#F8FAFC]"
          >
            {copied ? (
              <>
                <Check className="h-3.5 w-3.5 text-[#15803D]" />
                <span>Kopyalandı</span>
              </>
            ) : (
              <>
                <Copy className="h-3.5 w-3.5" />
                <span>Düzeltilmiş Kodu Kopyala</span>
              </>
            )}
          </button>

          <button
            type="button"
            onClick={onApplyFixedCode}
            className="whitespace-nowrap shrink-0 rounded-lg bg-[#1D4ED8] px-4 py-2 text-xs font-semibold text-white hover:bg-[#1E40AF]"
          >
            Editöre Uygula
          </button>
        </div>
      </div>

      {patchChanges.length > 0 && (
        <section className="rounded-xl border border-[#E2E5EA] bg-white">
          <div className="border-b border-[#E2E5EA] px-5 py-3 text-xs font-semibold text-[#111827]">
            A3 Değişiklik Özeti ({patchChanges.length})
          </div>
          <ul className="divide-y divide-[#F1F5F9]">
            {patchChanges.map((ch, idx) => (
              <li key={idx} className="px-5 py-3 text-xs">
                <div className="flex flex-wrap items-center gap-2 text-[#64748B]">
                  <span className="font-mono font-semibold text-[#111827]">
                    {ch.findingId}
                  </span>
                  <span aria-hidden="true">·</span>
                  <span className="font-mono">Satır {ch.lineRange}</span>
                </div>
                <p className="mt-1 font-medium text-[#111827]">{ch.description}</p>
                <p className="mt-0.5 text-[#4B5563]">{ch.rationale}</p>
              </li>
            ))}
          </ul>
        </section>
      )}

      <section className="overflow-hidden rounded-xl border border-[#1E293B] bg-[#0F172A]">
        <div className="overflow-x-auto lab-scroll-dark">
          <table className="w-full border-collapse font-mono text-xs leading-relaxed">
            <tbody>
              {diffLines.map((line, idx) => {
                let rowBg = '';
                let prefix = ' ';
                let textColor = 'text-[#CBD5E1]';

                if (line.type === 'removed') {
                  rowBg = 'bg-[#450A0A]/70';
                  prefix = '-';
                  textColor = 'text-[#FCA5A5]';
                } else if (line.type === 'added') {
                  rowBg = 'bg-[#052E16]/75';
                  prefix = '+';
                  textColor = 'text-[#86EFAC]';
                }

                return (
                  <tr key={idx} className={rowBg}>
                    <td className="w-12 select-none border-r border-[#1E293B] px-2.5 py-0.5 text-right text-[#64748B] tabular-nums">
                      {line.oldLineNo ?? ''}
                    </td>
                    <td className="w-12 select-none border-r border-[#1E293B] px-2.5 py-0.5 text-right text-[#64748B] tabular-nums">
                      {line.newLineNo ?? ''}
                    </td>
                    <td className={`w-6 select-none px-2 py-0.5 text-center ${textColor}`}>
                      {prefix}
                    </td>
                    <td className={`whitespace-pre px-2 py-0.5 ${textColor}`}>
                      {line.text || ' '}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
