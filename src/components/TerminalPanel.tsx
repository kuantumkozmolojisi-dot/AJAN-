import { useState, type FormEvent } from 'react';
import { Play, Trash2 } from 'lucide-react';
import type { TerminalLine } from '../types';
import { executeJavaScriptInSandbox } from '../engine/sandboxRuntime';

interface TerminalPanelProps {
  lines: TerminalLine[];
  originalCode: string;
  fixedCode: string;
  detectedLanguage: string;
  blockUnsafePatterns: boolean;
  onToggleSafety: (enabled: boolean) => void;
  onAppendLines: (newLines: TerminalLine[]) => void;
  onClearLines: () => void;
}

export function TerminalPanel({
  lines,
  originalCode,
  fixedCode,
  detectedLanguage,
  blockUnsafePatterns,
  onToggleSafety,
  onAppendLines,
  onClearLines,
}: TerminalPanelProps) {
  const [command, setCommand] = useState('console.log("Test:", [1, 2, 3].reduce((a, b) => a + b, 0))');

  const isJsRunnable =
    detectedLanguage === 'JavaScript' || detectedLanguage === 'unknown';

  const runCodeInTerminal = (label: string, code: string) => {
    const ts = new Date().toLocaleTimeString('tr-TR', { hour12: false });
    const entries: TerminalLine[] = [
      {
        id: `run-cmd-${Date.now()}`,
        kind: 'cmd',
        text: `${label} çalıştırılıyor...`,
        timestamp: ts,
      },
    ];

    const result = executeJavaScriptInSandbox(code, { blockUnsafePatterns });

    result.stdout.forEach((out, idx) => {
      entries.push({
        id: `run-out-${Date.now()}-${idx}`,
        kind: 'stdout',
        text: out,
        timestamp: ts,
      });
    });

    result.stderr.forEach((err, idx) => {
      entries.push({
        id: `run-err-${Date.now()}-${idx}`,
        kind: 'stderr',
        text: err,
        timestamp: ts,
      });
    });

    if (result.returnValue !== null) {
      entries.push({
        id: `run-ret-${Date.now()}`,
        kind: 'system',
        text: `dönen değer => ${result.returnValue}`,
        timestamp: ts,
      });
    }

    entries.push({
      id: `run-done-${Date.now()}`,
      kind: result.ok ? 'audit' : 'stderr',
      text: `${label} tamamlandı · durum: ${result.ok ? 'başarılı' : 'hata'} · süre: ${result.durationMs} ms`,
      timestamp: ts,
    });

    onAppendLines(entries);
  };

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    const trimmed = command.trim();
    if (!trimmed) return;
    runCodeInTerminal('Komut', trimmed);
  };

  return (
    <div className="flex flex-col gap-5">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[#E2E5EA] pb-4">
        <div>
          <h2 className="font-display text-xl font-semibold tracking-tight text-[#111827]">
            Canlı Doğrulama Terminali
          </h2>
          <p className="mt-1 text-sm text-[#4B5563]">
            Orijinal JavaScript kodunu ve ajanın düzelttiği sürümü doğrudan tarayıcıda
            çalıştırarak hatanın gerçekten giderildiğini doğrulayın.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <label className="inline-flex items-center gap-2 text-xs font-medium text-[#374151] mr-1">
            <input
              type="checkbox"
              checked={blockUnsafePatterns}
              onChange={(e) => onToggleSafety(e.target.checked)}
              className="h-4 w-4 accent-[#1D4ED8]"
            />
            <span>Güvenlik filtresi</span>
          </label>

          <button
            type="button"
            disabled={!isJsRunnable || !originalCode.trim()}
            onClick={() => runCodeInTerminal('Orijinal kod', originalCode)}
            className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-[#CBD5E1] bg-white px-3 py-2 text-xs font-medium text-[#111827] hover:bg-[#F8FAFC] disabled:opacity-50"
          >
            <Play className="h-3.5 w-3.5" />
            <span>Orijinali Çalıştır</span>
          </button>

          <button
            type="button"
            disabled={!isJsRunnable || !fixedCode.trim()}
            onClick={() => runCodeInTerminal('Düzeltilmiş kod', fixedCode)}
            className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg bg-[#1D4ED8] px-3 py-2 text-xs font-medium text-white hover:bg-[#1E40AF] disabled:opacity-50"
          >
            <Play className="h-3.5 w-3.5" />
            <span>Düzeltilmişi Çalıştır</span>
          </button>

          <button
            type="button"
            onClick={onClearLines}
            className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-[#CBD5E1] bg-white px-3 py-2 text-xs font-medium text-[#374151] hover:bg-[#F8FAFC]"
          >
            <Trash2 className="h-3.5 w-3.5" />
            <span>Temizle</span>
          </button>
        </div>
      </div>

      {!isJsRunnable && (
        <div className="rounded-lg border border-[#FDE68A] bg-[#FFFBEB] px-4 py-3 text-xs text-[#92400E]">
          Algılanan dil <strong>{detectedLanguage}</strong>. Tarayıcı içi terminal yalnızca
          JavaScript kodlarını doğrudan yürütür; diğer dillerin analizi Statik Tarama ve Derin
          Analiz ajanlarıyla tamamlanır.
        </div>
      )}

      <section className="overflow-hidden rounded-xl border border-[#1E293B] bg-[#0F172A] text-[#E2E8F0]">
        <div className="flex items-center justify-between border-b border-[#1E293B] px-4 py-2.5 text-xs text-[#94A3B8]">
          <span className="font-mono">dogrulama-terminali (izole JavaScript sandbox)</span>
          <span className="font-mono tabular-nums">{lines.length} satır</span>
        </div>

        <div className="h-[400px] overflow-y-auto p-4 font-mono text-xs leading-relaxed lab-scroll-dark">
          {lines.length === 0 ? (
            <div className="text-[#64748B]">
              Terminal hazır. &quot;Orijinali Çalıştır&quot; veya &quot;Düzeltilmişi Çalıştır&quot;
              düğmesini kullanın.
            </div>
          ) : (
            <div className="flex flex-col gap-1">
              {lines.map((line) => {
                let prefix = '';
                let colorClass = 'text-[#E2E8F0]';
                if (line.kind === 'cmd') {
                  prefix = '$ ';
                  colorClass = 'text-[#93C5FD] font-medium';
                } else if (line.kind === 'stdout') {
                  colorClass = 'text-[#86EFAC]';
                } else if (line.kind === 'stderr') {
                  colorClass = 'text-[#FCA5A5]';
                } else if (line.kind === 'audit') {
                  colorClass = 'text-[#FCD34D]';
                } else {
                  colorClass = 'text-[#94A3B8]';
                }
                return (
                  <div key={line.id} className="flex items-start gap-3">
                    <span className="shrink-0 select-none text-[#475569] tabular-nums">
                      {line.timestamp}
                    </span>
                    <span className={`${colorClass} whitespace-pre-wrap break-words min-w-0 flex-1`}>
                      {prefix}
                      {line.text}
                    </span>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        <form
          onSubmit={handleSubmit}
          className="flex flex-col gap-2 border-t border-[#1E293B] bg-[#0B1220] p-3 sm:flex-row sm:items-center"
        >
          <span className="hidden select-none font-mono text-xs text-[#60A5FA] sm:inline">$</span>
          <input
            type="text"
            value={command}
            onChange={(e) => setCommand(e.target.value)}
            placeholder="JavaScript komutu yazın..."
            className="flex-1 rounded-md border border-[#334155] bg-[#0F172A] px-3 py-2 font-mono text-xs text-[#F8FAFC] placeholder:text-[#64748B] focus:border-[#3B82F6] focus:outline-none"
          />
          <button
            type="submit"
            className="whitespace-nowrap shrink-0 rounded-md bg-[#2563EB] px-4 py-2 text-xs font-medium text-white hover:bg-[#1D4ED8]"
          >
            Çalıştır
          </button>
        </form>
      </section>
    </div>
  );
}
