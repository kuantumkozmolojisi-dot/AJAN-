import { useState, type FormEvent } from 'react';
import { Loader2, Play, ShieldCheck, Trash2 } from 'lucide-react';
import type { TerminalLine } from '../types';

interface TerminalPanelProps {
  lines: TerminalLine[];
  originalCode: string;
  fixedCode: string;
  detectedLanguage: string;
  backendAvailable: boolean;
  onAppendLines: (newLines: TerminalLine[]) => void;
  onClearLines: () => void;
}

interface ExecuteApiResponse {
  ok: boolean;
  timedOut: boolean;
  exitCode: number | null;
  stdout: string;
  stderr: string;
  durationMs: number;
  runtimeName: string;
  isolationDetails: string[];
  notRunReason: string | null;
  error?: string;
}

export function TerminalPanel({
  lines,
  originalCode,
  fixedCode,
  detectedLanguage,
  backendAvailable,
  onAppendLines,
  onClearLines,
}: TerminalPanelProps) {
  const [command, setCommand] = useState(
    'console.log("Test:", [1, 2, 3, 4].reduce((a, b) => a + b, 0));'
  );
  const [execLang, setExecLang] = useState<'JavaScript' | 'TypeScript' | 'Python'>(
    detectedLanguage === 'Python'
      ? 'Python'
      : detectedLanguage === 'TypeScript'
      ? 'TypeScript'
      : 'JavaScript'
  );
  const [running, setRunning] = useState(false);
  const [lastIsolation, setLastIsolation] = useState<string[]>([]);

  const isSupportedLang =
    detectedLanguage === 'JavaScript' ||
    detectedLanguage === 'TypeScript' ||
    detectedLanguage === 'Python';

  const runOnServerSandbox = async (
    label: string,
    codeToRun: string,
    lang: 'JavaScript' | 'TypeScript' | 'Python'
  ) => {
    const ts = new Date().toLocaleTimeString('tr-TR', { hour12: false });
    if (!backendAvailable) {
      onAppendLines([
        {
          id: `exec-nobackend-${Date.now()}`,
          kind: 'stderr',
          text: 'Sunucu bağlantısı bulunamadı. Güvenlik gereği kod tarayıcıda çalıştırılmadı.',
          timestamp: ts,
        },
      ]);
      return;
    }

    setRunning(true);
    onAppendLines([
      {
        id: `exec-start-${Date.now()}`,
        kind: 'cmd',
        text: `${label} (${lang}) izole sunucuda çalıştırılıyor...`,
        timestamp: ts,
      },
    ]);

    try {
      const resp = await fetch('/api/execute', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ code: codeToRun, language: lang, timeoutMs: 2000 }),
      });

      const data = (await resp.json()) as ExecuteApiResponse;
      if (!resp.ok) {
        throw new Error(data.error || 'Çalıştırma isteği başarısız oldu.');
      }

      if (data.isolationDetails?.length > 0) {
        setLastIsolation(data.isolationDetails);
      }

      const newEntries: TerminalLine[] = [];
      if (data.notRunReason) {
        newEntries.push({
          id: `exec-notrun-${Date.now()}`,
          kind: 'audit',
          text: `Çalıştırılamadı: ${data.notRunReason}`,
          timestamp: ts,
        });
      } else {
        if (data.stdout) {
          data.stdout.split('\n').forEach((line, idx) =>
            newEntries.push({
              id: `exec-out-${Date.now()}-${idx}`,
              kind: 'stdout',
              text: line,
              timestamp: ts,
            })
          );
        }
        if (data.stderr) {
          data.stderr.split('\n').forEach((line, idx) =>
            newEntries.push({
              id: `exec-err-${Date.now()}-${idx}`,
              kind: 'stderr',
              text: line,
              timestamp: ts,
            })
          );
        }
        newEntries.push({
          id: `exec-done-${Date.now()}`,
          kind: data.ok ? 'audit' : 'stderr',
          text: `${label} · ${data.runtimeName} · çıkış: ${data.exitCode ?? '—'} · süre: ${data.durationMs} ms`,
          timestamp: ts,
        });
      }
      onAppendLines(newEntries);
    } catch (err) {
      onAppendLines([
        {
          id: `exec-fail-${Date.now()}`,
          kind: 'stderr',
          text: `Sunucu çalıştırma hatası: ${err instanceof Error ? err.message : String(err)}`,
          timestamp: ts,
        },
      ]);
    } finally {
      setRunning(false);
    }
  };

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (!command.trim() || running) return;
    void runOnServerSandbox('Komut', command.trim(), execLang);
  };

  const targetLang: 'JavaScript' | 'TypeScript' | 'Python' =
    detectedLanguage === 'Python'
      ? 'Python'
      : detectedLanguage === 'TypeScript'
      ? 'TypeScript'
      : 'JavaScript';

  return (
    <div className="flex flex-col gap-5">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[#E2E5EA] pb-4">
        <div>
          <h2 className="font-display text-xl font-semibold tracking-tight text-[#111827]">
            İzole Sunucu Çalıştırma Terminali
          </h2>
          <p className="mt-1 text-sm text-[#4B5563]">
            Kodlar tarayıcıda değil, sunucu tarafında sırlar aktarılmadan ve ağ/yazma erişimi
            kapatılmış izole alt süreçte çalıştırılır.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={!isSupportedLang || !originalCode.trim() || running || !backendAvailable}
            onClick={() => void runOnServerSandbox('Orijinal kod', originalCode, targetLang)}
            className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-[#CBD5E1] bg-white px-3 py-2 text-xs font-medium text-[#111827] hover:bg-[#F8FAFC] disabled:opacity-50"
          >
            {running ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
            <span>Orijinali Çalıştır</span>
          </button>

          <button
            type="button"
            disabled={!isSupportedLang || !fixedCode.trim() || running || !backendAvailable}
            onClick={() => void runOnServerSandbox('Düzeltilmiş kod', fixedCode, targetLang)}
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

      {!backendAvailable && (
        <div className="rounded-lg border border-[#FECACA] bg-[#FEF2F2] px-4 py-3 text-xs text-[#991B1B]">
          Sunucu bağlantısı bulunamadığı için izole terminal kapalıdır. Güvenlik gereği kodlar
          tarayıcıda `new Function()` ile çalıştırılmaz.
        </div>
      )}

      {!isSupportedLang && backendAvailable && (
        <div className="rounded-lg border border-[#FDE68A] bg-[#FFFBEB] px-4 py-3 text-xs text-[#92400E]">
          Algılanan dil <strong>{detectedLanguage}</strong>. İzole sunucu çalıştırıcısı yalnızca
          JavaScript, TypeScript ve Python destekler; diğer diller &quot;çalıştırılamadı&quot;
          olarak işaretlenir.
        </div>
      )}

      {lastIsolation.length > 0 && (
        <div className="rounded-xl border border-[#E2E5EA] bg-white px-4 py-3 text-xs text-[#4B5563]">
          <div className="flex items-center gap-1.5 font-semibold text-[#111827]">
            <ShieldCheck className="h-4 w-4 text-[#15803D]" />
            <span>Aktif İzolasyon Katmanları</span>
          </div>
          <p className="mt-1">{lastIsolation.join(' · ')}</p>
        </div>
      )}

      <section className="overflow-hidden rounded-xl border border-[#1E293B] bg-[#0F172A] text-[#E2E8F0]">
        <div className="flex items-center justify-between border-b border-[#1E293B] px-4 py-2.5 text-xs text-[#94A3B8]">
          <span className="font-mono">POST /api/execute (izole alt süreç · env: &#123;&#125;)</span>
          <span className="font-mono tabular-nums">{lines.length} satır</span>
        </div>

        <div className="h-[380px] overflow-y-auto p-4 font-mono text-xs leading-relaxed lab-scroll-dark">
          {lines.length === 0 ? (
            <div className="text-[#64748B]">
              Terminal hazır. Kodunuzu veya aşağıdaki komutu izole sunucu ortamında çalıştırın.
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
          <select
            aria-label="Komut dili"
            value={execLang}
            onChange={(e) => setExecLang(e.target.value as 'JavaScript' | 'TypeScript' | 'Python')}
            className="rounded-md border border-[#334155] bg-[#0F172A] px-2.5 py-2 font-mono text-xs text-[#E2E8F0] focus:border-[#3B82F6] focus:outline-none"
          >
            <option value="JavaScript">JavaScript</option>
            <option value="TypeScript">TypeScript</option>
            <option value="Python">Python</option>
          </select>
          <input
            type="text"
            value={command}
            onChange={(e) => setCommand(e.target.value)}
            placeholder="İzole ortamda çalıştırılacak kod..."
            className="flex-1 rounded-md border border-[#334155] bg-[#0F172A] px-3 py-2 font-mono text-xs text-[#F8FAFC] placeholder:text-[#64748B] focus:border-[#3B82F6] focus:outline-none"
          />
          <button
            type="submit"
            disabled={running || !backendAvailable}
            className="whitespace-nowrap shrink-0 rounded-md bg-[#2563EB] px-4 py-2 text-xs font-medium text-white hover:bg-[#1D4ED8] disabled:opacity-50"
          >
            {running ? 'Çalışıyor...' : 'Çalıştır'}
          </button>
        </form>
      </section>
    </div>
  );
}
