import { useState, type FormEvent } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Info,
  Loader2,
  ShieldAlert,
  XCircle,
} from 'lucide-react';
import type {
  AnalysisCategory,
  AnalysisSeverity,
  AnalysisVerdict,
  CodeIssue,
} from '../types';

interface FindingsPanelProps {
  issues: CodeIssue[];
  summary: string;
  verdict: AnalysisVerdict | null;
  improvements: string[];
  testIdeas: string[];
  deepError: string | null;
  hasFixedCode: boolean;
  onJumpToLine: (line: number) => void;
  onOpenDiff: () => void;
  onApplyFixedCode: () => void;
  codeForAsk: string;
  deepAvailable: boolean;
}

const SEVERITY_ORDER: Record<AnalysisSeverity, number> = {
  critical: 0,
  high: 1,
  medium: 2,
  low: 3,
  info: 4,
};

const SEVERITY_LABEL: Record<AnalysisSeverity, string> = {
  critical: 'Kritik',
  high: 'Yüksek',
  medium: 'Orta',
  low: 'Düşük',
  info: 'Bilgi',
};

const CATEGORY_LABEL: Record<AnalysisCategory, string> = {
  bug: 'Hata',
  syntax: 'Sözdizimi',
  logic: 'Mantık',
  security: 'Güvenlik',
  performance: 'Performans',
  maintainability: 'Bakım',
};

const SOURCE_LABEL = {
  static: 'Statik Tarama',
  deep: 'Derin Analiz',
  runtime: 'Terminal Doğrulama',
};

function SeverityIndicator({ severity }: { severity: AnalysisSeverity }) {
  if (severity === 'critical') {
    return (
      <span className="inline-flex items-center gap-1 text-xs font-semibold text-[#B91C1C]">
        <XCircle className="h-3.5 w-3.5 shrink-0" />
        <span>{SEVERITY_LABEL[severity]}</span>
      </span>
    );
  }
  if (severity === 'high') {
    return (
      <span className="inline-flex items-center gap-1 text-xs font-semibold text-[#C2410C]">
        <ShieldAlert className="h-3.5 w-3.5 shrink-0" />
        <span>{SEVERITY_LABEL[severity]}</span>
      </span>
    );
  }
  if (severity === 'medium') {
    return (
      <span className="inline-flex items-center gap-1 text-xs font-semibold text-[#B45309]">
        <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
        <span>{SEVERITY_LABEL[severity]}</span>
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1 text-xs font-medium text-[#475569]">
      <Info className="h-3.5 w-3.5 shrink-0" />
      <span>{SEVERITY_LABEL[severity]}</span>
    </span>
  );
}

export function FindingsPanel({
  issues,
  summary,
  verdict,
  improvements,
  testIdeas,
  deepError,
  hasFixedCode,
  onJumpToLine,
  onOpenDiff,
  onApplyFixedCode,
  codeForAsk,
  deepAvailable,
}: FindingsPanelProps) {
  const [severityFilter, setSeverityFilter] = useState<'all' | 'critical_high' | 'security' | 'logic_bug'>('all');
  const [question, setQuestion] = useState('');
  const [askLoading, setAskLoading] = useState(false);
  const [askAnswer, setAskAnswer] = useState<string | null>(null);
  const [askError, setAskError] = useState<string | null>(null);

  const sortedIssues = [...issues].sort((a, b) => {
    const sevDiff = SEVERITY_ORDER[a.severity] - SEVERITY_ORDER[b.severity];
    if (sevDiff !== 0) return sevDiff;
    return a.line - b.line;
  });

  const filteredIssues = sortedIssues.filter((issue) => {
    if (severityFilter === 'critical_high') {
      return issue.severity === 'critical' || issue.severity === 'high';
    }
    if (severityFilter === 'security') {
      return issue.category === 'security';
    }
    if (severityFilter === 'logic_bug') {
      return issue.category === 'bug' || issue.category === 'logic' || issue.category === 'syntax';
    }
    return true;
  });

  const handleAsk = async (e: FormEvent) => {
    e.preventDefault();
    const trimmed = question.trim();
    if (!trimmed || !codeForAsk.trim()) return;

    setAskLoading(true);
    setAskError(null);
    setAskAnswer(null);

    try {
      const resp = await fetch('/api/ask-agent', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ code: codeForAsk, question: trimmed }),
      });
      const data = (await resp.json()) as { answer?: string; error?: string };
      if (!resp.ok) {
        throw new Error(data.error || 'Soru yanıtlanamadı.');
      }
      setAskAnswer(data.answer || 'Yanıt alınamadı.');
    } catch (err) {
      setAskError(err instanceof Error ? err.message : 'Bağlantı hatası.');
    } finally {
      setAskLoading(false);
    }
  };

  return (
    <div className="flex flex-col rounded-xl border border-[#E2E5EA] bg-white min-w-0">
      {/* Özet Başlık */}
      <div className="border-b border-[#E2E5EA] px-5 py-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="font-display text-lg font-semibold text-[#111827]">
            Denetim Raporu
          </h2>
          {verdict === 'clean' && (
            <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#15803D]">
              <CheckCircle2 className="h-4 w-4" />
              <span>Temiz</span>
            </span>
          )}
          {verdict === 'needs_attention' && (
            <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#B45309]">
              <AlertTriangle className="h-4 w-4" />
              <span>Düzeltme Öneriliyor</span>
            </span>
          )}
          {verdict === 'critical' && (
            <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#B91C1C]">
              <XCircle className="h-4 w-4" />
              <span>Kritik Hatalar Var</span>
            </span>
          )}
        </div>

        {summary && (
          <p className="mt-2 text-sm leading-relaxed text-[#374151]">{summary}</p>
        )}

        {deepError && (
          <div className="mt-3 rounded-lg border border-[#FECACA] bg-[#FEF2F2] px-3.5 py-2.5 text-xs text-[#991B1B]">
            <strong>Derin Analiz Ajanı:</strong> {deepError}
          </div>
        )}

        {hasFixedCode && (
          <div className="mt-4 flex flex-wrap items-center gap-2.5">
            <button
              type="button"
              onClick={onApplyFixedCode}
              className="whitespace-nowrap shrink-0 rounded-lg bg-[#1D4ED8] px-3.5 py-2 text-xs font-semibold text-white hover:bg-[#1E40AF]"
            >
              Düzeltilmiş Kodu Uygula
            </button>
            <button
              type="button"
              onClick={onOpenDiff}
              className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-[#CBD5E1] bg-white px-3.5 py-2 text-xs font-medium text-[#111827] hover:bg-[#F8FAFC]"
            >
              <span>Farkları Gör (Diff)</span>
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
        )}
      </div>

      {/* Filtre Çubuğu */}
      {issues.length > 0 && (
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#E2E5EA] px-5 py-2.5">
          <div className="inline-flex items-center gap-1 rounded-lg bg-[#F1F5F9] p-1">
            {[
              { id: 'all', label: `Tümü (${issues.length})` },
              { id: 'critical_high', label: 'Kritik / Yüksek' },
              { id: 'logic_bug', label: 'Mantık & Hata' },
              { id: 'security', label: 'Güvenlik' },
            ].map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() =>
                  setSeverityFilter(tab.id as typeof severityFilter)
                }
                className={`whitespace-nowrap shrink-0 rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
                  severityFilter === tab.id
                    ? 'bg-white text-[#111827] shadow-xs'
                    : 'text-[#475569] hover:text-[#111827]'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Bulgular Listesi */}
      <div className="max-h-[540px] overflow-y-auto divide-y divide-[#E2E5EA] lab-scroll">
        {filteredIssues.length === 0 ? (
          <div className="px-5 py-10 text-center">
            <p className="text-sm font-medium text-[#111827]">
              {issues.length === 0
                ? 'Henüz bulgu yok veya analiz çalıştırılmadı.'
                : 'Seçilen filtreyle eşleşen bulgu bulunamadı.'}
            </p>
            <p className="mt-1 text-xs text-[#64748B]">
              Soldaki editöre kod yapıştırıp &quot;Analiz Et&quot; düğmesine bastığınızda tüm
              hatalar satır numaralarıyla burada listelenir.
            </p>
          </div>
        ) : (
          filteredIssues.map((issue) => (
            <article key={issue.id} className="px-5 py-4 hover:bg-[#FAFBFD]">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-[#64748B]">
                  <SeverityIndicator severity={issue.severity} />
                  <span aria-hidden="true">·</span>
                  <span>{CATEGORY_LABEL[issue.category]}</span>
                  <span aria-hidden="true">·</span>
                  <span>{SOURCE_LABEL[issue.source]}</span>
                </div>

                <button
                  type="button"
                  onClick={() => onJumpToLine(issue.line)}
                  className="font-mono text-xs font-medium text-[#1D4ED8] hover:underline tabular-nums whitespace-nowrap shrink-0"
                >
                  Satır {issue.line}
                  {issue.endLine && issue.endLine > issue.line ? `–${issue.endLine}` : ''}
                </button>
              </div>

              <h3 className="mt-2 text-sm font-semibold text-[#111827]">
                {issue.title}
              </h3>

              <p className="mt-1 text-xs leading-relaxed text-[#374151]">
                {issue.explanation}
              </p>

              <div className="mt-2 space-y-1 text-xs leading-relaxed text-[#4B5563]">
                <p>
                  <strong className="font-semibold text-[#1F2937]">Etki:</strong> {issue.impact}
                </p>
                <p>
                  <strong className="font-semibold text-[#1F2937]">Çözüm:</strong>{' '}
                  {issue.fixSuggestion}
                </p>
              </div>

              {issue.fixedSnippet && (
                <pre className="mt-2.5 overflow-x-auto rounded-lg bg-[#0F172A] p-3 font-mono text-xs leading-relaxed text-[#86EFAC]">
                  {issue.fixedSnippet}
                </pre>
              )}
            </article>
          ))
        )}
      </div>

      {/* Ek Öneriler ve Test Fikirleri */}
      {(improvements.length > 0 || testIdeas.length > 0) && (
        <div className="grid grid-cols-1 gap-4 border-t border-[#E2E5EA] bg-[#FAFBFD] px-5 py-4 sm:grid-cols-2">
          {improvements.length > 0 && (
            <div>
              <h4 className="text-xs font-semibold text-[#111827]">İyileştirme Notları</h4>
              <ul className="mt-1.5 space-y-1 text-xs leading-relaxed text-[#4B5563] list-disc pl-4">
                {improvements.map((item, idx) => (
                  <li key={idx}>{item}</li>
                ))}
              </ul>
            </div>
          )}
          {testIdeas.length > 0 && (
            <div>
              <h4 className="text-xs font-semibold text-[#111827]">Önerilen Kenar Durum Testleri</h4>
              <ul className="mt-1.5 space-y-1 text-xs leading-relaxed text-[#4B5563] list-disc pl-4">
                {testIdeas.map((item, idx) => (
                  <li key={idx}>{item}</li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}

      {/* Ajana Doğrudan Soru Sor */}
      <div className="border-t border-[#E2E5EA] px-5 py-4">
        <form onSubmit={handleAsk} className="flex flex-col gap-2">
          <label htmlFor="ask-agent-input" className="text-xs font-semibold text-[#111827]">
            Bu kod hakkında ajana soru sor
          </label>
          <div className="flex gap-2">
            <input
              id="ask-agent-input"
              type="text"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              disabled={!deepAvailable || askLoading}
              placeholder={
                deepAvailable
                  ? 'Ör. 3. satırdaki döngüyü neden < yapmalıyım?'
                  : 'Derin analiz sunucusu bağlı değil'
              }
              className="flex-1 min-w-0 rounded-lg border border-[#CBD5E1] bg-white px-3 py-2 text-xs text-[#111827] placeholder:text-[#94A3B8] focus:border-[#1D4ED8] focus:outline-none disabled:bg-[#F1F5F9]"
            />
            <button
              type="submit"
              disabled={!deepAvailable || askLoading || !question.trim()}
              className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-[#CBD5E1] bg-white px-3.5 py-2 text-xs font-medium text-[#111827] hover:bg-[#F8FAFC] disabled:opacity-50"
            >
              {askLoading && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
              <span>Sor</span>
            </button>
          </div>
        </form>

        {askError && (
          <p className="mt-2 text-xs text-[#B91C1C]">{askError}</p>
        )}
        {askAnswer && (
          <div className="mt-3 rounded-lg bg-[#F8FAFC] border border-[#E2E5EA] p-3 text-xs leading-relaxed text-[#1F2937] whitespace-pre-wrap">
            {askAnswer}
          </div>
        )}
      </div>
    </div>
  );
}
