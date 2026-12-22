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
  AnalysisEngineMode,
  AnalysisSeverity,
  ConfidenceLevel,
  FullAnalysisReport,
} from '../../shared/contracts';

interface FindingsPanelProps {
  report: FullAnalysisReport | null;
  activeError: string | null;
  onJumpToLine: (line: number) => void;
  onOpenDiff: () => void;
  onOpenTests: () => void;
  onApplyFixedCode: () => void;
  codeForAsk: string;
  backendAvailable: boolean;
  engineMode: AnalysisEngineMode;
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
  type: 'Tip Hatası',
  logic: 'Mantık',
  security: 'Güvenlik',
  performance: 'Performans',
  maintainability: 'Bakım',
};

const CONFIDENCE_LABEL: Record<ConfidenceLevel, string> = {
  high: 'Yüksek güven',
  medium: 'Orta güven',
  low: 'Düşük güven',
};

const VERDICT_META: Record<
  FullAnalysisReport['verdict'],
  { label: string; colorClass: string }
> = {
  verified_clean: { label: 'Doğrulandı · Temiz', colorClass: 'text-[#15803D]' },
  fixed_and_verified: { label: 'Düzeltildi ve Doğrulandı', colorClass: 'text-[#15803D]' },
  needs_attention: { label: 'İnceleme Gerektiriyor', colorClass: 'text-[#B45309]' },
  critical_unresolved: { label: 'Kritik · Çözülmedi', colorClass: 'text-[#B91C1C]' },
  partial_analysis: { label: 'Kısmi Analiz', colorClass: 'text-[#B45309]' },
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
  report,
  activeError,
  onJumpToLine,
  onOpenDiff,
  onOpenTests,
  onApplyFixedCode,
  codeForAsk,
  backendAvailable,
  engineMode,
}: FindingsPanelProps) {
  const [filter, setFilter] = useState<'all' | 'critical_high' | 'security' | 'logic_bug'>('all');
  const [question, setQuestion] = useState('');
  const [askLoading, setAskLoading] = useState(false);
  const [askAnswer, setAskAnswer] = useState<string | null>(null);
  const [askMode, setAskMode] = useState<string | null>(null);
  const [askError, setAskError] = useState<string | null>(null);

  const issues = report?.findings ?? [];
  const sortedIssues = [...issues].sort((a, b) => {
    const sevDiff = SEVERITY_ORDER[a.severity] - SEVERITY_ORDER[b.severity];
    if (sevDiff !== 0) return sevDiff;
    return a.line - b.line;
  });

  const filteredIssues = sortedIssues.filter((item) => {
    if (filter === 'critical_high') {
      return item.severity === 'critical' || item.severity === 'high';
    }
    if (filter === 'security') return item.category === 'security';
    if (filter === 'logic_bug') {
      return (
        item.category === 'bug' ||
        item.category === 'logic' ||
        item.category === 'syntax' ||
        item.category === 'type'
      );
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
    setAskMode(null);

    try {
      const resp = await fetch('/api/ask-agent', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          code: codeForAsk,
          question: trimmed,
          engineMode,
          contextSummary: report?.summary,
        }),
      });
      const data = (await resp.json()) as {
        answer?: string;
        mode?: string;
        error?: string;
      };
      if (!resp.ok) throw new Error(data.error || 'Soru yanıtlanamadı.');
      setAskAnswer(data.answer || 'Yanıt alınamadı.');
      setAskMode(data.mode || null);
    } catch (err) {
      setAskError(err instanceof Error ? err.message : 'Sunucuya ulaşılamadı.');
    } finally {
      setAskLoading(false);
    }
  };

  return (
    <div className="flex flex-col rounded-xl border border-[#E2E5EA] bg-white min-w-0">
      <div className="border-b border-[#E2E5EA] px-5 py-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="font-display text-lg font-semibold text-[#111827]">
            Sentez Raporu (A7)
          </h2>
          {report && (
            <span className={`inline-flex items-center gap-1.5 text-xs font-semibold ${VERDICT_META[report.verdict].colorClass}`}>
              {(report.verdict === 'verified_clean' || report.verdict === 'fixed_and_verified') && (
                <CheckCircle2 className="h-4 w-4" />
              )}
              {(report.verdict === 'needs_attention' || report.verdict === 'partial_analysis') && (
                <AlertTriangle className="h-4 w-4" />
              )}
              {report.verdict === 'critical_unresolved' && <XCircle className="h-4 w-4" />}
              <span>{VERDICT_META[report.verdict].label}</span>
            </span>
          )}
        </div>

        {report && (
          <>
            <p className="mt-2 text-sm leading-relaxed text-[#374151]">
              {report.summary}
            </p>
            <p className="mt-1.5 text-xs text-[#64748B]">
              Nihai güven: <strong className="text-[#111827]">{CONFIDENCE_LABEL[report.finalConfidence]}</strong>
              <span className="mx-1.5 text-[#CBD5E1]" aria-hidden="true">·</span>
              {report.confidenceReason}
              <span className="mx-1.5 text-[#CBD5E1]" aria-hidden="true">·</span>
              <span className="font-mono text-[#475569]">
                {report.backendMode === 'local_full_pipeline'
                  ? 'Yerel Motor (API yok)'
                  : report.backendMode === 'full_pipeline'
                  ? 'Hibrit (Yerel + Gemini)'
                  : 'Kısmi Statik'}
              </span>
            </p>
          </>
        )}

        {activeError && (
          <div className="mt-3 rounded-lg border border-[#FECACA] bg-[#FEF2F2] px-3.5 py-2.5 text-xs text-[#991B1B]">
            <strong>Çalışma Hatası:</strong> {activeError}
          </div>
        )}

        {report?.backendNotice && (
          <div className="mt-3 rounded-lg border border-[#FDE68A] bg-[#FFFBEB] px-3.5 py-2.5 text-xs text-[#92400E]">
            {report.backendNotice}
          </div>
        )}

        {report && report.conflicts.length > 0 && (
          <div className="mt-3 rounded-lg border border-[#FDBA74] bg-[#FFF7ED] px-3.5 py-2.5 text-xs text-[#9A3412]">
            <div className="font-semibold">Ajanlar Arası Çelişki / Uyarı</div>
            <ul className="mt-1 list-disc pl-4 space-y-0.5">
              {report.conflicts.map((c, idx) => (
                <li key={idx}>{c}</li>
              ))}
            </ul>
          </div>
        )}

        {report && report.fixedCode && (
          <div className="mt-4 flex flex-wrap items-center gap-2">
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
              className="inline-flex items-center gap-1 whitespace-nowrap shrink-0 rounded-lg border border-[#CBD5E1] bg-white px-3 py-2 text-xs font-medium text-[#111827] hover:bg-[#F8FAFC]"
            >
              <span>Diff</span>
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={onOpenTests}
              className="inline-flex items-center gap-1 whitespace-nowrap shrink-0 rounded-lg border border-[#CBD5E1] bg-white px-3 py-2 text-xs font-medium text-[#111827] hover:bg-[#F8FAFC]"
            >
              <span>
                Testler ({report.execution.executed ? `${report.execution.fixedPassed}/${report.execution.totalTests}` : 'yok'})
              </span>
            </button>
          </div>
        )}
      </div>

      {/* Filtreler */}
      {issues.length > 0 && (
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#E2E5EA] px-5 py-2.5">
          <div className="inline-flex items-center gap-1 rounded-lg bg-[#F1F5F9] p-1">
            {[
              { id: 'all', label: `Tümü (${issues.length})` },
              { id: 'critical_high', label: 'Kritik / Yüksek' },
              { id: 'logic_bug', label: 'Hata / Tip / Mantık' },
              { id: 'security', label: 'Güvenlik' },
            ].map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setFilter(tab.id as typeof filter)}
                className={`whitespace-nowrap shrink-0 rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
                  filter === tab.id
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

      {/* Bulgular listesi */}
      <div className="max-h-[500px] overflow-y-auto divide-y divide-[#E2E5EA] lab-scroll">
        {filteredIssues.length === 0 ? (
          <div className="px-5 py-10 text-center">
            <p className="text-sm font-medium text-[#111827]">
              {report
                ? issues.length === 0
                  ? 'Doğrulanmış hata bulgusu yok.'
                  : 'Seçilen filtreye uygun bulgu yok.'
                : 'Analiz çalıştırılmadı.'}
            </p>
            <p className="mt-1 text-xs text-[#64748B]">
              Soldaki editöre kodunuzu yapıştırıp &quot;Analiz Et&quot; düğmesine bastığınızda 7
              ajanlı doğrulama hattı sırasıyla çalışır.
            </p>
          </div>
        ) : (
          filteredIssues.map((issue) => (
            <article key={issue.id} className="px-5 py-4 hover:bg-[#FAFBFD]">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 text-xs text-[#64748B]">
                  <SeverityIndicator severity={issue.severity} />
                  <span aria-hidden="true">·</span>
                  <span>{CATEGORY_LABEL[issue.category]}</span>
                  <span aria-hidden="true">·</span>
                  <span>{CONFIDENCE_LABEL[issue.confidence]}</span>
                  <span aria-hidden="true">·</span>
                  <span className="font-mono">{issue.sources.join('+')}</span>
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
                {issue.id}: {issue.title}
              </h3>

              <div className="mt-1.5 space-y-1 text-xs leading-relaxed text-[#374151]">
                <p>
                  <strong className="font-semibold text-[#1F2937]">Kanıt:</strong>{' '}
                  {issue.evidence}
                </p>
                <p>
                  <strong className="font-semibold text-[#1F2937]">Kök Neden:</strong>{' '}
                  {issue.rootCause}
                </p>
                <p>
                  <strong className="font-semibold text-[#1F2937]">Etki:</strong> {issue.impact}
                </p>
              </div>

              {issue.resolvedByFix !== null && (
                <div
                  className={`mt-2 text-xs font-medium ${
                    issue.resolvedByFix ? 'text-[#15803D]' : 'text-[#B91C1C]'
                  }`}
                >
                  {issue.resolvedByFix
                    ? 'A6 Denetimi: Düzeltilmiş kodda giderildi.'
                    : `A6 Denetimi: Giderilmedi — ${issue.disputeNote ?? ''}`}
                </div>
              )}
              {issue.resolvedByFix === null && issue.disputeNote && (
                <div className="mt-2 text-xs text-[#B45309]">{issue.disputeNote}</div>
              )}
            </article>
          ))
        )}
      </div>

      {/* Neden-Sonuç Zincirleri ve Elenen Yanlış Pozitifler */}
      {report &&
        (report.causalChains.length > 0 ||
          report.dismissedFalsePositives.length > 0 ||
          report.limitations.length > 0) && (
          <div className="space-y-3 border-t border-[#E2E5EA] bg-[#FAFBFD] px-5 py-4 text-xs text-[#4B5563]">
            {report.causalChains.length > 0 && (
              <div>
                <h4 className="font-semibold text-[#111827]">Neden-Sonuç İlişkileri</h4>
                <ul className="mt-1 list-disc pl-4 space-y-0.5">
                  {report.causalChains.map((item, idx) => (
                    <li key={idx}>{item}</li>
                  ))}
                </ul>
              </div>
            )}
            {report.dismissedFalsePositives.length > 0 && (
              <div>
                <h4 className="font-semibold text-[#111827]">
                  Elenen Yanlış Pozitifler ({report.dismissedFalsePositives.length})
                </h4>
                <ul className="mt-1 list-disc pl-4 space-y-0.5">
                  {report.dismissedFalsePositives.map((d, idx) => (
                    <li key={idx}>
                      <span className="font-mono">{d.staticId}</span>: {d.reason}
                    </li>
                  ))}
                </ul>
              </div>
            )}
            {report.limitations.length > 0 && (
              <div>
                <h4 className="font-semibold text-[#111827]">Kapsam ve Sınırlamalar</h4>
                <ul className="mt-1 list-disc pl-4 space-y-0.5">
                  {report.limitations.map((lim, idx) => (
                    <li key={idx}>{lim}</li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        )}

      {/* Takip Sorusu */}
      <div className="border-t border-[#E2E5EA] px-5 py-4">
        <form onSubmit={handleAsk} className="flex flex-col gap-2">
          <label htmlFor="ask-agent-input" className="text-xs font-semibold text-[#111827]">
            Bu kod ve rapor hakkında soru sor
          </label>
          <div className="flex gap-2">
            <input
              id="ask-agent-input"
              type="text"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              disabled={!backendAvailable || askLoading}
              placeholder={
                backendAvailable
                  ? 'Ör. Satır 18 neden NaN üretiyor? / SQL açığı nasıl düzeltilir?'
                  : 'Sunucu bağlantısı yok'
              }
              className="flex-1 min-w-0 rounded-lg border border-[#CBD5E1] bg-white px-3 py-2 text-xs text-[#111827] placeholder:text-[#94A3B8] focus:border-[#1D4ED8] focus:outline-none disabled:bg-[#F1F5F9]"
            />
            <button
              type="submit"
              disabled={!backendAvailable || askLoading || !question.trim()}
              className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-[#CBD5E1] bg-white px-3.5 py-2 text-xs font-medium text-[#111827] hover:bg-[#F8FAFC] disabled:opacity-50"
            >
              {askLoading && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
              <span>Sor</span>
            </button>
          </div>
        </form>
        {askError && <p className="mt-2 text-xs text-[#B91C1C]">{askError}</p>}
        {askAnswer && (
          <div className="mt-3 rounded-lg border border-[#E2E5EA] bg-[#F8FAFC] p-3 text-xs leading-relaxed text-[#1F2937] whitespace-pre-wrap">
            {askMode && (
              <div className="mb-1.5 font-mono text-[11px] text-[#64748B]">
                Kaynak: {askMode === 'local' ? 'Yerel AST/kural motoru (API yok)' : 'Hibrit / Gemini'}
              </div>
            )}
            {askAnswer}
          </div>
        )}
      </div>
    </div>
  );
}
