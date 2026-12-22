import { useEffect, useMemo, useState } from 'react';
import { Loader2, SearchCode } from 'lucide-react';
import type {
  ActiveTab,
  AnalysisFocus,
  AnalysisHistoryItem,
  AnalysisVerdict,
  CodeIssue,
  DeepAnalysisResponse,
  PipelineStepState,
  TerminalLine,
} from './types';
import { runStaticAnalysis } from './engine/staticAnalyzer';
import { executeJavaScriptInSandbox } from './engine/sandboxRuntime';
import { CODE_SAMPLES } from './engine/codeSamples';
import { AgentPipelineBar } from './components/AgentPipelineBar';
import { CodeEditorPanel } from './components/CodeEditorPanel';
import { FindingsPanel } from './components/FindingsPanel';
import { DiffViewer } from './components/DiffViewer';
import { TerminalPanel } from './components/TerminalPanel';
import { ArchitectureExplorer } from './components/ArchitectureExplorer';

const STORAGE_CODE_KEY = 'kod_denetim_last_code_v1';
const STORAGE_HISTORY_KEY = 'kod_denetim_history_v1';

const NAV_ITEMS: Array<{ id: ActiveTab; label: string }> = [
  { id: 'analyze', label: 'Analiz' },
  { id: 'diff', label: 'Farklar' },
  { id: 'terminal', label: 'Terminal' },
  { id: 'architecture', label: 'Mimari' },
];

function initialSteps(): PipelineStepState[] {
  return [
    {
      id: 'static',
      code: 'A1',
      name: 'Statik Tarama Ajanı',
      role: 'Tarayıcı içi sözdizimi & kural analizi',
      status: 'idle',
      summary: 'Analiz bekliyor.',
      durationMs: null,
    },
    {
      id: 'deep',
      code: 'A2',
      name: 'Derin Akıl Yürütme Ajanı',
      role: 'Mantık, güvenlik ve kök neden incelemesi',
      status: 'idle',
      summary: 'Analiz bekliyor.',
      durationMs: null,
    },
    {
      id: 'runtime',
      code: 'A3',
      name: 'Canlı Doğrulama Ajanı',
      role: 'İzole JavaScript terminal yürütmesi',
      status: 'idle',
      summary: 'JavaScript kodları çalıştırılır.',
      durationMs: null,
    },
    {
      id: 'synthesizer',
      code: 'A4',
      name: 'Rapor ve Çözüm Sentezi',
      role: 'Bulguları birleştirir ve düzeltilmiş kodu üretir',
      status: 'idle',
      summary: 'Sonuç bekliyor.',
      durationMs: null,
    },
  ];
}

function loadHistory(): AnalysisHistoryItem[] {
  try {
    const raw = localStorage.getItem(STORAGE_HISTORY_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.slice(0, 10) : [];
  } catch {
    return [];
  }
}

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('analyze');
  const [code, setCode] = useState<string>(() => {
    try {
      return localStorage.getItem(STORAGE_CODE_KEY) || CODE_SAMPLES[0].code;
    } catch {
      return CODE_SAMPLES[0].code;
    }
  });
  const [language, setLanguage] = useState<string>('auto');
  const [focus, setFocus] = useState<AnalysisFocus>('all');
  const [highlightedLine, setHighlightedLine] = useState<number | null>(null);
  const [blockUnsafePatterns, setBlockUnsafePatterns] = useState<boolean>(true);

  const [steps, setSteps] = useState<PipelineStepState[]>(initialSteps);
  const [isAnalyzing, setIsAnalyzing] = useState<boolean>(false);
  const [deepAvailable, setDeepAvailable] = useState<boolean>(true);

  const [issues, setIssues] = useState<CodeIssue[]>([]);
  const [summary, setSummary] = useState<string>('');
  const [verdict, setVerdict] = useState<AnalysisVerdict | null>(null);
  const [fixedCode, setFixedCode] = useState<string>('');
  const [improvements, setImprovements] = useState<string[]>([]);
  const [testIdeas, setTestIdeas] = useState<string[]>([]);
  const [deepError, setDeepError] = useState<string | null>(null);

  const [terminalLines, setTerminalLines] = useState<TerminalLine[]>([]);
  const [history, setHistory] = useState<AnalysisHistoryItem[]>(loadHistory);

  // Canlı metrikleri her düzenlemede anında hesapla
  const liveStaticPreview = useMemo(
    () => runStaticAnalysis(code, language),
    [code, language]
  );

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_CODE_KEY, code);
    } catch {
      // Depolama kapalıysa sessizce devam et
    }
  }, [code]);

  useEffect(() => {
    fetch('/api/health')
      .then((res) => (res.ok ? res.json() : null))
      .then((data: { deepAnalysisAvailable?: boolean } | null) => {
        if (data && typeof data.deepAnalysisAvailable === 'boolean') {
          setDeepAvailable(data.deepAnalysisAvailable);
        } else {
          setDeepAvailable(false);
        }
      })
      .catch(() => {
        setDeepAvailable(false);
      });
  }, []);

  const updateStep = (
    id: PipelineStepState['id'],
    patch: Partial<PipelineStepState>
  ) => {
    setSteps((prev) =>
      prev.map((step) => (step.id === id ? { ...step, ...patch } : step))
    );
  };

  const handleRunAnalysis = async () => {
    const trimmed = code.trim();
    if (!trimmed) return;

    setIsAnalyzing(true);
    setDeepError(null);
    setHighlightedLine(null);
    setFixedCode('');
    setImprovements([]);
    setTestIdeas([]);
    setSummary('');
    setVerdict(null);
    setSteps(initialSteps());
    const newTerminal: TerminalLine[] = [];
    const ts = () => new Date().toLocaleTimeString('tr-TR', { hour12: false });

    // --- ADIM 1: STATİK TARAMA AJANI (Gerçek, deterministik) ---
    updateStep('static', { status: 'running', summary: 'Kod taranıyor...' });
    const staticResult = runStaticAnalysis(code, language);
    const detectedLang = staticResult.metrics.detectedLanguage;

    updateStep('static', {
      status: staticResult.metrics.hasSyntaxError
        ? 'error'
        : staticResult.issues.length > 0
        ? 'warning'
        : 'ok',
      summary: `${staticResult.issues.length} ön bulgu · ${detectedLang}`,
      durationMs: staticResult.durationMs,
    });

    newTerminal.push({
      id: `sys-static-${Date.now()}`,
      kind: 'system',
      text: `Statik tarama tamamlandı (${detectedLang}): ${staticResult.issues.length} ön bulgu (${staticResult.durationMs} ms).`,
      timestamp: ts(),
    });

    // Geçici olarak statik bulguları hemen göster
    setIssues(staticResult.issues);

    // --- ADIM 2: DERİN AKIL YÜRÜTME AJANI (/api/analyze -> Gemini) ---
    updateStep('deep', { status: 'running', summary: 'Satır satır kök neden inceleniyor...' });
    let deepResult: DeepAnalysisResponse | null = null;

    try {
      const response = await fetch('/api/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          code,
          language,
          focus,
          staticHints: staticResult.issues.map(
            (i) => `Satır ${i.line}: ${i.title} (${i.category})`
          ),
        }),
      });

      const payload = (await response.json()) as DeepAnalysisResponse & { error?: string };
      if (!response.ok) {
        throw new Error(payload.error || 'Derin analiz isteği başarısız oldu.');
      }

      deepResult = payload;
      setDeepAvailable(true);
      updateStep('deep', {
        status:
          payload.verdict === 'critical'
            ? 'error'
            : payload.verdict === 'needs_attention'
            ? 'warning'
            : 'ok',
        summary: `${payload.issues.length} derin bulgu · ${payload.detectedLanguage}`,
        durationMs: payload.durationMs ?? null,
      });

      newTerminal.push({
        id: `sys-deep-${Date.now()}`,
        kind: 'audit',
        text: `Derin analiz tamamlandı: ${payload.issues.length} bulgu (${payload.durationMs ?? 0} ms).`,
        timestamp: ts(),
      });
    } catch (err) {
      const msg =
        err instanceof Error
          ? err.message
          : 'Derin analiz sunucusuna ulaşılamadı.';
      setDeepError(msg);
      updateStep('deep', {
        status: 'error',
        summary: 'Derin analiz tamamlanamadı.',
        durationMs: null,
      });
      newTerminal.push({
        id: `sys-deep-err-${Date.now()}`,
        kind: 'stderr',
        text: `Derin analiz hatası: ${msg}`,
        timestamp: ts(),
      });
    }

    // --- ADIM 3: CANLI DOĞRULAMA AJANI (JavaScript Terminal Sandbox) ---
    const runtimeIssues: CodeIssue[] = [];
    if (detectedLang === 'JavaScript' && !staticResult.metrics.hasSyntaxError) {
      updateStep('runtime', { status: 'running', summary: 'İzole terminalde çalıştırılıyor...' });
      const origRun = executeJavaScriptInSandbox(code, { blockUnsafePatterns });

      newTerminal.push({
        id: `rt-orig-cmd-${Date.now()}`,
        kind: 'cmd',
        text: 'Orijinal kod test ediliyor...',
        timestamp: ts(),
      });

      origRun.stdout.forEach((line, i) =>
        newTerminal.push({
          id: `rt-orig-out-${Date.now()}-${i}`,
          kind: 'stdout',
          text: `[orijinal] ${line}`,
          timestamp: ts(),
        })
      );
      origRun.stderr.forEach((line, i) =>
        newTerminal.push({
          id: `rt-orig-err-${Date.now()}-${i}`,
          kind: 'stderr',
          text: `[orijinal] ${line}`,
          timestamp: ts(),
        })
      );

      if (!origRun.ok && !origRun.blockedReason) {
        runtimeIssues.push({
          id: `runtime-crash-${Date.now()}`,
          source: 'runtime',
          title: 'Çalışma zamanı çökmesi doğrulandı',
          severity: 'critical',
          category: 'bug',
          line: 1,
          explanation: `Kod izole terminalde çalıştırıldığında hata fırlattı: ${origRun.stderr.join(' ')}`,
          impact: 'Bu kod çalışma zamanında doğrudan durur.',
          fixSuggestion: 'Hata mesajını ve aşağıdaki bulguları inceleyerek düzeltilmiş kodu uygulayın.',
        });
      }

      if (deepResult?.fixedCode && deepResult.fixedCode.trim()) {
        const fixRun = executeJavaScriptInSandbox(deepResult.fixedCode, {
          blockUnsafePatterns,
        });
        newTerminal.push({
          id: `rt-fix-cmd-${Date.now()}`,
          kind: 'cmd',
          text: 'Düzeltilmiş kod test ediliyor...',
          timestamp: ts(),
        });
        fixRun.stdout.forEach((line, i) =>
          newTerminal.push({
            id: `rt-fix-out-${Date.now()}-${i}`,
            kind: 'stdout',
            text: `[düzeltilmiş] ${line}`,
            timestamp: ts(),
          })
        );
        fixRun.stderr.forEach((line, i) =>
          newTerminal.push({
            id: `rt-fix-err-${Date.now()}-${i}`,
            kind: 'stderr',
            text: `[düzeltilmiş] ${line}`,
            timestamp: ts(),
          })
        );

        updateStep('runtime', {
          status: fixRun.ok ? 'ok' : 'warning',
          summary: fixRun.ok
            ? origRun.ok
              ? 'Her iki sürüm de çalıştı'
              : 'Hata doğrulandı, düzeltme çalıştı'
            : 'Düzeltilmiş sürüm hata verdi',
          durationMs: Math.round((origRun.durationMs + fixRun.durationMs) * 100) / 100,
        });
      } else {
        updateStep('runtime', {
          status: origRun.ok ? 'ok' : 'error',
          summary: origRun.ok ? 'Çökmeden çalıştı' : 'Çalışma zamanı hatası yakalandı',
          durationMs: origRun.durationMs,
        });
      }
    } else {
      updateStep('runtime', {
        status: 'skipped',
        summary:
          detectedLang !== 'JavaScript'
            ? `${detectedLang} tarayıcıda yürütülmez`
            : 'Sözdizimi hatası nedeniyle atlandı',
        durationMs: null,
      });
    }

    // --- ADIM 4: RAPOR VE ÇÖZÜM SENTEZİ ---
    const synthStart = performance.now();
    const mergedIssues: CodeIssue[] = [];
    const dedupKeys = new Set<string>();

    const deepMapped: CodeIssue[] = (deepResult?.issues ?? []).map((item, idx) => ({
      id: `deep-${idx}-${item.line}`,
      source: 'deep',
      ...item,
    }));

    // Önce derin analiz + runtime bulguları, ardından çakışmayan statik bulgular
    for (const issue of [...runtimeIssues, ...deepMapped, ...staticResult.issues]) {
      const key = `${issue.line}:${issue.category}:${issue.title.toLocaleLowerCase('tr-TR').slice(0, 18)}`;
      if (dedupKeys.has(key)) continue;
      dedupKeys.add(key);
      mergedIssues.push(issue);
    }

    const criticalCount = mergedIssues.filter((i) => i.severity === 'critical').length;
    const highCount = mergedIssues.filter((i) => i.severity === 'high').length;

    const finalVerdict: AnalysisVerdict = deepResult?.verdict
      ? criticalCount > 0
        ? 'critical'
        : deepResult.verdict
      : criticalCount > 0
      ? 'critical'
      : mergedIssues.length > 0
      ? 'needs_attention'
      : 'clean';

    const finalSummary =
      deepResult?.summary ||
      (mergedIssues.length === 0
        ? `Statik taramada ${detectedLang} kodunda bilinen bir hata bulunmadı.`
        : `Statik tarama sonucunda ${mergedIssues.length} bulgu tespit edildi (${criticalCount} kritik, ${highCount} yüksek).`);

    setIssues(mergedIssues);
    setSummary(finalSummary);
    setVerdict(finalVerdict);
    setFixedCode(deepResult?.fixedCode || '');
    setImprovements(deepResult?.improvements ?? []);
    setTestIdeas(deepResult?.testIdeas ?? []);
    setTerminalLines((prev) => [...newTerminal, ...prev].slice(0, 200));

    updateStep('synthesizer', {
      status:
        finalVerdict === 'critical'
          ? 'error'
          : finalVerdict === 'needs_attention'
          ? 'warning'
          : 'ok',
      summary: `${mergedIssues.length} benzersiz bulgu birleştirildi`,
      durationMs: Math.max(1, Math.round((performance.now() - synthStart) * 100) / 100),
    });

    // Geçmişe kaydet
    const firstNonEmptyLine = trimmed.split('\n')[0].slice(0, 48);
    const historyItem: AnalysisHistoryItem = {
      id: `hist-${Date.now()}`,
      title: firstNonEmptyLine || 'İsimsiz kod',
      language: deepResult?.detectedLanguage || detectedLang,
      verdict: finalVerdict,
      issueCount: mergedIssues.length,
      criticalCount,
      createdAt: ts(),
      code,
    };

    setHistory((prev) => {
      const next = [historyItem, ...prev.filter((h) => h.code !== code)].slice(0, 8);
      try {
        localStorage.setItem(STORAGE_HISTORY_KEY, JSON.stringify(next));
      } catch {
        // Depolama hatasını yoksay
      }
      return next;
    });

    setIsAnalyzing(false);
  };

  const handleSelectSample = (sampleId: string) => {
    const sample = CODE_SAMPLES.find((s) => s.id === sampleId);
    if (!sample) return;
    setCode(sample.code);
    setLanguage(sample.language === 'C/C++' ? 'C/C++' : sample.language);
    setIssues([]);
    setSummary('');
    setVerdict(null);
    setFixedCode('');
    setImprovements([]);
    setTestIdeas([]);
    setDeepError(null);
    setHighlightedLine(null);
    setSteps(initialSteps());
  };

  const handleApplyFixedCode = () => {
    if (!fixedCode) return;
    setCode(fixedCode);
    setActiveTab('analyze');
  };

  const handleJumpToLine = (line: number) => {
    setHighlightedLine(line);
    setActiveTab('analyze');
  };

  return (
    <div className="flex min-h-screen flex-col bg-[#F5F6F8] text-[#111827]">
      {/* Üst Çubuk: Tek satır, 3 bölge */}
      <header className="sticky top-0 z-20 border-b border-[#E2E5EA] bg-white/95 backdrop-blur-xs">
        <div className="mx-auto flex h-16 max-w-[1440px] items-center justify-between gap-8 px-4 sm:px-6">
          <a
            href="#top"
            onClick={(e) => {
              e.preventDefault();
              setActiveTab('analyze');
            }}
            className="font-display text-lg font-bold tracking-tight text-[#111827] whitespace-nowrap shrink-0"
          >
            Kod Denetim Ajanı
          </a>

          <nav
            className="hidden md:flex items-center gap-6 text-sm font-medium"
            aria-label="Ana gezinme"
          >
            {NAV_ITEMS.map((item) => {
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  className={`relative py-5 whitespace-nowrap shrink-0 transition-colors ${
                    active ? 'text-[#1D4ED8]' : 'text-[#4B5563] hover:text-[#111827]'
                  }`}
                >
                  {item.label}
                  {active && (
                    <span
                      className="absolute inset-x-0 bottom-0 h-0.5 bg-[#1D4ED8]"
                      aria-hidden="true"
                    />
                  )}
                </button>
              );
            })}
          </nav>

          <button
            type="button"
            disabled={isAnalyzing || !code.trim()}
            onClick={handleRunAnalysis}
            className="inline-flex items-center gap-2 whitespace-nowrap shrink-0 rounded-lg bg-[#1D4ED8] px-4 py-2 text-xs font-semibold text-white transition-colors hover:bg-[#1E40AF] disabled:opacity-50"
          >
            {isAnalyzing ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <SearchCode className="h-3.5 w-3.5" />
            )}
            <span>{isAnalyzing ? 'İnceleniyor...' : 'Analiz Et'}</span>
          </button>
        </div>

        <nav
          className="flex md:hidden items-center gap-1 overflow-x-auto border-t border-[#E2E5EA] px-4 py-1.5"
          aria-label="Mobil gezinme"
        >
          {NAV_ITEMS.map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => setActiveTab(item.id)}
              className={`whitespace-nowrap shrink-0 rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                activeTab === item.id
                  ? 'bg-[#EFF6FF] text-[#1D4ED8]'
                  : 'text-[#4B5563] hover:text-[#111827]'
              }`}
            >
              {item.label}
            </button>
          ))}
        </nav>
      </header>

      <main className="mx-auto w-full max-w-[1440px] flex-1 px-4 py-6 sm:px-6">
        {activeTab === 'analyze' && (
          <div className="flex flex-col gap-5">
            <AgentPipelineBar steps={steps} />

            <div className="grid grid-cols-1 gap-5 xl:grid-cols-[minmax(0,1.08fr)_minmax(0,0.92fr)] items-start">
              <CodeEditorPanel
                code={code}
                onChangeCode={setCode}
                language={language}
                onChangeLanguage={setLanguage}
                focus={focus}
                onChangeFocus={setFocus}
                highlightedLine={highlightedLine}
                metrics={liveStaticPreview.metrics}
                onSelectSample={handleSelectSample}
                onRunAnalysis={handleRunAnalysis}
                isAnalyzing={isAnalyzing}
              />

              <FindingsPanel
                issues={issues}
                summary={summary}
                verdict={verdict}
                improvements={improvements}
                testIdeas={testIdeas}
                deepError={deepError}
                hasFixedCode={Boolean(fixedCode)}
                onJumpToLine={handleJumpToLine}
                onOpenDiff={() => setActiveTab('diff')}
                onApplyFixedCode={handleApplyFixedCode}
                codeForAsk={code}
                deepAvailable={deepAvailable}
              />
            </div>

            {history.length > 0 && (
              <section className="rounded-xl border border-[#E2E5EA] bg-white">
                <div className="border-b border-[#E2E5EA] px-5 py-3 text-xs font-semibold text-[#374151]">
                  Son İncelemeler
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <tbody className="divide-y divide-[#F1F5F9]">
                      {history.map((item) => (
                        <tr key={item.id} className="hover:bg-[#F8FAFC]">
                          <td className="px-5 py-2.5 font-mono text-[#111827] max-w-[360px] truncate">
                            {item.title}
                          </td>
                          <td className="px-3 py-2.5 text-[#64748B]">{item.language}</td>
                          <td className="px-3 py-2.5 text-right font-mono tabular-nums text-[#475569]">
                            {item.issueCount} bulgu ({item.criticalCount} kritik)
                          </td>
                          <td className="px-3 py-2.5 text-right font-mono tabular-nums text-[#64748B]">
                            {item.createdAt}
                          </td>
                          <td className="px-5 py-2.5 text-right">
                            <button
                              type="button"
                              onClick={() => setCode(item.code)}
                              className="font-medium text-[#1D4ED8] hover:underline whitespace-nowrap shrink-0"
                            >
                              Yükle
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>
            )}
          </div>
        )}

        {activeTab === 'diff' && (
          <DiffViewer
            originalCode={code}
            fixedCode={fixedCode}
            onApplyFixedCode={handleApplyFixedCode}
          />
        )}

        {activeTab === 'terminal' && (
          <TerminalPanel
            lines={terminalLines}
            originalCode={code}
            fixedCode={fixedCode}
            detectedLanguage={liveStaticPreview.metrics.detectedLanguage}
            blockUnsafePatterns={blockUnsafePatterns}
            onToggleSafety={setBlockUnsafePatterns}
            onAppendLines={(newLines) =>
              setTerminalLines((prev) => [...newLines, ...prev].slice(0, 200))
            }
            onClearLines={() => setTerminalLines([])}
          />
        )}

        {activeTab === 'architecture' && <ArchitectureExplorer />}
      </main>

      <footer className="border-t border-[#E2E5EA] bg-white">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-3 px-4 py-4 text-xs text-[#64748B] sm:px-6">
          <span>
            Kod Denetim Ajanı · Statik tarama, derin akıl yürütme ve canlı doğrulama tek
            akışta.
          </span>
          <span>İnceleme geçmişi tarayıcınızda saklanır</span>
        </div>
      </footer>
    </div>
  );
}
