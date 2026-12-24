import { useEffect, useMemo, useState } from 'react';
import type { User } from 'firebase/auth';
import { Loader2, LogIn, LogOut, SearchCode } from 'lucide-react';
import {
  ensureUserProfile,
  logoutFirebase,
  signInWithGoogle,
  subscribeAuthState,
} from './firebase';
import type {
  AgentId,
  AgentTraceEntry,
  AnalysisEngineMode,
  FullAnalysisReport,
  StreamEvent,
} from '../shared/contracts';
import type {
  ActiveTab,
  AnalysisFocus,
  AnalysisHistoryItem,
  TerminalLine,
} from './types';
import { runStaticAnalysis } from './engine/staticAnalyzer';
import { CODE_SAMPLES } from './engine/codeSamples';
import {
  AgentPipelineBar,
  type LiveAgentCardState,
} from './components/AgentPipelineBar';
import { CodeEditorPanel } from './components/CodeEditorPanel';
import { FindingsPanel } from './components/FindingsPanel';
import { TestResultsPanel } from './components/TestResultsPanel';
import { TracePanel } from './components/TracePanel';
import { DiffViewer } from './components/DiffViewer';
import { TerminalPanel, type PendingTerminalFile } from './components/TerminalPanel';
import { ArchitectureExplorer } from './components/ArchitectureExplorer';
import { SelfBrainPanel } from './components/SelfBrainPanel';
import { VoiceBuilderPanel } from './components/VoiceBuilderPanel';

const STORAGE_CODE_KEY = 'kod_denetim_l2_code_v1';
const STORAGE_HISTORY_KEY = 'kod_denetim_l2_history_v1';

const NAV_ITEMS: Array<{ id: ActiveTab; label: string }> = [
  { id: 'analyze', label: 'Analiz' },
  { id: 'builder', label: 'Kod Geliştirme' },
  { id: 'brain', label: 'Transformer' },
  { id: 'terminal', label: 'Stüdyo' },
  { id: 'tests', label: 'Testler' },
  { id: 'diff', label: 'Farklar' },
  { id: 'trace', label: 'İz' },
  { id: 'architecture', label: 'Mimari' },
];

function createInitialAgents(): LiveAgentCardState[] {
  return (['A1', 'A2', 'A3', 'A4', 'A5', 'A6', 'A7'] as AgentId[]).map((id) => ({
    id,
    status: 'pending',
    attempt: 1,
    summary: 'Bekliyor.',
    durationMs: null,
  }));
}

function loadHistory(): AnalysisHistoryItem[] {
  try {
    const raw = localStorage.getItem(STORAGE_HISTORY_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.slice(0, 8) : [];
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
  const [engineMode, setEngineMode] = useState<AnalysisEngineMode>('local');
  const [storeDataOptIn, setStoreDataOptIn] = useState<boolean>(false);
  const [highlightedLine, setHighlightedLine] = useState<number | null>(null);

  const [backendAvailable, setBackendAvailable] = useState<boolean>(true);
  const [deepAvailable, setDeepAvailable] = useState<boolean>(false);
  const [healthModel, setHealthModel] = useState<string>('');

  const [agents, setAgents] = useState<LiveAgentCardState[]>(createInitialAgents);
  const [isAnalyzing, setIsAnalyzing] = useState<boolean>(false);
  const [retryCount, setRetryCount] = useState<number>(0);
  const [maxRetries, setMaxRetries] = useState<number>(2);
  const [retryEvents, setRetryEvents] = useState<
    Array<{ attempt: number; reasons: string[] }>
  >([]);
  const [liveTrace, setLiveTrace] = useState<AgentTraceEntry[]>([]);
  const [focusedTraceAgent, setFocusedTraceAgent] = useState<AgentId | null>(null);

  const [report, setReport] = useState<FullAnalysisReport | null>(null);
  const [activeError, setActiveError] = useState<string | null>(null);
  const [terminalLines, setTerminalLines] = useState<TerminalLine[]>([]);
  const [pendingTerminalFile, setPendingTerminalFile] = useState<PendingTerminalFile | null>(null);
  const [history, setHistory] = useState<AnalysisHistoryItem[]>(loadHistory);
  const [firebaseUser, setFirebaseUser] = useState<User | null>(null);
  const [authReady, setAuthReady] = useState<boolean>(false);
  const [authBusy, setAuthBusy] = useState<boolean>(false);

  // Tarayıcı içi önizleme metrikleri (yalnızca anlık satır/dal sayısı için)
  const previewMetrics = useMemo(
    () => runStaticAnalysis(code, language).metrics,
    [code, language]
  );

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_CODE_KEY, code);
    } catch {
      // Depolama engelliyse sessizce devam et
    }
  }, [code]);

  useEffect(() => {
    fetch('/api/health')
      .then((res) => (res.ok ? res.json() : null))
      .then(
        (
          data: {
            ok?: boolean;
            deepAnalysisAvailable?: boolean;
            model?: string;
          } | null
        ) => {
          if (data?.ok) {
            setBackendAvailable(true);
            const hasDeep = Boolean(data.deepAnalysisAvailable);
            setDeepAvailable(hasDeep);
            setHealthModel(data.model || '');
            if (hasDeep) {
              setEngineMode('hybrid');
            }
          } else {
            setBackendAvailable(false);
            setDeepAvailable(false);
          }
        }
      )
      .catch(() => {
        setBackendAvailable(false);
        setDeepAvailable(false);
      });
  }, []);

  useEffect(() => {
    const unsubscribe = subscribeAuthState((user) => {
      setFirebaseUser(user);
      setAuthReady(true);
      if (user && user.emailVerified) {
        void ensureUserProfile(user).catch((err) => {
          console.error('Kullanıcı profili senkronlanamadı:', err);
        });
      }
    });
    return unsubscribe;
  }, []);

  const handleGoogleSignIn = async () => {
    if (authBusy) return;
    setAuthBusy(true);
    try {
      await signInWithGoogle();
    } catch (err) {
      setActiveError(
        err instanceof Error ? `Oturum açma hatası: ${err.message}` : 'Google oturumu açılamadı.'
      );
    } finally {
      setAuthBusy(false);
    }
  };

  const handleSignOut = async () => {
    if (authBusy) return;
    setAuthBusy(true);
    try {
      await logoutFirebase();
    } finally {
      setAuthBusy(false);
    }
  };

  const handleStreamEvent = (event: StreamEvent) => {
    if (event.type === 'run_started') {
      setMaxRetries(event.maxRetries);
      return;
    }
    if (event.type === 'agent_status') {
      setAgents((prev) =>
        prev.map((a) =>
          a.id === event.agentId
            ? {
                ...a,
                status: event.status,
                attempt: event.attempt,
                summary: event.summary,
                durationMs:
                  event.durationMs !== undefined ? event.durationMs : a.durationMs,
              }
            : a
        )
      );
      return;
    }
    if (event.type === 'agent_trace') {
      setLiveTrace((prev) => [...prev, event.entry]);
      return;
    }
    if (event.type === 'retry_triggered') {
      setRetryCount((prev) => Math.max(prev, event.attempt - 1));
      setRetryEvents((prev) => [
        ...prev,
        { attempt: event.attempt, reasons: event.reasons },
      ]);
      return;
    }
    if (event.type === 'report_ready') {
      const nextReport = event.report;
      setReport(nextReport);
      setRetryCount(nextReport.retryCount);
      setLiveTrace(nextReport.trace);

      const ts = new Date().toLocaleTimeString('tr-TR', { hour12: false });
      const title = code.trim().split('\n')[0]?.slice(0, 48) || 'İsimsiz kod';
      const entry: AnalysisHistoryItem = {
        id: nextReport.runId,
        title,
        language: nextReport.metrics.detectedLanguage,
        verdict: nextReport.verdict,
        issueCount: nextReport.findings.length,
        retryCount: nextReport.retryCount,
        createdAt: ts,
        code,
      };
      setHistory((prev) => {
        const updated = [entry, ...prev.filter((h) => h.code !== code)].slice(0, 8);
        try {
          localStorage.setItem(STORAGE_HISTORY_KEY, JSON.stringify(updated));
        } catch {
          // yoksay
        }
        return updated;
      });
      return;
    }
    if (event.type === 'run_error') {
      setActiveError(event.message);
    }
  };

  const handleRunAnalysis = async () => {
    const trimmed = code.trim();
    if (!trimmed || isAnalyzing) return;

    setIsAnalyzing(true);
    setActiveError(null);
    setHighlightedLine(null);
    setReport(null);
    setLiveTrace([]);
    setRetryEvents([]);
    setRetryCount(0);
    setAgents(createInitialAgents());

    if (!backendAvailable) {
      setActiveError(
        'Backend sunucusuna ulaşılamadı. Seviye 2 çoklu ajan hattı ve izole çalıştırma ortamı sunucu tarafında çalışır; sahte analiz üretilmedi.'
      );
      setIsAnalyzing(false);
      return;
    }

    try {
      const resp = await fetch('/api/analyze/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          code,
          language,
          focus,
          engineMode,
          storeData: engineMode === 'hybrid' ? storeDataOptIn : false,
        }),
      });

      if (!resp.ok || !resp.body) {
        const errPayload = (await resp.json().catch(() => null)) as {
          error?: string;
        } | null;
        throw new Error(
          errPayload?.error || `Sunucu isteği reddetti (HTTP ${resp.status}).`
        );
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder('utf-8');
      let buffer = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const frames = buffer.split('\n\n');
        buffer = frames.pop() ?? '';

        for (const frame of frames) {
          const dataLine = frame
            .split('\n')
            .find((line) => line.startsWith('data:'));
          if (!dataLine) continue;
          const jsonStr = dataLine.slice(5).trim();
          if (!jsonStr) continue;
          try {
            const parsed = JSON.parse(jsonStr) as StreamEvent;
            handleStreamEvent(parsed);
          } catch {
            // Geçersiz SSE çerçevesini atla
          }
        }
      }
    } catch (err) {
      setActiveError(
        err instanceof Error
          ? err.message
          : 'Analiz akışı sırasında bağlantı hatası oluştu.'
      );
    } finally {
      setIsAnalyzing(false);
    }
  };

  const handleSelectSample = (sampleId: string) => {
    const sample = CODE_SAMPLES.find((s) => s.id === sampleId);
    if (!sample) return;
    setCode(sample.code);
    setLanguage(sample.language);
    setReport(null);
    setLiveTrace([]);
    setRetryEvents([]);
    setRetryCount(0);
    setActiveError(null);
    setHighlightedLine(null);
    setAgents(createInitialAgents());
  };

  const handleInspectAgent = (agentId: AgentId) => {
    setFocusedTraceAgent(agentId);
    setActiveTab('trace');
  };

  const handleApplyFixedCode = () => {
    if (!report?.fixedCode) return;
    setCode(report.fixedCode);
    setActiveTab('analyze');
  };

  const applySyncedReport = (syncedReport: FullAnalysisReport, nextCode?: string, nextLang?: string) => {
    if (nextCode !== undefined) setCode(nextCode);
    if (nextLang !== undefined) setLanguage(nextLang);
    setReport(syncedReport);
    setRetryCount(syncedReport.retryCount);
    setLiveTrace(syncedReport.trace);
    setRetryEvents([]);
    setActiveError(null);
    setAgents(
      (['A1', 'A2', 'A3', 'A4', 'A5', 'A6', 'A7'] as AgentId[]).map((id) => {
        const entries = syncedReport.trace.filter((t) => t.agentId === id);
        const latest = entries[entries.length - 1];
        if (!latest) {
          return { id, status: 'pending', attempt: 1, summary: 'Bekliyor.', durationMs: null };
        }
        return {
          id,
          status: latest.status,
          attempt: latest.attempt,
          summary: latest.outputSummary,
          durationMs: latest.durationMs,
        };
      })
    );
  };

  return (
    <div className="app-shell flex min-h-screen flex-col bg-[#F5F6F8] text-[#111827]">
      {/* Üst Çubuk: Tek satır, 3 bölge */}
      <header className="sticky top-0 z-20 border-b border-[#E2E5EA] bg-white/95 backdrop-blur-xs">
        <div className="mx-auto flex h-16 max-w-[1440px] items-center justify-between gap-6 px-4 sm:px-6">
          <a
            href="#top"
            onClick={(e) => {
              e.preventDefault();
              setActiveTab('analyze');
            }}
            className="font-display text-lg font-bold tracking-tight text-[#111827] whitespace-nowrap shrink-0"
          >
            <span className="brand-mark"><SearchCode className="h-5 w-5" /></span>
            <span className="brand-copy">
              <span className="brand-title">AJAN LAB</span>
              <span className="brand-subtitle">MULTI-AGENT CODE STUDIO</span>
            </span>
          </a>

          <nav
            className="hidden md:flex items-center gap-5 text-sm font-medium"
            aria-label="Ana gezinme"
          >
            {NAV_ITEMS.map((item) => {
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => {
                    if (item.id === 'trace') setFocusedTraceAgent(null);
                    setActiveTab(item.id);
                  }}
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

          <div className="flex items-center gap-2.5 shrink-0">
            {authReady && (
              firebaseUser ? (
                <div className="hidden sm:flex items-center gap-2 rounded-lg border border-[#E2E5EA] bg-[#F8FAFC] px-2.5 py-1.5 text-xs text-[#334155]">
                  <span className="max-w-[140px] truncate font-medium">
                    {firebaseUser.displayName || firebaseUser.email}
                  </span>
                  <button
                    type="button"
                    disabled={authBusy}
                    onClick={() => void handleSignOut()}
                    title="Çıkış Yap"
                    className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] font-medium text-[#475569] hover:bg-white hover:text-[#111827] disabled:opacity-50"
                  >
                    <LogOut className="h-3 w-3" />
                    <span>Çıkış</span>
                  </button>
                </div>
              ) : (
                <button
                  type="button"
                  disabled={authBusy}
                  onClick={() => void handleGoogleSignIn()}
                  className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-[#CBD5E1] bg-white px-3 py-2 text-xs font-medium text-[#111827] hover:bg-[#F8FAFC] disabled:opacity-50"
                >
                  <LogIn className="h-3.5 w-3.5 text-[#1D4ED8]" />
                  <span>Giriş Yap</span>
                </button>
              )
            )}

            <button
              type="button"
              disabled={isAnalyzing || !code.trim()}
              onClick={() => void handleRunAnalysis()}
              className="inline-flex items-center gap-2 whitespace-nowrap shrink-0 rounded-lg bg-[#1D4ED8] px-4 py-2 text-xs font-semibold text-white transition-colors hover:bg-[#1E40AF] disabled:opacity-50"
            >
              {isAnalyzing ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <SearchCode className="h-3.5 w-3.5" />
              )}
              <span>{isAnalyzing ? 'Çalışıyor...' : 'Analiz Et'}</span>
            </button>
          </div>
        </div>

        <nav
          className="flex md:hidden items-center gap-1 overflow-x-auto border-t border-[#E2E5EA] px-4 py-1.5"
          aria-label="Mobil gezinme"
        >
          {NAV_ITEMS.map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => {
                if (item.id === 'trace') setFocusedTraceAgent(null);
                setActiveTab(item.id);
              }}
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
        {!backendAvailable && (
          <div className="mb-5 rounded-xl border border-[#FECACA] bg-[#FEF2F2] px-4 py-3 text-xs text-[#991B1B]">
            <strong>Sunucu Bağlantısı Yok:</strong> `/api/health` yanıt vermediği için
            Seviye 2 sunucu tabanlı AST analizi, Gemini derin ajanları ve izole çalıştırma
            ortamı devre dışıdır. Uygulama sahte bağlantı veya sahte analiz sonucu üretmez.
          </div>
        )}

        {activeTab === 'analyze' && (
          <div className="flex flex-col gap-5">
            <section className="lab-intro" aria-labelledby="lab-heading">
              <div className="lab-intro-copy">
                <p className="lab-eyebrow">AUTONOMOUS CODE REVIEW <span>·</span> A1—A7 PIPELINE</p>
                <h1 id="lab-heading">Kodunuzu analiz edin. <span>Güvenle geliştirin.</span></h1>
                <p>Yedi uzman ajan, statik analizden doğrulamaya kadar kodunuzu birlikte inceler.</p>
              </div>
              <div className="lab-intro-stats" aria-label="Sistem özellikleri">
                <span><strong>07</strong> uzman ajan</span>
                <span><strong>AST</strong> tabanlı analiz</span>
                <span><strong>LOCAL</strong> öncelikli</span>
              </div>
            </section>
            <AgentPipelineBar
              agents={agents}
              retryCount={retryCount}
              maxRetries={maxRetries}
              totalDurationMs={report?.totalDurationMs ?? null}
              onInspectAgent={handleInspectAgent}
            />

            <div className="grid grid-cols-1 gap-5 xl:grid-cols-[minmax(0,1.06fr)_minmax(0,0.94fr)] items-start">
              <div className="flex flex-col gap-2.5 min-w-0">
                <CodeEditorPanel
                  code={code}
                  onChangeCode={setCode}
                  language={language}
                  onChangeLanguage={setLanguage}
                  focus={focus}
                  onChangeFocus={setFocus}
                  engineMode={engineMode}
                  onChangeEngineMode={setEngineMode}
                  deepAvailable={backendAvailable && deepAvailable}
                  highlightedLine={highlightedLine}
                  metrics={previewMetrics}
                  onSelectSample={handleSelectSample}
                  onRunAnalysis={() => void handleRunAnalysis()}
                  isAnalyzing={isAnalyzing}
                />

                <div className="flex flex-wrap items-center justify-between gap-2 px-1 text-xs text-[#64748B]">
                  {engineMode === 'hybrid' && deepAvailable ? (
                    <label className="inline-flex items-center gap-2 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={storeDataOptIn}
                        onChange={(e) => setStoreDataOptIn(e.target.checked)}
                        className="h-3.5 w-3.5 accent-[#1D4ED8]"
                      />
                      <span>Model tarafında geçici saklamaya izin ver (varsayılan: kapalı)</span>
                    </label>
                  ) : (
                    <span>
                      Tüm A1–A7 ajanları ve izole testler harici API anahtarı olmadan yerelde çalışır.
                    </span>
                  )}
                  <span className="font-mono">
                    {engineMode === 'local'
                      ? 'Motor: Yerel (API gerekmez)'
                      : deepAvailable
                      ? `Motor: Hibrit · ${healthModel || 'Gemini'}`
                      : 'Motor: Yerel yedek'}
                  </span>
                </div>
              </div>

              <FindingsPanel
                report={report}
                activeError={activeError}
                onJumpToLine={(line) => {
                  setHighlightedLine(line);
                  setActiveTab('analyze');
                }}
                onOpenDiff={() => setActiveTab('diff')}
                onOpenTests={() => setActiveTab('tests')}
                onApplyFixedCode={handleApplyFixedCode}
                codeForAsk={code}
                backendAvailable={backendAvailable}
                engineMode={engineMode}
              />
            </div>

            {history.length > 0 && (
              <section className="rounded-xl border border-[#E2E5EA] bg-white">
                <div className="border-b border-[#E2E5EA] px-5 py-3 text-xs font-semibold text-[#374151]">
                  Son İncelemeler (Yerel Tarayıcı Geçmişi)
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <tbody className="divide-y divide-[#F1F5F9]">
                      {history.map((item) => (
                        <tr key={item.id} className="hover:bg-[#F8FAFC]">
                          <td className="px-5 py-2.5 font-mono text-[#111827] max-w-[340px] truncate">
                            {item.title}
                          </td>
                          <td className="px-3 py-2.5 text-[#64748B]">{item.language}</td>
                          <td className="px-3 py-2.5 text-right font-mono tabular-nums text-[#475569]">
                            {item.issueCount} bulgu · {item.retryCount} deneme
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

        {activeTab === 'builder' && (
          <VoiceBuilderPanel
            backendAvailable={backendAvailable}
            deepAvailable={backendAvailable && deepAvailable}
            defaultEngineMode={engineMode}
            modelName={healthModel}
            onSyncReport={(builtReport, builtCode, builtLang) => {
              applySyncedReport(builtReport, builtCode, builtLang);
            }}
            onOpenPipelineTab={(tab) => setActiveTab(tab)}
            onSendToAuditor={(builtCode, builtLang) => {
              setCode(builtCode);
              setLanguage(builtLang === 'HTML' ? 'HTML' : builtLang);
              setActiveTab('analyze');
            }}
            onSendToTerminal={(builtCode, builtLang, filename) => {
              const safeName = (filename || 'uretilen.txt').replace(/^\/+/, '');
              setPendingTerminalFile({
                path: `projeler/${safeName}`,
                content: builtCode,
                previewHtml: builtLang === 'HTML' ? builtCode : undefined,
              });
              setActiveTab('terminal');
            }}
          />
        )}

        {activeTab === 'tests' && (
          <TestResultsPanel
            a4Tests={report?.a4Tests ?? null}
            execution={report?.execution ?? null}
          />
        )}

        {activeTab === 'diff' && (
          <DiffViewer
            originalCode={code}
            fixedCode={report?.fixedCode ?? ''}
            patchChanges={report?.patchChanges ?? []}
            onApplyFixedCode={handleApplyFixedCode}
          />
        )}

        {activeTab === 'trace' && (
          <TracePanel
            trace={liveTrace}
            retryEvents={retryEvents}
            focusedAgentId={focusedTraceAgent}
          />
        )}

        {activeTab === 'terminal' && (
          <TerminalPanel
            lines={terminalLines}
            originalCode={code}
            fixedCode={report?.fixedCode ?? ''}
            detectedLanguage={previewMetrics.detectedLanguage}
            backendAvailable={backendAvailable}
            deepAvailable={backendAvailable && deepAvailable}
            engineMode={engineMode}
            firebaseUser={firebaseUser}
            authReady={authReady}
            authBusy={authBusy}
            onSignIn={() => void handleGoogleSignIn()}
            onAppendLines={(newLines) =>
              setTerminalLines((prev) => [...prev, ...newLines].slice(-400))
            }
            onClearLines={() => setTerminalLines([])}
            onLoadCodeToEditor={(loadedCode, loadedLang) => {
              setCode(loadedCode);
              setLanguage(loadedLang || 'auto');
              setReport(null);
              setLiveTrace([]);
              setRetryEvents([]);
              setRetryCount(0);
              setActiveError(null);
              setHighlightedLine(null);
              setAgents(createInitialAgents());
              setActiveTab('analyze');
            }}
            onSyncReport={(syncedReport) => {
              applySyncedReport(syncedReport);
            }}
            pendingFileToSync={pendingTerminalFile}
            onConsumedPendingFile={() => setPendingTerminalFile(null)}
          />
        )}

        {activeTab === 'brain' && <SelfBrainPanel />}

        {activeTab === 'architecture' && <ArchitectureExplorer />}
      </main>

      <footer className="border-t border-[#E2E5EA] bg-white">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-3 px-4 py-4 text-xs text-[#64748B] sm:px-6">
          <span>
            Kod Denetim Ajanı · Seviye 2 (A1–A7) · Gerçek AST, izole sunucu çalıştırma ve
            bağımsız denetim hattı.
          </span>
          <span>Veri saklama varsayılan olarak kapalıdır</span>
        </div>
      </footer>
    </div>
  );
}
