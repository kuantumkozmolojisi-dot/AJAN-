import { useEffect, useMemo, useState } from 'react';
import type { User } from 'firebase/auth';
import {
  Brain,
  Code2,
  Loader2,
  LogIn,
  LogOut,
  SearchCode,
  TerminalSquare,
  Wand2,
} from 'lucide-react';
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
  AuditInspectorTab,
  PrimaryWorkspace,
  TerminalLine,
} from './types';
import { runStaticAnalysis } from './engine/staticAnalyzer';
import { CODE_SAMPLES } from './engine/codeSamples';
import { fetchJsonSafe } from './lib/safeFetch';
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

const WORKSPACES: Array<{
  id: PrimaryWorkspace;
  label: string;
  shortLabel: string;
  icon: typeof Brain;
}> = [
  { id: 'brain', label: 'Öğrenme & GPT', shortLabel: 'Öğrenme', icon: Brain },
  { id: 'analyze', label: 'Kod Denetimi', shortLabel: 'Denetim', icon: Code2 },
  { id: 'builder', label: 'Üretim Stüdyosu', shortLabel: 'Stüdyo', icon: Wand2 },
  { id: 'terminal', label: 'Terminal & Dosyalar', shortLabel: 'Terminal', icon: TerminalSquare },
];

const INSPECTOR_TABS: Array<{ id: AuditInspectorTab; label: string }> = [
  { id: 'findings', label: 'Bulgular' },
  { id: 'diff', label: 'Satır Farkı' },
  { id: 'tests', label: 'Testler' },
  { id: 'trace', label: 'Ajan İzi' },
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
  const [workspace, setWorkspace] = useState<PrimaryWorkspace>('brain');
  const [inspectorTab, setInspectorTab] = useState<AuditInspectorTab>('findings');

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

  const navigateLegacyTab = (tab: ActiveTab) => {
    if (tab === 'brain' || tab === 'builder' || tab === 'terminal') {
      setWorkspace(tab);
      return;
    }
    setWorkspace('analyze');
    if (tab === 'analyze') {
      setInspectorTab('findings');
      return;
    }
    setInspectorTab(tab);
  };

  const previewMetrics = useMemo(
    () => runStaticAnalysis(code, language).metrics,
    [code, language]
  );

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_CODE_KEY, code);
    } catch {
      // ignore storage quota errors
    }
  }, [code]);

  const [healthChecking, setHealthChecking] = useState<boolean>(false);

  const checkBackendHealth = async (maxAttempts = 3) => {
    setHealthChecking(true);
    try {
      for (let attempt = 1; attempt <= maxAttempts; attempt++) {
        try {
          const { data } = await fetchJsonSafe<{
            ok?: boolean;
            deepAnalysisAvailable?: boolean;
            model?: string;
          }>('/api/health');
          if (data?.ok) {
            setBackendAvailable(true);
            const hasDeep = Boolean(data.deepAnalysisAvailable);
            setDeepAvailable(hasDeep);
            setHealthModel(data.model || '');
            if (hasDeep) {
              setEngineMode('hybrid');
            }
            return;
          }
        } catch {
          if (attempt < maxAttempts) {
            await new Promise((r) => setTimeout(r, 900 * attempt));
            continue;
          }
        }
      }
      setBackendAvailable(false);
      setDeepAvailable(false);
    } finally {
      setHealthChecking(false);
    }
  };

  useEffect(() => {
    void checkBackendHealth(3);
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
      setInspectorTab('findings');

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
          // ignore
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

    setWorkspace('analyze');
    setInspectorTab('findings');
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
        'Sunucuya ulaşılamadı. A1–A7 çoklu ajan hattı ve izole çalıştırma ortamı sunucu tarafında çalışır; sahte analiz üretilmedi.'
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
        const rawErr = await resp.text().catch(() => '');
        let errMessage = `Sunucu isteği reddetti (HTTP ${resp.status}).`;
        try {
          const parsed = JSON.parse(rawErr) as { error?: string };
          if (parsed?.error) errMessage = parsed.error;
        } catch {
          if (rawErr.trim()) errMessage = `${errMessage} (${rawErr.trim().slice(0, 100)})`;
        }
        throw new Error(errMessage);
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
            // Skip invalid SSE frame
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
    setWorkspace('analyze');
    setInspectorTab('trace');
  };

  const handleApplyFixedCode = () => {
    if (!report?.fixedCode) return;
    setCode(report.fixedCode);
    setWorkspace('analyze');
    setInspectorTab('findings');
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
    <div className="flex min-h-screen flex-col bg-[#F8FAFC] text-[#0F172A]">
      {/* Tek Satır, 3 Bölge Üst Çubuk */}
      <header className="sticky top-0 z-30 border-b border-[#E2E8F0] bg-white/95 backdrop-blur-xs">
        <div className="mx-auto flex h-14 max-w-[1520px] items-center justify-between gap-4 px-4 sm:px-6">
          <a
            href="#top"
            onClick={(e) => {
              e.preventDefault();
              setWorkspace('brain');
            }}
            className="font-display text-base font-bold tracking-tight text-[#0F172A] whitespace-nowrap shrink-0"
          >
            Kod &amp; Zeka Stüdyosu
          </a>

          <nav
            className="hidden md:flex items-center gap-6 text-[13px] font-medium"
            aria-label="Ana çalışma alanları"
          >
            {WORKSPACES.map((item) => {
              const Icon = item.icon;
              const active = workspace === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setWorkspace(item.id)}
                  className={`relative inline-flex items-center gap-1.5 py-4 whitespace-nowrap shrink-0 transition-colors ${
                    active ? 'text-[#2563EB]' : 'text-[#475569] hover:text-[#0F172A]'
                  }`}
                >
                  <Icon className="h-3.5 w-3.5 shrink-0" />
                  <span>{item.label}</span>
                  {active && (
                    <span
                      className="absolute inset-x-0 bottom-0 h-0.5 bg-[#2563EB]"
                      aria-hidden="true"
                    />
                  )}
                </button>
              );
            })}
          </nav>

          <div className="flex items-center gap-2 shrink-0">
            {authReady && (
              firebaseUser ? (
                <div className="hidden sm:flex items-center gap-2 rounded-lg border border-[#E2E8F0] bg-[#F8FAFC] px-2.5 py-1 text-xs text-[#334155]">
                  <span className="max-w-[120px] truncate font-medium">
                    {firebaseUser.displayName || firebaseUser.email}
                  </span>
                  <button
                    type="button"
                    disabled={authBusy}
                    onClick={() => void handleSignOut()}
                    className="inline-flex items-center gap-1 text-[11px] font-medium text-[#475569] hover:text-[#0F172A] disabled:opacity-50"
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
                  className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-[#CBD5E1] bg-white px-2.5 py-1.5 text-xs font-medium text-[#0F172A] hover:bg-[#F8FAFC] disabled:opacity-50"
                >
                  <LogIn className="h-3.5 w-3.5 text-[#2563EB]" />
                  <span className="hidden sm:inline">Giriş Yap</span>
                </button>
              )
            )}

            <button
              type="button"
              disabled={isAnalyzing || !code.trim()}
              onClick={() => void handleRunAnalysis()}
              className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg bg-[#2563EB] px-3 py-1.5 text-xs font-semibold text-white transition-colors hover:bg-[#1D4ED8] disabled:opacity-50"
            >
              {isAnalyzing ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <SearchCode className="h-3.5 w-3.5" />
              )}
              <span>{isAnalyzing ? 'Analiz…' : 'Analiz Et'}</span>
            </button>
          </div>
        </div>

        {/* Mobil Tek Satır Çalışma Alanı Seçici (taşma yok) */}
        <nav
          className="grid grid-cols-4 border-t border-[#E2E8F0] bg-white md:hidden"
          aria-label="Mobil çalışma alanları"
        >
          {WORKSPACES.map((item) => {
            const active = workspace === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setWorkspace(item.id)}
                className={`border-b-2 py-2.5 text-center text-[12px] font-semibold transition-colors ${
                  active
                    ? 'border-[#2563EB] text-[#2563EB]'
                    : 'border-transparent text-[#475569]'
                }`}
              >
                {item.shortLabel}
              </button>
            );
          })}
        </nav>
      </header>

      <main className="mx-auto w-full max-w-[1520px] flex-1 px-4 py-5 sm:px-6">
        {!backendAvailable && (
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#FECACA] bg-[#FEF2F2] px-4 py-3 text-xs text-[#991B1B]">
            <div>
              <strong>Sunucu Bağlantısı Yok:</strong> <code className="font-mono">/api/health</code> yanıt
              vermediği için sunucu tabanlı SQLite sinirsel eğitim ve A1–A7 analiz hatları devre dışıdır.
              Sistem sahte sonuç üretmez.
            </div>
            <button
              type="button"
              disabled={healthChecking}
              onClick={() => void checkBackendHealth(2)}
              className="whitespace-nowrap rounded-lg border border-[#FCA5A5] bg-white px-3 py-1 font-semibold text-[#991B1B] hover:bg-[#FEF2F2] disabled:opacity-50"
            >
              {healthChecking ? 'Bağlanıyor…' : 'Yeniden Bağlan'}
            </button>
          </div>
        )}

        {/* 1. ÖĞRENME & GPT — Birleşik Yeni Nesil Merkez */}
        {workspace === 'brain' && <SelfBrainPanel />}

        {/* 2. KOD DENETİMİ — Tüm A1–A7, Fark, Test, İz ve Mimari Tek Ekranda */}
        {workspace === 'analyze' && (
          <div className="flex flex-col gap-5">
            <AgentPipelineBar
              agents={agents}
              retryCount={retryCount}
              maxRetries={maxRetries}
              totalDurationMs={report?.totalDurationMs ?? null}
              onInspectAgent={handleInspectAgent}
            />

            <div className="grid grid-cols-1 gap-5 xl:grid-cols-[minmax(0,1.02fr)_minmax(0,0.98fr)] items-start">
              <div className="flex min-w-0 flex-col gap-2.5">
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
                    <label className="inline-flex cursor-pointer items-center gap-2">
                      <input
                        type="checkbox"
                        checked={storeDataOptIn}
                        onChange={(e) => setStoreDataOptIn(e.target.checked)}
                        className="h-3.5 w-3.5 accent-[#2563EB]"
                      />
                      <span>Geçici bulut önbelleğine izin ver</span>
                    </label>
                  ) : (
                    <span>A1–A7 denetim hattı harici API anahtarı olmadan yerelde çalışır.</span>
                  )}
                  <span className="font-mono text-[11px]">
                    {engineMode === 'local'
                      ? 'Yerel Motor · API Yok'
                      : deepAvailable
                      ? `Hibrit · ${healthModel || 'Derin'}`
                      : 'Yerel Yedek'}
                  </span>
                </div>
              </div>

              {/* Birleşik Sağ Denetim Müfettişi (Bulgular · Satır Farkı · Testler · İz · Mimari) */}
              <div className="min-w-0 space-y-3">
                <div
                  className="no-scrollbar flex items-center gap-1 overflow-x-auto border-b border-[#E2E8F0] px-1"
                  role="tablist"
                  aria-label="Denetim sekmeleri"
                >
                  {INSPECTOR_TABS.map((t) => {
                    const active = inspectorTab === t.id;
                    return (
                      <button
                        key={t.id}
                        type="button"
                        role="tab"
                        aria-selected={active}
                        onClick={() => {
                          if (t.id === 'trace') setFocusedTraceAgent(null);
                          setInspectorTab(t.id);
                        }}
                        className={`whitespace-nowrap shrink-0 border-b-2 px-3 py-2 text-xs font-semibold transition-colors ${
                          active
                            ? 'border-[#2563EB] text-[#2563EB]'
                            : 'border-transparent text-[#64748B] hover:text-[#0F172A]'
                        }`}
                      >
                        {t.label}
                        {t.id === 'findings' && report ? ` (${report.findings.length})` : ''}
                      </button>
                    );
                  })}
                </div>

                {inspectorTab === 'findings' && (
                  <FindingsPanel
                    report={report}
                    activeError={activeError}
                    onJumpToLine={(line) => {
                      setHighlightedLine(line);
                      setInspectorTab('findings');
                    }}
                    onOpenDiff={() => setInspectorTab('diff')}
                    onOpenTests={() => setInspectorTab('tests')}
                    onApplyFixedCode={handleApplyFixedCode}
                    codeForAsk={code}
                    backendAvailable={backendAvailable}
                    engineMode={engineMode}
                  />
                )}

                {inspectorTab === 'diff' && (
                  <DiffViewer
                    originalCode={code}
                    fixedCode={report?.fixedCode ?? ''}
                    patchChanges={report?.patchChanges ?? []}
                    onApplyFixedCode={handleApplyFixedCode}
                  />
                )}

                {inspectorTab === 'tests' && (
                  <TestResultsPanel
                    a4Tests={report?.a4Tests ?? null}
                    execution={report?.execution ?? null}
                  />
                )}

                {inspectorTab === 'trace' && (
                  <TracePanel
                    trace={liveTrace}
                    retryEvents={retryEvents}
                    focusedAgentId={focusedTraceAgent}
                  />
                )}

                {inspectorTab === 'architecture' && <ArchitectureExplorer />}
              </div>
            </div>

            {history.length > 0 && (
              <section className="rounded-xl border border-[#E2E8F0] bg-white">
                <div className="border-b border-[#E2E8F0] px-5 py-3 text-xs font-semibold text-[#334155]">
                  Son İncelemeler
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <tbody className="divide-y divide-[#F1F5F9]">
                      {history.map((item) => (
                        <tr key={item.id} className="hover:bg-[#F8FAFC]">
                          <td className="max-w-[340px] truncate px-5 py-2.5 font-mono text-[#0F172A]">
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
                              className="whitespace-nowrap shrink-0 font-medium text-[#2563EB] hover:underline"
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

        {/* 3. ÜRETİM STÜDYOSU */}
        {workspace === 'builder' && (
          <VoiceBuilderPanel
            backendAvailable={backendAvailable}
            deepAvailable={backendAvailable && deepAvailable}
            defaultEngineMode={engineMode}
            modelName={healthModel}
            onSyncReport={(builtReport, builtCode, builtLang) => {
              applySyncedReport(builtReport, builtCode, builtLang);
            }}
            onOpenPipelineTab={(tab) => navigateLegacyTab(tab)}
            onSendToAuditor={(builtCode, builtLang) => {
              setCode(builtCode);
              setLanguage(builtLang === 'HTML' ? 'HTML' : builtLang);
              setWorkspace('analyze');
              setInspectorTab('findings');
            }}
            onSendToTerminal={(builtCode, builtLang, filename) => {
              const safeName = (filename || 'uretilen.txt').replace(/^\/+/, '');
              setPendingTerminalFile({
                path: `projeler/${safeName}`,
                content: builtCode,
                previewHtml: builtLang === 'HTML' ? builtCode : undefined,
              });
              setWorkspace('terminal');
            }}
          />
        )}

        {/* 4. TERMİNAL & DOSYALAR */}
        {workspace === 'terminal' && (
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
              setWorkspace('analyze');
              setInspectorTab('findings');
            }}
            onSyncReport={(syncedReport) => {
              applySyncedReport(syncedReport);
            }}
            pendingFileToSync={pendingTerminalFile}
            onConsumedPendingFile={() => setPendingTerminalFile(null)}
          />
        )}
      </main>
    </div>
  );
}
