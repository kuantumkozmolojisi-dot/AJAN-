import { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Code2,
  Columns2,
  Copy,
  Download,
  Eye,
  Loader2,
  Maximize2,
  Mic,
  MicOff,
  Minimize2,
  Monitor,
  Play,
  RefreshCw,
  RotateCcw,
  Send,
  ShieldCheck,
  Smartphone,
  Sparkles,
  Tablet,
  Terminal,
  ThumbsDown,
  ThumbsUp,
} from 'lucide-react';
import { fetchJsonSafe } from '../lib/safeFetch';
import {
  AGENT_METADATA,
  type AgentId,
  type AgentStatus,
  type AnalysisEngineMode,
  type BuildResult,
  type BuildStreamEvent,
  type BuilderTargetLanguage,
  type FullAnalysisReport,
} from '../../shared/contracts';

interface VoiceBuilderPanelProps {
  backendAvailable: boolean;
  deepAvailable: boolean;
  defaultEngineMode: AnalysisEngineMode;
  modelName?: string;
  onSyncReport?: (report: FullAnalysisReport, builtCode: string, builtLang: string) => void;
  onOpenPipelineTab?: (tab: 'tests' | 'diff' | 'trace') => void;
  onSendToAuditor: (code: string, language: string) => void;
  onSendToTerminal?: (code: string, language: string, filename: string) => void;
}

interface SandboxRunPreview {
  running: boolean;
  ok: boolean | null;
  stdout: string;
  stderr: string;
  exitCode: number | null;
  durationMs: number | null;
  runtimeName: string;
  error: string | null;
}

interface PreviewConsoleEntry {
  id: string;
  level: 'log' | 'warn' | 'error';
  text: string;
  at: string;
}

type ViewportWidthMode = 'desktop' | 'tablet' | 'mobile';
type OutputTabMode = 'split' | 'preview' | 'code' | 'plan';
type BuildStageMode = 'idle' | 'intent' | 'design' | 'coding' | 'verify' | 'complete';

const BUILD_STAGES: Array<{ id: Exclude<BuildStageMode, 'idle'>; label: string }> = [
  { id: 'intent', label: 'Niyet' },
  { id: 'design', label: 'Tasarım' },
  { id: 'coding', label: 'Kod Akışı' },
  { id: 'verify', label: 'A1–A7 Doğrulama' },
  { id: 'complete', label: 'Hazır' },
];

function parseSqlPreview(sql: string): Array<{ tableName: string; columns: string[] }> {
  const tables: Array<{ tableName: string; columns: string[] }> = [];
  const regex = /CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?([a-zA-Z0-9_."`]+)\s*\(([\s\S]*?)\)\s*;/gi;
  let match: RegExpExecArray | null;
  while ((match = regex.exec(sql)) !== null) {
    const tableName = match[1].replace(/["`]/g, '');
    const cols = match[2]
      .split(/\r?\n/)
      .map((line) => line.trim().replace(/,$/, ''))
      .filter((line) => line.length > 0 && !/^(CONSTRAINT|PRIMARY\s+KEY|FOREIGN\s+KEY|CHECK|UNIQUE)\b/i.test(line));
    tables.push({ tableName, columns: cols });
  }
  return tables;
}

/**
 * HTML önizleme içinde çalışan console.log / hata çıktılarını yalnızca ana sayfadaki
 * önizleme konsoluna güvenli postMessage ile iletir; kullanıcı kodunu değiştirmez.
 */
function buildInstrumentedPreviewHtml(html: string): string {
  const bridgeScript = `<script>(function(){
  function send(level, args){
    try{
      var text = Array.prototype.map.call(args, function(a){
        if(typeof a === 'string') return a;
        try{ return JSON.stringify(a); }catch(e){ return String(a); }
      }).join(' ');
      window.parent.postMessage({ source: 'kod-preview-console', level: level, text: text }, '*');
    }catch(e){}
  }
  var origLog = console.log, origWarn = console.warn, origErr = console.error;
  console.log = function(){ send('log', arguments); return origLog.apply(console, arguments); };
  console.warn = function(){ send('warn', arguments); return origWarn.apply(console, arguments); };
  console.error = function(){ send('error', arguments); return origErr.apply(console, arguments); };
  window.addEventListener('error', function(ev){
    send('error', [ev.message + (ev.lineno ? ' (satır ' + ev.lineno + ')' : '')]);
  });
})();</script>`;
  if (/<head[^>]*>/i.test(html)) {
    return html.replace(/<head([^>]*)>/i, `<head$1>${bridgeScript}`);
  }
  if (/<body[^>]*>/i.test(html)) {
    return html.replace(/<body([^>]*)>/i, `<body$1>${bridgeScript}`);
  }
  return `${bridgeScript}${html}`;
}

interface SpeechRecognitionAlternativeLike {
  transcript: string;
}
interface SpeechRecognitionResultLike {
  isFinal: boolean;
  0: SpeechRecognitionAlternativeLike;
}
interface SpeechRecognitionEventLike {
  resultIndex: number;
  results: ArrayLike<SpeechRecognitionResultLike>;
}
interface SpeechRecognitionLike {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  onresult: ((ev: SpeechRecognitionEventLike) => void) | null;
  onerror: ((ev: { error?: string }) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
}

type WindowWithSpeech = Window & {
  SpeechRecognition?: new () => SpeechRecognitionLike;
  webkitSpeechRecognition?: new () => SpeechRecognitionLike;
};

interface BuildHistoryItem {
  id: string;
  prompt: string;
  language: string;
  isModification: boolean;
  summary: string;
  timestamp: string;
}

const QUICK_PROMPTS: Array<{ label: string; prompt: string }> = [
  {
    label: 'Algoritma Görselleştirici (A*)',
    prompt: 'İnteraktif A* ve Dijkstra yol bulma algoritma görselleştiricisi yap; ızgarada engel çizilebilsin, adım adım hız ayarı ve performans metrikleri olsun.',
  },
  {
    label: 'Finans & Portföy Analiz Paneli',
    prompt: 'Kişisel yatırım portföyü analiz paneli yap; varlık ekle/sil, dağılım grafiği, getiri simülasyonu, risk skoru ve CSV dışa aktarma olsun.',
  },
  {
    label: '3B Fizik Simülasyonu',
    prompt: '3D fizik simülasyonu yap; yerçekimi, esnek çarpışma, yörünge modu ve fareyle kamera döndürme olsun.',
  },
  {
    label: 'Dalga & Sinyal Laboratuvarı',
    prompt: 'Fourier / sinüs dalga girişim ve spektrum laboratuvarı yap; frekans, genlik, faz kaydırıcıları ve anlık SVG/Canvas osiloskop grafiği olsun.',
  },
  {
    label: 'E-Ticaret Vitrini & Sepet',
    prompt: 'Kahve dükkanı e-ticaret vitrini yap; kategori filtresi, sepete ekle ve %20 KDV hesaplama olsun.',
  },
  {
    label: 'Çizim Tahtası (Canvas)',
    prompt: 'Fırça rengi, kalınlık ayarı, şekil çizimi ve PNG indirme özellikli çizim tahtası yap.',
  },
  {
    label: 'Piyano & Ses Sentezleyici',
    prompt: 'Web Audio ile klavyeden çalınabilen piyano ve BPM metronom uygulaması yap.',
  },
  {
    label: 'Kanban Proje Panosu',
    prompt: 'Koyu temalı 3 sütunlu Kanban görev panosu yap, arama, öncelik filtresi ve JSON indirme olsun.',
  },
  {
    label: 'Hafıza Kart Oyunu',
    prompt: 'Hamle ve süre sayaçlı 4x4 hafıza kart eşleştirme oyunu yap.',
  },
  {
    label: 'Veri & SQL Şema Tasarımı',
    prompt: 'SQL ile müşteri, ürün ve sipariş tablolarını Foreign Key, indeks ve gelişmiş JOIN raporlarıyla oluştur.',
  },
  {
    label: 'Güvenli Parola / Auth (JS)',
    prompt: 'Node.js ile scrypt ve rastgele tuz kullanarak parola hash ve token üretme modülü yaz.',
  },
  {
    label: 'Algoritma Paketi (Python)',
    prompt: 'Python ile ikili arama, merge sort ve asal sayı üretici algoritmaları yaz.',
  },
];

const FOLLOWUP_SUGGESTIONS = [
  'Koyu tema yap',
  'Açık tema yap',
  'Buna arama kutusu ekle',
  'CSV indirme ekle',
  'JSON indirme ekle',
  'KDV oranını %10 yap',
  "TypeScript'e çevir",
  "Python'a çevir",
];

function getSpeechCtor(): (new () => SpeechRecognitionLike) | null {
  if (typeof window === 'undefined') return null;
  const w = window as WindowWithSpeech;
  return w.SpeechRecognition || w.webkitSpeechRecognition || null;
}

export function VoiceBuilderPanel({
  backendAvailable,
  deepAvailable,
  defaultEngineMode,
  modelName,
  onSyncReport,
  onOpenPipelineTab,
  onSendToAuditor,
  onSendToTerminal,
}: VoiceBuilderPanelProps) {
  const [prompt, setPrompt] = useState('');
  const [interimText, setInterimText] = useState('');
  const [targetLanguage, setTargetLanguage] = useState<BuilderTargetLanguage>('auto');
  const [engineMode, setEngineMode] = useState<AnalysisEngineMode>(defaultEngineMode);
  const userPickedEngineRef = useRef(false);
  const [speechLang, setSpeechLang] = useState<'tr-TR' | 'en-US'>('tr-TR');
  const [isListening, setIsListening] = useState(false);
  const [micError, setMicError] = useState<string | null>(null);
  const [speechSupported, setSpeechSupported] = useState<boolean>(true);

  const [isBuilding, setIsBuilding] = useState(false);
  const [isReverifying, setIsReverifying] = useState(false);
  const [buildError, setBuildError] = useState<string | null>(null);
  const [result, setResult] = useState<BuildResult | null>(null);
  const [editedCode, setEditedCode] = useState<string>('');
  const [iterateOnExisting, setIterateOnExisting] = useState(true);
  const [outputTab, setOutputTab] = useState<OutputTabMode>('split');
  const [viewportMode, setViewportMode] = useState<ViewportWidthMode>('desktop');
  const [copied, setCopied] = useState(false);
  const [history, setHistory] = useState<BuildHistoryItem[]>([]);
  const [previewKey, setPreviewKey] = useState<number>(0);
  const [liveHtmlDoc, setLiveHtmlDoc] = useState<string>('');
  const [fullscreenPreview, setFullscreenPreview] = useState<boolean>(false);
  const [consoleLogs, setConsoleLogs] = useState<PreviewConsoleEntry[]>([]);
  const [autoSyncPreview, setAutoSyncPreview] = useState<boolean>(true);
  const [buildStage, setBuildStage] = useState<BuildStageMode>('idle');
  const [buildStageDetail, setBuildStageDetail] = useState<string>('');
  const [streamProgress, setStreamProgress] = useState<number>(0);
  const [streamChars, setStreamChars] = useState<number>(0);
  const [liveAgents, setLiveAgents] = useState<
    Partial<Record<AgentId, { status: AgentStatus; summary: string; durationMs?: number }>>
  >({});
  const [agentThoughts, setAgentThoughts] = useState<
    Array<{ id: string; agentLabel: string; phase: 'architect' | 'coder' | 'repair'; text: string }>
  >([]);
  const [activeModelLabel, setActiveModelLabel] = useState<string>('');
  const [repairNotice, setRepairNotice] = useState<string | null>(null);
  const [brainFeedbackMsg, setBrainFeedbackMsg] = useState<string | null>(null);
  const [brainFeedbackBusy, setBrainFeedbackBusy] = useState<boolean>(false);
  const [brainFeedbackGiven, setBrainFeedbackGiven] = useState<'up' | 'down' | null>(null);
  const lastPromptRef = useRef<string>('');
  const [sandboxRun, setSandboxRun] = useState<SandboxRunPreview>({
    running: false,
    ok: null,
    stdout: '',
    stderr: '',
    exitCode: null,
    durationMs: null,
    runtimeName: '',
    error: null,
  });

  const recognitionRef = useRef<SpeechRecognitionLike | null>(null);
  const iframeRef = useRef<HTMLIFrameElement | null>(null);
  const codeEditorRef = useRef<HTMLTextAreaElement | null>(null);
  const streamAbortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    if (!userPickedEngineRef.current) {
      setEngineMode(defaultEngineMode);
    }
  }, [defaultEngineMode]);

  useEffect(() => {
    setSpeechSupported(Boolean(getSpeechCtor()));
    return () => {
      try {
        recognitionRef.current?.stop();
      } catch {
        // konuşma oturumu temizlenirken sessizce kapat
      }
      streamAbortRef.current?.abort();
    };
  }, []);

  useEffect(() => {
    if (!autoSyncPreview || isBuilding || result?.language !== 'HTML') return;
    if (!editedCode.trim() || editedCode === liveHtmlDoc) return;
    const timer = window.setTimeout(() => {
      setLiveHtmlDoc(editedCode);
      setPreviewKey((k) => k + 1);
    }, 450);
    return () => window.clearTimeout(timer);
  }, [autoSyncPreview, isBuilding, result?.language, editedCode, liveHtmlDoc]);

  useEffect(() => {
    const onMessage = (ev: MessageEvent) => {
      if (!iframeRef.current || ev.source !== iframeRef.current.contentWindow) return;
      const payload = ev.data as { source?: string; level?: 'log' | 'warn' | 'error'; text?: string } | null;
      if (!payload || payload.source !== 'kod-preview-console' || typeof payload.text !== 'string') return;
      const entry: PreviewConsoleEntry = {
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
        level: payload.level === 'error' || payload.level === 'warn' ? payload.level : 'log',
        text: payload.text.slice(0, 600),
        at: new Date().toLocaleTimeString('tr-TR', { hour12: false }),
      };
      setConsoleLogs((prev) => [...prev.slice(-39), entry]);
    };
    window.addEventListener('message', onMessage);
    return () => window.removeEventListener('message', onMessage);
  }, []);

  const instrumentedPreviewSrc = useMemo(
    () => (liveHtmlDoc ? buildInstrumentedPreviewHtml(liveHtmlDoc) : ''),
    [liveHtmlDoc]
  );

  const toggleListening = () => {
    setMicError(null);
    if (isListening) {
      try {
        recognitionRef.current?.stop();
      } catch {
        // dinlemeyi durdur
      }
      setIsListening(false);
      setInterimText('');
      return;
    }

    const Ctor = getSpeechCtor();
    if (!Ctor) {
      setSpeechSupported(false);
      setMicError('Tarayıcınız sesli dikte (Web Speech API) desteklemiyor. Komutunuzu yazarak da kullanabilirsiniz.');
      return;
    }

    try {
      const rec = new Ctor();
      rec.lang = speechLang;
      rec.continuous = true;
      rec.interimResults = true;

      rec.onresult = (event) => {
        let finalChunk = '';
        let interimChunk = '';
        for (let i = event.resultIndex; i < event.results.length; i++) {
          const res = event.results[i];
          const text = res[0]?.transcript || '';
          if (res.isFinal) finalChunk += text;
          else interimChunk += text;
        }
        if (finalChunk.trim()) {
          setPrompt((prev) => {
            const sep = prev.trim() ? ' ' : '';
            return `${prev.trim()}${sep}${finalChunk.trim()}`;
          });
        }
        setInterimText(interimChunk);
      };

      rec.onerror = (ev) => {
        const code = ev.error || '';
        if (code === 'not-allowed' || code === 'service-not-allowed') {
          setMicError('Mikrofon izni reddedildi. Tarayıcı izinlerinden mikrofonu etkinleştirin veya yazılı girin.');
        } else if (code === 'no-speech') {
          setMicError('Ses algılanamadı; mikrofonu kontrol edip tekrar deneyin.');
        } else if (code !== 'aborted') {
          setMicError(`Ses tanıma hatası: ${code || 'bilinmiyor'}`);
        }
        setIsListening(false);
        setInterimText('');
      };

      rec.onend = () => {
        setIsListening(false);
        setInterimText('');
      };

      recognitionRef.current = rec;
      rec.start();
      setIsListening(true);
    } catch {
      setMicError('Mikrofon başlatılamadı. Lütfen tekrar deneyin veya yazılı komut girin.');
      setIsListening(false);
    }
  };

  const executeBuiltCodePreview = async (codeToRun: string, lang: 'JavaScript' | 'TypeScript' | 'Python') => {
    setSandboxRun({
      running: true,
      ok: null,
      stdout: '',
      stderr: '',
      exitCode: null,
      durationMs: null,
      runtimeName: lang,
      error: null,
    });
    try {
      const { data } = await fetchJsonSafe<{
        ok?: boolean;
        stdout?: string;
        stderr?: string;
        exitCode?: number | null;
        durationMs?: number;
        runtimeName?: string;
        error?: string;
      }>('/api/execute', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ code: codeToRun, language: lang, timeoutMs: 3000 }),
      });
      setSandboxRun({
        running: false,
        ok: Boolean(data.ok),
        stdout: data.stdout || '',
        stderr: data.stderr || '',
        exitCode: data.exitCode ?? (data.ok ? 0 : 1),
        durationMs: data.durationMs ?? null,
        runtimeName: data.runtimeName || lang,
        error: null,
      });
    } catch (err) {
      setSandboxRun({
        running: false,
        ok: false,
        stdout: '',
        stderr: '',
        exitCode: 1,
        durationMs: null,
        runtimeName: lang,
        error: err instanceof Error ? err.message : 'Çalıştırma hatası.',
      });
    }
  };

  const handleBuild = async (overridePrompt?: string) => {
    const textToBuild = (overridePrompt ?? prompt).trim();
    if (!textToBuild || isBuilding) return;

    if (isListening) {
      try {
        recognitionRef.current?.stop();
      } catch {
        // dinlemeyi sonlandır
      }
      setIsListening(false);
      setInterimText('');
    }

    if (!backendAvailable) {
      setBuildError('Sunucu bağlantısı yok. İnşa motoru ve doğrulama hattı sunucu tarafında çalışır.');
      return;
    }

    streamAbortRef.current?.abort();
    const controller = new AbortController();
    streamAbortRef.current = controller;

    const currentCode = editedCode || result?.code;
    const shouldModify = Boolean(result && iterateOnExisting);
    const existingLang = result?.language;

    setIsBuilding(true);
    setBuildError(null);
    setConsoleLogs([]);
    setBuildStage('intent');
    setBuildStageDetail('İstek çözümleniyor...');
    setStreamProgress(2);
    setStreamChars(0);
    setLiveAgents({});
    setAgentThoughts([]);
    setRepairNotice(null);
    setBrainFeedbackMsg(null);
    setBrainFeedbackGiven(null);
    lastPromptRef.current = prompt.trim();
    setActiveModelLabel('');
    setLiveHtmlDoc('');
    setEditedCode('');
    setResult(null);
    setSandboxRun({
      running: false,
      ok: null,
      stdout: '',
      stderr: '',
      exitCode: null,
      durationMs: null,
      runtimeName: '',
      error: null,
    });
    if (outputTab === 'plan') {
      setOutputTab('split');
    }

    try {
      const resp = await fetch('/api/build/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: controller.signal,
        body: JSON.stringify({
          prompt: textToBuild,
          targetLanguage,
          engineMode,
          existingCode: shouldModify ? currentCode : undefined,
          existingLanguage: shouldModify ? existingLang : undefined,
          verifyWithPipeline: true,
        }),
      });

      if (!resp.ok || !resp.body) {
        let errMessage = `Kod akışı başlatılamadı (HTTP ${resp.status}).`;
        const rawErr = await resp.text().catch(() => '');
        try {
          const errJson = JSON.parse(rawErr) as { error?: string };
          if (errJson.error) errMessage = errJson.error;
        } catch {
          if (rawErr.trim()) errMessage = `${errMessage} (${rawErr.trim().slice(0, 100)})`;
        }
        throw new Error(errMessage);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      let lastCode = '';
      let lastHtmlShown = '';

      const processEvent = (ev: BuildStreamEvent) => {
        if (ev.type === 'build_started') {
          setBuildStage('intent');
          setStreamProgress(3);
          if (ev.modelName) setActiveModelLabel(ev.modelName);
          return;
        }
        if (ev.type === 'agent_thought') {
          setAgentThoughts((prev) => {
            const last = prev[prev.length - 1];
            if (last && last.phase === ev.phase && last.agentLabel === ev.agentLabel && ev.phase === 'coder') {
              const merged = [...prev];
              merged[merged.length - 1] = {
                ...last,
                text: (last.text + ev.text).slice(-1400),
              };
              return merged;
            }
            return [
              ...prev.slice(-7),
              {
                id: `${Date.now()}-${prev.length}`,
                agentLabel: ev.agentLabel,
                phase: ev.phase,
                text: ev.text,
              },
            ];
          });
          return;
        }
        if (ev.type === 'build_stage') {
          setBuildStage(ev.stage);
          setBuildStageDetail(ev.detail);
          setStreamProgress((prev) => {
            if (ev.stage === 'intent') return Math.max(prev, 6);
            if (ev.stage === 'design') return Math.max(prev, 14);
            if (ev.stage === 'verify') return Math.max(prev, 92);
            if (ev.stage === 'complete') return 100;
            return prev;
          });
          return;
        }
        if (ev.type === 'plan_ready') {
          setResult({
            buildId: 'streaming',
            createdAt: new Date().toISOString(),
            durationMs: 0,
            engineUsed: engineMode === 'hybrid' && deepAvailable ? 'hybrid' : 'local',
            fallbackNotice: null,
            filename: ev.filename,
            language: ev.language,
            code: '',
            previewable: ev.previewable,
            plan: ev.plan,
            usageHint: '',
            limitations: [],
            verificationReport: null,
          });
          setOutputTab('split');
          setStreamProgress((prev) => Math.max(prev, 18));
          return;
        }
        if (ev.type === 'code_chunk') {
          lastCode += ev.chunk;
          setEditedCode(lastCode);
          setStreamChars(ev.totalChars);
          setStreamProgress(Math.max(18, Math.min(90, Math.round(18 + ev.progress * 0.72))));
          window.requestAnimationFrame(() => {
            const el = codeEditorRef.current;
            if (el) el.scrollTop = el.scrollHeight;
          });
          return;
        }
        if (ev.type === 'code_ready') {
          lastCode = ev.code;
          setEditedCode(ev.code);
          setStreamChars(ev.code.length);
          setStreamProgress(90);
          setResult((prev) => (prev ? { ...prev, code: ev.code } : prev));
          if (ev.language === 'HTML') {
            lastHtmlShown = ev.code;
            setLiveHtmlDoc(ev.code);
            setPreviewKey((k) => k + 1);
          } else if (
            ev.language === 'JavaScript' ||
            ev.language === 'TypeScript' ||
            ev.language === 'Python'
          ) {
            void executeBuiltCodePreview(ev.code, ev.language);
          }
          return;
        }
        if (ev.type === 'code_repaired') {
          lastCode = ev.code;
          setEditedCode(ev.code);
          setStreamChars(ev.code.length);
          setRepairNotice(ev.reason);
          setResult((prev) => (prev ? { ...prev, code: ev.code } : prev));
          if (ev.language === 'HTML') {
            lastHtmlShown = ev.code;
            setLiveHtmlDoc(ev.code);
            setPreviewKey((k) => k + 1);
          } else if (
            ev.language === 'JavaScript' ||
            ev.language === 'TypeScript' ||
            ev.language === 'Python'
          ) {
            void executeBuiltCodePreview(ev.code, ev.language);
          }
          return;
        }
        if (ev.type === 'agent_status') {
          setLiveAgents((prev) => ({
            ...prev,
            [ev.agentId]: {
              status: ev.status,
              summary: ev.summary,
              durationMs: ev.durationMs,
            },
          }));
          return;
        }
        if (ev.type === 'build_complete') {
          const data = ev.result;
          setResult(data);
          setEditedCode(data.code);
          setStreamChars(data.code.length);
          setStreamProgress(100);
          setBuildStage('complete');
          setBuildStageDetail('Kod doğrulandı ve canlı önizlemeye alındı.');
          if (data.language === 'HTML' && data.code !== lastHtmlShown) {
            lastHtmlShown = data.code;
            setLiveHtmlDoc(data.code);
            setPreviewKey((k) => k + 1);
          }
          if (data.verificationReport) {
            onSyncReport?.(data.verificationReport, data.code, data.language);
          }
          setHistory((prev) => [
            {
              id: data.buildId,
              prompt: textToBuild,
              language: data.language,
              isModification: data.plan.isModification,
              summary: data.plan.summary,
              timestamp: new Date().toLocaleTimeString('tr-TR', { hour12: false }),
            },
            ...prev.slice(0, 11),
          ]);
          if (!overridePrompt) setPrompt('');
          return;
        }
        if (ev.type === 'build_error') {
          throw new Error(ev.message || 'İnşa sırasında bir hata oluştu.');
        }
      };

      const consumeBuffer = (flushAll: boolean) => {
        const normalized = buffer.replace(/\r\n/g, '\n');
        const frames = normalized.split('\n\n');
        buffer = flushAll ? '' : frames.pop() ?? '';
        for (const frame of frames) {
          const dataLine = frame
            .split('\n')
            .filter((line) => line.startsWith('data:'))
            .map((line) => line.slice(5).trim())
            .join('');
          if (!dataLine) continue;
          const parsed = JSON.parse(dataLine) as BuildStreamEvent;
          processEvent(parsed);
        }
      };

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        consumeBuffer(false);
      }
      buffer += decoder.decode();
      if (buffer.trim()) {
        consumeBuffer(true);
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        return;
      }
      setBuildError(err instanceof Error ? err.message : 'Sunucuyla iletişim kurulamadı.');
      setBuildStage('idle');
    } finally {
      if (streamAbortRef.current === controller) {
        streamAbortRef.current = null;
      }
      setIsBuilding(false);
    }
  };

  const handleRunEditedCode = () => {
    if (!result) return;
    if (result.language === 'HTML') {
      setConsoleLogs([]);
      setLiveHtmlDoc(editedCode);
      setPreviewKey((k) => k + 1);
      if (outputTab === 'code') setOutputTab('split');
      return;
    }
    if (
      result.language === 'JavaScript' ||
      result.language === 'TypeScript' ||
      result.language === 'Python'
    ) {
      void executeBuiltCodePreview(editedCode, result.language);
      if (outputTab === 'code') setOutputTab('split');
    }
  };

  const handleReverifyEdited = async () => {
    if (!result || isReverifying || !editedCode.trim()) return;
    setIsReverifying(true);
    setBuildError(null);
    try {
      const { data: report } = await fetchJsonSafe<FullAnalysisReport & { error?: string }>('/api/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          code: editedCode,
          language: result.language,
          focus: 'all',
          engineMode,
        }),
      });
      setResult((prev) => (prev ? { ...prev, code: editedCode, verificationReport: report } : prev));
      onSyncReport?.(report, editedCode, result.language);
      handleRunEditedCode();
    } catch (err) {
      setBuildError(err instanceof Error ? err.message : 'Yeniden doğrulama başarısız oldu.');
    } finally {
      setIsReverifying(false);
    }
  };

  const handleCopy = async () => {
    const activeCode = editedCode || result?.code;
    if (!activeCode) return;
    try {
      await navigator.clipboard.writeText(activeCode);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  const handleDownload = () => {
    const activeCode = editedCode || result?.code;
    if (!activeCode || !result) return;
    const blob = new Blob([activeCode], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = result.filename || 'uygulama.txt';
    a.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const handleResetSession = () => {
    streamAbortRef.current?.abort();
    streamAbortRef.current = null;
    setIsBuilding(false);
    setResult(null);
    setEditedCode('');
    setLiveHtmlDoc('');
    setConsoleLogs([]);
    setBuildError(null);
    setBuildStage('idle');
    setBuildStageDetail('');
    setStreamProgress(0);
    setStreamChars(0);
    setLiveAgents({});
    setAgentThoughts([]);
    setActiveModelLabel('');
    setRepairNotice(null);
    setPrompt('');
    setOutputTab('split');
  };

  const vr = result?.verificationReport ?? null;
  const auditApproved = vr?.auditorReview?.approved ?? null;
  const activeCode = editedCode || result?.code || '';
  const lineCount = activeCode ? activeCode.split('\n').length : 0;
  const hasUnsyncedEdits = Boolean(result && editedCode !== result.code);

  const previewFrameWidthClass =
    viewportMode === 'mobile'
      ? 'w-[390px] max-w-full mx-auto border-x border-[#CBD5E1]'
      : viewportMode === 'tablet'
      ? 'w-[768px] max-w-full mx-auto border-x border-[#CBD5E1]'
      : 'w-full';

  const renderPreviewPane = () => {
    if (!result) return null;
    if (result.language === 'HTML') {
      return (
        <div
          className={
            fullscreenPreview
              ? 'fixed inset-0 z-50 flex flex-col bg-white'
              : 'flex flex-col bg-[#F1F5F9] min-w-0'
          }
        >
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#E2E5EA] bg-[#F8FAFC] px-3 py-2 text-xs text-[#475569]">
            <div className="flex items-center gap-2 min-w-0">
              <ShieldCheck className="h-3.5 w-3.5 shrink-0 text-[#15803D]" />
              <span className="truncate font-medium">Canlı Önizleme ({result.filename})</span>
            </div>
            <div className="flex items-center gap-1.5 shrink-0">
              <div className="hidden sm:inline-flex items-center rounded-md border border-[#CBD5E1] bg-white p-0.5">
                <button
                  type="button"
                  title="Masaüstü görünümü"
                  onClick={() => setViewportMode('desktop')}
                  className={`rounded p-1 ${
                    viewportMode === 'desktop' ? 'bg-[#EFF6FF] text-[#1D4ED8]' : 'text-[#64748B]'
                  }`}
                >
                  <Monitor className="h-3.5 w-3.5" />
                </button>
                <button
                  type="button"
                  title="Tablet görünümü"
                  onClick={() => setViewportMode('tablet')}
                  className={`rounded p-1 ${
                    viewportMode === 'tablet' ? 'bg-[#EFF6FF] text-[#1D4ED8]' : 'text-[#64748B]'
                  }`}
                >
                  <Tablet className="h-3.5 w-3.5" />
                </button>
                <button
                  type="button"
                  title="Mobil görünümü"
                  onClick={() => setViewportMode('mobile')}
                  className={`rounded p-1 ${
                    viewportMode === 'mobile' ? 'bg-[#EFF6FF] text-[#1D4ED8]' : 'text-[#64748B]'
                  }`}
                >
                  <Smartphone className="h-3.5 w-3.5" />
                </button>
              </div>
              <button
                type="button"
                onClick={() => {
                  setConsoleLogs([]);
                  setLiveHtmlDoc(editedCode || result.code);
                  setPreviewKey((k) => k + 1);
                }}
                className="inline-flex items-center gap-1 whitespace-nowrap shrink-0 rounded border border-[#CBD5E1] bg-white px-2 py-1 text-[11px] font-medium text-[#374151] hover:bg-[#F1F5F9]"
              >
                <RefreshCw className="h-3 w-3" />
                <span>Yenile</span>
              </button>
              <button
                type="button"
                onClick={() => setFullscreenPreview((v) => !v)}
                className="inline-flex items-center gap-1 whitespace-nowrap shrink-0 rounded border border-[#CBD5E1] bg-white px-2 py-1 text-[11px] font-medium text-[#374151] hover:bg-[#F1F5F9]"
              >
                {fullscreenPreview ? (
                  <Minimize2 className="h-3 w-3" />
                ) : (
                  <Maximize2 className="h-3 w-3" />
                )}
                <span>{fullscreenPreview ? 'Küçült' : 'Tam Ekran'}</span>
              </button>
            </div>
          </div>

          <div className={fullscreenPreview ? 'flex-1 overflow-auto bg-[#E2E8F0]' : 'overflow-auto bg-[#E2E8F0]'}>
            {!liveHtmlDoc ? (
              <div className="h-[560px] flex flex-col items-center justify-center bg-[#F8FAFC] px-6 text-center">
                <Loader2 className="h-6 w-6 animate-spin text-[#1D4ED8] mb-3" />
                <p className="text-sm font-semibold text-[#111827]">
                  Kod canlı akışla yazılıyor ({streamChars.toLocaleString('tr-TR')} karakter)
                </p>
                <p className="mt-1 text-xs text-[#64748B] max-w-sm">
                  Akış tamamlandığı anda etkileşimli önizleme burada otomatik olarak çalışacak.
                </p>
                <div className="mt-4 w-56 h-1 bg-[#E2E8F0] overflow-hidden rounded-full">
                  <div
                    className="h-full bg-[#1D4ED8] transition-all duration-150"
                    style={{ width: `${streamProgress}%` }}
                  />
                </div>
              </div>
            ) : (
              <iframe
                ref={iframeRef}
                key={previewKey}
                title={result.plan.title}
                sandbox="allow-scripts"
                srcDoc={instrumentedPreviewSrc}
                className={`${previewFrameWidthClass} block bg-white border-0 ${
                  fullscreenPreview ? 'h-full min-h-[calc(100vh-44px)]' : 'h-[560px]'
                }`}
              />
            )}
          </div>

          {consoleLogs.length > 0 && !fullscreenPreview && (
            <div className="border-t border-[#CBD5E1] bg-[#0F172A] px-3 py-2 text-[11px] font-mono text-[#E2E8F0]">
              <div className="flex items-center justify-between text-[#94A3B8] mb-1">
                <span>Önizleme Konsolu ({consoleLogs.length})</span>
                <button
                  type="button"
                  onClick={() => setConsoleLogs([])}
                  className="text-[#94A3B8] hover:text-white"
                >
                  Temizle
                </button>
              </div>
              <div className="max-h-24 overflow-y-auto space-y-0.5">
                {consoleLogs.map((entry) => (
                  <div
                    key={entry.id}
                    className={
                      entry.level === 'error'
                        ? 'text-[#FCA5A5]'
                        : entry.level === 'warn'
                        ? 'text-[#FDE68A]'
                        : 'text-[#86EFAC]'
                    }
                  >
                    [{entry.at}] {entry.text}
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      );
    }

    if (result.language === 'SQL') {
      const parsedTables = parseSqlPreview(activeCode);
      return (
        <div className="p-5 space-y-4 bg-[#F8FAFC] min-h-[460px]">
          <div className="flex items-center justify-between border-b border-[#E2E5EA] pb-2 text-xs">
            <span className="font-semibold text-[#111827]">SQL Şema &amp; Tablo Önizlemesi</span>
            <span className="font-mono text-[#64748B]">{result.filename}</span>
          </div>
          {parsedTables.length > 0 ? (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              {parsedTables.map((tbl) => (
                <div key={tbl.tableName} className="rounded-lg border border-[#E2E5EA] bg-white p-3.5 text-xs">
                  <div className="font-mono font-semibold text-[#1D4ED8] mb-2">
                    Tablo: {tbl.tableName}
                  </div>
                  <ul className="space-y-1 font-mono text-[11px] text-[#334155]">
                    {tbl.columns.map((c, idx) => (
                      <li key={idx} className="border-b border-[#F1F5F9] pb-1 last:border-b-0">
                        {c}
                      </li>
                    ))}
                  </ul>
                </div>
              ))}
            </div>
          ) : (
            <p className="text-xs text-[#475569]">Tablo tanımı algılanmadı; tam SQL sorgusu Kod alanında görüntülenebilir.</p>
          )}
        </div>
      );
    }

    return (
      <div className="bg-[#0F172A] text-[#E2E8F0] min-h-[480px] flex flex-col">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#1E293B] px-4 py-2.5 text-xs">
          <div className="flex items-center gap-2 font-mono">
            <Terminal className="h-3.5 w-3.5 text-[#38BDF8]" />
            <span>İzole Sandbox Canlı Çalıştırma ({result.language})</span>
          </div>
          <button
            type="button"
            disabled={sandboxRun.running}
            onClick={() =>
              void executeBuiltCodePreview(
                activeCode,
                result.language as 'JavaScript' | 'TypeScript' | 'Python'
              )
            }
            className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded bg-[#1D4ED8] px-3 py-1 text-xs font-semibold text-white hover:bg-[#1E40AF] disabled:opacity-50"
          >
            {sandboxRun.running ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Play className="h-3.5 w-3.5" />
            )}
            <span>{sandboxRun.running ? 'Çalıştırılıyor...' : 'Kodu Çalıştır'}</span>
          </button>
        </div>

        <div className="p-4 space-y-3 text-xs font-mono flex-1">
          <div className="flex flex-wrap items-center gap-3 text-[11px] text-[#94A3B8] tabular-nums">
            <span>Ortam: {sandboxRun.runtimeName || result.language}</span>
            {sandboxRun.exitCode !== null && <span>Çıkış kodu: {sandboxRun.exitCode}</span>}
            {sandboxRun.durationMs !== null && <span>Süre: {sandboxRun.durationMs} ms</span>}
          </div>
          {sandboxRun.error && (
            <div className="rounded border border-[#991B1B] bg-[#450A0A] p-3 text-[#FECACA]">
              {sandboxRun.error}
            </div>
          )}
          <div>
            <div className="text-[11px] text-[#94A3B8] mb-1">Standart Çıktı (stdout)</div>
            <pre className="rounded-lg border border-[#1E293B] bg-[#0B1220] p-3 max-h-[320px] overflow-auto whitespace-pre-wrap text-[#86EFAC]">
              {sandboxRun.running
                ? 'Çalıştırılıyor...'
                : sandboxRun.stdout || '(Çıktı üretilmedi)'}
            </pre>
          </div>
          {sandboxRun.stderr && (
            <div>
              <div className="text-[11px] text-[#FCA5A5] mb-1">Hata Çıktısı (stderr)</div>
              <pre className="rounded-lg border border-[#7F1D1D] bg-[#450A0A] p-3 max-h-[180px] overflow-auto whitespace-pre-wrap text-[#FECACA]">
                {sandboxRun.stderr}
              </pre>
            </div>
          )}
        </div>
      </div>
    );
  };

  const renderCodeEditorPane = () => {
    if (!result) return null;
    return (
      <div className="bg-[#0F172A] flex flex-col min-w-0">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#1E293B] px-4 py-2 text-xs text-[#94A3B8] font-mono">
          <span className="truncate tabular-nums">
            {result.filename} · {result.language} · {lineCount} satır
            {isBuilding ? ' · Canlı yazılıyor...' : ''}
          </span>
          <div className="flex items-center gap-2 shrink-0">
            {result.language === 'HTML' && !isBuilding && (
              <label className="inline-flex items-center gap-1 font-sans text-[11px] text-[#CBD5E1] cursor-pointer whitespace-nowrap shrink-0">
                <input
                  type="checkbox"
                  checked={autoSyncPreview}
                  onChange={(e) => setAutoSyncPreview(e.target.checked)}
                  className="h-3 w-3 accent-[#38BDF8]"
                />
                <span>Canlı Senkron</span>
              </label>
            )}
            {hasUnsyncedEdits && !isBuilding && (
              <span className="text-[#FCD34D] text-[11px]">Düzenlendi</span>
            )}
            <button
              type="button"
              disabled={isBuilding}
              onClick={handleRunEditedCode}
              className="inline-flex items-center gap-1 whitespace-nowrap shrink-0 rounded bg-[#1D4ED8] px-2.5 py-1 font-sans text-[11px] font-semibold text-white hover:bg-[#1E40AF] disabled:opacity-50"
            >
              <Play className="h-3 w-3" />
              <span>Önizlemede Çalıştır</span>
            </button>
            <button
              type="button"
              disabled={isReverifying || isBuilding}
              onClick={() => void handleReverifyEdited()}
              className="inline-flex items-center gap-1 whitespace-nowrap shrink-0 rounded border border-[#334155] bg-[#1E293B] px-2.5 py-1 font-sans text-[11px] font-medium text-[#E2E8F0] hover:bg-[#334155] disabled:opacity-50"
            >
              {isReverifying ? (
                <Loader2 className="h-3 w-3 animate-spin" />
              ) : (
                <ShieldCheck className="h-3 w-3 text-[#4ADE80]" />
              )}
              <span>A1–A7 Doğrula</span>
            </button>
          </div>
        </div>
        <textarea
          ref={codeEditorRef}
          aria-label="Üretilen kod düzenleyicisi"
          value={editedCode}
          readOnly={isBuilding}
          onChange={(e) => setEditedCode(e.target.value)}
          spellCheck={false}
          className="h-[560px] w-full resize-y border-0 bg-[#0B1220] p-4 font-mono text-xs leading-6 text-[#E2E8F0] focus:outline-none lab-scroll-dark"
        />
      </div>
    );
  };

  return (
    <div className="flex flex-col gap-5">
      {/* Başlık */}
      <div className="border-b border-[#E2E5EA] pb-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="font-display text-xl font-semibold tracking-tight text-[#111827]">
              Genel Amaçlı Çoklu Ajan Kod Stüdyosu
            </h2>
            <p className="mt-1 text-sm text-[#4B5563]">
              Aklınızdaki herhangi bir sistemi — uygulama, algoritma, görselleştirme, oyun, simülasyon,
              veri paneli veya SQL şeması — tarif edin; Mimar ve Mühendis ajanları canlı kodlayıp
              A1–A7 ile doğrulasın ve anında çalıştırsın.
            </p>
          </div>
          {result && (
            <button
              type="button"
              onClick={handleResetSession}
              className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-[#CBD5E1] bg-white px-3 py-1.5 text-xs font-medium text-[#374151] hover:bg-[#F8FAFC]"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              <span>Yeni Proje Başlat</span>
            </button>
          )}
        </div>
      </div>

      {/* Üst Komut ve Hızlı Örnekler Şeridi */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-[minmax(0,1fr)_minmax(0,0.85fr)] items-start">
        <section className="rounded-xl border border-[#E2E5EA] bg-white p-5">
          <div className="flex flex-wrap items-center gap-2 mb-3">
            <select
              aria-label="İnşa motoru"
              value={engineMode}
              onChange={(e) => {
                userPickedEngineRef.current = true;
                setEngineMode(e.target.value as AnalysisEngineMode);
              }}
              className="rounded-lg border border-[#CBD5E1] bg-white px-2.5 py-1.5 text-xs font-medium text-[#111827] focus:border-[#1D4ED8] focus:outline-none"
            >
              <option value="hybrid">
                {deepAvailable
                  ? `Çoklu Ajan (Genel Zeka${modelName ? ` · ${modelName}` : ''} + A1–A7)`
                  : 'Çoklu Ajan (Anahtar yoksa yerel yedek)'}
              </option>
              <option value="local">Yerel Çoklu Ajan Motoru (API Gerekmez)</option>
            </select>

            <select
              aria-label="Hedef dil"
              value={targetLanguage}
              onChange={(e) => setTargetLanguage(e.target.value as BuilderTargetLanguage)}
              className="rounded-lg border border-[#CBD5E1] bg-white px-2.5 py-1.5 text-xs font-medium text-[#111827] focus:border-[#1D4ED8] focus:outline-none"
            >
              <option value="auto">Otomatik (Canlı Önizleme Öncelikli)</option>
              <option value="HTML">Web Uygulaması (HTML/CSS/JS)</option>
              <option value="JavaScript">JavaScript</option>
              <option value="TypeScript">TypeScript</option>
              <option value="Python">Python</option>
              <option value="SQL">SQL</option>
            </select>

            <select
              aria-label="Konuşma dili"
              value={speechLang}
              onChange={(e) => setSpeechLang(e.target.value as 'tr-TR' | 'en-US')}
              className="rounded-lg border border-[#CBD5E1] bg-white px-2.5 py-1.5 text-xs font-medium text-[#475569] focus:border-[#1D4ED8] focus:outline-none"
            >
              <option value="tr-TR">Mikrofon: Türkçe</option>
              <option value="en-US">Mikrofon: English</option>
            </select>
          </div>

          <textarea
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            onKeyDown={(e) => {
              if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
                e.preventDefault();
                void handleBuild();
              }
            }}
            rows={4}
            placeholder={
              result
                ? 'Mevcut tasarımı geliştirmek için yazın veya konuşun (ör. "Koyu tema yap", "Arama kutusu ekle", "CSV indir")...'
                : 'Ne inşa etmek istediğinizi yazın veya mikrofonla anlatın (ör. "Kahve dükkanı vitrini ve sepeti yap", "Çizim tahtası yap", "Akvaryum pH simülatörü yap")...'
            }
            className="w-full resize-y rounded-lg border border-[#CBD5E1] bg-[#FAFBFD] p-3 text-sm leading-relaxed text-[#111827] placeholder:text-[#94A3B8] focus:border-[#1D4ED8] focus:bg-white focus:outline-none"
          />

          {interimText && (
            <p className="mt-2 text-xs italic text-[#1D4ED8]">
              Dinleniyor: {interimText}
            </p>
          )}

          {micError && (
            <p className="mt-2 text-xs text-[#B91C1C]">{micError}</p>
          )}

          {buildError && (
            <div className="mt-3 rounded-lg border border-[#FECACA] bg-[#FEF2F2] px-3 py-2 text-xs text-[#991B1B]">
              {buildError}
            </div>
          )}

          <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={toggleListening}
                disabled={!speechSupported && !isListening}
                className={`inline-flex items-center gap-2 whitespace-nowrap shrink-0 rounded-lg border px-3.5 py-2 text-xs font-semibold transition-colors ${
                  isListening
                    ? 'border-[#DC2626] bg-[#FEF2F2] text-[#B91C1C]'
                    : 'border-[#CBD5E1] bg-white text-[#111827] hover:bg-[#F8FAFC]'
                } disabled:opacity-50`}
              >
                {isListening ? (
                  <>
                    <MicOff className="h-3.5 w-3.5" />
                    <span>Dinlemeyi Durdur</span>
                  </>
                ) : (
                  <>
                    <Mic className="h-3.5 w-3.5" />
                    <span>Konuşarak Yaz</span>
                  </>
                )}
              </button>

              {result && (
                <label className="inline-flex items-center gap-1.5 text-xs text-[#475569] cursor-pointer">
                  <input
                    type="checkbox"
                    checked={iterateOnExisting}
                    onChange={(e) => setIterateOnExisting(e.target.checked)}
                    className="h-3.5 w-3.5 accent-[#1D4ED8]"
                  />
                  <span>Mevcut kodun üzerine inşa et</span>
                </label>
              )}
            </div>

            <button
              type="button"
              disabled={isBuilding || !prompt.trim()}
              onClick={() => void handleBuild()}
              className="inline-flex items-center gap-2 whitespace-nowrap shrink-0 rounded-lg bg-[#1D4ED8] px-4 py-2 text-xs font-semibold text-white hover:bg-[#1E40AF] disabled:opacity-50"
            >
              {isBuilding ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Send className="h-3.5 w-3.5" />
              )}
              <span>{isBuilding ? 'Tasarlanıyor...' : 'Tasarla ve Çalıştır'}</span>
            </button>
          </div>

          {result?.fallbackNotice && (
            <p className="mt-3 rounded-lg border border-[#FDE68A] bg-[#FFFBEB] px-3 py-2 text-xs text-[#92400E]">
              {result.fallbackNotice}
            </p>
          )}
        </section>

        <section className="rounded-xl border border-[#E2E5EA] bg-white p-5">
          <h3 className="text-xs font-semibold text-[#374151] mb-2.5">
            {result ? 'Hızlı Geliştirme Komutları' : 'Tek Tıkla Tasarım Örnekleri'}
          </h3>
          <div className="flex flex-wrap gap-2">
            {result
              ? FOLLOWUP_SUGGESTIONS.map((cmd) => (
                  <button
                    key={cmd}
                    type="button"
                    disabled={isBuilding}
                    onClick={() => void handleBuild(cmd)}
                    className="whitespace-nowrap shrink-0 rounded-lg border border-[#E2E5EA] bg-[#FAFBFD] px-3 py-1.5 text-xs font-medium text-[#374151] hover:border-[#CBD5E1] hover:bg-[#F1F5F9] disabled:opacity-50"
                  >
                    {cmd}
                  </button>
                ))
              : QUICK_PROMPTS.map((sample) => (
                  <button
                    key={sample.label}
                    type="button"
                    disabled={isBuilding}
                    onClick={() => {
                      setPrompt(sample.prompt);
                      void handleBuild(sample.prompt);
                    }}
                    className="whitespace-nowrap shrink-0 rounded-lg border border-[#E2E5EA] bg-[#FAFBFD] px-3 py-1.5 text-xs font-medium text-[#374151] hover:border-[#CBD5E1] hover:bg-[#F1F5F9] disabled:opacity-50"
                  >
                    {sample.label}
                  </button>
                ))}
          </div>
        </section>
      </div>

      {/* ANA ÇALIŞMA ALANI: Kod + Canlı Önizleme / Çalıştır */}
      <section className="rounded-xl border border-[#E2E5EA] bg-white overflow-hidden min-w-0">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#E2E5EA] px-4 py-3">
          <div className="inline-flex items-center gap-1 rounded-lg bg-[#F1F5F9] p-1">
            <button
              type="button"
              disabled={!result}
              onClick={() => setOutputTab('split')}
              className={`inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
                outputTab === 'split'
                  ? 'bg-white text-[#111827] shadow-xs'
                  : 'text-[#475569] hover:text-[#111827]'
              } disabled:opacity-40`}
            >
              <Columns2 className="h-3.5 w-3.5" />
              <span>Yan Yana</span>
            </button>
            <button
              type="button"
              disabled={!result}
              onClick={() => setOutputTab('preview')}
              className={`inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
                outputTab === 'preview'
                  ? 'bg-white text-[#111827] shadow-xs'
                  : 'text-[#475569] hover:text-[#111827]'
              } disabled:opacity-40`}
            >
              <Eye className="h-3.5 w-3.5" />
              <span>Canlı Önizleme</span>
            </button>
            <button
              type="button"
              disabled={!result}
              onClick={() => setOutputTab('code')}
              className={`inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
                outputTab === 'code'
                  ? 'bg-white text-[#111827] shadow-xs'
                  : 'text-[#475569] hover:text-[#111827]'
              } disabled:opacity-40`}
            >
              <Code2 className="h-3.5 w-3.5" />
              <span>Kod</span>
            </button>
            <button
              type="button"
              disabled={!result}
              onClick={() => setOutputTab('plan')}
              className={`inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
                outputTab === 'plan'
                  ? 'bg-white text-[#111827] shadow-xs'
                  : 'text-[#475569] hover:text-[#111827]'
              } disabled:opacity-40`}
            >
              <ShieldCheck className="h-3.5 w-3.5" />
              <span>Plan &amp; Ajanlar</span>
            </button>
          </div>

          {result && (
            <div className="flex flex-wrap items-center gap-2">
              <span className="hidden lg:inline text-xs text-[#64748B] font-mono tabular-nums mr-1">
                {result.language} · {lineCount} satır ·{' '}
                {result.engineUsed === 'local' ? 'Yerel' : 'Hibrit'} · {result.durationMs} ms
              </span>
              <button
                type="button"
                onClick={() => void handleCopy()}
                className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-[#CBD5E1] bg-white px-2.5 py-1.5 text-xs font-medium text-[#374151] hover:bg-[#F8FAFC]"
              >
                {copied ? (
                  <Check className="h-3.5 w-3.5 text-[#15803D]" />
                ) : (
                  <Copy className="h-3.5 w-3.5" />
                )}
                <span>{copied ? 'Kopyalandı' : 'Kopyala'}</span>
              </button>
              <button
                type="button"
                onClick={handleDownload}
                className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-[#CBD5E1] bg-white px-2.5 py-1.5 text-xs font-medium text-[#374151] hover:bg-[#F8FAFC]"
              >
                <Download className="h-3.5 w-3.5" />
                <span>{result.filename}</span>
              </button>
              {onSendToTerminal && (
                <button
                  type="button"
                  onClick={() => onSendToTerminal(activeCode, result.language, result.filename)}
                  className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-[#CBD5E1] bg-white px-3 py-1.5 text-xs font-semibold text-[#111827] hover:bg-[#F8FAFC]"
                >
                  <Terminal className="h-3.5 w-3.5 text-[#1D4ED8]" />
                  <span>Stüdyoya Aktar</span>
                </button>
              )}
              <button
                type="button"
                onClick={() => onSendToAuditor(activeCode, result.language)}
                className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg bg-[#0F172A] px-3 py-1.5 text-xs font-semibold text-white hover:bg-[#1E293B]"
              >
                <Sparkles className="h-3.5 w-3.5" />
                <span>Analizde Aç</span>
              </button>
            </div>
          )}
        </div>

        {result && !isBuilding && (
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#E2E5EA] bg-[#F8FAFC] px-4 py-1.5 text-[11px] text-[#475569]">
            <div className="flex flex-wrap items-center gap-2 font-mono">
              <span className="font-semibold text-[#111827]">
                Yerel Zeka G{result.brainInsight?.generation ?? 1}
              </span>
              {result.brainInsight && (
                <span>
                  Tahmin: {result.brainInsight.predictedLanguage}/{result.brainInsight.predictedArchetype} (%
                  {Math.round(result.brainInsight.confidence * 100)})
                </span>
              )}
              {result.brainInsight?.usedMemoryCode && (
                <span className="font-sans text-[#1D4ED8]">Özel hafızadan çağrıldı</span>
              )}
              {result.brainInsight?.appliedFixRules && result.brainInsight.appliedFixRules.length > 0 && (
                <span className="font-sans text-[#15803D]">
                  {result.brainInsight.appliedFixRules.length} öğrenilmiş onarım uygulandı
                </span>
              )}
              {brainFeedbackMsg && (
                <span className="font-sans font-medium text-[#15803D]">{brainFeedbackMsg}</span>
              )}
            </div>
            <div className="flex items-center gap-1.5">
              <span className="text-[#64748B]">Öğret:</span>
              <button
                type="button"
                disabled={brainFeedbackBusy || brainFeedbackGiven === 'up'}
                onClick={() => {
                  void (async () => {
                    setBrainFeedbackBusy(true);
                    try {
                      const { data } = await fetchJsonSafe<{ message?: string }>('/api/brain/feedback', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({
                          episodeId: result.brainInsight?.episodeIdSaved || undefined,
                          prompt: lastPromptRef.current || result.plan.title,
                          rating: 'up',
                          archetype: result.plan.archetype,
                          language: result.language,
                          features: result.plan.extractedFeatures,
                        }),
                      });
                      setBrainFeedbackGiven('up');
                      setBrainFeedbackMsg(data.message || 'Pekiştirildi.');
                    } catch (err) {
                      setBrainFeedbackMsg(err instanceof Error ? err.message : 'Geri bildirim gönderilemedi.');
                    } finally {
                      setBrainFeedbackBusy(false);
                    }
                  })();
                }}
                className={`inline-flex items-center gap-1 rounded border px-2 py-0.5 text-[11px] font-medium transition-colors ${
                  brainFeedbackGiven === 'up'
                    ? 'border-[#BBF7D0] bg-[#F0FDF4] text-[#15803D]'
                    : 'border-[#CBD5E1] bg-white text-[#334155] hover:bg-[#F1F5F9]'
                }`}
              >
                <ThumbsUp className="h-3 w-3" />
                <span>Doğru</span>
              </button>
              <button
                type="button"
                disabled={brainFeedbackBusy || brainFeedbackGiven === 'down'}
                onClick={() => {
                  void (async () => {
                    setBrainFeedbackBusy(true);
                    try {
                      const { data } = await fetchJsonSafe<{ message?: string }>('/api/brain/feedback', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({
                          episodeId: result.brainInsight?.episodeIdSaved || undefined,
                          prompt: lastPromptRef.current || result.plan.title,
                          rating: 'down',
                          archetype: result.plan.archetype,
                          language: result.language,
                        }),
                      });
                      setBrainFeedbackGiven('down');
                      setBrainFeedbackMsg(data.message || 'Öncelik düşürüldü.');
                    } catch (err) {
                      setBrainFeedbackMsg(err instanceof Error ? err.message : 'Geri bildirim gönderilemedi.');
                    } finally {
                      setBrainFeedbackBusy(false);
                    }
                  })();
                }}
                className={`inline-flex items-center gap-1 rounded border px-2 py-0.5 text-[11px] font-medium transition-colors ${
                  brainFeedbackGiven === 'down'
                    ? 'border-[#FECACA] bg-[#FEF2F2] text-[#991B1B]'
                    : 'border-[#CBD5E1] bg-white text-[#334155] hover:bg-[#F1F5F9]'
                }`}
              >
                <ThumbsDown className="h-3 w-3" />
                <span>Yanlış</span>
              </button>
            </div>
          </div>
        )}

        {(isBuilding || buildStage !== 'idle') && (
          <div className="border-b border-[#E2E5EA] bg-[#FAFBFD] px-4 py-2.5 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-1.5">
              <div className="flex flex-wrap items-center gap-3">
                {BUILD_STAGES.map((st, idx) => {
                  const activeIdx = BUILD_STAGES.findIndex((s) => s.id === buildStage);
                  const isDone = activeIdx > idx || buildStage === 'complete';
                  const isCurrent = activeIdx === idx && isBuilding;
                  return (
                    <span
                      key={st.id}
                      className={`font-medium whitespace-nowrap ${
                        isCurrent
                          ? 'text-[#1D4ED8] font-semibold'
                          : isDone
                          ? 'text-[#15803D]'
                          : 'text-[#94A3B8]'
                      }`}
                    >
                      {idx + 1}. {st.label}
                    </span>
                  );
                })}
              </div>
              <span className="font-mono text-[11px] text-[#475569] tabular-nums whitespace-nowrap shrink-0">
                %{streamProgress} · {streamChars.toLocaleString('tr-TR')} karakter
              </span>
            </div>
            <div className="h-1 w-full bg-[#E2E8F0] overflow-hidden rounded-full">
              <div
                className={`h-full transition-all duration-150 ${
                  buildStage === 'complete' ? 'bg-[#15803D]' : 'bg-[#1D4ED8]'
                }`}
                style={{ width: `${streamProgress}%` }}
              />
            </div>
            {buildStageDetail && (
              <div className="mt-1.5 flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#475569]">
                <span>{buildStageDetail}</span>
                {activeModelLabel && (
                  <span className="font-mono text-[#64748B] whitespace-nowrap shrink-0">
                    Motor: {activeModelLabel}
                  </span>
                )}
              </div>
            )}
            {repairNotice && (
              <p className="mt-1.5 text-[11px] font-medium text-[#15803D]">
                {repairNotice}
              </p>
            )}
            {agentThoughts.length > 0 && (
              <div className="mt-2 rounded-lg border border-[#E2E8F0] bg-white px-3 py-2 space-y-1 max-h-28 overflow-y-auto lab-scroll">
                {agentThoughts.map((th) => (
                  <div key={th.id} className="text-[11px] leading-snug text-[#334155]">
                    <span className="font-semibold text-[#111827] mr-1.5">{th.agentLabel}:</span>
                    <span className="whitespace-pre-wrap">{th.text}</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {(vr || Object.keys(liveAgents).length > 0) && (
          <div className="border-b border-[#E2E5EA] bg-[#F8FAFC] px-4 py-2 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-3 text-[#334155]">
                <span className="font-semibold text-[#111827]">A1–A7 Ajan Hattı:</span>
                {(['A1', 'A2', 'A3', 'A4', 'A5', 'A6', 'A7'] as AgentId[]).map((id) => {
                  const live = liveAgents[id];
                  const entry = vr?.trace.filter((t) => t.agentId === id).slice(-1)[0];
                  const status: AgentStatus = live?.status ?? entry?.status ?? 'pending';
                  const summary = live?.summary ?? entry?.outputSummary ?? '';
                  const colorCls =
                    status === 'completed'
                      ? 'text-[#15803D]'
                      : status === 'running'
                      ? 'text-[#1D4ED8]'
                      : status === 'warning'
                      ? 'text-[#B45309]'
                      : status === 'failed'
                      ? 'text-[#B91C1C]'
                      : 'text-[#64748B]';
                  const labelText =
                    status === 'completed'
                      ? 'Tamam'
                      : status === 'running'
                      ? 'Çalışıyor'
                      : status === 'warning'
                      ? 'Uyarı'
                      : status === 'failed'
                      ? 'Hata'
                      : 'Bekliyor';
                  return (
                    <span
                      key={id}
                      title={`${AGENT_METADATA[id].name}: ${summary}`}
                      className={`font-mono font-semibold whitespace-nowrap ${colorCls}`}
                    >
                      {id} {labelText}
                    </span>
                  );
                })}
              </div>
              {vr && onOpenPipelineTab && (
                <div className="flex items-center gap-3 shrink-0">
                  <button
                    type="button"
                    onClick={() => onOpenPipelineTab('tests')}
                    className="font-medium text-[#1D4ED8] hover:underline whitespace-nowrap shrink-0"
                  >
                    Testler ({vr.execution.fixedPassed}/{vr.execution.totalTests})
                  </button>
                  <button
                    type="button"
                    onClick={() => onOpenPipelineTab('trace')}
                    className="font-medium text-[#1D4ED8] hover:underline whitespace-nowrap shrink-0"
                  >
                    Ajan İzi ({vr.trace.length})
                  </button>
                </div>
              )}
            </div>
          </div>
        )}

        {isBuilding && !result ? (
          <div className="px-6 py-20 text-center space-y-3">
            <Loader2 className="h-7 w-7 animate-spin text-[#1D4ED8] mx-auto" />
            <p className="text-sm font-semibold text-[#111827]">
              İstek çözümleniyor ve mimari plan hazırlanıyor...
            </p>
            <p className="text-xs text-[#64748B] max-w-md mx-auto">
              Plan hazır olduğunda kod canlı olarak sağ-sol bölünmüş ekranda yazılmaya ve hemen
              önizlenmeye başlayacak.
            </p>
          </div>
        ) : !result ? (
          <div className="px-6 py-16 text-center">
            <p className="text-sm font-medium text-[#111827]">
              Başlamak için yukarıya ne tasarlamak istediğinizi yazın veya örneklerden birini seçin.
            </p>
            <p className="mt-1.5 text-xs text-[#64748B] max-w-lg mx-auto">
              Web uygulamaları, oyunlar, çizim ve ses araçları anında etkileşimli Canlı Önizleme ile
              açılır; JavaScript, TypeScript ve Python kodları ise izole sandbox ortamında doğrudan çalıştırılır.
            </p>
          </div>
        ) : outputTab === 'split' ? (
          <div className="grid grid-cols-1 xl:grid-cols-2 divide-y xl:divide-y-0 xl:divide-x divide-[#E2E5EA]">
            {renderCodeEditorPane()}
            {renderPreviewPane()}
          </div>
        ) : outputTab === 'preview' ? (
          renderPreviewPane()
        ) : outputTab === 'code' ? (
          renderCodeEditorPane()
        ) : (
          <div className="p-5 space-y-4 text-xs text-[#374151]">
            <div>
              <h3 className="text-sm font-semibold text-[#111827]">{result.plan.title}</h3>
              <p className="mt-1 text-[#4B5563] leading-relaxed">{result.plan.summary}</p>
              {result.usageHint && (
                <p className="mt-1.5 text-[#1D4ED8]">{result.usageHint}</p>
              )}
            </div>

            {vr && (
              <div
                className={`rounded-lg border px-4 py-3 ${
                  auditApproved
                    ? 'border-[#BBF7D0] bg-[#F0FDF4] text-[#166534]'
                    : 'border-[#FDE68A] bg-[#FFFBEB] text-[#92400E]'
                }`}
              >
                <div className="flex items-center gap-2 font-semibold">
                  {auditApproved ? (
                    <CheckCircle2 className="h-4 w-4 shrink-0" />
                  ) : (
                    <AlertTriangle className="h-4 w-4 shrink-0" />
                  )}
                  <span>
                    Otomatik Seviye 2 Doğrulaması:{' '}
                    {auditApproved ? 'Onaylandı' : 'İnceleme Önerilir'} ({vr.findings.length}{' '}
                    bulgu · {vr.finalConfidence} güven)
                  </span>
                </div>
                <p className="mt-1">{vr.confidenceReason}</p>
                {vr.auditorReview && (
                  <p className="mt-1 opacity-90">{vr.auditorReview.verdictSummary}</p>
                )}
              </div>
            )}

            {result.plan.architecture && (
              <div className="rounded-lg border border-[#E2E5EA] bg-[#FAFBFD] px-4 py-3 space-y-1">
                <h4 className="font-semibold text-[#111827]">Sistem Mimarisi</h4>
                <p className="text-[#374151] leading-relaxed">{result.plan.architecture}</p>
              </div>
            )}

            <div>
              <h4 className="font-semibold text-[#111827] mb-1.5">İnşa Adımları</h4>
              <ol className="list-decimal pl-4 space-y-1">
                {result.plan.steps.map((step, i) => (
                  <li key={i}>{step}</li>
                ))}
              </ol>
            </div>

            {((result.plan.edgeCases && result.plan.edgeCases.length > 0) ||
              (result.plan.verificationChecklist && result.plan.verificationChecklist.length > 0)) && (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3 border-t border-[#E2E5EA] pt-3">
                {result.plan.edgeCases && result.plan.edgeCases.length > 0 && (
                  <div>
                    <div className="font-semibold text-[#111827] mb-1">Güvenlik &amp; Sınır Durumlar</div>
                    <ul className="list-disc pl-4 space-y-0.5 text-[#4B5563]">
                      {result.plan.edgeCases.map((item, idx) => (
                        <li key={idx}>{item}</li>
                      ))}
                    </ul>
                  </div>
                )}
                {result.plan.verificationChecklist && result.plan.verificationChecklist.length > 0 && (
                  <div>
                    <div className="font-semibold text-[#111827] mb-1">Doğrulama Ölçütleri</div>
                    <ul className="list-disc pl-4 space-y-0.5 text-[#4B5563]">
                      {result.plan.verificationChecklist.map((item, idx) => (
                        <li key={idx}>{item}</li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            )}

            {(result.plan.extractedEntities.length > 0 ||
              result.plan.extractedNumbers.length > 0 ||
              result.plan.extractedFeatures.length > 0) && (
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 border-t border-[#E2E5EA] pt-3">
                <div>
                  <div className="font-semibold text-[#111827]">Çıkarılan Alanlar</div>
                  <p className="mt-1 text-[#4B5563]">
                    {result.plan.extractedEntities.join(', ') || 'Varsayılan'}
                  </p>
                </div>
                <div>
                  <div className="font-semibold text-[#111827]">Sayısal Kurallar</div>
                  <p className="mt-1 text-[#4B5563]">
                    {result.plan.extractedNumbers.join(', ') || 'Yok'}
                  </p>
                </div>
                <div>
                  <div className="font-semibold text-[#111827]">Özellikler</div>
                  <p className="mt-1 text-[#4B5563]">
                    {result.plan.extractedFeatures.join(', ') || 'Temel'}
                  </p>
                </div>
              </div>
            )}

            {result.limitations.length > 0 && (
              <div className="border-t border-[#E2E5EA] pt-3 text-[#64748B]">
                <div className="font-semibold text-[#374151]">Kapsam Notu</div>
                <ul className="mt-1 list-disc pl-4 space-y-0.5">
                  {result.limitations.map((lim, i) => (
                    <li key={i}>{lim}</li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        )}
      </section>

      {history.length > 0 && (
        <section className="rounded-xl border border-[#E2E5EA] bg-white overflow-hidden">
          <div className="border-b border-[#E2E5EA] px-5 py-3 text-xs font-semibold text-[#374151]">
            Oturum İnşa Geçmişi ({history.length})
          </div>
          <ul className="divide-y divide-[#F1F5F9] max-h-[220px] overflow-y-auto lab-scroll">
            {history.map((item) => (
              <li key={item.id} className="px-5 py-3 text-xs flex items-center justify-between gap-4">
                <div className="min-w-0">
                  <div className="text-[#64748B] font-mono">
                    {item.language} · {item.isModification ? 'Güncelleme' : 'Yeni İnşa'} · {item.timestamp}
                  </div>
                  <p className="mt-0.5 font-medium text-[#111827] truncate">&ldquo;{item.prompt}&rdquo;</p>
                </div>
                <button
                  type="button"
                  onClick={() => setPrompt(item.prompt)}
                  className="text-xs font-medium text-[#1D4ED8] hover:underline whitespace-nowrap shrink-0"
                >
                  Tekrar Yükle
                </button>
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}
