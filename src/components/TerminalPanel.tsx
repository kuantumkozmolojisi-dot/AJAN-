import {
  useEffect,
  useMemo,
  useRef,
  useState,
  type DragEvent,
  type FormEvent,
  type KeyboardEvent,
} from 'react';
import type { User } from 'firebase/auth';
import {
  Check,
  Code2,
  Eye,
  FileCode2,
  FilePlus2,
  FolderInput,
  FolderOpen,
  Hammer,
  Loader2,
  Lock,
  LogIn,
  Maximize2,
  Minimize2,
  Play,
  RefreshCw,
  SearchCode,
  ShieldCheck,
  Sparkles,
  Terminal as TerminalIcon,
  Trash2,
  Upload,
  Wrench,
} from 'lucide-react';
import {
  getFreshIdToken,
  loadCloudWorkspaceState,
  saveCloudWorkspaceFiles,
} from '../firebase';
import type {
  AnalysisEngineMode,
  BuildResult,
  BuilderTargetLanguage,
  FullAnalysisReport,
  TerminalExecResponse,
  TerminalUploadResponse,
  WorkspaceFile,
} from '../../shared/contracts';
import type { TerminalLine } from '../types';

const SHELL_SESSION_STORAGE_PREFIX = 'ajan_shell_session_v2_';
const MAX_UPLOAD_COUNT = 25;
const MAX_UPLOAD_FILE_BYTES = 262_144;
const SKIP_FOLDER_NAMES = new Set(['node_modules', '.git', '.next', 'dist', 'build', '__pycache__']);

const TERMINAL_COMMANDS = [
  'help',
  'clear',
  'pwd',
  'ls',
  'cd',
  'tree',
  'cat',
  'head',
  'tail',
  'wc',
  'touch',
  'mkdir',
  'rm',
  'cp',
  'mv',
  'grep',
  'sed',
  'awk',
  'sort',
  'uniq',
  'tar',
  'diff',
  'stat',
  'du',
  'find',
  'echo',
  'printf',
  'date',
  'chmod',
  'bash',
  'sh',
  'git',
  'npm',
  'npx',
  'node',
  'ts',
  'python3',
  'python',
  'tsc',
  'ast',
  'analiz',
  'test',
  'fix',
  'insa',
  'edit',
  'preview',
  'whoami',
  'uname',
  'env',
  'pkg',
  'history',
];

export interface PendingTerminalFile {
  path: string;
  content: string;
  previewHtml?: string;
}

type StudioStageTab = 'editor' | 'audit' | 'preview';

interface TerminalPanelProps {
  lines: TerminalLine[];
  originalCode: string;
  fixedCode: string;
  detectedLanguage: string;
  backendAvailable: boolean;
  deepAvailable?: boolean;
  engineMode?: AnalysisEngineMode;
  firebaseUser?: User | null;
  authReady?: boolean;
  authBusy?: boolean;
  onSignIn?: () => void;
  onAppendLines: (newLines: TerminalLine[]) => void;
  onClearLines: () => void;
  onLoadCodeToEditor: (code: string, language: string) => void;
  onSyncReport?: (report: FullAnalysisReport) => void;
  pendingFileToSync?: PendingTerminalFile | null;
  onConsumedPendingFile?: () => void;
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

interface DirectoryPickerHandle {
  kind: 'file' | 'directory';
  name: string;
  getFile?: () => Promise<File>;
  values?: () => AsyncIterableIterator<DirectoryPickerHandle>;
}

type WindowWithPickers = Window & {
  showOpenFilePicker?: (options?: {
    multiple?: boolean;
  }) => Promise<Array<{ getFile: () => Promise<File> }>>;
  showDirectoryPicker?: (options?: { mode?: 'read' | 'readwrite' }) => Promise<DirectoryPickerHandle>;
};

function nowTimestamp(): string {
  return new Date().toLocaleTimeString('tr-TR', { hour12: false });
}

function getStorageKeyForUid(uid?: string | null): string {
  return `${SHELL_SESSION_STORAGE_PREFIX}${uid ? uid.slice(0, 16) : 'anon'}`;
}

function filesFingerprint(list: WorkspaceFile[]): string {
  return list
    .map((f) => `${f.path}\u0001${f.language}\u0001${f.content}`)
    .sort()
    .join('\u0002');
}

export function TerminalPanel({
  lines,
  originalCode,
  fixedCode,
  detectedLanguage,
  backendAvailable,
  deepAvailable = false,
  engineMode = 'local',
  firebaseUser = null,
  authReady = true,
  authBusy = false,
  onSignIn,
  onAppendLines,
  onClearLines,
  onLoadCodeToEditor,
  onSyncReport,
  pendingFileToSync,
  onConsumedPendingFile,
}: TerminalPanelProps) {
  const [sessionId, setSessionId] = useState<string>('');
  const [cwd, setCwd] = useState<string>('/');
  const [files, setFiles] = useState<WorkspaceFile[]>([]);
  const [selectedFilePath, setSelectedFilePath] = useState<string>('ornekler/sepet_hatali.js');
  const [cloudSyncedAt, setCloudSyncedAt] = useState<string | null>(null);

  const [studioTab, setStudioTab] = useState<StudioStageTab>('editor');
  const [terminalExpanded, setTerminalExpanded] = useState<boolean>(false);

  // Orkestratör Hızlı İnşa Çubuğu
  const [quickPrompt, setQuickPrompt] = useState<string>('');
  const [quickTargetLang, setQuickTargetLang] = useState<BuilderTargetLanguage>('auto');
  const [quickEngineMode, setQuickEngineMode] = useState<AnalysisEngineMode>(engineMode);
  const [quickBuilding, setQuickBuilding] = useState<boolean>(false);
  const [lastBuildMeta, setLastBuildMeta] = useState<{
    title: string;
    usageHint: string;
    steps: string[];
  } | null>(null);

  const [commandInput, setCommandInput] = useState<string>('');
  const [cmdHistory, setCmdHistory] = useState<string[]>([]);
  const [historyIndex, setHistoryIndex] = useState<number>(-1);
  const [running, setRunning] = useState<boolean>(false);
  const [syncing, setSyncing] = useState<boolean>(false);
  const [lastDurationMs, setLastDurationMs] = useState<number | null>(null);
  const [lastExitCode, setLastExitCode] = useState<number | null>(null);

  const [showNewFileForm, setShowNewFileForm] = useState<boolean>(false);
  const [newFilePath, setNewFilePath] = useState<string>('projeler/deneme.js');
  const [newFileContent, setNewFileContent] = useState<string>(
    'console.log("Merhaba Ajan Stüdyosu");\n'
  );

  // Harici dosya/klasör erişim izni ve hızlı toplu yükleme durumları
  const [filePermissionGranted, setFilePermissionGranted] = useState<boolean>(false);
  const [permissionModalMode, setPermissionModalMode] = useState<'files' | 'folder' | 'drop' | null>(null);
  const [pendingDropFiles, setPendingDropFiles] = useState<Array<{ relativePath: string; file: File }>>([]);
  const [uploading, setUploading] = useState<boolean>(false);
  const [isDraggingFiles, setIsDraggingFiles] = useState<boolean>(false);
  const [lastUploadBadge, setLastUploadBadge] = useState<string | null>(null);

  const [editingFile, setEditingFile] = useState<{ path: string; content: string; language: string } | null>(null);
  const [savingFile, setSavingFile] = useState<boolean>(false);
  const [savedNotice, setSavedNotice] = useState<string | null>(null);
  const [previewHtml, setPreviewHtml] = useState<{ path: string; html: string } | null>(null);
  const [studioExecPreview, setStudioExecPreview] = useState<{
    path: string;
    language: string;
    running: boolean;
    ok: boolean | null;
    stdout: string;
    stderr: string;
    durationMs: number | null;
    exitCode: number | null;
  } | null>(null);
  const [studioAuditReport, setStudioAuditReport] = useState<FullAnalysisReport | null>(null);

  const scrollContainerRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const folderInputRef = useRef<HTMLInputElement | null>(null);
  const initializedRef = useRef<boolean>(false);

  const isSupportedLang =
    detectedLanguage === 'JavaScript' ||
    detectedLanguage === 'TypeScript' ||
    detectedLanguage === 'Python';

  const targetLang: 'JavaScript' | 'TypeScript' | 'Python' =
    detectedLanguage === 'Python'
      ? 'Python'
      : detectedLanguage === 'TypeScript'
      ? 'TypeScript'
      : 'JavaScript';

  const editorLineCount = useMemo(() => {
    if (!editingFile?.content) return 1;
    return editingFile.content.split('\n').length;
  }, [editingFile?.content]);

  useEffect(() => {
    const el = scrollContainerRef.current;
    if (!el) return;
    el.scrollTop = el.scrollHeight;
  }, [lines.length]);

  useEffect(() => {
    if (folderInputRef.current) {
      folderInputRef.current.setAttribute('webkitdirectory', '');
      folderInputRef.current.setAttribute('directory', '');
    }
  }, []);

  const persistSessionId = (id: string, uid?: string | null) => {
    setSessionId(id);
    try {
      localStorage.setItem(getStorageKeyForUid(uid ?? firebaseUser?.uid), id);
    } catch {
      // Depolama engelliyse sessizce geç
    }
  };

  const getAuthorizedHeaders = async (): Promise<Record<string, string> | null> => {
    const token = await getFreshIdToken(firebaseUser);
    if (!token) return null;
    return {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${token}`,
    };
  };

  const mirrorFilesToCloud = (sid: string, nextCwd: string, nextFiles: WorkspaceFile[]) => {
    if (!firebaseUser || !firebaseUser.emailVerified || !sid) return;
    void saveCloudWorkspaceFiles(firebaseUser, sid, nextCwd, nextFiles)
      .then(() => {
        setCloudSyncedAt(nowTimestamp());
      })
      .catch((err) => {
        console.error('Bulut eşitleme hatası:', err);
      });
  };

  const openFileInStudio = (file: WorkspaceFile) => {
    setSelectedFilePath(file.path);
    setEditingFile({ path: file.path, content: file.content, language: file.language });
    if (file.language === 'HTML') {
      setPreviewHtml({ path: file.path, html: file.content });
    }
  };

  const syncWorkspaceSession = async (announce = false, explicitSessionId?: string) => {
    if (!backendAvailable || !firebaseUser || !firebaseUser.emailVerified) return null;
    const headers = await getAuthorizedHeaders();
    if (!headers) return null;

    setSyncing(true);
    try {
      let storedSid = explicitSessionId ?? sessionId;
      if (!storedSid) {
        try {
          storedSid = localStorage.getItem(getStorageKeyForUid(firebaseUser.uid)) || '';
        } catch {
          storedSid = '';
        }
      }

      let restoreFiles: WorkspaceFile[] | undefined;
      let restoreFromCloud = false;
      if (storedSid && firebaseUser.emailVerified) {
        try {
          const cloudState = await loadCloudWorkspaceState(firebaseUser.uid, storedSid);
          if (cloudState.exists) {
            restoreFiles = cloudState.files;
            restoreFromCloud = true;
          }
        } catch {
          // Buluttan okuma başarısızsa sunucu SQLite kopyasıyla devam et
        }
      }

      const resp = await fetch('/api/terminal/session', {
        method: 'POST',
        headers,
        body: JSON.stringify({
          sessionId: storedSid || undefined,
          activeEditorCode: originalCode.trim() ? originalCode : undefined,
          activeEditorLanguage: detectedLanguage || 'auto',
          restoreFiles,
          restoreFromCloud,
        }),
      });
      const data = (await resp.json()) as {
        sessionId: string;
        cwd: string;
        files: WorkspaceFile[];
        error?: string;
      };
      if (!resp.ok) {
        throw new Error(data.error || 'Çalışma alanı oturumu başlatılamadı.');
      }
      persistSessionId(data.sessionId, firebaseUser.uid);
      setCwd(data.cwd || '/');
      setFiles(data.files || []);
      mirrorFilesToCloud(data.sessionId, data.cwd || '/', data.files || []);

      const active =
        data.files.find((f) => f.path === selectedFilePath) || data.files[0] || null;
      if (active && !editingFile) {
        openFileInStudio(active);
      }

      if (announce) {
        onAppendLines([
          {
            id: `term-sync-${Date.now()}`,
            kind: 'audit',
            text: `Çalışma alanı kalıcı veritabanı ve bulutla senkronlandı (${data.files.length} dosya · kök: ${data.cwd}).`,
            timestamp: nowTimestamp(),
          },
        ]);
      }
      return data;
    } catch (err) {
      if (announce) {
        onAppendLines([
          {
            id: `term-sync-err-${Date.now()}`,
            kind: 'stderr',
            text: `Oturum senkronizasyon hatası: ${err instanceof Error ? err.message : String(err)}`,
            timestamp: nowTimestamp(),
          },
        ]);
      }
      return null;
    } finally {
      setSyncing(false);
    }
  };

  useEffect(() => {
    if (!authReady) return;
    if (!firebaseUser) {
      initializedRef.current = false;
      setSessionId('');
      setFiles([]);
      setEditingFile(null);
      setCloudSyncedAt(null);
      return;
    }
    if (!backendAvailable) return;
    let storedSid = '';
    try {
      storedSid = localStorage.getItem(getStorageKeyForUid(firebaseUser.uid)) || '';
    } catch {
      storedSid = '';
    }
    setSessionId(storedSid);
    initializedRef.current = true;
    void (async () => {
      const synced = await syncWorkspaceSession(false, storedSid);
      if (synced && lines.length === 0) {
        onAppendLines([
          {
            id: `term-boot-${Date.now()}`,
            kind: 'system',
            text: `Tümleşik Stüdyo & İzole Linux Bash hazır (${synced.files.length} dosya · sahip: ${firebaseUser.email || firebaseUser.uid}).`,
            timestamp: nowTimestamp(),
          },
        ]);
      }
    })();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [backendAvailable, authReady, firebaseUser?.uid]);

  useEffect(() => {
    if (!pendingFileToSync || !backendAvailable || !firebaseUser) return;
    void (async () => {
      const headers = await getAuthorizedHeaders();
      if (!headers) return;
      let activeSid = sessionId;
      if (!activeSid) {
        const synced = await syncWorkspaceSession(false);
        activeSid = synced?.sessionId || '';
      }
      if (!activeSid) return;

      try {
        const resp = await fetch('/api/terminal/file', {
          method: 'POST',
          headers,
          body: JSON.stringify({
            sessionId: activeSid,
            path: pendingFileToSync.path,
            content: pendingFileToSync.content,
          }),
        });
        const data = (await resp.json()) as {
          sessionId: string;
          cwd: string;
          file: WorkspaceFile;
          files: WorkspaceFile[];
          error?: string;
        };
        if (resp.ok) {
          persistSessionId(data.sessionId, firebaseUser.uid);
          setFiles(data.files);
          mirrorFilesToCloud(data.sessionId, data.cwd || '/', data.files);
          openFileInStudio(data.file);
          if (pendingFileToSync.previewHtml) {
            setPreviewHtml({ path: data.file.path, html: pendingFileToSync.previewHtml });
            setStudioTab('preview');
          } else {
            setStudioTab('editor');
          }
          onAppendLines([
            {
              id: `term-import-${Date.now()}`,
              kind: 'audit',
              text: `"İnşa Et" çıktısı "${data.file.path}" (${data.file.language}) stüdyoya aktarıldı.`,
              timestamp: nowTimestamp(),
            },
          ]);
        }
      } finally {
        onConsumedPendingFile?.();
      }
    })();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pendingFileToSync, backendAvailable, firebaseUser?.uid]);

  const runFileLivePreview = async (filePath: string, codeContent: string, lang: 'JavaScript' | 'TypeScript' | 'Python') => {
    setStudioExecPreview({
      path: filePath,
      language: lang,
      running: true,
      ok: null,
      stdout: '',
      stderr: '',
      durationMs: null,
      exitCode: null,
    });
    try {
      const authHeaders = await getAuthorizedHeaders();
      if (!authHeaders) {
        throw new Error('Kod çalıştırmak için doğrulanmış e-posta hesabıyla giriş yapın.');
      }
      const resp = await fetch('/api/execute', {
        method: 'POST',
        headers: authHeaders,
        body: JSON.stringify({ code: codeContent, language: lang, timeoutMs: 3000 }),
      });
      const data = (await resp.json()) as ExecuteApiResponse;
      setStudioExecPreview({
        path: filePath,
        language: lang,
        running: false,
        ok: resp.ok ? data.ok : false,
        stdout: data.stdout || '',
        stderr: data.stderr || data.error || '',
        durationMs: data.durationMs ?? null,
        exitCode: data.exitCode ?? (data.ok ? 0 : 1),
      });
    } catch (err) {
      setStudioExecPreview({
        path: filePath,
        language: lang,
        running: false,
        ok: false,
        stdout: '',
        stderr: err instanceof Error ? err.message : 'Çalıştırılamadı.',
        durationMs: null,
        exitCode: 1,
      });
    }
  };

  const handleQuickOrchestrateBuild = async (e: FormEvent) => {
    e.preventDefault();
    const trimmed = quickPrompt.trim();
    if (!trimmed || quickBuilding || !backendAvailable) return;

    setQuickBuilding(true);
    const ts = nowTimestamp();
    onAppendLines([
      {
        id: `orch-start-${Date.now()}`,
        kind: 'cmd',
        text: `[Orkestratör · ${quickEngineMode === 'hybrid' ? 'Hibrit' : 'Yerel'}] "${trimmed}" -> Planlama, Kod İnşa ve A1–A7 doğrulama başlatıldı...`,
        timestamp: ts,
      },
    ]);

    try {
      let sid = sessionId;
      if (!sid) {
        const synced = await syncWorkspaceSession(false);
        sid = synced?.sessionId || '';
      }

      const resp = await fetch('/api/build', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          prompt: trimmed,
          targetLanguage: quickTargetLang,
          engineMode: quickEngineMode,
          verifyWithPipeline: true,
        }),
      });
      const built = (await resp.json()) as BuildResult & { error?: string };
      if (!resp.ok) {
        throw new Error(built.error || 'Orkestratör kod üretemedi.');
      }

      const savePath = `projeler/${built.filename.replace(/^\/+/, '')}`;
      if (sid) {
        const authHeaders = await getAuthorizedHeaders();
        const writeResp = authHeaders
          ? await fetch('/api/terminal/file', {
              method: 'POST',
              headers: authHeaders,
              body: JSON.stringify({
                sessionId: sid,
                path: savePath,
                content: built.code,
              }),
            })
          : null;
        const writeData = writeResp
          ? ((await writeResp.json()) as {
              file?: WorkspaceFile;
              files?: WorkspaceFile[];
              cwd?: string;
            })
          : null;
        if (writeResp?.ok && writeData?.files && writeData.file) {
          setFiles(writeData.files);
          mirrorFilesToCloud(sid, writeData.cwd || cwd || '/', writeData.files);
          openFileInStudio(writeData.file);
        } else {
          setSelectedFilePath(savePath);
          setEditingFile({ path: savePath, content: built.code, language: built.language });
        }
      } else {
        setSelectedFilePath(savePath);
        setEditingFile({ path: savePath, content: built.code, language: built.language });
      }

      if (built.language === 'HTML') {
        setPreviewHtml({ path: savePath, html: built.code });
        setStudioTab('preview');
      } else if (
        built.language === 'JavaScript' ||
        built.language === 'TypeScript' ||
        built.language === 'Python'
      ) {
        setStudioTab('preview');
        void runFileLivePreview(savePath, built.code, built.language);
      } else {
        setStudioTab('editor');
      }

      if (built.verificationReport) {
        setStudioAuditReport(built.verificationReport);
        onSyncReport?.(built.verificationReport);
      }

      setLastBuildMeta({
        title: built.plan.title,
        usageHint: built.usageHint,
        steps: built.plan.steps,
      });

      const ver = built.verificationReport;
      onAppendLines([
        {
          id: `orch-ok-${Date.now()}`,
          kind: 'audit',
          text: `✔ Orkestratör tamamlandı: /${savePath} (${built.language}) · ${ver ? `${ver.verdict} (${ver.findings.length} bulgu)` : 'hazır'}${built.usageHint ? ` — ${built.usageHint}` : ''}`,
          timestamp: nowTimestamp(),
        },
      ]);
      setQuickPrompt('');
    } catch (err) {
      onAppendLines([
        {
          id: `orch-err-${Date.now()}`,
          kind: 'stderr',
          text: `Orkestratör hatası: ${err instanceof Error ? err.message : String(err)}`,
          timestamp: nowTimestamp(),
        },
      ]);
    } finally {
      setQuickBuilding(false);
    }
  };

  const uploadBatchToWorkspace = async (items: Array<{ relativePath: string; file: File }>) => {
    if (!backendAvailable || items.length === 0) return;
    setUploading(true);
    const t0 = performance.now();

    try {
      let sid = sessionId;
      if (!sid) {
        const synced = await syncWorkspaceSession(false);
        sid = synced?.sessionId || '';
      }
      if (!sid) {
        throw new Error('Çalışma alanı oturumu başlatılamadı.');
      }

      const capped = items.slice(0, MAX_UPLOAD_COUNT);
      const clientRejected: Array<{ path: string; reason: string }> = [];
      if (items.length > MAX_UPLOAD_COUNT) {
        clientRejected.push({
          path: 'Toplu seçim',
          reason: `Tek seferde en fazla ${MAX_UPLOAD_COUNT} dosya yüklenir; ilk ${MAX_UPLOAD_COUNT} dosya işlendi.`,
        });
      }

      const decoded = await Promise.all(
        capped.map(async ({ relativePath, file }) => {
          if (file.size > MAX_UPLOAD_FILE_BYTES) {
            clientRejected.push({
              path: relativePath,
              reason: `Boyut (${Math.round(file.size / 1024)} KB) 256 KB sınırını aşıyor.`,
            });
            return null;
          }
          const buf = await file.arrayBuffer();
          const bytes = new Uint8Array(buf);
          if (bytes.includes(0)) {
            clientRejected.push({
              path: relativePath,
              reason: 'İkili (binary) dosya içeriği güvenlik nedeniyle engellendi.',
            });
            return null;
          }
          const text = new TextDecoder('utf-8', { fatal: false }).decode(bytes);
          return { relativePath, content: text };
        })
      );

      const readyFiles = decoded.filter(
        (x): x is { relativePath: string; content: string } => x !== null
      );

      if (readyFiles.length === 0) {
        onAppendLines(
          clientRejected.map((r, idx) => ({
            id: `up-crej-${Date.now()}-${idx}`,
            kind: 'stderr',
            text: `Yüklenemedi (${r.path}): ${r.reason}`,
            timestamp: nowTimestamp(),
          }))
        );
        return;
      }

      const headers = await getAuthorizedHeaders();
      if (!headers) {
        throw new Error('Dosya yüklemek için Google hesabınızla oturum açmalısınız.');
      }

      const resp = await fetch('/api/terminal/upload', {
        method: 'POST',
        headers,
        body: JSON.stringify({
          sessionId: sid,
          files: readyFiles,
        }),
      });
      const data = (await resp.json()) as TerminalUploadResponse & { error?: string };
      if (!resp.ok) {
        throw new Error(data.error || 'Dosya yükleme başarısız oldu.');
      }

      const elapsedMs = Math.max(1, Math.round(performance.now() - t0));
      persistSessionId(data.sessionId, firebaseUser?.uid);
      setFiles(data.files);
      mirrorFilesToCloud(data.sessionId, cwd, data.files);
      if (data.uploadedPaths[0]) {
        const firstUploaded = data.files.find((f) => f.path === data.uploadedPaths[0]);
        if (firstUploaded) {
          openFileInStudio(firstUploaded);
          setStudioTab('editor');
        } else {
          setSelectedFilePath(data.uploadedPaths[0]);
        }
      }

      const kb = (data.totalBytes / 1024).toFixed(1);
      setLastUploadBadge(`${data.uploadedCount} dosya · ${kb} KB · ${elapsedMs} ms`);

      const logEntries: TerminalLine[] = [];
      if (data.uploadedCount > 0) {
        logEntries.push({
          id: `up-ok-${Date.now()}`,
          kind: 'audit',
          text: `✔ İzinli yükleme tamamlandı: ${data.uploadedCount} dosya (${kb} KB, ${elapsedMs} ms) -> ${data.uploadedPaths.join(', ')}`,
          timestamp: nowTimestamp(),
        });
      }
      [...clientRejected, ...data.rejected].forEach((rej, idx) => {
        logEntries.push({
          id: `up-rej-${Date.now()}-${idx}`,
          kind: 'stderr',
          text: `Reddedildi (${rej.path}): ${rej.reason}`,
          timestamp: nowTimestamp(),
        });
      });
      if (logEntries.length > 0) {
        onAppendLines(logEntries);
      }
    } catch (err) {
      onAppendLines([
        {
          id: `up-err-${Date.now()}`,
          kind: 'stderr',
          text: `Dosya yükleme hatası: ${err instanceof Error ? err.message : String(err)}`,
          timestamp: nowTimestamp(),
        },
      ]);
    } finally {
      setUploading(false);
    }
  };

  const openFilePickerWithPermission = async () => {
    const win = window as WindowWithPickers;
    if (typeof win.showOpenFilePicker === 'function') {
      try {
        const handles = await win.showOpenFilePicker({ multiple: true });
        const picked = await Promise.all(
          handles.slice(0, MAX_UPLOAD_COUNT).map(async (h) => {
            const f = await h.getFile();
            return { relativePath: f.name, file: f };
          })
        );
        await uploadBatchToWorkspace(picked);
        return;
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') return;
      }
    }
    fileInputRef.current?.click();
  };

  const openFolderPickerWithPermission = async () => {
    const win = window as WindowWithPickers;
    if (typeof win.showDirectoryPicker === 'function') {
      try {
        const rootHandle = await win.showDirectoryPicker({ mode: 'read' });
        const collected: Array<{ relativePath: string; file: File }> = [];
        const walk = async (handle: DirectoryPickerHandle, prefix: string) => {
          if (!handle.values || collected.length >= MAX_UPLOAD_COUNT) return;
          for await (const entry of handle.values()) {
            if (collected.length >= MAX_UPLOAD_COUNT) break;
            if (entry.kind === 'directory') {
              if (SKIP_FOLDER_NAMES.has(entry.name)) continue;
              await walk(entry, `${prefix}${entry.name}/`);
            } else if (entry.kind === 'file' && entry.getFile) {
              const f = await entry.getFile();
              collected.push({ relativePath: `${prefix}${entry.name}`, file: f });
            }
          }
        };
        await walk(rootHandle, `${rootHandle.name}/`);
        await uploadBatchToWorkspace(collected);
        return;
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') return;
      }
    }
    folderInputRef.current?.click();
  };

  const requestExternalUpload = (mode: 'files' | 'folder') => {
    if (!backendAvailable || uploading) return;
    if (filePermissionGranted) {
      if (mode === 'files') void openFilePickerWithPermission();
      else void openFolderPickerWithPermission();
      return;
    }
    setPermissionModalMode(mode);
  };

  const handleConfirmPermission = () => {
    const mode = permissionModalMode;
    setPermissionModalMode(null);
    setFilePermissionGranted(true);
    if (mode === 'drop' && pendingDropFiles.length > 0) {
      const items = pendingDropFiles;
      setPendingDropFiles([]);
      void uploadBatchToWorkspace(items);
      return;
    }
    if (mode === 'files') {
      void openFilePickerWithPermission();
    } else if (mode === 'folder') {
      void openFolderPickerWithPermission();
    }
  };

  const handleCancelPermission = () => {
    setPermissionModalMode(null);
    setPendingDropFiles([]);
  };

  const handleDropFiles = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDraggingFiles(false);
    if (!backendAvailable || uploading) return;
    const dropped = Array.from(e.dataTransfer.files || []).map((f) => ({
      relativePath: f.webkitRelativePath || f.name,
      file: f,
    }));
    if (dropped.length === 0) return;

    if (filePermissionGranted) {
      void uploadBatchToWorkspace(dropped);
    } else {
      setPendingDropFiles(dropped);
      setPermissionModalMode('drop');
    }
  };

  const runShellCommand = async (rawCommand: string) => {
    const trimmed = rawCommand.trim();
    if (!trimmed || running) return;

    const ts = nowTimestamp();
    if (!backendAvailable) {
      onAppendLines([
        {
          id: `term-nobackend-${Date.now()}`,
          kind: 'stderr',
          text: 'Sunucu bağlantısı bulunamadı. Terminal komutları yalnızca izole sunucuda çalıştırılır.',
          timestamp: ts,
        },
      ]);
      return;
    }

    setRunning(true);
    setCmdHistory((prev) =>
      prev[prev.length - 1] === trimmed ? prev : [...prev.slice(-49), trimmed]
    );
    setHistoryIndex(-1);

    onAppendLines([
      {
        id: `term-cmd-${Date.now()}`,
        kind: 'cmd',
        text: `${cwd === '/' ? '~' : cwd} $ ${trimmed}`,
        timestamp: ts,
      },
    ]);

    try {
      const headers = await getAuthorizedHeaders();
      if (!headers) {
        throw new Error('Terminal komutları için Google hesabınızla oturum açmalısınız.');
      }
      let sid = sessionId;
      if (!sid) {
        const synced = await syncWorkspaceSession(false);
        sid = synced?.sessionId || '';
      }
      if (!sid) {
        throw new Error('Çalışma alanı oturumu oluşturulamadı.');
      }

      const prevFingerprint = filesFingerprint(files);
      const resp = await fetch('/api/terminal/exec', {
        method: 'POST',
        headers,
        body: JSON.stringify({
          sessionId: sid,
          command: trimmed,
          activeEditorCode: originalCode.trim() ? originalCode : undefined,
          activeEditorLanguage: detectedLanguage || 'auto',
        }),
      });

      const data = (await resp.json()) as TerminalExecResponse & { error?: string };
      if (!resp.ok) {
        throw new Error(data.error || 'Terminal komutu çalıştırılamadı.');
      }

      const nextFiles = data.files || [];
      persistSessionId(data.sessionId, firebaseUser?.uid);
      setCwd(data.cwd || '/');
      setFiles(nextFiles);
      if (editingFile && !nextFiles.some((f) => f.path === editingFile.path)) {
        setEditingFile(null);
      }
      if (previewHtml && !nextFiles.some((f) => f.path === previewHtml.path)) {
        setPreviewHtml(null);
      }
      if (
        filesFingerprint(nextFiles) !== prevFingerprint ||
        data.outputKind === 'files' ||
        data.outputKind === 'fix' ||
        data.outputKind === 'build'
      ) {
        mirrorFilesToCloud(data.sessionId, data.cwd || '/', nextFiles);
      }
      setLastDurationMs(data.durationMs);
      setLastExitCode(data.exitCode);

      if (data.clearScreen) {
        onClearLines();
        return;
      }

      const newEntries: TerminalLine[] = [];
      const resTs = nowTimestamp();
      if (data.stdout) {
        data.stdout.split('\n').forEach((line, idx) => {
          newEntries.push({
            id: `term-out-${Date.now()}-${idx}`,
            kind:
              data.outputKind === 'analysis' || data.outputKind === 'test' || data.outputKind === 'fix'
                ? line.startsWith('✔') || line.startsWith('===')
                  ? 'audit'
                  : 'stdout'
                : 'stdout',
            text: line,
            timestamp: resTs,
          });
        });
      }
      if (data.stderr) {
        data.stderr.split('\n').forEach((line, idx) => {
          newEntries.push({
            id: `term-err-${Date.now()}-${idx}`,
            kind: 'stderr',
            text: line,
            timestamp: resTs,
          });
        });
      }

      if (data.analysisReport) {
        setStudioAuditReport(data.analysisReport);
        onSyncReport?.(data.analysisReport);
        if (data.outputKind === 'analysis') {
          setStudioTab('audit');
        }
      }

      if (data.buildResult?.code) {
        const builtPath = data.buildResult.filename.replace(/^\/+/, '');
        setSelectedFilePath(builtPath);
        setEditingFile({
          path: builtPath,
          content: data.buildResult.code,
          language: data.buildResult.language,
        });
        if (data.buildResult.verificationReport) {
          setStudioAuditReport(data.buildResult.verificationReport);
          onSyncReport?.(data.buildResult.verificationReport);
        }
      }

      if (data.editorLoad) {
        newEntries.push({
          id: `term-edload-${Date.now()}`,
          kind: 'audit',
          text: `"${data.editorLoad.path}" Analiz editörüne yüklendi.`,
          timestamp: resTs,
        });
        onAppendLines(newEntries);
        onLoadCodeToEditor(data.editorLoad.code, data.editorLoad.language);
        return;
      }

      if (data.previewHtml) {
        setPreviewHtml(data.previewHtml);
        setStudioTab('preview');
      }

      if (newEntries.length > 0) {
        onAppendLines(newEntries);
      }
    } catch (err) {
      onAppendLines([
        {
          id: `term-fail-${Date.now()}`,
          kind: 'stderr',
          text: `Hata: ${err instanceof Error ? err.message : String(err)}`,
          timestamp: nowTimestamp(),
        },
      ]);
    } finally {
      setRunning(false);
    }
  };

  const runEditorSnippetInSandbox = async (label: string, codeToRun: string) => {
    const ts = nowTimestamp();
    if (!backendAvailable || !codeToRun.trim() || running) return;

    setRunning(true);
    onAppendLines([
      {
        id: `exec-start-${Date.now()}`,
        kind: 'cmd',
        text: `${label} (${targetLang}) izole sandbox'ta çalıştırılıyor...`,
        timestamp: ts,
      },
    ]);

    try {
      const authHeaders = await getAuthorizedHeaders();
      if (!authHeaders) {
        throw new Error('Terminal kodunu çalıştırmak için doğrulanmış e-posta hesabıyla giriş yapın.');
      }
      const resp = await fetch('/api/execute', {
        method: 'POST',
        headers: authHeaders,
        body: JSON.stringify({ code: codeToRun, language: targetLang, timeoutMs: 2000 }),
      });
      const data = (await resp.json()) as ExecuteApiResponse;
      if (!resp.ok) {
        throw new Error(data.error || 'Çalıştırma başarısız oldu.');
      }
      setLastDurationMs(data.durationMs);
      setLastExitCode(data.exitCode ?? (data.ok ? 0 : 1));

      const entries: TerminalLine[] = [];
      if (data.notRunReason) {
        entries.push({
          id: `exec-notrun-${Date.now()}`,
          kind: 'audit',
          text: `Çalıştırılamadı: ${data.notRunReason}`,
          timestamp: ts,
        });
      } else {
        if (data.stdout) {
          data.stdout.split('\n').forEach((line, idx) =>
            entries.push({
              id: `exec-out-${Date.now()}-${idx}`,
              kind: 'stdout',
              text: line,
              timestamp: ts,
            })
          );
        }
        if (data.stderr) {
          data.stderr.split('\n').forEach((line, idx) =>
            entries.push({
              id: `exec-err-${Date.now()}-${idx}`,
              kind: 'stderr',
              text: line,
              timestamp: ts,
            })
          );
        }
        entries.push({
          id: `exec-done-${Date.now()}`,
          kind: data.ok ? 'audit' : 'stderr',
          text: `${label} · ${data.runtimeName} · çıkış: ${data.exitCode ?? '—'} · süre: ${data.durationMs} ms`,
          timestamp: ts,
        });
      }
      onAppendLines(entries);
    } catch (err) {
      onAppendLines([
        {
          id: `exec-err-${Date.now()}`,
          kind: 'stderr',
          text: `Çalıştırma hatası: ${err instanceof Error ? err.message : String(err)}`,
          timestamp: ts,
        },
      ]);
    } finally {
      setRunning(false);
    }
  };

  const handleCreateFile = async (e: FormEvent) => {
    e.preventDefault();
    const cleaned = newFilePath.trim();
    if (!cleaned || !backendAvailable) return;
    let sid = sessionId;
    if (!sid) {
      const synced = await syncWorkspaceSession(false);
      sid = synced?.sessionId || '';
    }
    if (!sid) return;

    setSavingFile(true);
    try {
      const headers = await getAuthorizedHeaders();
      if (!headers) {
        throw new Error('Dosya oluşturmak için oturum açmanız gerekir.');
      }
      const resp = await fetch('/api/terminal/file', {
        method: 'POST',
        headers,
        body: JSON.stringify({
          sessionId: sid,
          path: cleaned,
          content: newFileContent,
        }),
      });
      const data = (await resp.json()) as {
        file: WorkspaceFile;
        files: WorkspaceFile[];
        cwd?: string;
        error?: string;
      };
      if (!resp.ok) {
        throw new Error(data.error || 'Dosya oluşturulamadı.');
      }
      setFiles(data.files);
      mirrorFilesToCloud(sid, data.cwd || cwd, data.files);
      openFileInStudio(data.file);
      setStudioTab('editor');
      setShowNewFileForm(false);
      onAppendLines([
        {
          id: `term-newf-${Date.now()}`,
          kind: 'audit',
          text: `Yeni dosya oluşturuldu: ${data.file.path} (${data.file.language})`,
          timestamp: nowTimestamp(),
        },
      ]);
    } catch (err) {
      onAppendLines([
        {
          id: `term-newf-err-${Date.now()}`,
          kind: 'stderr',
          text: `Dosya oluşturma hatası: ${err instanceof Error ? err.message : String(err)}`,
          timestamp: nowTimestamp(),
        },
      ]);
    } finally {
      setSavingFile(false);
    }
  };

  const handleSaveEditedFile = async (overrideContent?: string) => {
    if (!editingFile || !sessionId || !backendAvailable) return;
    const contentToSave = overrideContent !== undefined ? overrideContent : editingFile.content;
    setSavingFile(true);
    try {
      const headers = await getAuthorizedHeaders();
      if (!headers) {
        throw new Error('Dosya kaydetmek için oturum açmanız gerekir.');
      }
      const resp = await fetch('/api/terminal/file', {
        method: 'POST',
        headers,
        body: JSON.stringify({
          sessionId,
          path: editingFile.path,
          content: contentToSave,
        }),
      });
      const data = (await resp.json()) as {
        file: WorkspaceFile;
        files: WorkspaceFile[];
        cwd?: string;
        error?: string;
      };
      if (!resp.ok) {
        throw new Error(data.error || 'Dosya kaydedilemedi.');
      }
      setFiles(data.files);
      mirrorFilesToCloud(sessionId, data.cwd || cwd, data.files);
      setEditingFile({ path: data.file.path, content: data.file.content, language: data.file.language });
      if (data.file.language === 'HTML') {
        setPreviewHtml({ path: data.file.path, html: data.file.content });
      }
      setSavedNotice(`${data.file.path} kaydedildi`);
      window.setTimeout(() => setSavedNotice(null), 2000);
    } catch (err) {
      onAppendLines([
        {
          id: `term-save-err-${Date.now()}`,
          kind: 'stderr',
          text: `Kaydetme hatası: ${err instanceof Error ? err.message : String(err)}`,
          timestamp: nowTimestamp(),
        },
      ]);
    } finally {
      setSavingFile(false);
    }
  };

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (!commandInput.trim() || running) return;
    const cmd = commandInput;
    setCommandInput('');
    void runShellCommand(cmd);
  };

  const handleInputKeyDown = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'ArrowUp') {
      if (cmdHistory.length === 0) return;
      e.preventDefault();
      const nextIdx =
        historyIndex === -1 ? cmdHistory.length - 1 : Math.max(0, historyIndex - 1);
      setHistoryIndex(nextIdx);
      setCommandInput(cmdHistory[nextIdx] || '');
      return;
    }

    if (e.key === 'ArrowDown') {
      if (historyIndex === -1) return;
      e.preventDefault();
      const nextIdx = historyIndex + 1;
      if (nextIdx >= cmdHistory.length) {
        setHistoryIndex(-1);
        setCommandInput('');
      } else {
        setHistoryIndex(nextIdx);
        setCommandInput(cmdHistory[nextIdx] || '');
      }
      return;
    }

    if (e.key === 'Tab') {
      e.preventDefault();
      const val = commandInput;
      const parts = val.split(/\s+/);
      const endsWithSpace = /\s$/.test(val);
      const currentToken = endsWithSpace ? '' : parts[parts.length - 1] || '';

      if (parts.length <= 1 && !endsWithSpace) {
        const matches = TERMINAL_COMMANDS.filter((c) => c.startsWith(currentToken.toLowerCase()));
        if (matches.length === 1) {
          setCommandInput(`${matches[0]} `);
        } else if (matches.length > 1) {
          onAppendLines([
            {
              id: `term-tab-${Date.now()}`,
              kind: 'system',
              text: `Komut önerileri: ${matches.join('  ')}`,
              timestamp: nowTimestamp(),
            },
          ]);
        }
      } else {
        const candidates = files.map((f) => f.path);
        const matches = candidates.filter((p) =>
          p.toLowerCase().startsWith(currentToken.toLowerCase())
        );
        if (matches.length === 1) {
          const prefix = endsWithSpace
            ? val
            : val.slice(0, val.length - currentToken.length);
          setCommandInput(`${prefix}${matches[0]}`);
        } else if (matches.length > 1) {
          onAppendLines([
            {
              id: `term-tabf-${Date.now()}`,
              kind: 'system',
              text: `Dosya önerileri: ${matches.join('  ')}`,
              timestamp: nowTimestamp(),
            },
          ]);
        }
      }
    }
  };

  const runQuickActionForFile = (verb: string) => {
    const target = selectedFilePath || files[0]?.path;
    if (!target) {
      setCommandInput(`${verb} `);
      inputRef.current?.focus();
      return;
    }
    void runShellCommand(`${verb} ${target}`);
  };

  const runByFileRuntime = (file: WorkspaceFile) => {
    if (file.language === 'Python') {
      void runShellCommand(`python3 ${file.path}`);
    } else if (file.language === 'TypeScript') {
      void runShellCommand(`ts ${file.path}`);
    } else if (file.language === 'HTML') {
      setPreviewHtml({ path: file.path, html: file.content });
      setStudioTab('preview');
      void runShellCommand(`preview ${file.path}`);
    } else if (file.language === 'JavaScript') {
      void runShellCommand(`node ${file.path}`);
    } else {
      void runShellCommand(`analiz ${file.path}`);
    }
  };

  return (
    <div className="flex flex-col gap-4">
      {/* Gizli dosya / klasör seçiciler */}
      <input
        ref={fileInputRef}
        type="file"
        multiple
        accept=".js,.jsx,.ts,.tsx,.py,.sql,.html,.htm,.css,.scss,.json,.md,.txt,.sh,.bash,.csv,.yml,.yaml,.xml"
        className="hidden"
        onChange={(e) => {
          const selected = Array.from(e.target.files || []).map((f) => ({
            relativePath: f.name,
            file: f,
          }));
          e.target.value = '';
          if (selected.length > 0) void uploadBatchToWorkspace(selected);
        }}
      />
      <input
        ref={folderInputRef}
        type="file"
        multiple
        className="hidden"
        onChange={(e) => {
          const selected = Array.from(e.target.files || [])
            .filter((f) => {
              const rel = f.webkitRelativePath || f.name;
              return !rel.split('/').some((seg) => SKIP_FOLDER_NAMES.has(seg));
            })
            .map((f) => ({
              relativePath: f.webkitRelativePath || f.name,
              file: f,
            }));
          e.target.value = '';
          if (selected.length > 0) void uploadBatchToWorkspace(selected);
        }}
      />

      {/* Harici Dosya Erişim İzni Penceresi */}
      {permissionModalMode && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4"
          role="dialog"
          aria-modal="true"
          aria-labelledby="file-permission-title"
        >
          <div className="w-full max-w-md rounded-xl border border-[#E2E5EA] bg-white p-5 shadow-xl">
            <div className="flex items-start gap-3">
              <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-[#EFF6FF] text-[#1D4ED8]">
                <Lock className="h-4 w-4" />
              </div>
              <div className="min-w-0 flex-1">
                <h3 id="file-permission-title" className="text-sm font-semibold text-[#111827]">
                  Harici Dosyalara Erişim İzni
                </h3>
                <p className="mt-1.5 text-xs leading-relaxed text-[#4B5563]">
                  {permissionModalMode === 'drop'
                    ? `Bırakılan ${pendingDropFiles.length} dosya okunup yalnızca bu oturumun izole `
                    : 'Seçeceğiniz dosya veya klasör yalnızca tarayıcınızdan salt okunur okunarak bu oturumun izole '}
                  <span className="font-mono font-medium text-[#111827]">/yuklenenler/</span> dizinine
                  aktarılacaktır.
                </p>
                <ul className="mt-3 space-y-1.5 rounded-lg border border-[#E2E5EA] bg-[#F8FAFC] p-3 text-[11px] text-[#334155]">
                  <li>• Yalnızca seçtiğiniz dosyalar okunur; diğer klasörlere erişilmez.</li>
                  <li>• Tek seferde en fazla {MAX_UPLOAD_COUNT} metin/kod dosyası (dosya başı 256 KB).</li>
                  <li>• İkili (binary) dosyalar ve üst dizin (../) yolları otomatik engellenir.</li>
                </ul>
              </div>
            </div>
            <div className="mt-4 flex items-center justify-end gap-2">
              <button
                type="button"
                onClick={handleCancelPermission}
                className="rounded-lg border border-[#CBD5E1] bg-white px-3.5 py-2 text-xs font-medium text-[#374151] hover:bg-[#F8FAFC]"
              >
                Vazgeç
              </button>
              <button
                type="button"
                onClick={handleConfirmPermission}
                className="rounded-lg bg-[#1D4ED8] px-4 py-2 text-xs font-semibold text-white hover:bg-[#1E40AF]"
              >
                {permissionModalMode === 'drop' ? 'İzin Ver ve Yükle' : 'İzin Ver ve Seç'}
              </button>
            </div>
          </div>
        </div>
      )}

      {authReady && firebaseUser && !firebaseUser.emailVerified && (
        <section className="rounded-xl border border-[#FDE68A] bg-[#FFFBEB] px-4 py-3 text-xs text-[#92400E]">
          Çalışma alanı ve bulut senkronizasyonu için hesabınızın e-posta adresinin doğrulanmış olması gerekir.
        </section>
      )}

      {authReady && !firebaseUser && (
        <section className="rounded-xl border border-[#BFDBFE] bg-[#EFF6FF] p-5">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-start gap-3">
              <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-white text-[#1D4ED8] border border-[#BFDBFE]">
                <Lock className="h-5 w-5" />
              </div>
              <div>
                <h3 className="text-sm font-semibold text-[#0F172A]">
                  Kişisel Çalışma Alanı Kimlik Doğrulaması Gerekli
                </h3>
                <p className="mt-1 max-w-2xl text-xs leading-relaxed text-[#334155]">
                  Terminal oturumunuz ve dosyalarınız başka istemcilerden tamamen izole edilir. Sunucu
                  yeniden başlatılsa dahi dosyalarınızın kalıcı veritabanı ve Firestore hesabınızda
                  korunması için Google hesabınızla oturum açın.
                </p>
              </div>
            </div>
            <button
              type="button"
              disabled={authBusy || !onSignIn}
              onClick={onSignIn}
              className="inline-flex items-center gap-2 whitespace-nowrap shrink-0 rounded-lg bg-[#1D4ED8] px-4 py-2.5 text-xs font-semibold text-white hover:bg-[#1E40AF] disabled:opacity-50"
            >
              {authBusy ? <Loader2 className="h-4 w-4 animate-spin" /> : <LogIn className="h-4 w-4" />}
              <span>Google ile Oturum Aç ve Stüdyoyu Başlat</span>
            </button>
          </div>
        </section>
      )}

      {/* Üst Başlık ve Hızlı Orkestratör Komut Çubuğu */}
      <section className="rounded-xl border border-[#E2E5EA] bg-white p-4">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#F1F5F9] pb-3.5">
          <div>
            <h2 className="font-display text-lg font-semibold tracking-tight text-[#111827]">
              Tümleşik Geliştirici Stüdyosu (Editör · Orkestratör · İzole Bash)
            </h2>
            <p className="mt-0.5 text-xs text-[#64748B]">
              Tek çalışma alanında doğal dilden kod üretin, A1–A7 ile denetleyip otomatik düzeltin,
              canlı önizleyin ve gerçek Linux Bash (<span className="font-mono">{cwd}</span>) çalıştırın.
              {firebaseUser && (
                <span className="ml-2 font-medium text-[#15803D]">
                  · Sahip: {firebaseUser.email || firebaseUser.uid} (Kalıcı DB{cloudSyncedAt ? ` · Bulut ${cloudSyncedAt}` : ''})
                </span>
              )}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              disabled={uploading || !backendAvailable}
              onClick={() => requestExternalUpload('files')}
              className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-[#CBD5E1] bg-white px-2.5 py-1.5 text-xs font-medium text-[#111827] hover:bg-[#F8FAFC] disabled:opacity-50"
            >
              {uploading ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Upload className="h-3.5 w-3.5 text-[#1D4ED8]" />
              )}
              <span>Dosya Yükle</span>
            </button>

            <button
              type="button"
              disabled={uploading || !backendAvailable}
              onClick={() => requestExternalUpload('folder')}
              className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-[#CBD5E1] bg-white px-2.5 py-1.5 text-xs font-medium text-[#111827] hover:bg-[#F8FAFC] disabled:opacity-50"
            >
              <FolderInput className="h-3.5 w-3.5 text-[#1D4ED8]" />
              <span>Klasör Yükle</span>
            </button>

            <button
              type="button"
              disabled={syncing || !backendAvailable}
              onClick={() => void syncWorkspaceSession(true)}
              className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-[#CBD5E1] bg-white px-2.5 py-1.5 text-xs font-medium text-[#111827] hover:bg-[#F8FAFC] disabled:opacity-50"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${syncing ? 'animate-spin' : ''}`} />
              <span>Senkronla</span>
            </button>

            <button
              type="button"
              disabled={!isSupportedLang || !originalCode.trim() || running || !backendAvailable}
              onClick={() => void runEditorSnippetInSandbox('Orijinal editör kodu', originalCode)}
              className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-[#CBD5E1] bg-white px-2.5 py-1.5 text-xs font-medium text-[#111827] hover:bg-[#F8FAFC] disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5" />
              <span>Orijinali Koş</span>
            </button>

            <button
              type="button"
              disabled={!isSupportedLang || !fixedCode.trim() || running || !backendAvailable}
              onClick={() => void runEditorSnippetInSandbox('Düzeltilmiş kod', fixedCode)}
              className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-[#1D4ED8] bg-[#EFF6FF] px-2.5 py-1.5 text-xs font-semibold text-[#1D4ED8] hover:bg-[#DBEAFE] disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5" />
              <span>Yamayı Koş</span>
            </button>
          </div>
        </div>

        {/* Evrensel Orkestratör Hızlı İstek Çubuğu */}
        <form
          onSubmit={(e) => void handleQuickOrchestrateBuild(e)}
          className="mt-3 flex flex-col gap-2 lg:flex-row lg:items-center"
        >
          <div className="relative flex-1">
            <Sparkles className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-[#1D4ED8]" />
            <input
              type="text"
              value={quickPrompt}
              onChange={(e) => setQuickPrompt(e.target.value)}
              placeholder='Ne isterseniz yazın: "Regex test aracı yap", "XOX oyunu yap", "Python matris çarpımı", "Roket yakıt simülatörü"...'
              className="w-full rounded-lg border border-[#CBD5E1] bg-[#F8FAFC] py-2 pl-9 pr-3 text-xs text-[#111827] placeholder:text-[#64748B] focus:border-[#1D4ED8] focus:bg-white focus:outline-none"
            />
          </div>

          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <select
              value={quickEngineMode}
              onChange={(e) => setQuickEngineMode(e.target.value as AnalysisEngineMode)}
              aria-label="Orkestratör motoru"
              className="rounded-lg border border-[#CBD5E1] bg-white px-2.5 py-2 text-xs text-[#111827] focus:border-[#1D4ED8] focus:outline-none"
            >
              <option value="local">API&apos;siz Yerel</option>
              <option value="hybrid">
                {deepAvailable ? 'Gemini Hibrit' : 'Hibrit (yedekli)'}
              </option>
            </select>

            <select
              value={quickTargetLang}
              onChange={(e) => setQuickTargetLang(e.target.value as BuilderTargetLanguage)}
              aria-label="Hedef dil"
              className="rounded-lg border border-[#CBD5E1] bg-white px-2.5 py-2 text-xs text-[#111827] focus:border-[#1D4ED8] focus:outline-none"
            >
              <option value="auto">Dil: Otomatik</option>
              <option value="HTML">Web / HTML</option>
              <option value="JavaScript">JavaScript</option>
              <option value="TypeScript">TypeScript</option>
              <option value="Python">Python</option>
              <option value="SQL">SQL</option>
            </select>

            <button
              type="submit"
              disabled={quickBuilding || !backendAvailable || quickPrompt.trim().length < 3}
              className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg bg-[#1D4ED8] px-3.5 py-2 text-xs font-semibold text-white hover:bg-[#1E40AF] disabled:opacity-50"
            >
              {quickBuilding ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Hammer className="h-3.5 w-3.5" />
              )}
              <span>{quickBuilding ? 'Orkestratör Çalışıyor...' : 'İnşa Et & Stüdyoya Al'}</span>
            </button>
          </div>
        </form>

        {lastBuildMeta && (
          <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-[#E2E5EA] bg-[#F8FAFC] px-3 py-2 text-[11px] text-[#334155]">
            <div className="truncate">
              <strong className="text-[#111827]">{lastBuildMeta.title}:</strong>{' '}
              {lastBuildMeta.usageHint}
            </div>
            <span className="shrink-0 font-mono text-[#1D4ED8]">
              {lastBuildMeta.steps.length} orkestratör adımı
            </span>
          </div>
        )}
      </section>

      {!backendAvailable && (
        <div className="rounded-lg border border-[#FECACA] bg-[#FEF2F2] px-4 py-3 text-xs text-[#991B1B]">
          Sunucu bağlantısı bulunamadığı için izole çalışma stüdyosu kapalıdır.
        </div>
      )}

      {/* Ana 2 Sütunlu IDE Yerleşimi: Sol Dosya Gezgini + Sağ IDE Aşama & Bash Terminali */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-[270px_minmax(0,1fr)] items-start">
        {/* SOL SÜTUN: Dosya Gezgini & İzinli Yükleme */}
        <aside
          onDragOver={(e) => {
            e.preventDefault();
            if (!isDraggingFiles) setIsDraggingFiles(true);
          }}
          onDragLeave={() => setIsDraggingFiles(false)}
          onDrop={handleDropFiles}
          className={`rounded-xl border bg-white overflow-hidden transition-colors ${
            isDraggingFiles ? 'border-[#1D4ED8] ring-2 ring-[#BFDBFE]' : 'border-[#E2E5EA]'
          }`}
        >
          <div className="flex items-center justify-between border-b border-[#E2E5EA] px-3.5 py-2.5">
            <div className="flex items-center gap-2 text-xs font-semibold text-[#111827]">
              <FolderOpen className="h-4 w-4 text-[#1D4ED8]" />
              <span className="tabular-nums">Dosyalar ({files.length})</span>
            </div>
            <div className="flex items-center gap-1">
              <button
                type="button"
                disabled={uploading || !backendAvailable}
                onClick={() => requestExternalUpload('files')}
                className="inline-flex items-center gap-1 whitespace-nowrap shrink-0 rounded border border-[#CBD5E1] bg-white px-2 py-1 text-[11px] font-medium text-[#1D4ED8] hover:bg-[#EFF6FF] disabled:opacity-50"
                title="Harici dosya yükle"
              >
                <Upload className="h-3 w-3" />
                <span>Yükle</span>
              </button>
              <button
                type="button"
                onClick={() => setShowNewFileForm((v) => !v)}
                className="inline-flex items-center gap-1 whitespace-nowrap shrink-0 rounded border border-[#CBD5E1] bg-white px-2 py-1 text-[11px] font-medium text-[#111827] hover:bg-[#F8FAFC]"
              >
                <FilePlus2 className="h-3.5 w-3.5" />
                <span>Yeni</span>
              </button>
            </div>
          </div>

          <div className="flex items-center justify-between border-b border-[#F1F5F9] bg-[#F8FAFC] px-3.5 py-1.5 text-[11px] text-[#475569]">
            <span className="truncate">
              {filePermissionGranted
                ? 'İzin aktif (salt okunur)'
                : 'Dosya bırakın veya Yükle seçin'}
            </span>
            {lastUploadBadge && (
              <span className="shrink-0 font-mono text-[10px] text-[#15803D] tabular-nums">
                {lastUploadBadge}
              </span>
            )}
          </div>

          {showNewFileForm && (
            <form
              onSubmit={(e) => void handleCreateFile(e)}
              className="border-b border-[#E2E5EA] bg-[#F8FAFC] p-3 flex flex-col gap-2"
            >
              <input
                type="text"
                value={newFilePath}
                onChange={(e) => setNewFilePath(e.target.value)}
                placeholder="projeler/yeni.js"
                className="w-full rounded border border-[#CBD5E1] bg-white px-2.5 py-1.5 font-mono text-xs text-[#111827] focus:border-[#1D4ED8] focus:outline-none"
              />
              <textarea
                rows={4}
                value={newFileContent}
                onChange={(e) => setNewFileContent(e.target.value)}
                placeholder="Dosya içeriği..."
                className="w-full resize-y rounded border border-[#CBD5E1] bg-white p-2 font-mono text-xs text-[#111827] focus:border-[#1D4ED8] focus:outline-none"
              />
              <div className="flex items-center justify-end gap-1.5">
                <button
                  type="button"
                  onClick={() => setShowNewFileForm(false)}
                  className="rounded border border-[#CBD5E1] bg-white px-2.5 py-1 text-[11px] font-medium text-[#475569]"
                >
                  Vazgeç
                </button>
                <button
                  type="submit"
                  disabled={savingFile || !newFilePath.trim()}
                  className="rounded bg-[#1D4ED8] px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-[#1E40AF] disabled:opacity-50"
                >
                  {savingFile ? 'Kaydediliyor...' : 'Oluştur'}
                </button>
              </div>
            </form>
          )}

          <div className="max-h-[640px] overflow-y-auto divide-y divide-[#F1F5F9] lab-scroll">
            {files.length === 0 ? (
              <div className="p-4 text-xs text-[#64748B]">Henüz dosya yok.</div>
            ) : (
              files.map((file) => {
                const isSelected = selectedFilePath === file.path;
                const isRunnable =
                  file.language === 'JavaScript' ||
                  file.language === 'TypeScript' ||
                  file.language === 'Python' ||
                  file.language === 'HTML';
                return (
                  <div
                    key={file.path}
                    className={`group px-3 py-2 transition-colors ${
                      isSelected ? 'bg-[#EFF6FF]' : 'hover:bg-[#F8FAFC]'
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => {
                        openFileInStudio(file);
                        setStudioTab(file.language === 'HTML' ? 'preview' : 'editor');
                      }}
                      className="w-full text-left"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="truncate font-mono text-xs font-medium text-[#111827]">
                          {file.path}
                        </span>
                      </div>
                      <div className="mt-0.5 flex items-center justify-between text-[11px] text-[#64748B] tabular-nums">
                        <span>{file.language}</span>
                        <span>{file.content.length} B</span>
                      </div>
                    </button>

                    <div className="mt-1.5 flex items-center gap-1">
                      {isRunnable && (
                        <button
                          type="button"
                          disabled={running}
                          onClick={() => {
                            openFileInStudio(file);
                            runByFileRuntime(file);
                          }}
                          className="inline-flex items-center gap-1 rounded border border-[#E2E5EA] bg-white px-2 py-0.5 text-[11px] text-[#15803D] hover:border-[#BBF7D0]"
                        >
                          {file.language === 'HTML' ? (
                            <Eye className="h-3 w-3" />
                          ) : (
                            <Play className="h-3 w-3" />
                          )}
                          <span>{file.language === 'HTML' ? 'Önizle' : 'Koş'}</span>
                        </button>
                      )}
                      <button
                        type="button"
                        disabled={running}
                        onClick={() => {
                          openFileInStudio(file);
                          void runShellCommand(`analiz ${file.path}`);
                        }}
                        className="inline-flex items-center gap-1 rounded border border-[#E2E5EA] bg-white px-2 py-0.5 text-[11px] text-[#1D4ED8] hover:border-[#BFDBFE]"
                      >
                        <SearchCode className="h-3 w-3" />
                        <span>Analiz</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => onLoadCodeToEditor(file.content, file.language)}
                        className="inline-flex items-center gap-1 rounded border border-[#E2E5EA] bg-white px-2 py-0.5 text-[11px] text-[#334155] hover:border-[#CBD5E1]"
                        title="Ana Analiz sekmesine yükle"
                      >
                        <Code2 className="h-3 w-3" />
                        <span>Ana</span>
                      </button>
                      <button
                        type="button"
                        disabled={running}
                        onClick={() => void runShellCommand(`rm ${file.path}`)}
                        className="ml-auto inline-flex items-center rounded border border-[#E2E5EA] bg-white p-1 text-[#DC2626] hover:border-[#FECACA]"
                        aria-label={`${file.path} dosyasını sil`}
                      >
                        <Trash2 className="h-3 w-3" />
                      </button>
                    </div>
                  </div>
                );
              })
            )}
          </div>
        </aside>

        {/* SAĞ SÜTUN: Tümleşik IDE Sahnesi + Alt Linux Bash Terminali */}
        <div className="flex flex-col gap-4 min-w-0">
          {/* ORTA IDE SAHNESİ */}
          <section className="overflow-hidden rounded-xl border border-[#E2E5EA] bg-white">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#E2E5EA] bg-[#FAFBFD] px-3.5 py-2">
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => setStudioTab('editor')}
                  className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                    studioTab === 'editor'
                      ? 'bg-[#0F172A] text-white'
                      : 'text-[#475569] hover:bg-[#F1F5F9] hover:text-[#111827]'
                  }`}
                >
                  <FileCode2 className="h-3.5 w-3.5" />
                  <span>Kod Düzenleyici</span>
                </button>
                <button
                  type="button"
                  onClick={() => setStudioTab('audit')}
                  className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                    studioTab === 'audit'
                      ? 'bg-[#0F172A] text-white'
                      : 'text-[#475569] hover:bg-[#F1F5F9] hover:text-[#111827]'
                  }`}
                >
                  <SearchCode className="h-3.5 w-3.5" />
                  <span>
                    Denetim &amp; Fark
                    {studioAuditReport ? ` (${studioAuditReport.findings.length})` : ''}
                  </span>
                </button>
                <button
                  type="button"
                  onClick={() => setStudioTab('preview')}
                  className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                    studioTab === 'preview'
                      ? 'bg-[#0F172A] text-white'
                      : 'text-[#475569] hover:bg-[#F1F5F9] hover:text-[#111827]'
                  }`}
                >
                  <Eye className="h-3.5 w-3.5" />
                  <span>Canlı Önizleme</span>
                </button>
              </div>

              {editingFile && (
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="font-mono text-[11px] text-[#475569] mr-1">
                    {editingFile.path} · {editingFile.language}
                  </span>
                  {savedNotice && (
                    <span className="inline-flex items-center gap-1 text-[11px] font-medium text-[#15803D]">
                      <Check className="h-3.5 w-3.5" />
                      {savedNotice}
                    </span>
                  )}
                  <button
                    type="button"
                    disabled={savingFile}
                    onClick={() => void handleSaveEditedFile()}
                    className="rounded border border-[#CBD5E1] bg-white px-2.5 py-1 text-[11px] font-medium text-[#111827] hover:bg-[#F8FAFC] disabled:opacity-50"
                  >
                    {savingFile ? 'Kaydediliyor...' : 'Kaydet'}
                  </button>
                  <button
                    type="button"
                    disabled={running}
                    onClick={async () => {
                      await handleSaveEditedFile();
                      await runShellCommand(`analiz ${editingFile.path}`);
                    }}
                    className="inline-flex items-center gap-1 rounded bg-[#1D4ED8] px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-[#1E40AF] disabled:opacity-50"
                  >
                    <SearchCode className="h-3 w-3" />
                    <span>Denetle (A1–A7)</span>
                  </button>
                  <button
                    type="button"
                    disabled={running}
                    onClick={async () => {
                      await handleSaveEditedFile();
                      await runShellCommand(`fix ${editingFile.path} --save`);
                    }}
                    className="inline-flex items-center gap-1 rounded border border-[#CBD5E1] bg-white px-2.5 py-1 text-[11px] font-medium text-[#111827] hover:bg-[#F8FAFC] disabled:opacity-50"
                  >
                    <Wrench className="h-3 w-3" />
                    <span>Düzelt (A3)</span>
                  </button>
                </div>
              )}
            </div>

            {studioTab === 'editor' && (
              <div className="bg-[#0F172A] text-[#E2E8F0]">
                {editingFile ? (
                  <div className="flex max-h-[340px] overflow-auto lab-scroll-dark">
                    <div
                      aria-hidden="true"
                      className="select-none border-r border-[#1E293B] bg-[#0B1220] px-3 py-3 text-right font-mono text-xs leading-6 text-[#475569] tabular-nums"
                    >
                      {Array.from({ length: editorLineCount }, (_, i) => (
                        <div key={i}>{i + 1}</div>
                      ))}
                    </div>
                    <textarea
                      value={editingFile.content}
                      spellCheck={false}
                      onChange={(e) =>
                        setEditingFile((prev) =>
                          prev ? { ...prev, content: e.target.value } : null
                        )
                      }
                      className="min-h-[260px] w-full flex-1 resize-none bg-transparent p-3 font-mono text-xs leading-6 text-[#F8FAFC] focus:outline-none"
                      rows={Math.max(11, Math.min(20, editorLineCount))}
                    />
                  </div>
                ) : (
                  <div className="p-6 text-xs text-[#94A3B8]">
                    Sol gezginden bir dosya seçin veya üst çubuktan yeni proje inşa edin.
                  </div>
                )}
              </div>
            )}

            {studioTab === 'audit' && (
              <div className="max-h-[340px] overflow-y-auto p-4 lab-scroll">
                {!studioAuditReport ? (
                  <div className="text-xs text-[#64748B]">
                    Aktif dosya üzerinde A1–A7 çoklu ajan incelemesi başlatmak için sağ üstteki{' '}
                    <strong>Denetle (A1–A7)</strong> düğmesine veya terminalde{' '}
                    <span className="font-mono">analiz</span> komutuna tıklayın.
                  </div>
                ) : (
                  <div className="flex flex-col gap-3">
                    <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-[#E2E5EA] bg-[#F8FAFC] px-3.5 py-2.5 text-xs">
                      <div>
                        <span className="font-semibold text-[#111827]">
                          Karar: {studioAuditReport.verdict}
                        </span>
                        <span className="mx-2 text-[#CBD5E1]">·</span>
                        <span className="font-mono text-[#1D4ED8]">
                          Güven: {studioAuditReport.finalConfidence}
                        </span>
                        <div className="mt-0.5 text-[11px] text-[#475569]">
                          {studioAuditReport.summary}
                        </div>
                      </div>
                      {studioAuditReport.fixedCode &&
                        editingFile &&
                        studioAuditReport.fixedCode !== editingFile.content && (
                          <button
                            type="button"
                            onClick={() => void handleSaveEditedFile(studioAuditReport.fixedCode)}
                            className="rounded bg-[#15803D] px-3 py-1.5 text-[11px] font-semibold text-white hover:bg-[#166534]"
                          >
                            A3 Düzeltmesini Uygula &amp; Kaydet
                          </button>
                        )}
                    </div>

                    {studioAuditReport.findings.length === 0 ? (
                      <div className="rounded-lg border border-[#BBF7D0] bg-[#F0FDF4] px-3.5 py-2.5 text-xs text-[#166534]">
                        ✔ A1–A7 kontrollerinden temiz geçti; hata veya güvenlik açığı bulunmadı.
                      </div>
                    ) : (
                      <div className="divide-y divide-[#F1F5F9] rounded-lg border border-[#E2E5EA]">
                        {studioAuditReport.findings.map((f) => (
                          <div key={f.id} className="p-3 text-xs">
                            <div className="flex items-center justify-between gap-2">
                              <span className="font-semibold text-[#111827]">{f.title}</span>
                              <span className="font-mono text-[11px] text-[#64748B] tabular-nums">
                                Satır {f.line} · {f.severity.toUpperCase()}
                              </span>
                            </div>
                            <p className="mt-1 text-[11px] text-[#475569]">{f.rootCause}</p>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}

            {studioTab === 'preview' && (
              <div>
                {editingFile && editingFile.language === 'HTML' ? (
                  <div>
                    <div className="flex items-center justify-between border-b border-[#E2E5EA] bg-[#F8FAFC] px-3.5 py-2 text-xs">
                      <span className="flex items-center gap-1.5 font-medium text-[#111827]">
                        <ShieldCheck className="h-3.5 w-3.5 text-[#15803D]" />
                        İzole Önizleme: <span className="font-mono text-[#1D4ED8]">{editingFile.path}</span>
                      </span>
                      <span className="text-[11px] text-[#64748B]">sandbox=&quot;allow-scripts&quot;</span>
                    </div>
                    <iframe
                      title={`Önizleme: ${editingFile.path}`}
                      sandbox="allow-scripts"
                      srcDoc={editingFile.content}
                      className="h-[420px] w-full border-0 bg-white"
                    />
                  </div>
                ) : editingFile &&
                  (editingFile.language === 'JavaScript' ||
                    editingFile.language === 'TypeScript' ||
                    editingFile.language === 'Python') ? (
                  <div className="bg-[#0F172A] text-[#E2E8F0] min-h-[340px]">
                    <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#1E293B] px-3.5 py-2 text-xs">
                      <span className="font-mono text-[#38BDF8]">
                        {editingFile.path} ({editingFile.language}) · İzole Sandbox Önizlemesi
                      </span>
                      <button
                        type="button"
                        disabled={studioExecPreview?.running}
                        onClick={() =>
                          void runFileLivePreview(
                            editingFile.path,
                            editingFile.content,
                            editingFile.language as 'JavaScript' | 'TypeScript' | 'Python'
                          )
                        }
                        className="inline-flex items-center gap-1.5 rounded bg-[#1D4ED8] px-3 py-1 text-xs font-semibold text-white hover:bg-[#1E40AF] disabled:opacity-50"
                      >
                        <Play className="h-3 w-3" />
                        <span>{studioExecPreview?.running ? 'Çalıştırılıyor...' : 'Şimdi Çalıştır'}</span>
                      </button>
                    </div>
                    <div className="p-4 space-y-3 font-mono text-xs">
                      {studioExecPreview && studioExecPreview.path === editingFile.path ? (
                        <>
                          <div className="text-[11px] text-[#94A3B8]">
                            Çıkış: {studioExecPreview.exitCode ?? '—'} · Süre: {studioExecPreview.durationMs ?? '—'} ms
                          </div>
                          <pre className="rounded border border-[#1E293B] bg-[#0B1220] p-3 max-h-[240px] overflow-auto whitespace-pre-wrap text-[#86EFAC]">
                            {studioExecPreview.stdout || '(Standart çıktı boş)'}
                          </pre>
                          {studioExecPreview.stderr && (
                            <pre className="rounded border border-[#7F1D1D] bg-[#450A0A] p-3 max-h-[160px] overflow-auto whitespace-pre-wrap text-[#FECACA]">
                              {studioExecPreview.stderr}
                            </pre>
                          )}
                        </>
                      ) : (
                        <p className="text-[#94A3B8]">
                          Bu dosyanın canlı çıktısını görmek için sağ üstteki <strong>Şimdi Çalıştır</strong> düğmesine basın.
                        </p>
                      )}
                    </div>
                  </div>
                ) : previewHtml ? (
                  <div>
                    <div className="flex items-center justify-between border-b border-[#E2E5EA] bg-[#F8FAFC] px-3.5 py-2 text-xs">
                      <span className="flex items-center gap-1.5 font-medium text-[#111827]">
                        <ShieldCheck className="h-3.5 w-3.5 text-[#15803D]" />
                        İzole Önizleme: <span className="font-mono text-[#1D4ED8]">{previewHtml.path}</span>
                      </span>
                      <span className="text-[11px] text-[#64748B]">sandbox=&quot;allow-scripts&quot;</span>
                    </div>
                    <iframe
                      title={`Önizleme: ${previewHtml.path}`}
                      sandbox="allow-scripts"
                      srcDoc={previewHtml.html}
                      className="h-[420px] w-full border-0 bg-white"
                    />
                  </div>
                ) : (
                  <div className="p-6 text-xs text-[#64748B]">
                    Önizlenecek dosya seçilmedi. Üst çubuktan herhangi bir web uygulaması, Python veya JS/TS modülü isteyin.
                  </div>
                )}
              </div>
            )}
          </section>

          {/* ALT ENTEGRE LİNUX BASH TERMİNALİ */}
          <section className="overflow-hidden rounded-xl border border-[#1E293B] bg-[#0F172A] text-[#E2E8F0]">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#1E293B] bg-[#0B1220] px-3.5 py-2 text-xs text-[#94A3B8]">
              <div className="flex items-center gap-2 font-mono">
                <TerminalIcon className="h-3.5 w-3.5 text-[#38BDF8]" />
                <span className="text-[#E2E8F0]">bash@izole:{cwd}</span>
                {selectedFilePath && (
                  <span className="hidden sm:inline text-[#64748B]">· hedef: {selectedFilePath}</span>
                )}
              </div>
              <div className="flex items-center gap-3 font-mono tabular-nums">
                {lastDurationMs !== null && (
                  <span>
                    çıkış: {lastExitCode ?? 0} · {lastDurationMs} ms
                  </span>
                )}
                <span>{lines.length} satır</span>
                <button
                  type="button"
                  onClick={() => setTerminalExpanded((v) => !v)}
                  className="text-[#94A3B8] hover:text-white"
                  title={terminalExpanded ? 'Terminali küçült' : 'Terminali genişlet'}
                >
                  {terminalExpanded ? (
                    <Minimize2 className="h-3.5 w-3.5" />
                  ) : (
                    <Maximize2 className="h-3.5 w-3.5" />
                  )}
                </button>
                <button
                  type="button"
                  onClick={onClearLines}
                  className="text-[#94A3B8] hover:text-[#FCA5A5]"
                  title="Ekranı temizle"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-1.5 border-b border-[#1E293B] bg-[#111C33] px-3 py-1.5">
              {[
                { label: 'ls -la', run: () => void runShellCommand('ls -la') },
                { label: 'git status', run: () => void runShellCommand('git status') },
                { label: 'npm --version', run: () => void runShellCommand('npm --version') },
                { label: 'tree', run: () => void runShellCommand('tree') },
                { label: 'analiz', run: () => runQuickActionForFile('analiz') },
                { label: 'test', run: () => runQuickActionForFile('test') },
                { label: 'fix --save', run: () => runQuickActionForFile('fix --save') },
                { label: 'ast', run: () => runQuickActionForFile('ast') },
                { label: 'node', run: () => runQuickActionForFile('node') },
                { label: 'python3', run: () => runQuickActionForFile('python3') },
                { label: 'tsc', run: () => runQuickActionForFile('tsc') },
                { label: 'pkg list', run: () => void runShellCommand('pkg list') },
                { label: 'help', run: () => void runShellCommand('help') },
              ].map((btn) => (
                <button
                  key={btn.label}
                  type="button"
                  disabled={running || !backendAvailable}
                  onClick={btn.run}
                  className="whitespace-nowrap shrink-0 rounded border border-[#334155] bg-[#0F172A] px-2 py-0.5 font-mono text-[11px] text-[#CBD5E1] hover:border-[#38BDF8] hover:text-white disabled:opacity-50"
                >
                  {btn.label}
                </button>
              ))}
            </div>

            <div
              ref={scrollContainerRef}
              className={`${
                terminalExpanded ? 'h-[420px]' : 'h-[240px]'
              } overflow-y-auto p-3.5 font-mono text-xs leading-relaxed transition-all lab-scroll-dark`}
            >
              {lines.length === 0 ? (
                <div className="text-[#64748B]">
                  Linux Bash kabuğu hazır. Komut listesi için{' '}
                  <span className="text-[#93C5FD]">help</span>, boru hattı için{' '}
                  <span className="text-[#93C5FD]">ls -la | wc -l</span> veya analiz için{' '}
                  <span className="text-[#93C5FD]">analiz ornekler/sepet_hatali.js</span> yazın.
                </div>
              ) : (
                <div className="flex flex-col gap-1">
                  {lines.map((line) => {
                    let colorClass = 'text-[#E2E8F0]';
                    if (line.kind === 'cmd') {
                      colorClass = 'text-[#93C5FD] font-semibold';
                    } else if (line.kind === 'stdout') {
                      colorClass = 'text-[#E2E8F0]';
                    } else if (line.kind === 'stderr') {
                      colorClass = 'text-[#FCA5A5]';
                    } else if (line.kind === 'audit') {
                      colorClass = 'text-[#86EFAC]';
                    } else {
                      colorClass = 'text-[#94A3B8]';
                    }
                    return (
                      <div key={line.id} className="flex items-start gap-3">
                        <span className="shrink-0 select-none text-[#475569] tabular-nums">
                          {line.timestamp}
                        </span>
                        <span className={`${colorClass} whitespace-pre-wrap break-words min-w-0 flex-1`}>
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
              className="flex flex-col gap-2 border-t border-[#1E293B] bg-[#0B1220] p-2.5 sm:flex-row sm:items-center"
            >
              <span className="shrink-0 font-mono text-xs text-[#38BDF8] select-none">
                {cwd === '/' ? '~' : cwd} $
              </span>
              <input
                ref={inputRef}
                type="text"
                value={commandInput}
                onChange={(e) => setCommandInput(e.target.value)}
                onKeyDown={handleInputKeyDown}
                placeholder='Bash veya ajan komutu (ör. grep -rn SELECT ornekler | wc -l, git init, analiz ...)'
                className="flex-1 rounded border border-[#334155] bg-[#0F172A] px-3 py-1.5 font-mono text-xs text-[#F8FAFC] placeholder:text-[#64748B] focus:border-[#3B82F6] focus:outline-none"
              />
              <button
                type="submit"
                disabled={running || !backendAvailable || !commandInput.trim()}
                className="inline-flex items-center justify-center gap-1.5 whitespace-nowrap shrink-0 rounded bg-[#2563EB] px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-[#1D4ED8] disabled:opacity-50"
              >
                {running && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                <span>{running ? 'Çalışıyor...' : 'Çalıştır'}</span>
              </button>
            </form>
          </section>

          <div className="flex items-center gap-2 rounded-xl border border-[#E2E5EA] bg-white px-4 py-2.5 text-xs text-[#4B5563]">
            <ShieldCheck className="h-4 w-4 shrink-0 text-[#15803D]" />
            <span>
              <strong>İzolasyon:</strong> Her oturum geçici bir klasöre hapsedilir; sunucu sistem
              yolları (<span className="font-mono">/etc</span>, <span className="font-mono">/app</span>
              ), kök dışı <span className="font-mono">..</span> ve gizli anahtarlar kabuğa aktarılmaz.
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}
