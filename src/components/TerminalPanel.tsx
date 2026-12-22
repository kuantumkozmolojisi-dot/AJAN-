import {
  useEffect,
  useRef,
  useState,
  type DragEvent,
  type FormEvent,
  type KeyboardEvent,
} from 'react';
import {
  Check,
  Code2,
  Eye,
  FilePlus2,
  FolderInput,
  FolderOpen,
  Loader2,
  Lock,
  Pencil,
  Play,
  RefreshCw,
  SearchCode,
  ShieldCheck,
  Terminal as TerminalIcon,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import type {
  TerminalExecResponse,
  TerminalUploadResponse,
  WorkspaceFile,
} from '../../shared/contracts';
import type { TerminalLine } from '../types';

const SHELL_SESSION_STORAGE_KEY = 'ajan_shell_session_v1';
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

interface TerminalPanelProps {
  lines: TerminalLine[];
  originalCode: string;
  fixedCode: string;
  detectedLanguage: string;
  backendAvailable: boolean;
  onAppendLines: (newLines: TerminalLine[]) => void;
  onClearLines: () => void;
  onLoadCodeToEditor: (code: string, language: string) => void;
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

export function TerminalPanel({
  lines,
  originalCode,
  fixedCode,
  detectedLanguage,
  backendAvailable,
  onAppendLines,
  onClearLines,
  onLoadCodeToEditor,
  pendingFileToSync,
  onConsumedPendingFile,
}: TerminalPanelProps) {
  const [sessionId, setSessionId] = useState<string>(() => {
    try {
      return localStorage.getItem(SHELL_SESSION_STORAGE_KEY) || '';
    } catch {
      return '';
    }
  });
  const [cwd, setCwd] = useState<string>('/');
  const [files, setFiles] = useState<WorkspaceFile[]>([]);
  const [selectedFilePath, setSelectedFilePath] = useState<string>('ornekler/sepet_hatali.js');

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
    'console.log("Merhaba Ajan Kabuğu");\n'
  );

  // Harici dosya/klasör erişim izni ve hızlı toplu yükleme durumları
  const [filePermissionGranted, setFilePermissionGranted] = useState<boolean>(false);
  const [permissionModalMode, setPermissionModalMode] = useState<'files' | 'folder' | 'drop' | null>(null);
  const [pendingDropFiles, setPendingDropFiles] = useState<Array<{ relativePath: string; file: File }>>([]);
  const [uploading, setUploading] = useState<boolean>(false);
  const [isDraggingFiles, setIsDraggingFiles] = useState<boolean>(false);
  const [lastUploadBadge, setLastUploadBadge] = useState<string | null>(null);

  const [editingFile, setEditingFile] = useState<{ path: string; content: string } | null>(null);
  const [savingFile, setSavingFile] = useState<boolean>(false);
  const [savedNotice, setSavedNotice] = useState<string | null>(null);
  const [previewHtml, setPreviewHtml] = useState<{ path: string; html: string } | null>(null);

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

  const persistSessionId = (id: string) => {
    setSessionId(id);
    try {
      localStorage.setItem(SHELL_SESSION_STORAGE_KEY, id);
    } catch {
      // Depolama engelliyse sessizce geç
    }
  };

  const syncWorkspaceSession = async (announce = false) => {
    if (!backendAvailable) return null;
    setSyncing(true);
    try {
      const resp = await fetch('/api/terminal/session', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          sessionId: sessionId || undefined,
          activeEditorCode: originalCode.trim() ? originalCode : undefined,
          activeEditorLanguage: detectedLanguage || 'auto',
        }),
      });
      const data = (await resp.json()) as {
        sessionId: string;
        cwd: string;
        files: WorkspaceFile[];
        error?: string;
      };
      if (!resp.ok) {
        throw new Error(data.error || 'Terminal oturumu başlatılamadı.');
      }
      persistSessionId(data.sessionId);
      setCwd(data.cwd || '/');
      setFiles(data.files || []);
      if (announce) {
        onAppendLines([
          {
            id: `term-sync-${Date.now()}`,
            kind: 'audit',
            text: `Çalışma alanı editörle senkronlandı (${data.files.length} dosya · kök: ${data.cwd}).`,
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
    if (!backendAvailable || initializedRef.current) return;
    initializedRef.current = true;
    void (async () => {
      const synced = await syncWorkspaceSession(false);
      if (synced && lines.length === 0) {
        onAppendLines([
          {
            id: `term-boot-${Date.now()}`,
            kind: 'system',
            text: `İzole Linux Bash & Ajan oturumu hazır (${synced.files.length} dosya). Komutlar için "help", analiz için "analiz ornekler/sepet_hatali.js" yazın.`,
            timestamp: nowTimestamp(),
          },
        ]);
      }
    })();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [backendAvailable]);

  useEffect(() => {
    if (!pendingFileToSync || !backendAvailable) return;
    void (async () => {
      let activeSid = sessionId;
      if (!activeSid) {
        const synced = await syncWorkspaceSession(false);
        activeSid = synced?.sessionId || '';
      }
      if (!activeSid) return;

      try {
        const resp = await fetch('/api/terminal/file', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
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
          persistSessionId(data.sessionId);
          setFiles(data.files);
          setSelectedFilePath(data.file.path);
          if (pendingFileToSync.previewHtml) {
            setPreviewHtml({ path: data.file.path, html: pendingFileToSync.previewHtml });
          }
          onAppendLines([
            {
              id: `term-import-${Date.now()}`,
              kind: 'audit',
              text: `"İnşa Et" sekmesinden "${data.file.path}" dosyası (${data.file.language}) çalışma alanına aktarıldı.`,
              timestamp: nowTimestamp(),
            },
          ]);
        }
      } finally {
        onConsumedPendingFile?.();
      }
    })();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pendingFileToSync, backendAvailable]);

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

      const resp = await fetch('/api/terminal/upload', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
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
      persistSessionId(data.sessionId);
      setFiles(data.files);
      if (data.uploadedPaths[0]) {
        setSelectedFilePath(data.uploadedPaths[0]);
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
        // Gömülü iframe kısıtlarında <input type="file"> yedeğine düş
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
        // Gömülü iframe kısıtlarında webkitdirectory <input> yedeğine düş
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
      let sid = sessionId;
      if (!sid) {
        const synced = await syncWorkspaceSession(false);
        sid = synced?.sessionId || '';
      }
      if (!sid) {
        throw new Error('Çalışma alanı oturumu oluşturulamadı.');
      }

      const resp = await fetch('/api/terminal/exec', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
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

      persistSessionId(data.sessionId);
      setCwd(data.cwd || '/');
      setFiles(data.files || []);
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
      const resp = await fetch('/api/execute', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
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
      const resp = await fetch('/api/terminal/file', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          sessionId: sid,
          path: cleaned,
          content: newFileContent,
        }),
      });
      const data = (await resp.json()) as {
        file: WorkspaceFile;
        files: WorkspaceFile[];
        error?: string;
      };
      if (!resp.ok) {
        throw new Error(data.error || 'Dosya oluşturulamadı.');
      }
      setFiles(data.files);
      setSelectedFilePath(data.file.path);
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

  const handleSaveEditedFile = async () => {
    if (!editingFile || !sessionId || !backendAvailable) return;
    setSavingFile(true);
    try {
      const resp = await fetch('/api/terminal/file', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          sessionId,
          path: editingFile.path,
          content: editingFile.content,
        }),
      });
      const data = (await resp.json()) as {
        file: WorkspaceFile;
        files: WorkspaceFile[];
        error?: string;
      };
      if (!resp.ok) {
        throw new Error(data.error || 'Dosya kaydedilemedi.');
      }
      setFiles(data.files);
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
      void runShellCommand(`preview ${file.path}`);
    } else if (file.language === 'JavaScript') {
      void runShellCommand(`node ${file.path}`);
    } else {
      void runShellCommand(`analiz ${file.path}`);
    }
  };

  return (
    <div className="flex flex-col gap-5">
      {/* Gizli dosya / klasör seçiciler (tarayıcı izin fallback'i) */}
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

      {/* Üst Başlık ve Ana Eylemler */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[#E2E5EA] pb-4">
        <div>
          <h2 className="font-display text-xl font-semibold tracking-tight text-[#111827]">
            İzole Geliştirici Terminali (Linux Bash &amp; Ajanlar)
          </h2>
          <p className="mt-1 text-sm text-[#4B5563]">
            Gerçek Linux Bash çalışma klasörü (<span className="font-mono">{cwd}</span>), boru
            hatları (<span className="font-mono">|</span>), <span className="font-mono">git</span>,{' '}
            <span className="font-mono">npm</span>, A1–A7 kod denetimi ve izinli harici dosya yükleme
            bir arada.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={uploading || !backendAvailable}
            onClick={() => requestExternalUpload('files')}
            className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-[#CBD5E1] bg-white px-3 py-2 text-xs font-medium text-[#111827] hover:bg-[#F8FAFC] disabled:opacity-50"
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
            className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-[#CBD5E1] bg-white px-3 py-2 text-xs font-medium text-[#111827] hover:bg-[#F8FAFC] disabled:opacity-50"
          >
            <FolderInput className="h-3.5 w-3.5 text-[#1D4ED8]" />
            <span>Klasör Yükle</span>
          </button>

          <button
            type="button"
            disabled={syncing || !backendAvailable}
            onClick={() => void syncWorkspaceSession(true)}
            className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-[#CBD5E1] bg-white px-3 py-2 text-xs font-medium text-[#111827] hover:bg-[#F8FAFC] disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${syncing ? 'animate-spin' : ''}`} />
            <span>Editörü Senkronla</span>
          </button>

          <button
            type="button"
            disabled={!isSupportedLang || !originalCode.trim() || running || !backendAvailable}
            onClick={() => void runEditorSnippetInSandbox('Orijinal editör kodu', originalCode)}
            className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-[#CBD5E1] bg-white px-3 py-2 text-xs font-medium text-[#111827] hover:bg-[#F8FAFC] disabled:opacity-50"
          >
            <Play className="h-3.5 w-3.5" />
            <span>Orijinali Çalıştır</span>
          </button>

          <button
            type="button"
            disabled={!isSupportedLang || !fixedCode.trim() || running || !backendAvailable}
            onClick={() => void runEditorSnippetInSandbox('Düzeltilmiş kod', fixedCode)}
            className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg bg-[#1D4ED8] px-3 py-2 text-xs font-semibold text-white hover:bg-[#1E40AF] disabled:opacity-50"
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
          Sunucu bağlantısı bulunamadığı için izole çalışma terminali kapalıdır.
        </div>
      )}

      {/* 2 Sütunlu Çalışma Alanı: Sol Dosya Gezgini + Sağ Bash & Ajan Terminali */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-[290px_minmax(0,1fr)] items-start">
        {/* SOL SÜTUN: Çalışma Alanı Dosya Gezgini + Sürükle-Bırak Yükleme */}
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
          <div className="flex items-center justify-between border-b border-[#E2E5EA] px-4 py-3">
            <div className="flex items-center gap-2 text-xs font-semibold text-[#111827]">
              <FolderOpen className="h-4 w-4 text-[#1D4ED8]" />
              <span>Dosyalar ({files.length})</span>
            </div>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                disabled={uploading || !backendAvailable}
                onClick={() => requestExternalUpload('files')}
                className="inline-flex items-center gap-1 whitespace-nowrap shrink-0 rounded-md border border-[#CBD5E1] bg-white px-2 py-1 text-[11px] font-medium text-[#1D4ED8] hover:bg-[#EFF6FF] disabled:opacity-50"
                title="Harici dosya yükle"
              >
                <Upload className="h-3 w-3" />
                <span>Yükle</span>
              </button>
              <button
                type="button"
                onClick={() => setShowNewFileForm((v) => !v)}
                className="inline-flex items-center gap-1 whitespace-nowrap shrink-0 rounded-md border border-[#CBD5E1] bg-white px-2 py-1 text-[11px] font-medium text-[#111827] hover:bg-[#F8FAFC]"
              >
                <FilePlus2 className="h-3.5 w-3.5" />
                <span>Yeni</span>
              </button>
            </div>
          </div>

          <div className="flex items-center justify-between border-b border-[#F1F5F9] bg-[#F8FAFC] px-3.5 py-2 text-[11px] text-[#475569]">
            <span className="truncate">
              {filePermissionGranted
                ? 'Dosya erişim izni verildi (salt okunur)'
                : 'Dosya bırakın veya Yükle ile izin verin'}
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
                className="w-full rounded-md border border-[#CBD5E1] bg-white px-2.5 py-1.5 font-mono text-xs text-[#111827] focus:border-[#1D4ED8] focus:outline-none"
              />
              <textarea
                rows={4}
                value={newFileContent}
                onChange={(e) => setNewFileContent(e.target.value)}
                placeholder="Dosya içeriği..."
                className="w-full resize-y rounded-md border border-[#CBD5E1] bg-white p-2 font-mono text-xs text-[#111827] focus:border-[#1D4ED8] focus:outline-none"
              />
              <div className="flex items-center justify-end gap-1.5">
                <button
                  type="button"
                  onClick={() => setShowNewFileForm(false)}
                  className="rounded-md border border-[#CBD5E1] bg-white px-2.5 py-1 text-[11px] font-medium text-[#475569]"
                >
                  Vazgeç
                </button>
                <button
                  type="submit"
                  disabled={savingFile || !newFilePath.trim()}
                  className="rounded-md bg-[#1D4ED8] px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-[#1E40AF] disabled:opacity-50"
                >
                  {savingFile ? 'Kaydediliyor...' : 'Oluştur'}
                </button>
              </div>
            </form>
          )}

          <div className="max-h-[470px] overflow-y-auto divide-y divide-[#F1F5F9] lab-scroll">
            {files.length === 0 ? (
              <div className="p-4 text-xs text-[#64748B]">Henüz dosya yüklenmedi.</div>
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
                    className={`px-3.5 py-2.5 transition-colors ${
                      isSelected ? 'bg-[#EFF6FF]' : 'hover:bg-[#F8FAFC]'
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => setSelectedFilePath(file.path)}
                      className="w-full text-left"
                    >
                      <div className="truncate font-mono text-xs font-medium text-[#111827]">
                        {file.path}
                      </div>
                      <div className="mt-0.5 flex items-center justify-between text-[11px] text-[#64748B] tabular-nums">
                        <span>{file.language}</span>
                        <span>{file.content.length} B</span>
                      </div>
                    </button>

                    <div className="mt-2 flex flex-wrap items-center gap-1">
                      <button
                        type="button"
                        onClick={() => {
                          setSelectedFilePath(file.path);
                          setEditingFile({ path: file.path, content: file.content });
                        }}
                        className="inline-flex items-center gap-1 rounded border border-[#E2E5EA] bg-white px-2 py-0.5 text-[11px] text-[#334155] hover:border-[#CBD5E1] hover:text-[#111827]"
                        title="Satır içi düzenle"
                      >
                        <Pencil className="h-3 w-3" />
                        <span>Düzenle</span>
                      </button>

                      {isRunnable && (
                        <button
                          type="button"
                          disabled={running}
                          onClick={() => {
                            setSelectedFilePath(file.path);
                            runByFileRuntime(file);
                          }}
                          className="inline-flex items-center gap-1 rounded border border-[#E2E5EA] bg-white px-2 py-0.5 text-[11px] text-[#15803D] hover:border-[#BBF7D0]"
                          title="Çalıştır veya Önizle"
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
                          setSelectedFilePath(file.path);
                          void runShellCommand(`analiz ${file.path}`);
                        }}
                        className="inline-flex items-center gap-1 rounded border border-[#E2E5EA] bg-white px-2 py-0.5 text-[11px] text-[#1D4ED8] hover:border-[#BFDBFE]"
                        title="A1-A7 tam denetim"
                      >
                        <SearchCode className="h-3 w-3" />
                        <span>Analiz</span>
                      </button>

                      <button
                        type="button"
                        onClick={() => onLoadCodeToEditor(file.content, file.language)}
                        className="inline-flex items-center gap-1 rounded border border-[#E2E5EA] bg-white px-2 py-0.5 text-[11px] text-[#334155] hover:border-[#CBD5E1]"
                        title="Analiz sekmesine yükle"
                      >
                        <Code2 className="h-3 w-3" />
                        <span>Editöre</span>
                      </button>

                      <button
                        type="button"
                        disabled={running}
                        onClick={() => void runShellCommand(`rm ${file.path}`)}
                        className="inline-flex items-center rounded border border-[#E2E5EA] bg-white px-1.5 py-0.5 text-[11px] text-[#DC2626] hover:border-[#FECACA]"
                        title="Dosyayı sil"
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

        {/* SAĞ SÜTUN: Gerçek Bash & Ajan Komut Çubuğu + Terminal + Düzenleyici / Önizleme */}
        <div className="flex flex-col gap-4 min-w-0">
          <section className="overflow-hidden rounded-xl border border-[#1E293B] bg-[#0F172A] text-[#E2E8F0]">
            {/* Üst Durum Çubuğu */}
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#1E293B] bg-[#0B1220] px-4 py-2.5 text-xs text-[#94A3B8]">
              <div className="flex items-center gap-2 font-mono">
                <TerminalIcon className="h-3.5 w-3.5 text-[#38BDF8]" />
                <span className="text-[#E2E8F0]">bash@izole:{cwd}</span>
                {selectedFilePath && (
                  <span className="text-[#64748B]">· hedef: {selectedFilePath}</span>
                )}
              </div>
              <div className="flex items-center gap-3 font-mono tabular-nums">
                {lastDurationMs !== null && (
                  <span>
                    çıkış: {lastExitCode ?? 0} · {lastDurationMs} ms
                  </span>
                )}
                <span>{lines.length} satır</span>
              </div>
            </div>

            {/* Linux Bash + Ajan Hızlı Komut Çubuğu */}
            <div className="flex flex-wrap items-center gap-1.5 border-b border-[#1E293B] bg-[#111C33] px-3 py-2">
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
                {
                  label: 'insa',
                  run: () => {
                    setCommandInput(
                      'insa "Python ile asal sayı üretici ve ikili arama modülü yaz" --out=projeler/algoritma.py'
                    );
                    inputRef.current?.focus();
                  },
                },
                { label: 'pkg list', run: () => void runShellCommand('pkg list') },
                { label: 'help', run: () => void runShellCommand('help') },
              ].map((btn) => (
                <button
                  key={btn.label}
                  type="button"
                  disabled={running || !backendAvailable}
                  onClick={btn.run}
                  className="whitespace-nowrap shrink-0 rounded border border-[#334155] bg-[#0F172A] px-2 py-1 font-mono text-[11px] text-[#CBD5E1] hover:border-[#38BDF8] hover:text-white disabled:opacity-50"
                >
                  {btn.label}
                </button>
              ))}
            </div>

            {/* Çıktı Ekranı */}
            <div
              ref={scrollContainerRef}
              className="h-[390px] overflow-y-auto p-4 font-mono text-xs leading-relaxed lab-scroll-dark"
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

            {/* Etkileşimli Komut Satırı */}
            <form
              onSubmit={handleSubmit}
              className="flex flex-col gap-2 border-t border-[#1E293B] bg-[#0B1220] p-3 sm:flex-row sm:items-center"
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
                className="flex-1 rounded-md border border-[#334155] bg-[#0F172A] px-3 py-2 font-mono text-xs text-[#F8FAFC] placeholder:text-[#64748B] focus:border-[#3B82F6] focus:outline-none"
              />
              <button
                type="submit"
                disabled={running || !backendAvailable || !commandInput.trim()}
                className="inline-flex items-center justify-center gap-1.5 whitespace-nowrap shrink-0 rounded-md bg-[#2563EB] px-4 py-2 text-xs font-semibold text-white hover:bg-[#1D4ED8] disabled:opacity-50"
              >
                {running && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                <span>{running ? 'Çalışıyor...' : 'Çalıştır'}</span>
              </button>
            </form>
          </section>

          {/* Satır İçi Dosya Düzenleyici */}
          {editingFile && (
            <section className="rounded-xl border border-[#E2E5EA] bg-white overflow-hidden">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#E2E5EA] px-4 py-2.5">
                <div className="flex items-center gap-2 text-xs font-semibold text-[#111827]">
                  <Pencil className="h-3.5 w-3.5 text-[#1D4ED8]" />
                  <span className="font-mono">{editingFile.path}</span>
                  {savedNotice && (
                    <span className="inline-flex items-center gap-1 text-[#15803D]">
                      <Check className="h-3.5 w-3.5" />
                      {savedNotice}
                    </span>
                  )}
                </div>
                <div className="flex flex-wrap items-center gap-1.5">
                  <button
                    type="button"
                    disabled={savingFile}
                    onClick={() => void handleSaveEditedFile()}
                    className="rounded-md bg-[#1D4ED8] px-3 py-1.5 text-xs font-semibold text-white hover:bg-[#1E40AF] disabled:opacity-50"
                  >
                    {savingFile ? 'Kaydediliyor...' : 'Kaydet'}
                  </button>
                  <button
                    type="button"
                    onClick={async () => {
                      await handleSaveEditedFile();
                      await runShellCommand(`analiz ${editingFile.path}`);
                    }}
                    className="rounded-md border border-[#CBD5E1] bg-white px-2.5 py-1.5 text-xs font-medium text-[#111827] hover:bg-[#F8FAFC]"
                  >
                    Kaydet &amp; Analiz Et
                  </button>
                  <button
                    type="button"
                    onClick={() => setEditingFile(null)}
                    className="rounded-md border border-[#CBD5E1] bg-white p-1.5 text-[#475569] hover:bg-[#F8FAFC]"
                    aria-label="Düzenleyiciyi kapat"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
              <textarea
                rows={10}
                value={editingFile.content}
                onChange={(e) =>
                  setEditingFile((prev) => (prev ? { ...prev, content: e.target.value } : null))
                }
                className="w-full resize-y bg-[#FAFBFD] p-4 font-mono text-xs leading-6 text-[#111827] focus:bg-white focus:outline-none"
              />
            </section>
          )}

          {/* İzole HTML Canlı Önizleme */}
          {previewHtml && (
            <section className="rounded-xl border border-[#E2E5EA] bg-white overflow-hidden">
              <div className="flex items-center justify-between border-b border-[#E2E5EA] px-4 py-2.5 text-xs">
                <div className="flex items-center gap-2 font-semibold text-[#111827]">
                  <ShieldCheck className="h-4 w-4 text-[#15803D]" />
                  <span>İzole HTML Canlı Önizleme:</span>
                  <span className="font-mono text-[#1D4ED8]">{previewHtml.path}</span>
                </div>
                <button
                  type="button"
                  onClick={() => setPreviewHtml(null)}
                  className="rounded-md border border-[#CBD5E1] bg-white p-1 text-[#475569] hover:bg-[#F8FAFC]"
                  aria-label="Önizlemeyi kapat"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
              <iframe
                title={`Önizleme: ${previewHtml.path}`}
                sandbox="allow-scripts"
                srcDoc={previewHtml.html}
                className="h-[460px] w-full border-0 bg-white"
              />
            </section>
          )}

          {/* Alt İzolasyon Garantisi Notu */}
          <div className="flex items-center gap-2 rounded-xl border border-[#E2E5EA] bg-white px-4 py-3 text-xs text-[#4B5563]">
            <ShieldCheck className="h-4 w-4 shrink-0 text-[#15803D]" />
            <span>
              <strong>İzolasyon:</strong> Her oturum geçici bir klasöre hapsedilir; sunucu sistem
              yolları (<span className="font-mono">/etc</span>, <span className="font-mono">/app</span>
              ), kök dışı <span className="font-mono">..</span> ve gizli anahtarlar (
              <span className="font-mono">GEMINI_API_KEY</span>) kabuğa kesinlikle aktarılmaz.
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}
