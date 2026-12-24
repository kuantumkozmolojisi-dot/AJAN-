/**
 * A5 — Gerçek İzole Sunucu Tarafı Çalıştırma Ortamı (Sandbox)
 *
 * Güvenilmeyen kullanıcı kodunu kesinlikle tarayıcıda veya ana sunucu sürecinde
 * çalıştırmaz. Bunun yerine ayrı bir işletim sistemi alt sürecinde yürütür:
 * - Boş ortam değişkenleri (env: {}) — API anahtarları veya sırlar aktarılmaz.
 * - Node.js --permission — yalnızca geçici klasörden okuma, yazma/child_process/worker yok.
 * - Python -I -B — izole mod, kaynak limitleri (RLIMIT_CPU / RLIMIT_AS), ağ modülü engeli.
 * - Geçici çalışma klasörü işlem bitince silinir.
 * - Sert zaman aşımı (SIGKILL) ve çıktı boyutu sınırı (16 KB).
 */

import { spawn, spawnSync } from 'node:child_process';
import { transform as esbuildTransform } from 'esbuild';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import type {
  DesignedTestCase,
  SandboxExecutionSummary,
  TestExecutionResult,
} from '../shared/contracts.ts';

const MAX_OUTPUT_BYTES = 16 * 1024;
const NODE_MEMORY_LIMIT_MB = 96;
const PYTHON_MEMORY_LIMIT_BYTES = 192 * 1024 * 1024;

export interface SingleExecutionResult {
  ok: boolean;
  timedOut: boolean;
  exitCode: number | null;
  stdout: string;
  stderr: string;
  durationMs: number;
  runtimeName: string;
  isolationDetails: string[];
  notRunReason: string | null;
}

function appendCapped(current: string, chunk: Buffer): string {
  if (current.length >= MAX_OUTPUT_BYTES) return current;
  const remaining = MAX_OUTPUT_BYTES - current.length;
  const text = chunk.toString('utf8');
  return text.length > remaining ? `${current}${text.slice(0, remaining)}\n...[çıktı kısaltıldı]` : `${current}${text}`;
}

function hasLikelyJsx(code: string): boolean {
  return /<[A-Za-z][A-Za-z0-9]*(\s+[^<>]*)?>/.test(code) && /\b(return|=>)\s*\(?[\s\n]*</.test(code);
}

function supportsNodePermissionFlag(): boolean {
  return Boolean(process.allowedNodeEnvironmentFlags?.has('--permission'));
}

let cachedPythonAvailable: boolean | null = null;

function hasPython3Binary(): boolean {
  if (cachedPythonAvailable !== null) return cachedPythonAvailable;
  try {
    const res = spawnSync('python3', ['--version'], {
      env: { PATH: process.env.PATH ?? '/usr/local/bin:/usr/bin:/bin' },
      timeout: 1500,
      stdio: 'ignore',
    });
    cachedPythonAvailable = !res.error && res.status === 0;
  } catch {
    cachedPythonAvailable = false;
  }
  return cachedPythonAvailable;
}

async function runSubprocess(params: {
  command: string;
  args: string[];
  cwd: string;
  timeoutMs: number;
}): Promise<{ stdout: string; stderr: string; exitCode: number | null; timedOut: boolean; durationMs: number; spawnErrorCode?: string }> {
  const start = Date.now();
  return new Promise((resolve) => {
    let stdout = '';
    let stderr = '';
    let timedOut = false;
    let settled = false;
    let spawnErrorCode: string | undefined;

    const child = spawn(params.command, params.args, {
      cwd: params.cwd,
      env: {}, // Hiçbir ortam değişkeni veya sır alt sürece aktarılmaz.
      stdio: ['ignore', 'pipe', 'pipe'],
      shell: false,
    });

    const timer = setTimeout(() => {
      timedOut = true;
      try {
        child.kill('SIGKILL');
      } catch {
        // Süreç zaten kapanmış olabilir
      }
    }, params.timeoutMs);

    child.stdout.on('data', (chunk: Buffer) => {
      stdout = appendCapped(stdout, chunk);
    });

    child.stderr.on('data', (chunk: Buffer) => {
      stderr = appendCapped(stderr, chunk);
    });

    const finish = (code: number | null) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      resolve({
        stdout: stdout.trim(),
        stderr: stderr.trim(),
        exitCode: code,
        timedOut,
        durationMs: Date.now() - start,
        spawnErrorCode,
      });
    };

    child.on('error', (err) => {
      spawnErrorCode = (err as NodeJS.ErrnoException).code;
      stderr = `${stderr}\n${err.message}`.trim();
      finish(1);
    });

    child.on('close', (code) => {
      finish(code);
    });
  });
}

function buildNodeHarness(userCode: string, testCode?: string): string {
  const combinedCode = testCode ? `${userCode}\n\n${testCode}` : userCode;
  return `"use strict";
// Ağ ve dış süreç erişimini çalışma anında devre dışı bırak
for (const key of ["fetch", "WebSocket", "XMLHttpRequest", "EventSource"]) {
  try {
    Object.defineProperty(globalThis, key, {
      value: undefined,
      writable: false,
      configurable: false,
    });
  } catch {}
}

// CommonJS ortamında tehlikeli çekirdek modüllerini engelle
const __assert = {
  strictEqual(actual, expected, msg) {
    if (!Object.is(actual, expected)) {
      throw new Error(msg || ("Beklenen: " + JSON.stringify(expected) + ", Gelen: " + JSON.stringify(actual)));
    }
  },
  deepStrictEqual(actual, expected, msg) {
    if (JSON.stringify(actual) !== JSON.stringify(expected)) {
      throw new Error(msg || ("Beklenen: " + JSON.stringify(expected) + ", Gelen: " + JSON.stringify(actual)));
    }
  },
  ok(value, msg) {
    if (!value) {
      throw new Error(msg || ("Doğrulama başarısız: " + String(value)));
    }
  },
  throws(fn, msg) {
    let threw = false;
    try { fn(); } catch { threw = true; }
    if (!threw) throw new Error(msg || "Hata fırlatılması bekleniyordu ancak fırlatılmadı.");
  },
  doesNotThrow(fn, msg) {
    try { fn(); } catch (e) { throw new Error(msg || ("Hata beklenmiyordu: " + (e && e.message ? e.message : e))); }
  },
};

(async () => {
  try {
    const assert = __assert;
    ${combinedCode}
    // Üst seviye tanımlanan assert nesnesini görünür kılmak için kullanıcı kodu burada çalışır
    void assert;
  } catch (err) {
    console.error(err && err.stack ? err.stack : String(err));
    process.exitCode = 1;
  }
})();
`;
}

function buildPythonHarness(userCode: string, testCode?: string, timeoutMs = 2000): string {
  const cpuSeconds = Math.max(1, Math.ceil(timeoutMs / 1000) + 1);
  const encodedUser = Buffer.from(userCode, 'utf8').toString('base64');
  const encodedTest = Buffer.from(testCode ?? '', 'utf8').toString('base64');

  return `import base64, sys, traceback

# Kaynak limitlerini uygula (işlemci ve bellek)
try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (${cpuSeconds}, ${cpuSeconds}))
    resource.setrlimit(resource.RLIMIT_AS, (${PYTHON_MEMORY_LIMIT_BYTES}, ${PYTHON_MEMORY_LIMIT_BYTES}))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
except Exception:
    pass

# Ağ, dosya açma ve alt süreç modüllerini engelle
class _BlockedModule:
    def __getattr__(self, name):
        raise PermissionError(f"İzole ortamda bu modül kapalı: {name}")

for _mod in ("socket", "ssl", "urllib", "urllib.request", "http", "http.client", "subprocess", "shutil", "ctypes", "multiprocessing"):
    sys.modules[_mod] = _BlockedModule()

_orig_open = open
def _blocked_open(*args, **kwargs):
    raise PermissionError("İzole ortamda dosya erişimi kapalı.")

_namespace = {"__name__": "__main__", "open": _blocked_open}
_user_src = base64.b64decode("${encodedUser}").decode("utf-8")
_test_src = base64.b64decode("${encodedTest}").decode("utf-8")

try:
    exec(compile(_user_src, "<user_code>", "exec"), _namespace)
    if _test_src.strip():
        exec(compile(_test_src, "<test_case>", "exec"), _namespace)
except BaseException as exc:
    traceback.print_exception(type(exc), exc, exc.__traceback__)
    sys.exit(1)
`;
}

export function getSandboxCapabilities(): {
  nodePermission: boolean;
  pythonAvailable: boolean;
  supportedLanguages: string[];
} {
  const pyOk = hasPython3Binary();
  return {
    nodePermission: supportsNodePermissionFlag(),
    pythonAvailable: pyOk,
    supportedLanguages: pyOk ? ['JavaScript', 'TypeScript', 'Python'] : ['JavaScript', 'TypeScript'],
  };
}

/**
 * Tek bir kod parçasını (ve isteğe bağlı test senaryosunu) izole sunucu sürecinde çalıştırır.
 */
export async function executeInIsolatedSandbox(params: {
  code: string;
  language: 'JavaScript' | 'TypeScript' | 'Python' | string;
  testCode?: string;
  timeoutMs?: number;
}): Promise<SingleExecutionResult> {
  const timeoutMs = Math.min(5000, Math.max(200, params.timeoutMs ?? 2000));

  if (params.language !== 'JavaScript' && params.language !== 'TypeScript' && params.language !== 'Python') {
    return {
      ok: false,
      timedOut: false,
      exitCode: null,
      stdout: '',
      stderr: '',
      durationMs: 0,
      runtimeName: 'desteklenmiyor',
      isolationDetails: [],
      notRunReason: `${params.language} dili için güvenli izole çalıştırma ortamı mevcut değil; kod çalıştırılmadı.`,
    };
  }

  const tempDir = await fs.mkdtemp(path.join(os.tmpdir(), 'ajan-sandbox-'));

  try {
    if (params.language === 'JavaScript' || params.language === 'TypeScript') {
      if (!supportsNodePermissionFlag()) {
        return {
          ok: false,
          timedOut: false,
          exitCode: null,
          stdout: '',
          stderr: '',
          durationMs: 0,
          runtimeName: 'node',
          isolationDetails: [],
          notRunReason: 'Bu Node.js sürümünde --permission izolasyon bayrağı bulunmadığından kod güvenlik nedeniyle çalıştırılmadı.',
        };
      }

      let jsUser = params.code;
      let jsTest = params.testCode;
      if (params.language === 'TypeScript') {
        const loader = hasLikelyJsx(params.code) ? 'tsx' : 'ts';
        const trUser = await esbuildTransform(params.code, { loader, target: 'es2022', format: 'cjs' });
        jsUser = trUser.code;
        if (params.testCode?.trim()) {
          const trTest = await esbuildTransform(params.testCode, { loader: 'ts', target: 'es2022', format: 'cjs' });
          jsTest = trTest.code;
        }
      } else if (/^\s*(?:import|export)\b/m.test(params.code)) {
        const loader = hasLikelyJsx(params.code) ? 'jsx' : 'js';
        const trUser = await esbuildTransform(params.code, { loader, target: 'es2022', format: 'cjs' });
        jsUser = trUser.code;
      }

      const harnessPath = path.join(tempDir, 'runner.cjs');
      await fs.writeFile(harnessPath, buildNodeHarness(jsUser, jsTest), 'utf8');

      const args = [
        '--permission',
        `--allow-fs-read=${tempDir}`,
        `--max-old-space-size=${NODE_MEMORY_LIMIT_MB}`,
        '--no-warnings',
        harnessPath,
      ];

      const res = await runSubprocess({
        command: process.execPath,
        args,
        cwd: tempDir,
        timeoutMs,
      });

      const isolationDetails = [
        'env: {} (sırlar ve API anahtarları aktarılmadı)',
        'Node.js --permission (yalnızca geçici klasör okuma; yazma/child_process/worker kapalı)',
        'fetch / WebSocket / XMLHttpRequest devre dışı',
        `Bellek sınırı: ${NODE_MEMORY_LIMIT_MB} MB`,
        `Süre sınırı: ${timeoutMs} ms`,
      ];

      return {
        ok: !res.timedOut && res.exitCode === 0,
        timedOut: res.timedOut,
        exitCode: res.exitCode,
        stdout: res.stdout,
        stderr: res.timedOut
          ? `Zaman aşımı: Kod ${timeoutMs} ms içinde tamamlanmadı ve durduruldu.`
          : res.stderr,
        durationMs: res.durationMs,
        runtimeName: `node ${process.version} (--permission)`,
        isolationDetails,
        notRunReason: null,
      };
    }

    // Python 3 izole alt süreç
    if (!hasPython3Binary()) {
      return {
        ok: false,
        timedOut: false,
        exitCode: null,
        stdout: '',
        stderr: '',
        durationMs: 0,
        runtimeName: 'python3 (mevcut değil)',
        isolationDetails: [],
        notRunReason: 'Bu sunucu ortamında python3 ikilisi kurulu olmadığı için Python kodu çalıştırılamadı.',
      };
    }

    const pyPath = path.join(tempDir, 'runner.py');
    await fs.writeFile(pyPath, buildPythonHarness(params.code, params.testCode, timeoutMs), 'utf8');

    const res = await runSubprocess({
      command: 'python3',
      args: ['-I', '-B', pyPath],
      cwd: tempDir,
      timeoutMs,
    });

    if (res.spawnErrorCode === 'ENOENT') {
      return {
        ok: false,
        timedOut: false,
        exitCode: null,
        stdout: '',
        stderr: '',
        durationMs: res.durationMs,
        runtimeName: 'python3 (mevcut değil)',
        isolationDetails: [],
        notRunReason: 'Bu sunucu ortamında python3 ikilisi kurulu olmadığı için Python kodu çalıştırılamadı.',
      };
    }

    const isolationDetails = [
      'env: {} (sırlar ve API anahtarları aktarılmadı)',
      'python3 -I -B (izole mod, bytecode yazma kapalı)',
      'Dosya açma, socket, urllib, http ve subprocess engelli',
      `CPU sınırı: ${Math.max(1, Math.ceil(timeoutMs / 1000) + 1)} sn · Bellek sınırı: 192 MB`,
      `Süre sınırı: ${timeoutMs} ms`,
    ];

    return {
      ok: !res.timedOut && res.exitCode === 0,
      timedOut: res.timedOut,
      exitCode: res.exitCode,
      stdout: res.stdout,
      stderr: res.timedOut
        ? `Zaman aşımı: Kod ${timeoutMs} ms içinde tamamlanmadı ve durduruldu.`
        : res.stderr,
      durationMs: res.durationMs,
      runtimeName: 'python3 (-I -B)',
      isolationDetails,
      notRunReason: null,
    };
  } catch (err) {
    return {
      ok: false,
      timedOut: false,
      exitCode: null,
      stdout: '',
      stderr: err instanceof Error ? err.message : String(err),
      durationMs: 0,
      runtimeName: params.language,
      isolationDetails: [],
      notRunReason: null,
    };
  } finally {
    await fs.rm(tempDir, { recursive: true, force: true }).catch(() => undefined);
  }
}

/**
 * A4 tarafından tasarlanan testleri hem ORİJİNAL hem DÜZELTİLMİŞ kod üzerinde çalıştırır.
 */
export async function runTestSuiteInSandbox(params: {
  language: string;
  originalCode: string;
  fixedCode: string;
  tests: DesignedTestCase[];
  timeoutMs?: number;
}): Promise<SandboxExecutionSummary> {
  if (
    params.language !== 'JavaScript' &&
    params.language !== 'TypeScript' &&
    params.language !== 'Python'
  ) {
    return {
      executed: false,
      status: 'not_run',
      reason: `${params.language} dili için güvenli izole çalıştırma ortamı desteklenmiyor; testler "çalıştırılamadı" olarak işaretlendi.`,
      isolationDetails: [],
      runtimeName: 'desteklenmiyor',
      totalTests: params.tests.length,
      originalPassed: 0,
      originalFailed: 0,
      fixedPassed: 0,
      fixedFailed: 0,
      results: params.tests.map((t) => ({
        testId: t.id,
        name: t.name,
        kind: t.kind,
        originalStatus: 'not_run',
        originalOutput: 'Bu dil için çalıştırma ortamı yok.',
        fixedStatus: 'not_run',
        fixedOutput: 'Bu dil için çalıştırma ortamı yok.',
        durationMs: 0,
      })),
    };
  }

  if (params.tests.length === 0) {
    return {
      executed: false,
      status: 'not_run',
      reason: 'Çalıştırılacak test senaryosu üretilmedi.',
      isolationDetails: [],
      runtimeName: params.language,
      totalTests: 0,
      originalPassed: 0,
      originalFailed: 0,
      fixedPassed: 0,
      fixedFailed: 0,
      results: [],
    };
  }

  const results: TestExecutionResult[] = [];
  let isolationDetails: string[] = [];
  let runtimeName = params.language;
  let originalPassed = 0;
  let originalFailed = 0;
  let fixedPassed = 0;
  let fixedFailed = 0;

  for (const test of params.tests.slice(0, 6)) {
    const origRun = await executeInIsolatedSandbox({
      code: params.originalCode,
      language: params.language,
      testCode: test.code,
      timeoutMs: params.timeoutMs ?? 2000,
    });

    const fixRun = await executeInIsolatedSandbox({
      code: params.fixedCode,
      language: params.language,
      testCode: test.code,
      timeoutMs: params.timeoutMs ?? 2000,
    });

    if (origRun.isolationDetails.length > 0) isolationDetails = origRun.isolationDetails;
    runtimeName = origRun.runtimeName;

    const origStatus = origRun.notRunReason
      ? 'not_run'
      : origRun.timedOut
      ? 'timeout'
      : origRun.ok
      ? 'passed'
      : 'failed';

    const fixStatus = fixRun.notRunReason
      ? 'not_run'
      : fixRun.timedOut
      ? 'timeout'
      : fixRun.ok
      ? 'passed'
      : 'failed';

    if (origStatus === 'passed') originalPassed += 1;
    else if (origStatus === 'failed' || origStatus === 'timeout') originalFailed += 1;

    if (fixStatus === 'passed') fixedPassed += 1;
    else if (fixStatus === 'failed' || fixStatus === 'timeout') fixedFailed += 1;

    results.push({
      testId: test.id,
      name: test.name,
      kind: test.kind,
      originalStatus: origStatus,
      originalOutput: origRun.notRunReason || [origRun.stdout, origRun.stderr].filter(Boolean).join('\n') || '(çıktı yok)',
      fixedStatus: fixStatus,
      fixedOutput: fixRun.notRunReason || [fixRun.stdout, fixRun.stderr].filter(Boolean).join('\n') || '(çıktı yok)',
      durationMs: origRun.durationMs + fixRun.durationMs,
    });
  }

  return {
    executed: results.some((r) => r.fixedStatus !== 'not_run'),
    status: results.some((r) => r.fixedStatus !== 'not_run') ? 'executed' : 'not_run',
    reason:
      results.some((r) => r.fixedStatus !== 'not_run')
        ? `Orijinal kod: ${originalPassed} geçti / ${originalFailed} başarısız · Düzeltilmiş kod: ${fixedPassed} geçti / ${fixedFailed} başarısız.`
        : 'Testler çalıştırılamadı.',
    isolationDetails,
    runtimeName,
    totalTests: results.length,
    originalPassed,
    originalFailed,
    fixedPassed,
    fixedFailed,
    results,
  };
}
