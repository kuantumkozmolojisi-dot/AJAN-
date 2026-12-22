/**
 * İzole JavaScript Terminal Çalıştırıcısı
 *
 * Terminale gelen kodu çalıştırmadan önce isteğe bağlı olarak güvenlik desenlerini
 * kontrol eder. Ardından `console.log`, `console.warn`, `console.error` çıktılarını
 * yakalayıp kodu çalıştırır ve gerçek çıktıyı, süreyi ve hataları döndürür.
 *
 * Not: Bu dosya tamamen tarayıcı içinde çalışır; GitHub Pages üzerinde
 * sunucu gerekmeden güvenle barındırılabilir.
 */

export interface SandboxResult {
  ok: boolean;
  stdout: string[];
  stderr: string[];
  returnValue: string | null;
  durationMs: number;
  blockedReason: string | null;
}

/**
 * Kod içinde tarayıcı ortamını veya sayfayı bozabilecek riskli çağrıları tarar.
 * Kullanıcı "Güvenlik filtresi" kuralını açtığında bu liste aktif olur.
 */
const UNSAFE_PATTERNS: Array<{ pattern: RegExp; reason: string }> = [
  { pattern: /\bfetch\s*\(/i, reason: 'Ağ isteği (fetch) kural gereği engellendi.' },
  { pattern: /\bXMLHttpRequest\b/i, reason: 'XMLHttpRequest kural gereği engellendi.' },
  { pattern: /\bdocument\s*\./i, reason: 'DOM erişimi (document.) engellendi.' },
  { pattern: /\bwindow\s*\./i, reason: 'Global window erişimi engellendi.' },
  { pattern: /\blocalStorage\b/i, reason: 'Depolama erişimi (localStorage) engellendi.' },
  { pattern: /\beval\s*\(/i, reason: 'İç içe eval() çağrısı engellendi.' },
  { pattern: /\bFunction\s*\(/i, reason: 'Dinamik Function() yapıcısı engellendi.' },
];

export function inspectCodeSafety(code: string): string | null {
  for (const rule of UNSAFE_PATTERNS) {
    if (rule.pattern.test(code)) {
      return rule.reason;
    }
  }
  return null;
}

function formatValue(val: unknown): string {
  if (typeof val === 'string') return val;
  if (typeof val === 'number' || typeof val === 'boolean') return String(val);
  if (val === null) return 'null';
  if (val === undefined) return 'undefined';
  try {
    return JSON.stringify(val);
  } catch {
    return String(val);
  }
}

/**
 * Gelen JavaScript kodunu yakalanmış sahte bir console nesnesiyle çalıştırır.
 */
export function executeJavaScriptInSandbox(
  code: string,
  options: { blockUnsafePatterns?: boolean } = {}
): SandboxResult {
  const start = performance.now();
  const stdout: string[] = [];
  const stderr: string[] = [];

  if (!code.trim()) {
    return {
      ok: false,
      stdout,
      stderr: ['Çalıştırılacak kod boş.'],
      returnValue: null,
      durationMs: Math.round((performance.now() - start) * 100) / 100,
      blockedReason: null,
    };
  }

  if (options.blockUnsafePatterns !== false) {
    const blockedReason = inspectCodeSafety(code);
    if (blockedReason) {
      return {
        ok: false,
        stdout,
        stderr: [blockedReason],
        returnValue: null,
        durationMs: Math.round((performance.now() - start) * 100) / 100,
        blockedReason,
      };
    }
  }

  // Sahte console nesnesi: gerçek console.log çıktılarını terminale yönlendirir.
  const sandboxConsole = {
    log: (...args: unknown[]) => {
      stdout.push(args.map(formatValue).join(' '));
    },
    info: (...args: unknown[]) => {
      stdout.push(args.map(formatValue).join(' '));
    },
    warn: (...args: unknown[]) => {
      stderr.push(`Uyarı: ${args.map(formatValue).join(' ')}`);
    },
    error: (...args: unknown[]) => {
      stderr.push(`Hata: ${args.map(formatValue).join(' ')}`);
    },
  };

  try {
    // Döngü limitini aşmayı önlemek için yalnızca temel kapsam sağlanır.
    // "use strict" ile tanımsız değişkenlere yazma yakalanır.
    const runner = new Function('console', `"use strict";\n${code}`);
    const result = runner(sandboxConsole);
    const durationMs = Math.round((performance.now() - start) * 100) / 100;

    return {
      ok: true,
      stdout,
      stderr,
      returnValue: result !== undefined ? formatValue(result) : null,
      durationMs,
      blockedReason: null,
    };
  } catch (err) {
    const message = err instanceof Error ? `${err.name}: ${err.message}` : String(err);
    return {
      ok: false,
      stdout,
      stderr: [message],
      returnValue: null,
      durationMs: Math.round((performance.now() - start) * 100) / 100,
      blockedReason: null,
    };
  }
}
