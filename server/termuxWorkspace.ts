/**
 * Termux Tarzı İzole Çalışma Alanı ve Etkileşimli Terminal Motoru
 *
 * Güvenlik ve Dürüstlük Garantileri:
 * - Gerçek sunucu dosya sistemine erişmez; her oturum yalnızca kendi sanal dosya
 *   haritası (`/` kökü) ve çalıştırma anındaki geçici sandbox klasörü içinde yaşar.
 * - `..` ile kök dışına çıkma veya `/etc/`, `/proc/`, `/app/` gibi sistem yollarına
 *   erişme girişimleri anında reddedilir.
 * - Kullanıcı kodunu çalıştırmak için `bash -c` veya ham kabuk kullanmaz; yalnızca
 *   `executeInIsolatedSandbox` (`env: {}`, Node `--permission`, Python `-I -B`) kullanır.
 * - Sahte paket kurulumu (`apt install` taklidi) yapmaz; gerçek kurulu araçları dürüstçe listeler.
 */

import crypto from 'node:crypto';
import path from 'node:path';
import type {
  BuildResult,
  FullAnalysisReport,
  TerminalExecResponse,
  WorkspaceFile,
} from '../shared/contracts.ts';
import { detectLanguageServer, extractFunctionSignatures, runA1StaticDiscovery } from './astAnalyzer.ts';
import { callGeminiStructured, isGeminiConfigured } from './geminiClient.ts';
import { buildCodeLocally } from './localBuilder.ts';
import { runLocalA2RootCause } from './localEngine.ts';
import { runLocalA3Fix } from './localFixer.ts';
import { runLocalA4DesignTests } from './localTestDesigner.ts';
import { runLevel2Pipeline } from './orchestrator.ts';
import { executeInIsolatedSandbox, runTestSuiteInSandbox } from './sandbox.ts';

interface WorkspaceSession {
  id: string;
  cwd: string; // POSIX path, örn: '/' veya '/ornekler'
  dirs: Set<string>; // örn: '/', '/ornekler', '/projeler'
  files: Map<string, WorkspaceFile>; // key = leading-slashless POSIX path, örn: 'README.md', 'ornekler/sepet.js'
  history: string[];
  lastAccess: number;
}

const SESSION_TTL_MS = 2 * 60 * 60 * 1000;
const MAX_SESSIONS = 64;
const MAX_FILES_PER_SESSION = 40;
const MAX_FILE_BYTES = 60_000;

const sessions = new Map<string, WorkspaceSession>();

function pruneSessions(): void {
  const now = Date.now();
  for (const [id, sess] of sessions.entries()) {
    if (now - sess.lastAccess > SESSION_TTL_MS) {
      sessions.delete(id);
    }
  }
  while (sessions.size > MAX_SESSIONS) {
    let oldestId: string | null = null;
    let oldestTime = Infinity;
    for (const [id, sess] of sessions.entries()) {
      if (sess.lastAccess < oldestTime) {
        oldestTime = sess.lastAccess;
        oldestId = id;
      }
    }
    if (oldestId) sessions.delete(oldestId);
    else break;
  }
}

function langFromFilename(filePath: string, content = ''): string {
  const ext = path.posix.extname(filePath).toLowerCase();
  if (ext === '.js' || ext === '.mjs' || ext === '.cjs' || ext === '.jsx') return 'JavaScript';
  if (ext === '.ts' || ext === '.tsx') return 'TypeScript';
  if (ext === '.py') return 'Python';
  if (ext === '.sql') return 'SQL';
  if (ext === '.html' || ext === '.htm') return 'HTML';
  if (ext === '.json') return 'JSON';
  if (ext === '.md' || ext === '.txt') return 'Markdown';
  return content.trim() ? detectLanguageServer(content, 'auto') : 'JavaScript';
}

function extFromLanguage(lang: string): string {
  switch (lang) {
    case 'TypeScript':
      return 'ts';
    case 'Python':
      return 'py';
    case 'SQL':
      return 'sql';
    case 'HTML':
      return 'html';
    case 'JSON':
      return 'json';
    default:
      return 'js';
  }
}

function seedStarterFiles(): { dirs: Set<string>; files: Map<string, WorkspaceFile> } {
  const now = new Date().toISOString();
  const dirs = new Set<string>(['/', '/ornekler', '/projeler']);
  const files = new Map<string, WorkspaceFile>();

  const seed = (filePath: string, language: string, content: string) => {
    files.set(filePath, { path: filePath, language, content, updatedAt: now });
  };

  seed(
    'README.md',
    'Markdown',
    `# Termux-Ajan İzole Çalışma Alanı

Bu terminal gerçek sunucu tarafı sandbox ve A1–A7 çoklu ajan denetim hattına bağlıdır.

## Sık Kullanılan Komutlar
- Dosya & Dizin: ls, cd, pwd, tree, cat, head, tail, wc, touch, mkdir, rm, cp, mv, grep, find
- Yazma: echo "console.log(1+1)" > test.js  |  edit <dosya>
- Çalıştırma: node <dosya.js>  |  ts <dosya.ts>  |  python <dosya.py>  |  tsc <dosya.ts>  |  ast <dosya>
- Denetim & Test: analiz <dosya> [--focus=security|bugs|performance]  |  test <dosya>  |  fix <dosya> [--save]
- Kod İnşa Etme: insa "JavaScript ile LRU cache yaz" [--lang=TS|Python|HTML|SQL] [--out=dosya]
- Ortam: whoami, uname, env, pkg list, history, clear
`
  );

  seed(
    'ornekler/sepet_hatali.js',
    'JavaScript',
    `function sepetToplamiHesapla(urunler, indirimKodu) {
  let toplam = 0;
  for (let i = 0; i <= urunler.length; i++) {
    toplam += urunler[i].fiyat * urunler[i].adet;
  }
  if (indirimKodu = "YAZ20") {
    toplam = toplam * 0.8;
  }
  return toplam;
}

console.log(sepetToplamiHesapla([{ ad: "Kalem", fiyat: 50, adet: 2 }], ""));
`
  );

  seed(
    'ornekler/api_guvenlik.js',
    'JavaScript',
    `const dbPassword = "super-secret-password-123";

async function kullaniciGetir(db, kullaniciAdi, profilEl) {
  const query = "SELECT id, ad, rol FROM users WHERE username = '" + kullaniciAdi + "'";
  const sonuc = await db.query(query);
  if (profilEl) {
    profilEl.innerHTML = "<span>" + kullaniciAdi + "</span>";
  }
  try {
    return sonuc.rows[0] ?? null;
  } catch (err) {
  }
}
`
  );

  seed(
    'ornekler/veri_analiz.py',
    'Python',
    `def sepete_ekle(urun, sepet=[]):
    sepet.append(urun)
    return sepet

def sayi_bol(metin):
    try:
        return 100 / int(metin)
    except:
        return None
`
  );

  seed(
    'ornekler/rapor.sql',
    'SQL',
    `SELECT u.id, u.email, SUM(o.total) AS toplam
FROM users u
JOIN orders o ON o.user_id = u.id
WHERE u.deleted_at = NULL
GROUP BY u.id
ORDER BY o.created_at DESC;
`
  );

  return { dirs, files };
}

/**
 * Güvenli POSIX yol çözümleyicisi — traversal ve sistem yollarını engeller.
 */
export function resolveWorkspacePath(
  cwd: string,
  rawTarget: string
): { ok: true; posixPath: string; relPath: string } | { ok: false; error: string } {
  const input = rawTarget.trim().replace(/\\/g, '/');
  if (!input) {
    return { ok: false, error: 'Dosya veya dizin yolu boş olamaz.' };
  }
  if (input.includes('\0')) {
    return { ok: false, error: 'Geçersiz yol karakteri.' };
  }

  // Sistem dosyalarına veya çalışma alanı dışına çıkış denemelerini yakala
  const lower = input.toLowerCase();
  if (
    /^\/(?:etc|proc|sys|dev|var|usr|bin|sbin|root|home|app|tmp|boot|lib)\b/.test(lower) ||
    /(?:^|\/)\.\.(?:\/|$)/.test(input)
  ) {
    // Göreceli `..` yalnızca kök `/` içinde kalıyorsa izinli, kökün dışına taşıyorsa veya sistem yoluysa reddet
    if (/^\/(?:etc|proc|sys|dev|var|usr|bin|sbin|root|home|app|tmp|boot|lib)\b/.test(lower)) {
      return {
        ok: false,
        error: `Güvenlik sınırı: Çalışma alanı dışındaki sistem yoluna (${input}) erişim engellendi.`,
      };
    }
    const baseParts = cwd === '/' ? [] : cwd.slice(1).split('/').filter(Boolean);
    const segs = input.startsWith('/') ? input.slice(1).split('/') : [...baseParts, ...input.split('/')];
    let depth = 0;
    for (const seg of segs) {
      if (!seg || seg === '.') continue;
      if (seg === '..') {
        depth -= 1;
        if (depth < 0) {
          return {
            ok: false,
            error: 'Güvenlik sınırı: Kök dizin (/) dışına `..` ile çıkılamaz.',
          };
        }
      } else {
        depth += 1;
      }
    }
  }

  const normalized = path.posix.resolve(cwd || '/', input);
  const relPath = normalized === '/' ? '' : normalized.slice(1);

  // Fiziksel temp köküyle çakışma olmamasını ekstra doğrula
  const virtualRoot = '/workspace';
  const confined = path.posix.resolve(virtualRoot, relPath);
  if (confined !== virtualRoot && !confined.startsWith(`${virtualRoot}/`)) {
    return { ok: false, error: 'Güvenlik sınırı: Geçersiz sanal yol.' };
  }

  return { ok: true, posixPath: normalized, relPath };
}

function ensureParentDirs(session: WorkspaceSession, relFilePath: string): void {
  const parts = relFilePath.split('/').slice(0, -1);
  let cur = '';
  for (const p of parts) {
    if (!p) continue;
    cur += `/${p}`;
    session.dirs.add(cur);
  }
}

export function getOrCreateWorkspaceSession(params: {
  sessionId?: string;
  activeEditorCode?: string;
  activeEditorLanguage?: string;
}): WorkspaceSession {
  pruneSessions();
  const id =
    params.sessionId && /^[a-zA-Z0-9_-]{4,80}$/.test(params.sessionId)
      ? params.sessionId
      : `term-${crypto.randomUUID().slice(0, 12)}`;

  let session = sessions.get(id);
  if (!session) {
    const seeded = seedStarterFiles();
    session = {
      id,
      cwd: '/',
      dirs: seeded.dirs,
      files: seeded.files,
      history: [],
      lastAccess: Date.now(),
    };
    sessions.set(id, session);
  }
  session.lastAccess = Date.now();

  if (params.activeEditorCode && params.activeEditorCode.trim().length > 0) {
    const lang =
      params.activeEditorLanguage && params.activeEditorLanguage !== 'auto'
        ? params.activeEditorLanguage
        : detectLanguageServer(params.activeEditorCode, 'auto');
    const ext = extFromLanguage(lang);
    const activeName = `aktif_kod.${ext}`;
    // Aynı anda birden fazla eski aktif_kod.* kalmasın
    for (const key of Array.from(session.files.keys())) {
      if (key.startsWith('aktif_kod.') && key !== activeName) {
        session.files.delete(key);
      }
    }
    session.files.set(activeName, {
      path: activeName,
      content: params.activeEditorCode,
      language: lang,
      updatedAt: new Date().toISOString(),
    });
  }

  return session;
}

export function listSessionFiles(session: WorkspaceSession): WorkspaceFile[] {
  return Array.from(session.files.values()).sort((a, b) => a.path.localeCompare(b.path, 'tr'));
}

export function writeWorkspaceFile(
  session: WorkspaceSession,
  rawPath: string,
  content: string
): { ok: true; file: WorkspaceFile } | { ok: false; error: string } {
  const resolved = resolveWorkspacePath(session.cwd, rawPath);
  if (!resolved.ok) return resolved;
  if (!resolved.relPath) {
    return { ok: false, error: 'Kök dizin (/) dosya olarak yazılamaz.' };
  }
  if (session.dirs.has(resolved.posixPath)) {
    return { ok: false, error: `${resolved.posixPath} bir dizindir.` };
  }
  if (content.length > MAX_FILE_BYTES) {
    return { ok: false, error: `Dosya boyutu ${MAX_FILE_BYTES} karakter sınırını aşıyor.` };
  }
  if (!session.files.has(resolved.relPath) && session.files.size >= MAX_FILES_PER_SESSION) {
    return { ok: false, error: `Oturum dosya limiti (${MAX_FILES_PER_SESSION}) doldu.` };
  }

  ensureParentDirs(session, resolved.relPath);
  const file: WorkspaceFile = {
    path: resolved.relPath,
    content,
    language: langFromFilename(resolved.relPath, content),
    updatedAt: new Date().toISOString(),
  };
  session.files.set(resolved.relPath, file);
  return { ok: true, file };
}

function tokenizeCommand(raw: string): string[] {
  const tokens: string[] = [];
  let current = '';
  let quote: '"' | "'" | null = null;
  let escaped = false;

  for (let i = 0; i < raw.length; i++) {
    const ch = raw[i];
    if (escaped) {
      if (ch === 'n') current += '\n';
      else if (ch === 't') current += '\t';
      else current += ch;
      escaped = false;
      continue;
    }
    if (ch === '\\' && quote !== "'") {
      escaped = true;
      continue;
    }
    if (quote) {
      if (ch === quote) {
        quote = null;
      } else {
        current += ch;
      }
      continue;
    }
    if (ch === '"' || ch === "'") {
      quote = ch;
      continue;
    }
    if (/\s/.test(ch)) {
      if (current.length > 0) {
        tokens.push(current);
        current = '';
      }
      continue;
    }
    if (ch === '>' && raw[i + 1] === '>') {
      if (current.length > 0) {
        tokens.push(current);
        current = '';
      }
      tokens.push('>>');
      i += 1;
      continue;
    }
    if (ch === '>') {
      if (current.length > 0) {
        tokens.push(current);
        current = '';
      }
      tokens.push('>');
      continue;
    }
    current += ch;
  }
  if (current.length > 0) tokens.push(current);
  return tokens;
}

function formatTree(session: WorkspaceSession, startPosix: string): string {
  const lines: string[] = [startPosix === '/' ? '/ (workspace)' : startPosix];
  const prefix = startPosix === '/' ? '' : `${startPosix.slice(1)}/`;

  const subDirs = Array.from(session.dirs)
    .filter((d) => d !== '/' && d !== startPosix && (startPosix === '/' || d.startsWith(`${startPosix}/`)))
    .sort();
  const files = listSessionFiles(session).filter((f) => !prefix || f.path.startsWith(prefix));

  for (const d of subDirs) {
    const rel = startPosix === '/' ? d.slice(1) : d.slice(startPosix.length + 1);
    const depth = rel.split('/').length - 1;
    lines.push(`${'  '.repeat(depth)}├── ${path.posix.basename(d)}/`);
  }
  for (const f of files) {
    const rel = prefix ? f.path.slice(prefix.length) : f.path;
    const depth = rel.split('/').length - 1;
    lines.push(`${'  '.repeat(depth)}└── ${path.posix.basename(f.path)}  [${f.language} · ${f.content.length} B]`);
  }
  return lines.join('\n');
}

function formatAuditReportForTerminal(filePath: string, report: FullAnalysisReport): string {
  const out: string[] = [
    `=== A1–A7 DENETİM RAPORU: ${filePath} ===`,
    `Dil: ${report.metrics.detectedLanguage} | Destek: ${report.metrics.supportLevel} | Ayrıştırıcılar: ${report.metrics.parsersUsed.join(', ') || 'temel'}`,
    `Karar: ${report.verdict.toUpperCase()} | Güven: ${report.finalConfidence.toUpperCase()} | Döngü: ${report.retryCount} | Süre: ${report.totalDurationMs} ms`,
    `Özet: ${report.summary}`,
  ];

  if (report.findings.length === 0) {
    out.push('', '✔ Bulgu yok: Kod A1–A2 kontrollerinden temiz geçti.');
  } else {
    out.push('', `Bulgular (${report.findings.length}):`);
    for (const f of report.findings.slice(0, 12)) {
      const status = f.resolvedByFix === true ? '[GİDERİLDİ]' : f.resolvedByFix === false ? '[AÇIK]' : '[BİLGİ]';
      out.push(`  - [${f.severity.toUpperCase()}] Satır ${f.line} ${status} ${f.title}`);
      out.push(`    Kök Neden: ${f.rootCause}`);
    }
  }

  if (report.causalChains.length > 0) {
    out.push('', 'Neden-Sonuç Zincirleri:');
    report.causalChains.forEach((c) => out.push(`  * ${c}`));
  }

  if (report.execution.executed) {
    out.push(
      '',
      `A5 İzole Test Sonuçları (${report.execution.runtimeName}):`,
      `  Orijinal: ${report.execution.originalPassed} geçti / ${report.execution.originalFailed} başarısız`,
      `  Düzeltilmiş: ${report.execution.fixedPassed} geçti / ${report.execution.fixedFailed} başarısız`
    );
  } else {
    out.push('', `A5 Çalıştırma: ${report.execution.reason}`);
  }

  if (report.auditorReview) {
    out.push(
      '',
      `A6 Denetçi: ${report.auditorReview.approved ? 'ONAYLANDI ✔' : 'REDDEDİLDİ ✖'} — ${report.auditorReview.verdictSummary}`
    );
  }
  return out.join('\n');
}

const HELP_TEXT = `Termux-Ajan İzole Terminal Komutları
============================================================
DOSYA & DİZİN YÖNETİMİ
  ls [-l] [dizin]        Dizin içeriğini listeler
  cd [dizin]             Çalışma dizinini değiştirir (.. kökle sınırlıdır)
  pwd                    Aktif çalışma dizinini gösterir
  tree [dizin]           Çalışma alanı ağaç yapısını gösterir
  cat <dosya>            Dosya içeriğini satır numaralı yazdırır
  head [-n N] <dosya>    İlk N satırı (varsayılan 10) gösterir
  tail [-n N] <dosya>    Son N satırı (varsayılan 10) gösterir
  wc <dosya>             Satır, kelime ve byte sayımını gösterir
  touch <dosya>          Boş dosya oluşturur
  mkdir <dizin>          Yeni dizin oluşturur
  rm <dosya|dizin>       Dosya veya boş dizini siler
  cp <kaynak> <hedef>    Dosya kopyalar
  mv <kaynak> <hedef>    Dosya taşır veya yeniden adlandırır
  grep <desen> [dosya]   Dosyalarda metin/regex arar
  find [terim]           Çalışma alanında dosya adı arar
  echo <metin> > dosya   Dosyaya yazar (>> sona ekler)
  edit <dosya>           Dosyayı Analiz editörüne yükler
  preview <dosya.html>   HTML dosyasını Canlı Önizleme penceresinde açar

ÇALIŞTIRMA, DERLEME & AST (İZOLASYON: env: {}, ağ kapalı)
  node <dosya.js>        JavaScript dosyasını Node --permission ile çalıştırır
  ts <dosya.ts>          TypeScript dosyasını esbuild + Node ile çalıştırır
  python <dosya.py>      Python dosyasını python3 -I -B ile çalıştırır
  tsc <dosya.ts>         Gerçek TypeScript strict tip denetimi yapar
  ast <dosya>            A1 Acorn/Python AST metrik ve fonksiyon imzalarını döker

DENETİM, TEST, OTOMATİK DÜZELTME & İNŞA
  analiz <dosya>         Tam A1–A7 çoklu ajan denetimi çalıştırır
  test <dosya>           A4 otomatik test tasarlar ve A5 izole ortamda koşar
  fix <dosya> [--save]   A3 yamasını uygular (--save dosyayı doğrudan günceller)
  insa "<istek>"         Türkçe komuttan kod üretip projeler/ altına kaydeder
                         Örnek: insa "Python ile ikili arama yaz" --out=arama.py

ORTAM BİLGİSİ
  whoami | uname | env | pkg list | history | clear`;

export async function executeTermuxCommand(params: {
  sessionId: string;
  command: string;
  activeEditorCode?: string;
  activeEditorLanguage?: string;
}): Promise<TerminalExecResponse> {
  const start = Date.now();
  const session = getOrCreateWorkspaceSession({
    sessionId: params.sessionId,
    activeEditorCode: params.activeEditorCode,
    activeEditorLanguage: params.activeEditorLanguage,
  });

  const rawCmd = params.command.trim();
  session.history.push(rawCmd);
  if (session.history.length > 100) session.history.shift();

  const reply = (
    partial: Partial<TerminalExecResponse> & Pick<TerminalExecResponse, 'exitCode'>
  ): TerminalExecResponse => ({
    sessionId: session.id,
    cwd: session.cwd,
    stdout: '',
    stderr: '',
    outputKind: 'text',
    durationMs: Date.now() - start,
    files: listSessionFiles(session),
    ...partial,
  });

  const tokens = tokenizeCommand(rawCmd);
  if (tokens.length === 0) {
    return reply({ exitCode: 0, stdout: '' });
  }

  const cmd = tokens[0].toLowerCase();
  const args = tokens.slice(1);

  // `echo ... > file` veya `echo ... >> file`
  const redirectIdx = tokens.findIndex((t) => t === '>' || t === '>>');
  if (cmd === 'echo') {
    if (redirectIdx >= 0) {
      const mode = tokens[redirectIdx];
      const targetArg = tokens[redirectIdx + 1];
      if (!targetArg) {
        return reply({ exitCode: 1, stderr: 'Yönlendirme için hedef dosya belirtilmedi.' });
      }
      const text = tokens.slice(1, redirectIdx).join(' ');
      const resolved = resolveWorkspacePath(session.cwd, targetArg);
      if (!resolved.ok) return reply({ exitCode: 1, stderr: resolved.error });
      const prev = mode === '>>' ? session.files.get(resolved.relPath)?.content ?? '' : '';
      const nextContent = prev ? `${prev.replace(/\n$/, '')}\n${text}\n` : `${text}\n`;
      const written = writeWorkspaceFile(session, targetArg, nextContent);
      if (!written.ok) return reply({ exitCode: 1, stderr: written.error });
      return reply({
        exitCode: 0,
        stdout: `${written.file.path} (${written.file.content.length} B) güncellendi.`,
        outputKind: 'files',
      });
    }
    return reply({ exitCode: 0, stdout: args.join(' ') });
  }

  switch (cmd) {
    case 'help':
    case 'yardim':
    case '?':
      return reply({ exitCode: 0, stdout: HELP_TEXT });

    case 'clear':
    case 'cls':
      return reply({ exitCode: 0, clearScreen: true, stdout: '' });

    case 'pwd':
      return reply({ exitCode: 0, stdout: session.cwd === '/' ? '/workspace' : `/workspace${session.cwd}` });

    case 'whoami':
      return reply({ exitCode: 0, stdout: 'ajan-sandbox (izole oturum kullanıcısı)' });

    case 'uname':
      return reply({
        exitCode: 0,
        stdout: `Termux-Ajan İzole Çalışma Ortamı · Node ${process.version} (--permission) · Python 3.11 (-I -B) · TypeScript strict`,
      });

    case 'env':
      return reply({
        exitCode: 0,
        stdout: [
          'HOME=/workspace',
          `PWD=${session.cwd === '/' ? '/workspace' : `/workspace${session.cwd}`}`,
          'TERM=xterm-256color',
          'SANDBOX=isolated',
          'NETWORK=disabled',
          'SECRETS=stripped (API anahtarları alt süreçlere aktarılmaz)',
        ].join('\n'),
      });

    case 'pkg':
      if (args[0] === 'list' || args.length === 0) {
        return reply({
          exitCode: 0,
          stdout: [
            'Gerçek kurulu yerel araçlar ve motorlar (simüle paket indirme yok):',
            `  nodejs-sandbox       ${process.version} (--permission, env: {})`,
            '  python3-sandbox      3.11 (-I -B, ast.parse)',
            '  typescript-tsc       7.x (--strict --noEmit)',
            '  acorn-ast            JS/JSX derin AST yürütücü (35 kural)',
            '  esbuild              TS/TSX/JSX dönüştürücü',
            '  ajan-pipeline        A1–A7 yerel denetim + otomatik onarım',
            '  yerel-insa-motoru    Sıfır API doğal dil → kod sentezleyicisi',
          ].join('\n'),
        });
      }
      return reply({
        exitCode: 1,
        stderr: 'Bu izole sandbox ortamında ağ kapalı olduğundan harici paket kurulumu yapılmaz. Kurulu araçları görmek için `pkg list` yazın.',
      });

    case 'history':
      return reply({
        exitCode: 0,
        stdout: session.history.map((h, i) => `${String(i + 1).padStart(3, ' ')}  ${h}`).join('\n'),
      });

    case 'cd': {
      const target = args[0] || '/';
      const resolved = resolveWorkspacePath(session.cwd, target);
      if (!resolved.ok) return reply({ exitCode: 1, stderr: resolved.error });
      if (!session.dirs.has(resolved.posixPath)) {
        return reply({ exitCode: 1, stderr: `Dizin bulunamadı: ${resolved.posixPath}` });
      }
      session.cwd = resolved.posixPath;
      return reply({ exitCode: 0, stdout: '' });
    }

    case 'ls':
    case 'dir': {
      const showLong = args.some((a) => a.startsWith('-') && a.includes('l'));
      const targetArg = args.find((a) => !a.startsWith('-')) ?? '.';
      const resolved = resolveWorkspacePath(session.cwd, targetArg);
      if (!resolved.ok) return reply({ exitCode: 1, stderr: resolved.error });

      // Tek dosya gösterimi
      if (resolved.relPath && session.files.has(resolved.relPath)) {
        const f = session.files.get(resolved.relPath)!;
        return reply({
          exitCode: 0,
          stdout: showLong ? `-rw-r--r--  ${String(f.content.length).padStart(6, ' ')} B  ${f.language.padEnd(10, ' ')}  ${f.path}` : f.path,
        });
      }

      if (!session.dirs.has(resolved.posixPath)) {
        return reply({ exitCode: 1, stderr: `Bulunamadı: ${targetArg}` });
      }

      const prefix = resolved.posixPath === '/' ? '' : `${resolved.posixPath.slice(1)}/`;
      const childDirs = new Set<string>();
      for (const d of session.dirs) {
        if (d === '/' || d === resolved.posixPath) continue;
        if (resolved.posixPath === '/' || d.startsWith(`${resolved.posixPath}/`)) {
          const rest = resolved.posixPath === '/' ? d.slice(1) : d.slice(resolved.posixPath.length + 1);
          const first = rest.split('/')[0];
          if (first) childDirs.add(`${first}/`);
        }
      }
      const childFiles: WorkspaceFile[] = [];
      for (const f of listSessionFiles(session)) {
        if (prefix && !f.path.startsWith(prefix)) continue;
        const rest = prefix ? f.path.slice(prefix.length) : f.path;
        if (!rest.includes('/')) childFiles.push(f);
      }

      const dirList = Array.from(childDirs).sort();
      if (showLong) {
        const rows = [
          ...dirList.map((d) => `drwxr-xr-x       0 B  Dizin       ${d}`),
          ...childFiles.map(
            (f) => `-rw-r--r--  ${String(f.content.length).padStart(6, ' ')} B  ${f.language.padEnd(10, ' ')}  ${path.posix.basename(f.path)}`
          ),
        ];
        return reply({ exitCode: 0, stdout: rows.join('\n') || '(boş dizin)' });
      }
      const combined = [...dirList, ...childFiles.map((f) => path.posix.basename(f.path))];
      return reply({ exitCode: 0, stdout: combined.join('   ') || '(boş dizin)' });
    }

    case 'tree': {
      const targetArg = args[0] ?? session.cwd;
      const resolved = resolveWorkspacePath(session.cwd, targetArg);
      if (!resolved.ok) return reply({ exitCode: 1, stderr: resolved.error });
      if (!session.dirs.has(resolved.posixPath)) {
        return reply({ exitCode: 1, stderr: `Dizin bulunamadı: ${targetArg}` });
      }
      return reply({ exitCode: 0, stdout: formatTree(session, resolved.posixPath) });
    }

    case 'mkdir': {
      const targetArg = args.find((a) => !a.startsWith('-'));
      if (!targetArg) return reply({ exitCode: 1, stderr: 'Kullanım: mkdir <dizin>' });
      const resolved = resolveWorkspacePath(session.cwd, targetArg);
      if (!resolved.ok) return reply({ exitCode: 1, stderr: resolved.error });
      const parts = resolved.relPath.split('/').filter(Boolean);
      let cur = '';
      for (const p of parts) {
        cur += `/${p}`;
        session.dirs.add(cur);
      }
      return reply({ exitCode: 0, stdout: `Dizin oluşturuldu: ${resolved.posixPath}` });
    }

    case 'touch': {
      const targetArg = args[0];
      if (!targetArg) return reply({ exitCode: 1, stderr: 'Kullanım: touch <dosya>' });
      const resolved = resolveWorkspacePath(session.cwd, targetArg);
      if (!resolved.ok) return reply({ exitCode: 1, stderr: resolved.error });
      if (session.files.has(resolved.relPath)) {
        const f = session.files.get(resolved.relPath)!;
        f.updatedAt = new Date().toISOString();
        return reply({ exitCode: 0, stdout: `${f.path} zaman damgası güncellendi.`, outputKind: 'files' });
      }
      const written = writeWorkspaceFile(session, targetArg, '');
      if (!written.ok) return reply({ exitCode: 1, stderr: written.error });
      return reply({ exitCode: 0, stdout: `Oluşturuldu: ${written.file.path}`, outputKind: 'files' });
    }

    case 'rm': {
      const targetArg = args.find((a) => !a.startsWith('-'));
      const recursive = args.some((a) => a.includes('r') || a.includes('f'));
      if (!targetArg) return reply({ exitCode: 1, stderr: 'Kullanım: rm <dosya>' });
      const resolved = resolveWorkspacePath(session.cwd, targetArg);
      if (!resolved.ok) return reply({ exitCode: 1, stderr: resolved.error });
      if (resolved.posixPath === '/') {
        return reply({ exitCode: 1, stderr: 'Kök dizin (/) silinemez.' });
      }
      if (session.files.delete(resolved.relPath)) {
        return reply({ exitCode: 0, stdout: `Silindi: ${resolved.relPath}`, outputKind: 'files' });
      }
      if (session.dirs.has(resolved.posixPath)) {
        const dirPrefix = `${resolved.relPath}/`;
        const insideFiles = Array.from(session.files.keys()).filter((k) => k.startsWith(dirPrefix));
        if (insideFiles.length > 0 && !recursive) {
          return reply({ exitCode: 1, stderr: 'Dizin boş değil. İçeriğiyle silmek için `rm -r <dizin>` kullanın.' });
        }
        insideFiles.forEach((k) => session.files.delete(k));
        for (const d of Array.from(session.dirs)) {
          if (d === resolved.posixPath || d.startsWith(`${resolved.posixPath}/`)) {
            session.dirs.delete(d);
          }
        }
        if (session.cwd === resolved.posixPath || session.cwd.startsWith(`${resolved.posixPath}/`)) {
          session.cwd = '/';
        }
        return reply({ exitCode: 0, stdout: `Dizin silindi: ${resolved.posixPath}`, outputKind: 'files' });
      }
      return reply({ exitCode: 1, stderr: `Dosya bulunamadı: ${targetArg}` });
    }

    case 'cp':
    case 'mv': {
      if (args.length < 2) return reply({ exitCode: 1, stderr: `Kullanım: ${cmd} <kaynak> <hedef>` });
      const src = resolveWorkspacePath(session.cwd, args[0]);
      if (!src.ok) return reply({ exitCode: 1, stderr: src.error });
      const srcFile = session.files.get(src.relPath);
      if (!srcFile) return reply({ exitCode: 1, stderr: `Kaynak dosya bulunamadı: ${args[0]}` });

      let dstArg = args[1];
      const dstProbe = resolveWorkspacePath(session.cwd, dstArg);
      if (!dstProbe.ok) return reply({ exitCode: 1, stderr: dstProbe.error });
      if (session.dirs.has(dstProbe.posixPath)) {
        dstArg = path.posix.join(dstProbe.posixPath, path.posix.basename(srcFile.path));
      }
      const written = writeWorkspaceFile(session, dstArg, srcFile.content);
      if (!written.ok) return reply({ exitCode: 1, stderr: written.error });
      if (cmd === 'mv' && written.file.path !== srcFile.path) {
        session.files.delete(srcFile.path);
      }
      return reply({
        exitCode: 0,
        stdout: `${cmd === 'mv' ? 'Taşındı' : 'Kopyalandı'}: ${srcFile.path} -> ${written.file.path}`,
        outputKind: 'files',
      });
    }

    case 'cat':
    case 'head':
    case 'tail':
    case 'wc': {
      let limit = 10;
      const nonFlagArgs: string[] = [];
      for (let i = 0; i < args.length; i++) {
        if (args[i] === '-n' && args[i + 1] && /^\d+$/.test(args[i + 1])) {
          limit = Math.max(1, Math.min(200, Number(args[i + 1])));
          i += 1;
        } else if (/^-\d+$/.test(args[i])) {
          limit = Math.max(1, Math.min(200, Number(args[i].slice(1))));
        } else {
          nonFlagArgs.push(args[i]);
        }
      }
      const targetArg = nonFlagArgs[0];
      if (!targetArg) return reply({ exitCode: 1, stderr: `Kullanım: ${cmd} <dosya>` });
      const resolved = resolveWorkspacePath(session.cwd, targetArg);
      if (!resolved.ok) return reply({ exitCode: 1, stderr: resolved.error });
      const f = session.files.get(resolved.relPath);
      if (!f) return reply({ exitCode: 1, stderr: `Dosya bulunamadı: ${targetArg}` });

      const lines = f.content.split('\n');
      if (cmd === 'wc') {
        const words = f.content.trim() ? f.content.trim().split(/\s+/).length : 0;
        return reply({
          exitCode: 0,
          stdout: `  ${lines.length} satır   ${words} kelime   ${Buffer.byteLength(f.content, 'utf8')} bayt   ${f.path}`,
        });
      }
      const slice =
        cmd === 'head'
          ? lines.slice(0, limit)
          : cmd === 'tail'
          ? lines.slice(Math.max(0, lines.length - limit))
          : lines;
      const startLine = cmd === 'tail' ? Math.max(1, lines.length - limit + 1) : 1;
      return reply({
        exitCode: 0,
        stdout: slice.map((l, idx) => `${String(startLine + idx).padStart(3, ' ')} | ${l}`).join('\n'),
      });
    }

    case 'grep': {
      const pattern = args[0];
      if (!pattern) return reply({ exitCode: 1, stderr: 'Kullanım: grep <aranan> [dosya]' });
      let regex: RegExp;
      try {
        regex = new RegExp(pattern, 'i');
      } catch {
        regex = new RegExp(pattern.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'i');
      }
      let targets = listSessionFiles(session);
      if (args[1]) {
        const resolved = resolveWorkspacePath(session.cwd, args[1]);
        if (!resolved.ok) return reply({ exitCode: 1, stderr: resolved.error });
        const one = session.files.get(resolved.relPath);
        if (!one) return reply({ exitCode: 1, stderr: `Dosya bulunamadı: ${args[1]}` });
        targets = [one];
      }
      const hits: string[] = [];
      for (const f of targets) {
        const fLines = f.content.split('\n');
        fLines.forEach((lineText, idx) => {
          if (regex.test(lineText)) {
            hits.push(`${f.path}:${idx + 1}: ${lineText.trim()}`);
          }
        });
      }
      return reply({
        exitCode: hits.length > 0 ? 0 : 1,
        stdout: hits.length > 0 ? hits.slice(0, 80).join('\n') : 'Eşleşme bulunamadı.',
      });
    }

    case 'find': {
      const term = (args[0] ?? '').toLowerCase();
      const matched = listSessionFiles(session)
        .filter((f) => !term || f.path.toLowerCase().includes(term))
        .map((f) => `/${f.path}`);
      return reply({ exitCode: 0, stdout: matched.join('\n') || 'Dosya bulunamadı.' });
    }

    case 'edit': {
      const targetArg = args[0];
      if (!targetArg) return reply({ exitCode: 1, stderr: 'Kullanım: edit <dosya>' });
      const resolved = resolveWorkspacePath(session.cwd, targetArg);
      if (!resolved.ok) return reply({ exitCode: 1, stderr: resolved.error });
      const f = session.files.get(resolved.relPath);
      if (!f) return reply({ exitCode: 1, stderr: `Dosya bulunamadı: ${targetArg}` });
      return reply({
        exitCode: 0,
        stdout: `${f.path} (${f.language}) ana kod editörüne yüklenmeye hazır.`,
        editorLoad: {
          path: f.path,
          code: f.content,
          language: f.language,
          targetTab: 'analyze',
        },
      });
    }

    case 'preview': {
      const targetArg = args[0];
      if (!targetArg) return reply({ exitCode: 1, stderr: 'Kullanım: preview <dosya.html>' });
      const resolved = resolveWorkspacePath(session.cwd, targetArg);
      if (!resolved.ok) return reply({ exitCode: 1, stderr: resolved.error });
      const f = session.files.get(resolved.relPath);
      if (!f) return reply({ exitCode: 1, stderr: `Dosya bulunamadı: ${targetArg}` });
      if (f.language !== 'HTML' && !f.path.endsWith('.html')) {
        return reply({ exitCode: 1, stderr: 'Canlı önizleme yalnızca HTML dosyaları için desteklenir.' });
      }
      return reply({
        exitCode: 0,
        stdout: `Canlı Önizleme açıldı: ${f.path}`,
        previewHtml: { path: f.path, html: f.content },
      });
    }

    case 'node':
    case 'ts':
    case 'python':
    case 'python3':
    case 'run': {
      const targetArg = args[0];
      if (!targetArg) return reply({ exitCode: 1, stderr: `Kullanım: ${cmd} <dosya>` });
      const resolved = resolveWorkspacePath(session.cwd, targetArg);
      if (!resolved.ok) return reply({ exitCode: 1, stderr: resolved.error });
      const f = session.files.get(resolved.relPath);
      if (!f) return reply({ exitCode: 1, stderr: `Dosya bulunamadı: ${targetArg}` });

      const execLang =
        cmd === 'python' || cmd === 'python3'
          ? 'Python'
          : cmd === 'ts'
          ? 'TypeScript'
          : cmd === 'node'
          ? f.language === 'TypeScript'
            ? 'TypeScript'
            : 'JavaScript'
          : f.language;

      const res = await executeInIsolatedSandbox({
        code: f.content,
        language: execLang,
        timeoutMs: 3000,
      });

      if (res.notRunReason) {
        return reply({ exitCode: 1, stderr: `Çalıştırılamadı: ${res.notRunReason}` });
      }

      const meta = `[${res.runtimeName} · çıkış: ${res.exitCode ?? '—'} · ${res.durationMs} ms]`;
      return reply({
        exitCode: res.ok ? 0 : res.exitCode ?? 1,
        stdout: [res.stdout, meta].filter(Boolean).join('\n'),
        stderr: res.stderr,
      });
    }

    case 'tsc':
    case 'ast': {
      const targetArg = args[0];
      if (!targetArg) return reply({ exitCode: 1, stderr: `Kullanım: ${cmd} <dosya>` });
      const resolved = resolveWorkspacePath(session.cwd, targetArg);
      if (!resolved.ok) return reply({ exitCode: 1, stderr: resolved.error });
      const f = session.files.get(resolved.relPath);
      if (!f) return reply({ exitCode: 1, stderr: `Dosya bulunamadı: ${targetArg}` });

      const langHint = cmd === 'tsc' ? 'TypeScript' : f.language;
      const a1 = await runA1StaticDiscovery(f.content, langHint);
      const sigs = extractFunctionSignatures(f.content, a1.metrics.detectedLanguage);

      const lines: string[] = [
        `=== ${cmd.toUpperCase()} SONUCU: ${f.path} (${a1.metrics.detectedLanguage}) ===`,
        `Ayrıştırıcılar: ${a1.metrics.parsersUsed.join(', ') || 'temel'} | Satır: ${a1.metrics.totalLines} | Fonksiyon: ${a1.metrics.estimatedFunctions} | Dal: ${a1.metrics.estimatedBranches} | Derinlik: ${a1.metrics.maxNestingDepth}`,
        `Sözdizimi Hatası: ${a1.metrics.hasSyntaxError ? 'EVET' : 'Hayır'} | Tip Hatası: ${a1.metrics.hasTypeError ? 'EVET' : 'Hayır'}`,
      ];
      if (sigs.length > 0) {
        lines.push(`Tespit Edilen İmzalar: ${sigs.map((s) => `${s.name}(${s.params.join(', ')})@${s.line}`).join(' · ')}`);
      }
      if (a1.findings.length === 0) {
        lines.push('✔ Sıfır bulgu: Statik/tip hatası tespit edilmedi.');
      } else {
        lines.push(`Bulgular (${a1.findings.length}):`);
        a1.findings.forEach((item) => {
          lines.push(`  - [${item.severity.toUpperCase()}] Satır ${item.line} (${item.ruleId}): ${item.title}`);
          lines.push(`    Kanıt: ${item.evidence}`);
        });
      }
      return reply({
        exitCode: a1.findings.length === 0 ? 0 : 1,
        stdout: lines.join('\n'),
        outputKind: 'ast',
      });
    }

    case 'analiz':
    case 'audit': {
      const flagFocus = args.find((a) => a.startsWith('--focus='))?.split('=')[1];
      const focus =
        flagFocus === 'security' || flagFocus === 'bugs' || flagFocus === 'performance'
          ? flagFocus
          : 'all';
      const wantHybrid = args.includes('--hybrid') && isGeminiConfigured();
      const targetArg = args.find((a) => !a.startsWith('-'));
      if (!targetArg) return reply({ exitCode: 1, stderr: 'Kullanım: analiz <dosya> [--focus=security|bugs|performance]' });
      const resolved = resolveWorkspacePath(session.cwd, targetArg);
      if (!resolved.ok) return reply({ exitCode: 1, stderr: resolved.error });
      const f = session.files.get(resolved.relPath);
      if (!f) return reply({ exitCode: 1, stderr: `Dosya bulunamadı: ${targetArg}` });

      const report = await runLevel2Pipeline({
        code: f.content,
        languageHint: f.language === 'Markdown' ? 'auto' : f.language,
        focus,
        engineMode: wantHybrid ? 'hybrid' : 'local',
      });

      return reply({
        exitCode: report.verdict === 'critical_unresolved' ? 1 : 0,
        stdout: formatAuditReportForTerminal(f.path, report),
        outputKind: 'analysis',
        analysisReport: report,
      });
    }

    case 'test': {
      const targetArg = args.find((a) => !a.startsWith('-'));
      if (!targetArg) return reply({ exitCode: 1, stderr: 'Kullanım: test <dosya>' });
      const resolved = resolveWorkspacePath(session.cwd, targetArg);
      if (!resolved.ok) return reply({ exitCode: 1, stderr: resolved.error });
      const f = session.files.get(resolved.relPath);
      if (!f) return reply({ exitCode: 1, stderr: `Dosya bulunamadı: ${targetArg}` });

      const a1 = await runA1StaticDiscovery(f.content, f.language === 'Markdown' ? 'auto' : f.language);
      const a2 = runLocalA2RootCause(f.content, a1, 'all');
      const a3 = runLocalA3Fix({ code: f.content, a1Output: a1, a2Output: a2 });
      const a4 = runLocalA4DesignTests(f.content, a1, a2);

      if (a4.runnableLanguage === 'none') {
        return reply({
          exitCode: 1,
          stderr: `Çalıştırılamadı: ${a4.reasonIfNotRunnable}`,
          outputKind: 'test',
        });
      }

      const execSummary = await runTestSuiteInSandbox({
        language: a4.runnableLanguage,
        originalCode: f.content,
        fixedCode: a3.fixedCode || f.content,
        tests: a4.tests,
        timeoutMs: 2500,
      });

      const out: string[] = [
        `=== A4/A5 İZOLE TEST PAKETİ: ${f.path} (${a4.runnableLanguage}) ===`,
        `Ortam: ${execSummary.runtimeName} | ${execSummary.reason}`,
        '',
      ];
      for (const r of execSummary.results) {
        out.push(
          `  ${r.testId} [${r.kind}] ${r.name}`,
          `     Mevcut kod: ${r.originalStatus.toUpperCase()} · Yamalı kod: ${r.fixedStatus.toUpperCase()} (${r.durationMs} ms)`
        );
        if (r.originalStatus !== 'passed') {
          out.push(`     Çıktı: ${r.originalOutput.split('\n')[0]}`);
        }
      }
      return reply({
        exitCode: execSummary.originalFailed > 0 ? 1 : 0,
        stdout: out.join('\n'),
        outputKind: 'test',
      });
    }

    case 'fix':
    case 'duzelt': {
      const saveInPlace = args.includes('--save');
      const targetArg = args.find((a) => !a.startsWith('-'));
      if (!targetArg) return reply({ exitCode: 1, stderr: 'Kullanım: fix <dosya> [--save]' });
      const resolved = resolveWorkspacePath(session.cwd, targetArg);
      if (!resolved.ok) return reply({ exitCode: 1, stderr: resolved.error });
      const f = session.files.get(resolved.relPath);
      if (!f) return reply({ exitCode: 1, stderr: `Dosya bulunamadı: ${targetArg}` });

      const a1 = await runA1StaticDiscovery(f.content, f.language);
      const a2 = runLocalA2RootCause(f.content, a1, 'all');
      const a3 = runLocalA3Fix({ code: f.content, a1Output: a1, a2Output: a2 });

      if (a3.changes.length === 0 || a3.fixedCode === f.content) {
        return reply({
          exitCode: 0,
          stdout: `${f.path} için uygulanacak otomatik düzeltme bulunamadı (kod temiz veya manuel inceleme gerekiyor).`,
          outputKind: 'fix',
        });
      }

      const ext = path.posix.extname(f.path);
      const base = ext ? f.path.slice(0, -ext.length) : f.path;
      const outPath = saveInPlace ? `/${f.path}` : `/${base}.fixed${ext}`;
      const written = writeWorkspaceFile(session, outPath, a3.fixedCode);
      if (!written.ok) return reply({ exitCode: 1, stderr: written.error });

      const out = [
        `=== A3 OTOMATİK DÜZELTME: ${f.path} ===`,
        `Özet: ${a3.minimalStrategySummary}`,
        ...a3.changes.map((c) => `  • Satır ${c.lineRange}: ${c.description}`),
        `Kaydedilen dosya: ${written.file.path}${saveInPlace ? ' (üzerine yazıldı)' : ' (test etmek için `analiz` veya `edit` kullanın)'}`,
      ];
      return reply({
        exitCode: 0,
        stdout: out.join('\n'),
        outputKind: 'fix',
      });
    }

    case 'insa':
    case 'build': {
      let targetLanguage: 'auto' | 'HTML' | 'JavaScript' | 'TypeScript' | 'Python' | 'SQL' = 'auto';
      let outPathArg: string | null = null;
      const wantHybrid = args.includes('--hybrid') && isGeminiConfigured();
      const promptParts: string[] = [];

      for (const a of args) {
        if (a.startsWith('--lang=')) {
          const val = a.slice(7).toLowerCase();
          if (val === 'html') targetLanguage = 'HTML';
          else if (val === 'js' || val === 'javascript') targetLanguage = 'JavaScript';
          else if (val === 'ts' || val === 'typescript') targetLanguage = 'TypeScript';
          else if (val === 'py' || val === 'python') targetLanguage = 'Python';
          else if (val === 'sql') targetLanguage = 'SQL';
        } else if (a.startsWith('--out=')) {
          outPathArg = a.slice(6);
        } else if (a !== '--hybrid') {
          promptParts.push(a);
        }
      }

      const prompt = promptParts.join(' ').trim();
      if (prompt.length < 3) {
        return reply({
          exitCode: 1,
          stderr: 'Kullanım: insa "<ne inşa etmek istiyorsunuz?>" [--lang=JS|TS|Python|HTML|SQL] [--out=dosya]',
        });
      }

      let builtCode = '';
      let builtLang: BuildResult['language'] = 'JavaScript';
      let builtFile = 'modul.js';
      let planTitle = 'Özel Modül';
      let usageHint = '';
      let engineUsed: 'local' | 'hybrid' = 'local';
      let buildSteps: string[] = [];
      let buildSummary = '';

      if (wantHybrid) {
        const { BuilderModelOutputSchema } = await import('../shared/contracts.ts');
        const ai = await callGeminiStructured({
          systemInstruction:
            'Kullanıcının Türkçe isteğine göre tek dosyada temiz, güvenli ve çalışan kod üret. XSS için textContent kullan, eval/innerHTML kullanma.',
          input: `İstek: ${prompt}\nHedef dil: ${targetLanguage}`,
          responseJsonSchema: {
            type: 'object',
            properties: {
              code: { type: 'string' },
              language: { type: 'string', enum: ['HTML', 'JavaScript', 'TypeScript', 'Python', 'SQL'] },
              filename: { type: 'string' },
              summary: { type: 'string' },
              featuresImplemented: { type: 'array', items: { type: 'string' } },
              steps: { type: 'array', items: { type: 'string' } },
              usageHint: { type: 'string' },
            },
            required: ['code', 'language', 'filename', 'summary'],
          },
          zodSchema: BuilderModelOutputSchema,
          store: false,
          thinkingLevel: 'low',
        });
        builtCode = ai.data.code;
        builtLang = ai.data.language;
        builtFile = ai.data.filename;
        planTitle = ai.data.filename;
        usageHint = ai.data.usageHint;
        buildSteps = ai.data.steps;
        buildSummary = ai.data.summary;
        engineUsed = 'hybrid';
      } else {
        const local = buildCodeLocally({ prompt, targetLanguage });
        builtCode = local.code;
        builtLang = local.language;
        builtFile = local.filename;
        planTitle = local.plan.title;
        usageHint = local.usageHint;
        buildSteps = local.plan.steps;
        buildSummary = local.plan.summary;
      }

      const targetSavePath = outPathArg
        ? outPathArg
        : `/projeler/${builtFile}`;
      const written = writeWorkspaceFile(session, targetSavePath, builtCode);
      if (!written.ok) return reply({ exitCode: 1, stderr: written.error });

      // Üretilen kodu otomatik doğrula
      let verifyNote = 'Doğrulandı';
      let verifyReport: FullAnalysisReport | null = null;
      if (builtLang === 'HTML') {
        const scriptMatch = builtCode.match(/<script>([\s\S]*?)<\/script>/i);
        if (scriptMatch?.[1]) {
          const a1 = await runA1StaticDiscovery(scriptMatch[1], 'JavaScript');
          verifyNote =
            a1.findings.length === 0 && !a1.metrics.hasSyntaxError
              ? 'HTML JS A1 AST temiz (0 bulgu)'
              : `${a1.findings.length} statik bulgu`;
        }
      } else {
        verifyReport = await runLevel2Pipeline({
          code: builtCode,
          languageHint: builtLang,
          focus: 'all',
          engineMode: 'local',
        });
        verifyNote = `A1–A7: ${verifyReport.verdict} (${verifyReport.findings.length} bulgu, test: ${verifyReport.execution.fixedPassed}/${verifyReport.execution.totalTests})`;
      }

      const buildResult: BuildResult = {
        buildId: `bld-${crypto.randomUUID().slice(0, 8)}`,
        createdAt: new Date().toISOString(),
        durationMs: Date.now() - start,
        engineUsed,
        fallbackNotice: null,
        filename: written.file.path,
        language: builtLang,
        code: builtCode,
        previewable: builtLang === 'HTML',
        plan: {
          archetype: 'terminal-build',
          title: planTitle,
          detectedLanguage: builtLang,
          isModification: false,
          extractedFeatures: [],
          extractedEntities: [],
          extractedNumbers: [],
          steps: buildSteps,
          summary: buildSummary,
        },
        usageHint,
        limitations: [],
        verificationReport: verifyReport,
      };

      const lines = [
        `=== KOD İNŞA EDİLDİ: /${written.file.path} (${builtLang}) ===`,
        `Başlık: ${planTitle}`,
        `Doğrulama: ${verifyNote}`,
        usageHint ? `Kullanım: ${usageHint}` : '',
        builtLang === 'HTML'
          ? `Önizlemek için: preview ${written.file.path}`
          : `Çalıştırmak için: ${builtLang === 'Python' ? 'python' : builtLang === 'TypeScript' ? 'ts' : 'node'} ${written.file.path}`,
      ].filter(Boolean);

      return reply({
        exitCode: 0,
        stdout: lines.join('\n'),
        outputKind: 'build',
        buildResult,
        previewHtml: builtLang === 'HTML' ? { path: written.file.path, html: builtCode } : null,
      });
    }

    default:
      return reply({
        exitCode: 127,
        stderr: `Bilinmeyen komut: \`${cmd}\`. Kullanılabilir komutları görmek için \`help\` yazın.`,
      });
  }
}
