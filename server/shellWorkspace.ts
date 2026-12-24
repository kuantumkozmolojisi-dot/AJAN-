/**
 * İzole Geliştirici Kabuğu (Gerçek Linux Bash) ve Ajan Çalışma Alanı Motoru
 *
 * Güvenlik ve Dürüstlük Garantileri:
 * - Her oturum `os.tmpdir()/ajan-ws-<sessionId>/` altında gerçek bir geçici klasörde yaşar;
 *   süresi dolan oturumların klasörleri diskten temizlenir.
 * - Genel kabuk komutları, boru hatları (`|`), zincirler (`&&`, `||`, `;`), yönlendirmeler (`>`, `>>`, `<`),
 *   `git`, `npm`, `node`, `python3`, `grep`, `sed`, `awk`, `diff`, `tar` doğrudan gerçek `/usr/bin/bash` ile çalışır.
 * - Host gizli anahtarları (`GEMINI_API_KEY`, `APP_URL`, `process.env`) alt süreçlere ASLA aktarılmaz.
 * - Sistem dizinlerine (`/etc`, `/proc`, `/sys`, `/app`, `/root`, `/var`, `169.254.169.254`) erişim,
 *   kök dışı `..` kaçışı ve kök dışına çıkan sembolik bağlar (symlink) engellenir.
 * - Tümleşik `analiz`, `test`, `fix`, `insa`, `ast`, `tsc`, `edit`, `preview` komutları A1–A7 ajanlarıyla entegredir.
 */

import { spawn } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import type {
  BuildResult,
  FullAnalysisReport,
  TerminalExecResponse,
  TerminalUploadFileInput,
  TerminalUploadResponse,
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
import {
  getDbSession,
  getDbSessionFiles,
  listUserDbSessions,
  replaceDbSessionFiles,
  updateDbSessionCwd,
  upsertDbSession,
  upsertDbSessionFile,
  type DbWorkspaceSummary,
} from './workspaceDb.ts';

export class WorkspaceOwnershipError extends Error {
  readonly status = 403;
  constructor(message = 'Bu çalışma alanı oturumu başka bir kullanıcıya aittir.') {
    super(message);
    this.name = 'WorkspaceOwnershipError';
  }
}

export interface WorkspaceSession {
  id: string;
  ownerId: string;
  fsRoot: string; // Gerçek geçici kök dizin: /tmp/ajan-ws-<id>
  cwd: string; // Sanal POSIX yol: '/' veya '/ornekler'
  dirs: Set<string>;
  files: Map<string, WorkspaceFile>; // key = baştaki '/' olmayan POSIX göreli yol
  history: string[];
  lastAccess: number;
}

const SESSION_TTL_MS = 2 * 60 * 60 * 1000;
const MAX_SESSIONS = 64;
const MAX_FILES_PER_SESSION = 150;
const MAX_FILE_BYTES = 262_144; // 256 KB/dosya
const MAX_OUTPUT_BYTES = 200_000;

const sessions = new Map<string, WorkspaceSession>();

function removeSessionDiskDir(fsRoot: string): void {
  try {
    fs.rmSync(fsRoot, { recursive: true, force: true });
  } catch {
    // Temizleme sırasında oluşabilecek yarış hatasını yoksay
  }
}

function pruneSessions(): void {
  const now = Date.now();
  for (const [id, sess] of sessions.entries()) {
    if (now - sess.lastAccess > SESSION_TTL_MS) {
      removeSessionDiskDir(sess.fsRoot);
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
    if (oldestId) {
      const target = sessions.get(oldestId);
      if (target) removeSessionDiskDir(target.fsRoot);
      sessions.delete(oldestId);
    } else {
      break;
    }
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
  if (ext === '.sh' || ext === '.bash') return 'Bash';
  if (ext === '.css' || ext === '.scss') return 'CSS';
  if (ext === '.md' || ext === '.txt' || ext === '.csv' || ext === '.yml' || ext === '.yaml') return 'Markdown';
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
  const dirs = new Set<string>(['/', '/ornekler', '/projeler', '/yuklenenler']);
  const files = new Map<string, WorkspaceFile>();

  const seed = (filePath: string, language: string, content: string) => {
    files.set(filePath, { path: filePath, language, content, updatedAt: now });
  };

  seed(
    'README.md',
    'Markdown',
    `# İzole Geliştirici Kabuğu (Linux Bash + A1–A7 Ajanları)

Bu terminal her oturum için ayrılmış gerçek bir Linux Bash çalışma klasöründe çalışır ve A1–A7 denetim hattıyla tümleşiktir.

## Kabuk & Geliştirici Komutları (Gerçek Bash)
- Dosya & Boru Hatları: ls -la, cd, pwd, cat, grep, sed, awk, sort, uniq, wc, diff, find, tar, |, &&, >, >>
- Sürüm & Paket: git init / status / commit, npm init -y / test / run, node, python3
- Harici Dosyalar: Üstteki "Dosya Yükle" / "Klasör Yükle" butonlarıyla izin vererek yüklediğiniz dosyalar \`/yuklenenler/\` içine kaydedilir.

## Ajan Komutları
- analiz <dosya> [--focus=security|bugs|performance]  (Tam A1–A7 denetimi)
- test <dosya>                                       (A4 test tasarımı + A5 izole çalıştırma)
- fix <dosya> [--save]                               (A3 minimal düzeltme yaması)
- insa "<istek>" [--lang=HTML|JS|TS|Python|SQL]      (Doğal dilden kod üretimi)
- ast <dosya> | tsc <dosya.ts> | edit <dosya> | preview <dosya.html>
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

  const lower = input.toLowerCase();
  if (/^\/(?:etc|proc|sys|dev|var|usr|bin|sbin|root|home|app|tmp|boot|lib)\b/.test(lower)) {
    return {
      ok: false,
      error: `Güvenlik sınırı: Çalışma alanı dışındaki sistem yoluna (${input}) erişim engellendi.`,
    };
  }

  if (/(?:^|\/)\.\.(?:\/|$)/.test(input)) {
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

function writeFileToSessionDisk(session: WorkspaceSession, relPath: string, content: string): void {
  const safeAbs = path.resolve(session.fsRoot, relPath);
  const realRoot = fs.realpathSync(session.fsRoot);
  if (safeAbs !== realRoot && !safeAbs.startsWith(`${realRoot}${path.sep}`)) {
    throw new Error('Güvenlik sınırı: Disk yolu kök dışına çıktı.');
  }
  fs.mkdirSync(path.dirname(safeAbs), { recursive: true });
  fs.writeFileSync(safeAbs, content, 'utf8');
}

function syncSessionMapToDisk(session: WorkspaceSession): void {
  fs.mkdirSync(session.fsRoot, { recursive: true });
  for (const d of session.dirs) {
    if (d === '/') continue;
    const rel = d.slice(1);
    const target = path.resolve(session.fsRoot, rel);
    if (target.startsWith(`${session.fsRoot}${path.sep}`)) {
      fs.mkdirSync(target, { recursive: true });
    }
  }
  for (const f of session.files.values()) {
    writeFileToSessionDisk(session, f.path, f.content);
  }
}

const SKIP_SCAN_DIRS = new Set(['.git', 'node_modules', '.npm-cache']);

function syncDiskToSessionMap(session: WorkspaceSession): void {
  if (!fs.existsSync(session.fsRoot)) {
    fs.mkdirSync(session.fsRoot, { recursive: true });
  }
  const realRoot = fs.realpathSync(session.fsRoot);
  const nextDirs = new Set<string>(['/']);
  const nextFiles = new Map<string, WorkspaceFile>();

  const walk = (absDir: string, posixPrefix: string) => {
    let entries: fs.Dirent[];
    try {
      entries = fs.readdirSync(absDir, { withFileTypes: true });
    } catch {
      return;
    }

    for (const entry of entries) {
      if (entry.name.startsWith('.ajan_')) continue;
      const absChild = path.join(absDir, entry.name);
      const posixChild = posixPrefix ? `${posixPrefix}/${entry.name}` : entry.name;

      // Sembolik bağ kontrolü — kök dışına işaret eden symlink varsa anında sil
      if (entry.isSymbolicLink()) {
        try {
          const targetReal = fs.realpathSync(absChild);
          if (targetReal !== realRoot && !targetReal.startsWith(`${realRoot}${path.sep}`)) {
            fs.unlinkSync(absChild);
            continue;
          }
        } catch {
          try {
            fs.unlinkSync(absChild);
          } catch {
            // yoksay
          }
          continue;
        }
      }

      if (entry.isDirectory()) {
        if (SKIP_SCAN_DIRS.has(entry.name)) continue;
        nextDirs.add(`/${posixChild}`);
        walk(absChild, posixChild);
      } else if (entry.isFile()) {
        if (nextFiles.size >= MAX_FILES_PER_SESSION) continue;
        try {
          const stat = fs.statSync(absChild);
          if (stat.size > MAX_FILE_BYTES) continue;
          const buf = fs.readFileSync(absChild);
          if (buf.includes(0)) continue; // İkili dosya (binary) UI düzenleyicisine alma
          const content = buf.toString('utf8');
          const prev = session.files.get(posixChild);
          const updatedAt = new Date(stat.mtimeMs).toISOString();
          nextFiles.set(posixChild, {
            path: posixChild,
            content,
            language: prev && prev.content === content ? prev.language : langFromFilename(posixChild, content),
            updatedAt,
          });
        } catch {
          // Okunamayan dosyayı atla
        }
      }
    }
  };

  walk(session.fsRoot, '');
  session.dirs = nextDirs;
  session.files = nextFiles;
}

export function clearInMemorySessionsForTest(): void {
  for (const sess of sessions.values()) {
    removeSessionDiskDir(sess.fsRoot);
  }
  sessions.clear();
}

export function listOwnerWorkspaces(ownerId: string): DbWorkspaceSummary[] {
  return listUserDbSessions(ownerId);
}

export function getOrCreateWorkspaceSession(params: {
  sessionId?: string;
  ownerId: string;
  activeEditorCode?: string;
  activeEditorLanguage?: string;
  restoreFiles?: WorkspaceFile[];
  restoreFromCloud?: boolean;
}): WorkspaceSession {
  if (!params.ownerId || !params.ownerId.trim()) {
    throw new WorkspaceOwnershipError('Oturum için doğrulanmış kullanıcı kimliği gereklidir.');
  }
  const ownerId = params.ownerId.trim();
  pruneSessions();

  const id =
    params.sessionId && /^[a-zA-Z0-9_-]{4,80}$/.test(params.sessionId)
      ? params.sessionId
      : `shell-${crypto.randomUUID().slice(0, 12)}`;

  let session = sessions.get(id);
  if (session && session.ownerId !== ownerId) {
    throw new WorkspaceOwnershipError('Bu çalışma alanı oturumu başka bir kullanıcıya aittir.');
  }

  if (!session) {
    const dbSession = getDbSession(id);
    if (dbSession) {
      if (dbSession.ownerId !== ownerId) {
        throw new WorkspaceOwnershipError('Bu çalışma alanı oturumu başka bir kullanıcıya aittir.');
      }
      const dbFiles = getDbSessionFiles(id);
      const dirs = new Set<string>(['/', '/ornekler', '/projeler', '/yuklenenler']);
      const files = new Map<string, WorkspaceFile>();
      for (const f of dbFiles) {
        files.set(f.path, f);
      }
      const fsRoot = path.join(os.tmpdir(), `ajan-ws-${id}`);
      removeSessionDiskDir(fsRoot);
      fs.mkdirSync(fsRoot, { recursive: true });
      session = {
        id,
        ownerId: dbSession.ownerId,
        fsRoot,
        cwd: dbSession.cwd || '/',
        dirs,
        files,
        history: [],
        lastAccess: Date.now(),
      };
      for (const f of files.values()) {
        ensureParentDirs(session, f.path);
      }
      syncSessionMapToDisk(session);
      sessions.set(id, session);
    } else {
      const now = new Date().toISOString();
      const hasCloudSnapshot = Boolean(params.restoreFromCloud);
      const seeded = seedStarterFiles();
      const fsRoot = path.join(os.tmpdir(), `ajan-ws-${id}`);
      removeSessionDiskDir(fsRoot);
      fs.mkdirSync(fsRoot, { recursive: true });
      session = {
        id,
        ownerId,
        fsRoot,
        cwd: '/',
        dirs: hasCloudSnapshot ? new Set<string>(['/', '/ornekler', '/projeler', '/yuklenenler']) : seeded.dirs,
        files: hasCloudSnapshot ? new Map<string, WorkspaceFile>() : seeded.files,
        history: [],
        lastAccess: Date.now(),
      };

      if (params.restoreFiles && params.restoreFiles.length > 0) {
        for (const item of params.restoreFiles.slice(0, MAX_FILES_PER_SESSION)) {
          const resolved = resolveWorkspacePath('/', item.path);
          if (!resolved.ok || !resolved.relPath || item.content.includes('\0')) continue;
          if (Buffer.byteLength(item.content, 'utf8') > MAX_FILE_BYTES) continue;
          ensureParentDirs(session, resolved.relPath);
          session.files.set(resolved.relPath, {
            path: resolved.relPath,
            content: item.content,
            language: item.language || langFromFilename(resolved.relPath, item.content),
            updatedAt: item.updatedAt || now,
          });
        }
      }

      syncSessionMapToDisk(session);
      upsertDbSession({
        id: session.id,
        ownerId: session.ownerId,
        cwd: session.cwd,
        createdAt: now,
        updatedAt: now,
      });
      replaceDbSessionFiles(session.id, listSessionFiles(session), now);
      sessions.set(id, session);
    }
  }
  session.lastAccess = Date.now();

  if (params.activeEditorCode && params.activeEditorCode.trim().length > 0) {
    const lang =
      params.activeEditorLanguage && params.activeEditorLanguage !== 'auto'
        ? params.activeEditorLanguage
        : detectLanguageServer(params.activeEditorCode, 'auto');
    const ext = extFromLanguage(lang);
    const activeName = `aktif_kod.${ext}`;
    for (const key of Array.from(session.files.keys())) {
      if (key.startsWith('aktif_kod.') && key !== activeName) {
        session.files.delete(key);
        try {
          fs.rmSync(path.resolve(session.fsRoot, key), { force: true });
        } catch {
          // yoksay
        }
      }
    }
    const updatedFile: WorkspaceFile = {
      path: activeName,
      content: params.activeEditorCode,
      language: lang,
      updatedAt: new Date().toISOString(),
    };
    session.files.set(activeName, updatedFile);
    writeFileToSessionDisk(session, activeName, params.activeEditorCode);
    replaceDbSessionFiles(session.id, listSessionFiles(session), updatedFile.updatedAt);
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
  const byteLen = Buffer.byteLength(content, 'utf8');
  if (byteLen > MAX_FILE_BYTES) {
    return { ok: false, error: `Dosya boyutu ${Math.round(MAX_FILE_BYTES / 1024)} KB sınırını aşıyor.` };
  }
  if (content.includes('\0')) {
    return { ok: false, error: 'İkili (binary) içerik desteklenmiyor.' };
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
  writeFileToSessionDisk(session, resolved.relPath, content);
  upsertDbSessionFile(session.id, file);
  return { ok: true, file };
}

/**
 * Harici kullanıcı dosya/klasörlerini toplu ve güvenli biçimde `yuklenenler/` altına yazar.
 */
export function uploadWorkspaceFiles(params: {
  sessionId?: string;
  ownerId: string;
  files: TerminalUploadFileInput[];
}): TerminalUploadResponse {
  const start = Date.now();
  const session = getOrCreateWorkspaceSession({ sessionId: params.sessionId, ownerId: params.ownerId });
  const uploadedPaths: string[] = [];
  const rejected: Array<{ path: string; reason: string }> = [];
  let totalBytes = 0;

  for (const item of params.files) {
    const rawRel = item.relativePath.trim().replace(/\\/g, '/').replace(/^\/+/, '');
    if (!rawRel || rawRel.includes('\0')) {
      rejected.push({ path: item.relativePath, reason: 'Geçersiz dosya yolu.' });
      continue;
    }
    if (
      rawRel.split('/').some((seg) => seg === '..' || seg === '.') ||
      /^(?:etc|proc|sys|dev|var|usr|bin|sbin|root|home|app|tmp|boot|lib)(?:\/|$)/i.test(rawRel)
    ) {
      rejected.push({
        path: item.relativePath,
        reason: 'Güvenlik sınırı: Yol geçişi (../) veya sistem yolu reddedildi.',
      });
      continue;
    }

    const targetRel = rawRel.startsWith('yuklenenler/') ? rawRel : `yuklenenler/${rawRel}`;
    const bytes = Buffer.byteLength(item.content, 'utf8');
    if (bytes > MAX_FILE_BYTES) {
      rejected.push({
        path: item.relativePath,
        reason: `Dosya boyutu (${Math.round(bytes / 1024)} KB) 256 KB sınırını aşıyor.`,
      });
      continue;
    }
    if (item.content.includes('\0')) {
      rejected.push({
        path: item.relativePath,
        reason: 'İkili (binary) dosya içeriği güvenlik gerekçesiyle reddedildi.',
      });
      continue;
    }

    const written = writeWorkspaceFile(session, `/${targetRel}`, item.content);
    if (!written.ok) {
      rejected.push({ path: item.relativePath, reason: written.error });
      continue;
    }
    uploadedPaths.push(written.file.path);
    totalBytes += bytes;
  }

  return {
    sessionId: session.id,
    uploadedCount: uploadedPaths.length,
    totalBytes,
    durationMs: Date.now() - start,
    uploadedPaths,
    rejected,
    files: listSessionFiles(session),
  };
}

function tokenizeSimpleCommand(raw: string): string[] {
  const tokens: string[] = [];
  let current = '';
  let quote: '"' | "'" | null = null;
  let escaped = false;

  for (let i = 0; i < raw.length; i++) {
    const ch = raw[i];
    if (escaped) {
      current += ch === 'n' ? '\n' : ch === 't' ? '\t' : ch;
      escaped = false;
      continue;
    }
    if (ch === '\\' && quote !== "'") {
      escaped = true;
      continue;
    }
    if (quote) {
      if (ch === quote) quote = null;
      else current += ch;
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
    current += ch;
  }
  if (current.length > 0) tokens.push(current);
  return tokens;
}

function hasShellControlSyntax(raw: string): boolean {
  let quote: '"' | "'" | null = null;
  let escaped = false;
  for (let i = 0; i < raw.length; i++) {
    const ch = raw[i];
    if (escaped) {
      escaped = false;
      continue;
    }
    if (ch === '\\' && quote !== "'") {
      escaped = true;
      continue;
    }
    if (quote) {
      if (ch === quote) quote = null;
      continue;
    }
    if (ch === '"' || ch === "'") {
      quote = ch;
      continue;
    }
    if (ch === '|' || ch === ';' || ch === '>' || ch === '<' || ch === '`') {
      return true;
    }
    if (ch === '&' && raw[i + 1] === '&') {
      return true;
    }
    if (ch === '$' && raw[i + 1] === '(') {
      return true;
    }
  }
  return false;
}

/**
 * Bash komutuna geçmeden önce sistem yollarına ve kök dışına çıkış denemelerine karşı güvenlik denetimi yapar.
 */
function validateShellCommandSecurity(
  rawCmd: string,
  session: WorkspaceSession
): { ok: true; rewrittenCmd: string } | { ok: false; error: string } {
  if (rawCmd.includes('\0')) {
    return { ok: false, error: 'Güvenlik sınırı: Komutta geçersiz null karakter.' };
  }

  // Host sistem dizinlerine ve cloud metadata servisine erişim denemelerini engelle
  const forbiddenAbsPattern =
    /(?:^|[\s"'=:(><])(\/(?:etc|proc|sys|app|root|var|boot|home|tmp)(?:\/[^\s"'`;|&)]*)?)/i;
  const absMatch = rawCmd.match(forbiddenAbsPattern);
  if (absMatch) {
    return {
      ok: false,
      error: `Güvenlik sınırı: Çalışma alanı dışındaki sistem yoluna (${absMatch[1]}) erişim engellendi.`,
    };
  }

  // `/dev/tcp`, `/dev/udp`, `/dev/sd`, `/dev/mem` veya `169.254.169.254` engeli (yalnızca `/dev/null` serbest)
  const devMatch = rawCmd.match(/\/dev\/([a-zA-Z0-9_-]+)/);
  if (devMatch && devMatch[1] !== 'null') {
    return {
      ok: false,
      error: `Güvenlik sınırı: /dev/${devMatch[1]} aygıt erişimi engellendi.`,
    };
  }
  if (/169\.254\.169\.254|metadata\.google\.internal/i.test(rawCmd)) {
    return {
      ok: false,
      error: 'Güvenlik sınırı: Bulut metadata adresine erişim engellendi.',
    };
  }

  // Çalışma alanı dışına `ln -s` veya ham ağ araçları engeli
  if (/(?:^|[;|&]\s*)(?:nc|ncat|socat|telnet|ssh|scp|sftp)\b/i.test(rawCmd)) {
    return {
      ok: false,
      error: 'Güvenlik sınırı: İzin verilmeyen ağ/tünel komutu engellendi.',
    };
  }

  // Göreceli `..` geçişlerinin sanal `/` dışına taşmadığını doğrula
  const pathCandidates = rawCmd.match(/(?:^|\s)([^\s;|&><"'`]*\.\.[^\s;|&><"'`]*)/g) ?? [];
  const baseParts = session.cwd === '/' ? [] : session.cwd.slice(1).split('/').filter(Boolean);
  for (const rawCand of pathCandidates) {
    const cand = rawCand.trim().replace(/\\/g, '/');
    const segs = cand.startsWith('/') ? cand.slice(1).split('/') : [...baseParts, ...cand.split('/')];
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

  // `cd /ornekler` veya `cd /` gibi çalışma alanı içi POSIX kök yolunu fiziksel session.fsRoot yoluna eşle
  let rewrittenCmd = rawCmd.replace(
    /(^|\s|&&|\|\||;)\s*cd\s+\/(?=\s|$|;|&&|\|\|)/g,
    `$1 cd "${session.fsRoot}"`
  );
  rewrittenCmd = rewrittenCmd.replace(
    /(^|\s|&&|\|\||;)\s*cd\s+\/([^\s;|&]+)/g,
    (_m, prefix: string, sub: string) => `${prefix} cd "${session.fsRoot}/${sub}"`
  );

  // `npm install` veya `npm i` çalıştırılırsa lifecycle betiklerini devre dışı bırak
  if (/^\s*npm\s+(?:install|i|ci)\b/.test(rewrittenCmd) && !rewrittenCmd.includes('--ignore-scripts')) {
    rewrittenCmd = rewrittenCmd.replace(
      /^(\s*npm\s+(?:install|i|ci)\b)/,
      '$1 --ignore-scripts --no-audit --no-fund'
    );
  }

  return { ok: true, rewrittenCmd };
}

async function runBashInSessionWorkspace(
  session: WorkspaceSession,
  rawCmd: string
): Promise<{
  stdout: string;
  stderr: string;
  exitCode: number;
  timedOut: boolean;
}> {
  const sec = validateShellCommandSecurity(rawCmd, session);
  if (!sec.ok) {
    return { stdout: '', stderr: sec.error, exitCode: 126, timedOut: false };
  }

  const realRoot = fs.realpathSync(session.fsRoot);
  const absCwd = session.cwd === '/' ? realRoot : path.resolve(realRoot, session.cwd.slice(1));
  if (!fs.existsSync(absCwd)) {
    fs.mkdirSync(absCwd, { recursive: true });
  }

  const cwdMarkerPath = path.join(os.tmpdir(), `ajan-cwd-${crypto.randomUUID()}.txt`);
  const npmCacheDir = path.join(realRoot, '.npm-cache');
  fs.mkdirSync(npmCacheDir, { recursive: true });

  const bashBin = ['/bin/bash', '/usr/bin/bash', '/usr/local/bin/bash'].find((p) => fs.existsSync(p));
  if (!bashBin) {
    return {
      stdout: '',
      stderr: 'Bu sunucu çalışma zamanında Linux bash kabuğu (/bin/bash) mevcut değil; yerli komutları (ls, cd, cat, analiz, test, node) kullanabilirsiniz.',
      exitCode: 127,
      timedOut: false,
    };
  }

  const pyBin = ['/usr/bin/python3', '/usr/local/bin/python3', '/bin/python3'].find((p) => fs.existsSync(p)) ?? 'python3';
  const nodeDir = path.dirname(process.execPath);
  const localBinDir = path.resolve(process.cwd(), 'node_modules', '.bin');
  const safePath = [nodeDir, localBinDir, '/usr/local/bin', '/usr/bin', '/bin']
    .filter((v, idx, arr) => Boolean(v) && arr.indexOf(v) === idx)
    .join(':');

  // Kullanıcı betiğinin bulunduğu konumu korumak için EXIT tuzağı ile son dizini yakala
  const wrappedScript = [
    'set -o pipefail',
    'ulimit -t 10 -f 40960 2>/dev/null || true',
    `python() { "${pyBin}" "$@"; }`,
    `trap 'pwd -P > "${cwdMarkerPath}" 2>/dev/null || true' EXIT`,
    sec.rewrittenCmd,
  ].join('\n');

  const isNpmCmd = /\bnpm\b/.test(rawCmd);
  const timeoutMs = isNpmCmd ? 15_000 : 8_000;

  return new Promise((resolve) => {
    const cleanEnv: Record<string, string> = {
      HOME: realRoot,
      PWD: absCwd,
      PATH: safePath,
      TERM: 'xterm-256color',
      LANG: 'C.UTF-8',
      npm_config_cache: npmCacheDir,
      NPM_CONFIG_UPDATE_NOTIFIER: 'false',
      GIT_CONFIG_GLOBAL: '/dev/null',
      GIT_CONFIG_SYSTEM: '/dev/null',
      GIT_AUTHOR_NAME: 'Geliştirici',
      GIT_AUTHOR_EMAIL: 'dev@ajan.local',
      GIT_COMMITTER_NAME: 'Geliştirici',
      GIT_COMMITTER_EMAIL: 'dev@ajan.local',
      PYTHONDONTWRITEBYTECODE: '1',
    };

    const child = spawn(bashBin, ['--noprofile', '--norc', '-s'], {
      cwd: absCwd,
      env: cleanEnv,
      stdio: ['pipe', 'pipe', 'pipe'],
    });

    let stdoutBuf = '';
    let stderrBuf = '';
    let timedOut = false;

    const timer = setTimeout(() => {
      timedOut = true;
      child.kill('SIGKILL');
    }, timeoutMs);

    child.stdout.on('data', (chunk: Buffer) => {
      if (stdoutBuf.length < MAX_OUTPUT_BYTES) {
        stdoutBuf += chunk.toString('utf8');
      }
    });
    child.stderr.on('data', (chunk: Buffer) => {
      if (stderrBuf.length < MAX_OUTPUT_BYTES) {
        stderrBuf += chunk.toString('utf8');
      }
    });

    child.on('error', (err) => {
      clearTimeout(timer);
      try {
        fs.rmSync(cwdMarkerPath, { force: true });
      } catch {
        // yoksay
      }
      resolve({
        stdout: stdoutBuf.trimEnd(),
        stderr: `Kabuk başlatma hatası: ${err.message}`,
        exitCode: 1,
        timedOut: false,
      });
    });

    child.on('close', (code) => {
      clearTimeout(timer);

      // Yeni çalışma dizinini doğrula ve kök içinde tut
      try {
        if (fs.existsSync(cwdMarkerPath)) {
          const reported = fs.readFileSync(cwdMarkerPath, 'utf8').trim();
          fs.rmSync(cwdMarkerPath, { force: true });
          if (reported) {
            const realNewCwd = fs.realpathSync(reported);
            if (realNewCwd === realRoot) {
              session.cwd = '/';
            } else if (realNewCwd.startsWith(`${realRoot}${path.sep}`)) {
              const rel = path.relative(realRoot, realNewCwd).split(path.sep).join('/');
              session.cwd = `/${rel}`;
            } else {
              session.cwd = '/';
            }
          }
        }
      } catch {
        session.cwd = '/';
      }

      // Diskteki dosya değişikliklerini oturum haritasına aktar (kök dışı sembolik bağları temizle)
      syncDiskToSessionMap(session);
      const syncNow = new Date().toISOString();
      updateDbSessionCwd(session.id, session.ownerId, session.cwd, syncNow);
      replaceDbSessionFiles(session.id, listSessionFiles(session), syncNow);

      // Çıktılarda geçici /tmp/ajan-ws-<id> yolunu gizleyip temiz /workspace gösterimi sun
      const cleanOut = stdoutBuf.replaceAll(realRoot, '/workspace').trimEnd();
      let cleanErr = stderrBuf.replaceAll(realRoot, '/workspace').trimEnd();
      if (timedOut) {
        cleanErr = `${cleanErr ? `${cleanErr}\n` : ''}Zaman aşımı: Komut ${timeoutMs / 1000} saniye sınırını aştığı için sonlandırıldı.`;
      }

      resolve({
        stdout: cleanOut.slice(0, MAX_OUTPUT_BYTES),
        stderr: cleanErr.slice(0, MAX_OUTPUT_BYTES),
        exitCode: timedOut ? 124 : code ?? 0,
        timedOut,
      });
    });

    child.stdin.write(`${wrappedScript}\n`);
    child.stdin.end();
  });
}

function formatTree(session: WorkspaceSession, startPosix: string): string {
  const lines: string[] = [startPosix === '/' ? '/ (çalışma alanı)' : startPosix];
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

const HELP_TEXT = `İzole Geliştirici Kabuğu & Ajan Komutları
============================================================
GERÇEK LINUX BASH KOMUTLARI & BORU HATLARI
  ls [-la], cd, pwd, cat, head, tail, wc, touch, mkdir, rm, cp, mv
  grep, sed, awk, sort, uniq, diff, tar, stat, du, find, env, history
  Boru ve zincir: cmd1 | cmd2   |   cmd1 && cmd2   |   echo "..." > dosya
  Sürüm ve paket: git init / status / add / commit / log
                  npm init -y / test / run / install <paket>
                  node <dosya.js>  |  python3 <dosya.py>  |  bash <betik.sh>

TÜMLEŞİK AJAN, DERLEME & EDİTÖR KOMUTLARI
  analiz <dosya>         Tam A1–A7 çoklu ajan denetimi çalıştırır
  test <dosya>           A4 test tasarlar ve A5 izole ortamda çalıştırır
  fix <dosya> [--save]   A3 yamasını uygular (--save dosyayı günceller)
  insa "<istek>"         Doğal dilden kod üretir [--lang=HTML|TS|Python|SQL] [--out=dosya]
  ast <dosya>            A1 Acorn/Python AST metrik ve fonksiyon imzalarını döker
  tsc <dosya.ts>         Gerçek TypeScript strict tip denetimi yapar
  ts <dosya.ts>          TypeScript dosyasını esbuild + Node ile çalıştırır
  edit <dosya>           Dosyayı Ana Kod Editörüne yükler
  preview <dosya.html>   HTML dosyasını Canlı Önizleme penceresinde açar
  tree [dizin]           Çalışma alanı ağaç yapısını gösterir
  pkg list               Kurulu yerel araç ve çalışma zamanlarını listeler
  clear                  Ekranı temizler`;

export async function executeTerminalCommand(params: {
  sessionId: string;
  ownerId: string;
  command: string;
  activeEditorCode?: string;
  activeEditorLanguage?: string;
}): Promise<TerminalExecResponse> {
  const start = Date.now();
  const session = getOrCreateWorkspaceSession({
    sessionId: params.sessionId,
    ownerId: params.ownerId,
    activeEditorCode: params.activeEditorCode,
    activeEditorLanguage: params.activeEditorLanguage,
  });

  const rawCmd = params.command.trim();
  if (rawCmd) {
    session.history.push(rawCmd);
    if (session.history.length > 100) session.history.shift();
  }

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

  if (!rawCmd) {
    return reply({ exitCode: 0, stdout: '' });
  }

  const hasShellOps = hasShellControlSyntax(rawCmd);
  const tokens = tokenizeSimpleCommand(rawCmd);
  const cmd = tokens[0]?.toLowerCase() ?? '';
  const args = tokens.slice(1);

  // Boru/zincir içermeyen özel çalışma alanı ve ajan komutları doğrudan tümleşik motorlara yönlenir
  if (!hasShellOps) {
    if (cmd === 'help' || cmd === 'yardim' || cmd === '?') {
      return reply({ exitCode: 0, stdout: HELP_TEXT });
    }

    if (cmd === 'clear' || cmd === 'cls') {
      return reply({ exitCode: 0, clearScreen: true, stdout: '' });
    }

    if (cmd === 'history') {
      return reply({
        exitCode: 0,
        stdout: session.history.map((h, i) => `${String(i + 1).padStart(3, ' ')}  ${h}`).join('\n'),
      });
    }

    if (cmd === 'tree') {
      const targetArg = args[0] ?? session.cwd;
      const resolved = resolveWorkspacePath(session.cwd, targetArg);
      if (!resolved.ok) return reply({ exitCode: 1, stderr: resolved.error });
      if (!session.dirs.has(resolved.posixPath)) {
        return reply({ exitCode: 1, stderr: `Dizin bulunamadı: ${targetArg}` });
      }
      return reply({ exitCode: 0, stdout: formatTree(session, resolved.posixPath) });
    }

    if (cmd === 'pkg' && (args[0] === 'list' || args.length === 0)) {
      const hasBash = ['/bin/bash', '/usr/bin/bash', '/usr/local/bin/bash'].some((p) => fs.existsSync(p));
      const hasGit = ['/usr/bin/git', '/usr/local/bin/git', '/bin/git'].some((p) => fs.existsSync(p));
      const hasPython = ['/usr/bin/python3', '/usr/local/bin/python3', '/bin/python3'].some((p) => fs.existsSync(p));
      return reply({
        exitCode: 0,
        stdout: [
          'Sunucuda kurulu gerçek kabuk, derleyiciler ve ajan motorları:',
          `  gnu-bash             ${hasBash ? 'kurulu (--noprofile --norc, izole geçici kök)' : 'bu konteynerde yok (yerleşik POSIX komutları aktif)'}`,
          `  nodejs               ${process.version} (--permission sandbox + kabuk çalıştırıcısı)`,
          `  git                  ${hasGit ? 'kurulu (yerel sürüm kontrolü)' : 'bu konteynerde yok'}`,
          `  python3              ${hasPython ? 'kurulu (-I -B izole çalıştırma + ast.parse)' : 'bu konteynerde yok (serverless)'}`,
          '  typescript           Compiler API + --strict --noEmit',
          '  acorn-ast            JS/JSX/HTML <script> derin AST analizörü',
          '  esbuild              TS/TSX/JSX dönüştürücü',
          '  ajan-pipeline        A1–A7 yerel denetim + otomatik onarım',
          '  yerel-insa-motoru    Sıfır API doğal dil → kod sentezleyicisi',
        ].join('\n'),
      });
    }

    if (cmd === 'edit') {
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

    if (cmd === 'preview') {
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

    if (cmd === 'ts') {
      const targetArg = args[0];
      if (!targetArg) return reply({ exitCode: 1, stderr: 'Kullanım: ts <dosya.ts>' });
      const resolved = resolveWorkspacePath(session.cwd, targetArg);
      if (!resolved.ok) return reply({ exitCode: 1, stderr: resolved.error });
      const f = session.files.get(resolved.relPath);
      if (!f) return reply({ exitCode: 1, stderr: `Dosya bulunamadı: ${targetArg}` });

      const res = await executeInIsolatedSandbox({
        code: f.content,
        language: 'TypeScript',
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

    if (cmd === 'tsc' || cmd === 'ast') {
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

    if (cmd === 'analiz' || cmd === 'audit') {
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

    if (cmd === 'test') {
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

    if (cmd === 'fix' || cmd === 'duzelt') {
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

    if (cmd === 'insa' || cmd === 'build') {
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

      if (targetLanguage === 'auto' && outPathArg) {
        const ext = path.posix.extname(outPathArg).toLowerCase();
        if (ext === '.html' || ext === '.htm') targetLanguage = 'HTML';
        else if (ext === '.js' || ext === '.mjs') targetLanguage = 'JavaScript';
        else if (ext === '.ts') targetLanguage = 'TypeScript';
        else if (ext === '.py') targetLanguage = 'Python';
        else if (ext === '.sql') targetLanguage = 'SQL';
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

      const verifyReport = await runLevel2Pipeline({
        code: builtCode,
        languageHint: builtLang,
        focus: 'all',
        engineMode: 'local',
      });
      if (
        verifyReport.fixedCode &&
        verifyReport.fixedCode !== builtCode &&
        verifyReport.auditorReview?.approved &&
        !verifyReport.metrics.hasSyntaxError
      ) {
        builtCode = verifyReport.fixedCode;
        buildSteps = [
          ...buildSteps,
          `[Orkestratör A3/A6] ${verifyReport.patchChanges.length} iyileştirme uygulanıp doğrulandı.`,
        ];
      }

      const targetSavePath = outPathArg ? outPathArg : `/projeler/${builtFile}`;
      const written = writeWorkspaceFile(session, targetSavePath, builtCode);
      if (!written.ok) return reply({ exitCode: 1, stderr: written.error });

      const verifyNote =
        builtLang === 'HTML'
          ? `HTML + <script> A1–A7: ${verifyReport.verdict} (${verifyReport.findings.length} bulgu)`
          : `A1–A7: ${verifyReport.verdict} (${verifyReport.findings.length} bulgu, test: ${verifyReport.execution.fixedPassed}/${verifyReport.execution.totalTests})`;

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
          : `Çalıştırmak için: ${builtLang === 'Python' ? 'python3' : builtLang === 'TypeScript' ? 'ts' : 'node'} ${written.file.path}`,
      ].filter(Boolean);

      return reply({
        exitCode: 0,
        stdout: lines.join('\n'),
        outputKind: 'build',
        buildResult,
        previewHtml: builtLang === 'HTML' ? { path: written.file.path, html: builtCode } : null,
      });
    }
  }

  // Tüm diğer Linux komutları, boru hatları, git, npm, grep, sed, awk, node, python3 gerçek Bash ile çalışır
  const bashResult = await runBashInSessionWorkspace(session, rawCmd);
  const fileMutating =
    /(?:^|\s|&&|;)(?:touch|mkdir|rm|cp|mv|git|npm|tar|tee|cat\s+.*>|echo\s+.*>|>|>>)\b/.test(rawCmd);

  return reply({
    exitCode: bashResult.exitCode,
    stdout: bashResult.stdout,
    stderr: bashResult.stderr,
    outputKind: fileMutating ? 'files' : 'text',
  });
}
