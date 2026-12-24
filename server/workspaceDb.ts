/**
 * Kalıcı Sunucu Çalışma Alanı Veritabanı (Node SQLite — Parametreli Sorgular)
 *
 * Her çalışma alanı oturumunun sahibini (`owner_id`), son çalışma dizinini (`cwd`)
 * ve tüm dosyalarını diskte kalıcı SQLite veritabanında saklar.
 * Sunucu yeniden başlatıldığında oturum ve dosyalar buradan geri yüklenir.
 */

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import type { WorkspaceFile } from '../shared/contracts.ts';

export interface DbWorkspaceSessionRow {
  id: string;
  ownerId: string;
  cwd: string;
  createdAt: string;
  updatedAt: string;
}

export interface DbWorkspaceSummary extends DbWorkspaceSessionRow {
  fileCount: number;
}

let dbInstance: DatabaseSync | null = null;
let dbLocation: string | null = null;

function resolveDbPath(): string {
  const envPath = process.env.WORKSPACE_DB_PATH?.trim();
  if (envPath) return envPath;
  if (process.env.VERCEL) return path.join(os.tmpdir(), 'ajan-workspaces.db');
  return path.resolve(process.cwd(), 'data', 'workspaces.db');
}

function ensureInitialized(): DatabaseSync {
  const targetPath = resolveDbPath();
  if (dbInstance && dbLocation === targetPath) {
    return dbInstance;
  }
  if (dbInstance) {
    try {
      dbInstance.close();
    } catch {
      // Kapatma hatasını yoksay
    }
    dbInstance = null;
  }

  if (targetPath !== ':memory:') {
    fs.mkdirSync(path.dirname(targetPath), { recursive: true });
  }

  const db = new DatabaseSync(targetPath);
  if (targetPath !== ':memory:') {
    db.exec('PRAGMA journal_mode = WAL;');
  }
  db.exec('PRAGMA foreign_keys = ON;');
  db.exec(`
    CREATE TABLE IF NOT EXISTS workspace_sessions (
      id TEXT PRIMARY KEY,
      owner_id TEXT NOT NULL,
      cwd TEXT NOT NULL,
      created_at TEXT NOT NULL,
      updated_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_ws_owner ON workspace_sessions(owner_id);

    CREATE TABLE IF NOT EXISTS workspace_files (
      session_id TEXT NOT NULL,
      path TEXT NOT NULL,
      content TEXT NOT NULL,
      language TEXT NOT NULL,
      updated_at TEXT NOT NULL,
      PRIMARY KEY (session_id, path),
      FOREIGN KEY (session_id) REFERENCES workspace_sessions(id) ON DELETE CASCADE
    );
  `);

  dbInstance = db;
  dbLocation = targetPath;
  return db;
}

export function resetWorkspaceDbForTests(customPath?: string): void {
  if (dbInstance) {
    try {
      dbInstance.close();
    } catch {
      // yoksay
    }
    dbInstance = null;
    dbLocation = null;
  }
  if (customPath !== undefined) {
    process.env.WORKSPACE_DB_PATH = customPath;
  }
}

export function getDbSession(sessionId: string): DbWorkspaceSessionRow | null {
  const db = ensureInitialized();
  const stmt = db.prepare(
    'SELECT id, owner_id AS ownerId, cwd, created_at AS createdAt, updated_at AS updatedAt FROM workspace_sessions WHERE id = ?'
  );
  const row = stmt.get(sessionId) as unknown as DbWorkspaceSessionRow | undefined;
  return row ? { ...row } : null;
}

export function listUserDbSessions(ownerId: string): DbWorkspaceSummary[] {
  const db = ensureInitialized();
  const stmt = db.prepare(`
    SELECT
      s.id,
      s.owner_id AS ownerId,
      s.cwd,
      s.created_at AS createdAt,
      s.updated_at AS updatedAt,
      COUNT(f.path) AS fileCount
    FROM workspace_sessions s
    LEFT JOIN workspace_files f ON f.session_id = s.id
    WHERE s.owner_id = ?
    GROUP BY s.id
    ORDER BY s.updated_at DESC
    LIMIT 30
  `);
  const rows = stmt.all(ownerId) as unknown as Array<DbWorkspaceSummary>;
  return rows.map((r) => ({ ...r, fileCount: Number(r.fileCount || 0) }));
}

export function upsertDbSession(params: {
  id: string;
  ownerId: string;
  cwd: string;
  createdAt: string;
  updatedAt: string;
}): void {
  const db = ensureInitialized();
  const stmt = db.prepare(`
    INSERT INTO workspace_sessions (id, owner_id, cwd, created_at, updated_at)
    VALUES (?, ?, ?, ?, ?)
    ON CONFLICT(id) DO UPDATE SET
      cwd = excluded.cwd,
      updated_at = excluded.updated_at
  `);
  stmt.run(params.id, params.ownerId, params.cwd, params.createdAt, params.updatedAt);
}

export function updateDbSessionCwd(
  sessionId: string,
  ownerId: string,
  cwd: string,
  updatedAt: string
): void {
  const db = ensureInitialized();
  const stmt = db.prepare(
    'UPDATE workspace_sessions SET cwd = ?, updated_at = ? WHERE id = ? AND owner_id = ?'
  );
  stmt.run(cwd, updatedAt, sessionId, ownerId);
}

export function getDbSessionFiles(sessionId: string): WorkspaceFile[] {
  const db = ensureInitialized();
  const stmt = db.prepare(
    'SELECT path, content, language, updated_at AS updatedAt FROM workspace_files WHERE session_id = ? ORDER BY path ASC'
  );
  const rows = stmt.all(sessionId) as unknown as Array<WorkspaceFile>;
  return rows.map((r) => ({
    path: r.path,
    content: r.content,
    language: r.language,
    updatedAt: r.updatedAt,
  }));
}

export function upsertDbSessionFile(sessionId: string, file: WorkspaceFile): void {
  const db = ensureInitialized();
  const insertStmt = db.prepare(`
    INSERT INTO workspace_files (session_id, path, content, language, updated_at)
    VALUES (?, ?, ?, ?, ?)
    ON CONFLICT(session_id, path) DO UPDATE SET
      content = excluded.content,
      language = excluded.language,
      updated_at = excluded.updated_at
  `);
  const touchStmt = db.prepare('UPDATE workspace_sessions SET updated_at = ? WHERE id = ?');
  db.exec('BEGIN IMMEDIATE');
  try {
    insertStmt.run(sessionId, file.path, file.content, file.language, file.updatedAt);
    touchStmt.run(file.updatedAt, sessionId);
    db.exec('COMMIT');
  } catch (err) {
    db.exec('ROLLBACK');
    throw err;
  }
}

export function replaceDbSessionFiles(sessionId: string, files: WorkspaceFile[], updatedAt: string): void {
  const db = ensureInitialized();
  const delStmt = db.prepare('DELETE FROM workspace_files WHERE session_id = ?');
  const insStmt = db.prepare(`
    INSERT INTO workspace_files (session_id, path, content, language, updated_at)
    VALUES (?, ?, ?, ?, ?)
  `);
  const touchStmt = db.prepare('UPDATE workspace_sessions SET updated_at = ? WHERE id = ?');

  db.exec('BEGIN IMMEDIATE');
  try {
    delStmt.run(sessionId);
    for (const file of files) {
      insStmt.run(sessionId, file.path, file.content, file.language, file.updatedAt);
    }
    touchStmt.run(updatedAt, sessionId);
    db.exec('COMMIT');
  } catch (err) {
    db.exec('ROLLBACK');
    throw err;
  }
}
