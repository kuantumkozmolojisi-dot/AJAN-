/**
 * Sunucu Tarafı Kullanıcı Kimlik Doğrulama Modülü (Firebase ID Token Doğrulama)
 *
 * Not: Firebase Admin SDK yalnızca `projectId` ile başlatılır ve
 * `verifyIdToken(token)` çağrısı IAM izni gerektirmez (Starter Tier uyumlu).
 */

import fs from 'node:fs';
import path from 'node:path';
import { getApp, getApps, initializeApp, type App } from 'firebase-admin/app';
import { getAuth } from 'firebase-admin/auth';

export interface AuthenticatedUser {
  uid: string;
  email: string | null;
  emailVerified: boolean;
  name: string | null;
}

export type TokenVerifier = (authHeader: string | undefined) => Promise<AuthenticatedUser | null>;

interface FirebaseAppletConfigFile {
  projectId?: string;
}

let cachedProjectId: string | null | undefined;

function readConfiguredProjectId(): string | null {
  if (cachedProjectId !== undefined) return cachedProjectId;
  try {
    const configPath = path.resolve(process.cwd(), 'firebase-applet-config.json');
    if (!fs.existsSync(configPath)) {
      cachedProjectId = null;
      return null;
    }
    const raw = JSON.parse(fs.readFileSync(configPath, 'utf8')) as FirebaseAppletConfigFile;
    if (
      !raw.projectId ||
      raw.projectId === 'remixed-project-id' ||
      raw.projectId.trim().length === 0
    ) {
      cachedProjectId = null;
      return null;
    }
    cachedProjectId = raw.projectId.trim();
    return cachedProjectId;
  } catch {
    cachedProjectId = null;
    return null;
  }
}

function getFirebaseAdminApp(): App | null {
  const projectId = readConfiguredProjectId();
  if (!projectId) return null;
  return getApps().length > 0 ? getApp() : initializeApp({ projectId });
}

export function extractBearerToken(authHeader: string | undefined): string | null {
  if (!authHeader || typeof authHeader !== 'string') return null;
  const match = authHeader.match(/^Bearer\s+([^\s]+)$/i);
  return match ? match[1].trim() : null;
}

export async function verifyFirebaseBearerToken(
  authHeader: string | undefined
): Promise<AuthenticatedUser | null> {
  const token = extractBearerToken(authHeader);
  if (!token) return null;

  const adminApp = getFirebaseAdminApp();
  if (!adminApp) return null;

  try {
    const decoded = await getAuth(adminApp).verifyIdToken(token);
    if (!decoded.uid) return null;
    // E-posta kimliği varsa doğrulanmış olmasını zorunlu kıl (spoofing önlemi)
    if (decoded.email && decoded.email_verified === false) {
      return null;
    }
    return {
      uid: decoded.uid,
      email: decoded.email ?? null,
      emailVerified: Boolean(decoded.email_verified),
      name: typeof decoded.name === 'string' ? decoded.name : null,
    };
  } catch {
    return null;
  }
}
