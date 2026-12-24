/**
 * Sunucu Tarafı Kullanıcı Kimlik Doğrulama Modülü (Firebase ID Token Doğrulama)
 *
 * Not: Firebase Admin SDK yalnızca `projectId` ile başlatılır ve
 * `verifyIdToken(token)` çağrısı IAM izni gerektirmez (Starter Tier uyumlu).
 * `firebase-applet-config.json` statik olarak içeri aktarılır; böylece Vercel
 * serverless paketlemesinde dosya izleme hatası yaşanmaz.
 */

import fs from 'node:fs';
import path from 'node:path';
import { getApp, getApps, initializeApp, type App } from 'firebase-admin/app';
import { getAuth } from 'firebase-admin/auth';
import firebaseAppletConfig from '../firebase-applet-config.json' with { type: 'json' };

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

function normalizeProjectId(value: string | undefined | null): string | null {
  if (!value || typeof value !== 'string') return null;
  const trimmed = value.trim();
  if (!trimmed || trimmed === 'remixed-project-id') return null;
  return trimmed;
}

function readConfiguredProjectId(): string | null {
  if (cachedProjectId !== undefined) return cachedProjectId;

  const envId =
    normalizeProjectId(process.env.FIREBASE_PROJECT_ID) ??
    normalizeProjectId(process.env.VITE_FIREBASE_PROJECT_ID);
  if (envId) {
    cachedProjectId = envId;
    return cachedProjectId;
  }

  const staticId = normalizeProjectId((firebaseAppletConfig as FirebaseAppletConfigFile)?.projectId);
  if (staticId) {
    cachedProjectId = staticId;
    return cachedProjectId;
  }

  try {
    const configPath = path.resolve(process.cwd(), 'firebase-applet-config.json');
    if (fs.existsSync(configPath)) {
      const raw = JSON.parse(fs.readFileSync(configPath, 'utf8')) as FirebaseAppletConfigFile;
      const fsId = normalizeProjectId(raw.projectId);
      if (fsId) {
        cachedProjectId = fsId;
        return cachedProjectId;
      }
    }
  } catch {
    // ignore
  }

  cachedProjectId = null;
  return null;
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
    // Firestore güvenlik kurallarıyla tam uyum: doğrulanmış e-posta (email_verified === true) zorunludur
    if (decoded.email_verified !== true) {
      return null;
    }
    return {
      uid: decoded.uid,
      email: decoded.email ?? null,
      emailVerified: true,
      name: typeof decoded.name === 'string' ? decoded.name : null,
    };
  } catch {
    return null;
  }
}
