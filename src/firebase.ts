import { initializeApp } from 'firebase/app';
import {
  GoogleAuthProvider,
  getAuth,
  onAuthStateChanged,
  signInWithPopup,
  signOut,
  type User,
} from 'firebase/auth';
import {
  collection,
  doc,
  getDoc,
  getDocFromServer,
  getDocs,
  getFirestore,
  limit,
  query,
  serverTimestamp,
  setDoc,
  updateDoc,
  where,
  writeBatch,
} from 'firebase/firestore';
import firebaseConfig from '../firebase-applet-config.json';
import {
  planCloudFileSync,
  type CloudDesiredFileRecord,
  type CloudExistingFileRecord,
  type WorkspaceFile,
} from '../shared/contracts';

const app = initializeApp(firebaseConfig);
export const db = getFirestore(app, firebaseConfig.firestoreDatabaseId);
export const auth = getAuth(app);

const googleProvider = new GoogleAuthProvider();
googleProvider.setCustomParameters({ prompt: 'select_account' });

export enum OperationType {
  CREATE = 'create',
  UPDATE = 'update',
  DELETE = 'delete',
  LIST = 'list',
  GET = 'get',
  WRITE = 'write',
}

export interface FirestoreErrorInfo {
  error: string;
  operationType: OperationType;
  path: string | null;
  authInfo: {
    userId?: string | null;
    email?: string | null;
    emailVerified?: boolean | null;
    isAnonymous?: boolean | null;
    tenantId?: string | null;
    providerInfo?: {
      providerId?: string | null;
      email?: string | null;
    }[];
  };
}

export function handleFirestoreError(
  error: unknown,
  operationType: OperationType,
  path: string | null
): never {
  const errInfo: FirestoreErrorInfo = {
    error: error instanceof Error ? error.message : String(error),
    authInfo: {
      userId: auth.currentUser?.uid,
      email: auth.currentUser?.email,
      emailVerified: auth.currentUser?.emailVerified,
      isAnonymous: auth.currentUser?.isAnonymous,
      tenantId: auth.currentUser?.tenantId,
      providerInfo:
        auth.currentUser?.providerData?.map((provider) => ({
          providerId: provider.providerId,
          email: provider.email,
        })) || [],
    },
    operationType,
    path,
  };
  console.error('Firestore Error: ', JSON.stringify(errInfo));
  throw new Error(JSON.stringify(errInfo));
}

async function testConnection(): Promise<void> {
  try {
    await getDocFromServer(doc(db, 'test', 'connection'));
  } catch (error) {
    if (error instanceof Error && error.message.includes('the client is offline')) {
      console.error('Firebase bağlantısı çevrimdışı görünüyor. Lütfen yapılandırmayı kontrol edin.');
    }
  }
}

void testConnection();

export function subscribeAuthState(callback: (user: User | null) => void): () => void {
  return onAuthStateChanged(auth, callback);
}

export async function signInWithGoogle(): Promise<User> {
  const result = await signInWithPopup(auth, googleProvider);
  return result.user;
}

export async function logoutFirebase(): Promise<void> {
  await signOut(auth);
}

export async function getFreshIdToken(user: User | null): Promise<string | null> {
  if (!user) return null;
  try {
    return await user.getIdToken();
  } catch {
    return null;
  }
}

/**
 * Dosya yolunu Firestore belge kimliği kurallarına (`^[a-zA-Z0-9_\-]+$`, max 128)
 * uygun deterministik bir anahtara çevirir.
 */
async function pathToFileDocId(filePath: string): Promise<string> {
  const data = new TextEncoder().encode(filePath);
  const hashBuffer = await crypto.subtle.digest('SHA-256', data);
  const hex = Array.from(new Uint8Array(hashBuffer))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
  return `f_${hex.slice(0, 40)}`;
}

export async function ensureUserProfile(user: User): Promise<void> {
  if (!user.uid || !user.emailVerified) return;
  const userPath = `users/${user.uid}`;
  const ref = doc(db, 'users', user.uid);
  try {
    const snap = await getDoc(ref);
    const email = (user.email || `${user.uid}@users.local`).slice(0, 254);
    const displayName = (user.displayName || email.split('@')[0] || 'Geliştirici').slice(0, 120);
    if (!snap.exists()) {
      await setDoc(ref, {
        uid: user.uid,
        email,
        displayName,
        createdAt: serverTimestamp(),
        updatedAt: serverTimestamp(),
      });
    } else {
      const existing = snap.data() as { email?: string; displayName?: string };
      if (existing.email !== email || existing.displayName !== displayName) {
        await updateDoc(ref, {
          email,
          displayName,
          updatedAt: serverTimestamp(),
        });
      }
    }
  } catch (error) {
    handleFirestoreError(error, OperationType.WRITE, userPath);
  }
}

export interface CloudWorkspaceInfo {
  id: string;
  name: string;
  cwd: string;
}

export async function listCloudWorkspaces(uid: string): Promise<CloudWorkspaceInfo[]> {
  if (!uid) return [];
  const colPath = `users/${uid}/workspaces`;
  try {
    const q = query(
      collection(db, 'users', uid, 'workspaces'),
      where('ownerId', '==', uid),
      limit(20)
    );
    const snap = await getDocs(q);
    return snap.docs.map((d) => {
      const data = d.data() as { id: string; name: string; cwd: string };
      return { id: data.id, name: data.name, cwd: data.cwd };
    });
  } catch (error) {
    handleFirestoreError(error, OperationType.LIST, colPath);
  }
}

export async function ensureCloudWorkspace(
  user: User,
  workspaceId: string,
  cwd = '/',
  name = 'Varsayılan Stüdyo'
): Promise<void> {
  if (!user.uid || !workspaceId || !user.emailVerified) return;
  await ensureUserProfile(user);
  const wsPath = `users/${user.uid}/workspaces/${workspaceId}`;
  const ref = doc(db, 'users', user.uid, 'workspaces', workspaceId);
  try {
    const snap = await getDoc(ref);
    const safeCwd = cwd.slice(0, 200) || '/';
    const safeName = name.slice(0, 120) || 'Stüdyo';
    if (!snap.exists()) {
      await setDoc(ref, {
        id: workspaceId,
        ownerId: user.uid,
        name: safeName,
        cwd: safeCwd,
        createdAt: serverTimestamp(),
        updatedAt: serverTimestamp(),
      });
    } else {
      const data = snap.data() as { cwd?: string; name?: string };
      if (data.cwd !== safeCwd) {
        await updateDoc(ref, {
          name: data.name || safeName,
          cwd: safeCwd,
          updatedAt: serverTimestamp(),
        });
      }
    }
  } catch (error) {
    handleFirestoreError(error, OperationType.WRITE, wsPath);
  }
}

export async function loadCloudWorkspaceState(
  uid: string,
  workspaceId: string
): Promise<{ exists: boolean; files: WorkspaceFile[] }> {
  if (!uid || !workspaceId) return { exists: false, files: [] };
  const wsPath = `users/${uid}/workspaces/${workspaceId}`;
  try {
    const wsSnap = await getDoc(doc(db, 'users', uid, 'workspaces', workspaceId));
    const files = await loadCloudWorkspaceFiles(uid, workspaceId);
    return {
      exists: wsSnap.exists() || files.length > 0,
      files,
    };
  } catch (error) {
    handleFirestoreError(error, OperationType.GET, wsPath);
  }
}

export async function loadCloudWorkspaceFiles(
  uid: string,
  workspaceId: string
): Promise<WorkspaceFile[]> {
  if (!uid || !workspaceId) return [];
  const colPath = `users/${uid}/workspaces/${workspaceId}/files`;
  try {
    const q = query(
      collection(db, 'users', uid, 'workspaces', workspaceId, 'files'),
      where('ownerId', '==', uid),
      where('workspaceId', '==', workspaceId),
      limit(150)
    );
    const snap = await getDocs(q);
    return snap.docs.map((d) => {
      const data = d.data() as {
        path: string;
        content: string;
        language: string;
      };
      return {
        path: data.path,
        content: data.content,
        language: data.language,
        updatedAt: new Date().toISOString(),
      };
    });
  } catch (error) {
    handleFirestoreError(error, OperationType.LIST, colPath);
  }
}

export async function saveCloudWorkspaceFiles(
  user: User,
  workspaceId: string,
  cwd: string,
  files: WorkspaceFile[]
): Promise<void> {
  if (!user.uid || !workspaceId || !user.emailVerified) return;
  await ensureCloudWorkspace(user, workspaceId, cwd);

  const colPath = `users/${user.uid}/workspaces/${workspaceId}/files`;
  try {
    const q = query(
      collection(db, 'users', user.uid, 'workspaces', workspaceId, 'files'),
      where('ownerId', '==', user.uid),
      where('workspaceId', '==', workspaceId),
      limit(150)
    );
    const existingSnap = await getDocs(q);
    const existingRecords: CloudExistingFileRecord[] = existingSnap.docs.map((d) => {
      const data = d.data() as { content: string; language: string };
      return {
        docId: d.id,
        content: data.content,
        language: data.language,
      };
    });

    const capped = files.slice(0, 150);
    const desiredRecords: CloudDesiredFileRecord[] = [];
    for (const file of capped) {
      if (file.path.length > 200 || file.content.length > 262_144) continue;
      const docId = await pathToFileDocId(file.path);
      desiredRecords.push({
        docId,
        path: file.path,
        content: file.content,
        language: file.language.slice(0, 40) || 'JavaScript',
      });
    }

    const plan = planCloudFileSync(existingRecords, desiredRecords);
    const allOps: Array<
      | { kind: 'create'; item: CloudDesiredFileRecord }
      | { kind: 'update'; item: CloudDesiredFileRecord }
      | { kind: 'delete'; docId: string }
    > = [
      ...plan.creates.map((item) => ({ kind: 'create' as const, item })),
      ...plan.updates.map((item) => ({ kind: 'update' as const, item })),
      ...plan.deleteDocIds.map((docId) => ({ kind: 'delete' as const, docId })),
    ];

    if (allOps.length === 0) return;

    const BATCH_LIMIT = 400;
    for (let offset = 0; offset < allOps.length; offset += BATCH_LIMIT) {
      const chunk = allOps.slice(offset, offset + BATCH_LIMIT);
      const batch = writeBatch(db);
      for (const op of chunk) {
        if (op.kind === 'create') {
          const ref = doc(db, 'users', user.uid, 'workspaces', workspaceId, 'files', op.item.docId);
          batch.set(ref, {
            id: op.item.docId,
            ownerId: user.uid,
            workspaceId,
            path: op.item.path,
            content: op.item.content,
            language: op.item.language,
            createdAt: serverTimestamp(),
            updatedAt: serverTimestamp(),
          });
        } else if (op.kind === 'update') {
          const ref = doc(db, 'users', user.uid, 'workspaces', workspaceId, 'files', op.item.docId);
          batch.update(ref, {
            content: op.item.content,
            language: op.item.language,
            updatedAt: serverTimestamp(),
          });
        } else {
          const ref = doc(db, 'users', user.uid, 'workspaces', workspaceId, 'files', op.docId);
          batch.delete(ref);
        }
      }
      await batch.commit();
    }
  } catch (error) {
    handleFirestoreError(error, OperationType.WRITE, colPath);
  }
}
