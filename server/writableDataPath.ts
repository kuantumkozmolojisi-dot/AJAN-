import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

let cachedWritableDir: string | null = null;

function isDirWritable(dir: string): boolean {
  try {
    fs.mkdirSync(dir, { recursive: true });
    fs.accessSync(dir, fs.constants.W_OK);
    const probe = path.join(dir, `.write_probe_${process.pid}`);
    fs.writeFileSync(probe, 'ok');
    fs.unlinkSync(probe);
    return true;
  } catch {
    return false;
  }
}

/**
 * Resolves a writable SQLite file path.
 * Uses process.cwd()/data locally when writable, and automatically falls back
 * to os.tmpdir()/kod-denetim-data on read-only serverless filesystems (e.g. Vercel /var/task).
 */
export function resolveWritableDataPath(envOverrideVar: string, filename: string): string {
  const custom = process.env[envOverrideVar]?.trim();
  if (custom) {
    return custom;
  }

  if (!cachedWritableDir) {
    const isServerless = Boolean(
      process.env.VERCEL ||
        process.env.VERCEL_ENV ||
        process.env.NOW_REGION ||
        process.env.AWS_LAMBDA_FUNCTION_NAME
    );

    const localDataDir = path.resolve(process.cwd(), 'data');
    if (!isServerless && isDirWritable(localDataDir)) {
      cachedWritableDir = localDataDir;
    } else {
      const tmpDataDir = path.join(os.tmpdir(), 'kod-denetim-data');
      if (isDirWritable(tmpDataDir)) {
        cachedWritableDir = tmpDataDir;
      } else if (isDirWritable(localDataDir)) {
        cachedWritableDir = localDataDir;
      } else {
        return ':memory:';
      }
    }
  }

  return path.join(cachedWritableDir, filename);
}
