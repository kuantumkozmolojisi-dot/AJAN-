import type { Request, Response } from 'express';
import { createApp } from '../server.ts';

let cachedApp: ReturnType<typeof createApp> | null = null;

function getApp() {
  if (!cachedApp) {
    cachedApp = createApp();
  }
  return cachedApp;
}

export default function handler(req: Request, res: Response) {
  try {
    const app = getApp();
    return app(req, res);
  } catch (err) {
    res.status(500).json({
      error: err instanceof Error ? err.message : 'Sunucu başlatma hatası.',
    });
  }
}
