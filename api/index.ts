import type { Request, Response } from 'express';
import { createApp } from '../server.ts';

export const maxDuration = 60;

let cachedApp: ReturnType<typeof createApp> | null = null;

function getApp() {
  if (!cachedApp) {
    cachedApp = createApp();
  }
  return cachedApp;
}

export default function handler(req: Request, res: Response) {
  try {
    // Vercel bazı çalışma zamanlarında gövdeyi önceden ayrıştırabilir;
    // Express json() ara katmanının boş akışı tekrar okumasını önle.
    const rawReq = req as Request & { _body?: boolean };
    if (req.body !== undefined && rawReq._body !== true) {
      rawReq._body = true;
    }

    const app = getApp();
    return app(req, res);
  } catch (err) {
    if (!res.headersSent) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Sunucu başlatma hatası.',
      });
    }
  }
}
