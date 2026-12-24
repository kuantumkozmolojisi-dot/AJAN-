import { createApp } from '../server.ts';

// Vercel'de yalnızca /tmp yazılabilir; yollar ilk istekte okunur.
if (process.env.VERCEL) {
  process.env.WORKSPACE_DB_PATH ??= '/tmp/workspaces.db';
  process.env.BRAIN_DB_PATH ??= '/tmp/self_brain.db';
  process.env.TRANSFORMER_DB_PATH ??= '/tmp/transformer_gpt.db';
}

const app = createApp();

export default app;
