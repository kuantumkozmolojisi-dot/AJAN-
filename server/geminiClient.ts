/**
 * Sunucu Tarafı Gemini API İstemcisi (@google/genai Interactions API)
 *
 * - API anahtarını yalnızca process.env.GEMINI_API_KEY üzerinden okur.
 * - Model adını process.env.GEMINI_MODEL ile yönetir (varsayılan: gemini-helium).
 * - Zaman aşımı, sınırlı yeniden deneme ve Zod şema doğrulaması uygular.
 * - Varsayılan olarak store: false kullanır; kullanıcı kodu sunucuda saklanmaz.
 */

import { GoogleGenAI } from '@google/genai';
import type { z } from 'zod';

export const DEFAULT_GEMINI_MODEL = 'gemini-helium';

export function getGeminiModelName(): string {
  const configured = process.env.GEMINI_MODEL?.trim();
  return configured && configured.length > 0 ? configured : DEFAULT_GEMINI_MODEL;
}

export function isGeminiConfigured(): boolean {
  return Boolean(process.env.GEMINI_API_KEY?.trim());
}

export function createGeminiClient(): GoogleGenAI | null {
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey) return null;
  return new GoogleGenAI({
    apiKey,
    httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
  });
}

export class GeminiServiceError extends Error {
  status: number;
  code: 'missing_key' | 'invalid_key' | 'permission_denied' | 'quota_exceeded' | 'timeout' | 'invalid_response' | 'upstream';

  constructor(
    message: string,
    status: number,
    code: GeminiServiceError['code']
  ) {
    super(message);
    this.name = 'GeminiServiceError';
    this.status = status;
    this.code = code;
  }
}

export function classifyGeminiError(err: unknown): GeminiServiceError {
  if (err instanceof GeminiServiceError) return err;
  const raw = err instanceof Error ? err.message : String(err);

  if (/API_KEY_INVALID|API key not valid/i.test(raw)) {
    return new GeminiServiceError(
      'API anahtarı geçersiz görünüyor. Ayarlar > Secrets panelinden kontrol edin.',
      400,
      'invalid_key'
    );
  }
  if (/PERMISSION_DENIED|403/i.test(raw)) {
    return new GeminiServiceError(
      'Gemini servisi erişimi reddetti. API anahtarınızı ve yetkilerini kontrol edin.',
      403,
      'permission_denied'
    );
  }
  if (/RESOURCE_EXHAUSTED|429/i.test(raw)) {
    return new GeminiServiceError(
      'Gemini API kotası geçici olarak doldu. Kısa bir süre sonra tekrar deneyin.',
      429,
      'quota_exceeded'
    );
  }
  if (/TIMEOUT|timed out|AbortError/i.test(raw)) {
    return new GeminiServiceError(
      'Derin analiz isteği zaman aşımına uğradı.',
      504,
      'timeout'
    );
  }
  return new GeminiServiceError(
    `Derin analiz çağrısı başarısız oldu: ${raw.slice(0, 220)}`,
    502,
    'upstream'
  );
}

function isRetryable(err: GeminiServiceError): boolean {
  return err.code === 'upstream' || err.code === 'timeout' || err.code === 'quota_exceeded';
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function withTimeout<T>(promise: Promise<T>, timeoutMs: number): Promise<T> {
  let timer: NodeJS.Timeout | undefined;
  try {
    return await Promise.race([
      promise,
      new Promise<never>((_, reject) => {
        timer = setTimeout(
          () => reject(new GeminiServiceError('İstek zaman aşımına uğradı.', 504, 'timeout')),
          timeoutMs
        );
      }),
    ]);
  } finally {
    if (timer) clearTimeout(timer);
  }
}

export async function callGeminiStructured<T>(params: {
  systemInstruction: string;
  input: string;
  responseJsonSchema: Record<string, unknown>;
  zodSchema: z.ZodType<T>;
  timeoutMs?: number;
  maxRetries?: number;
  store?: boolean;
  thinkingLevel?: 'minimal' | 'low' | 'medium' | 'high';
}): Promise<{ data: T; durationMs: number; model: string }> {
  const ai = createGeminiClient();
  if (!ai) {
    throw new GeminiServiceError(
      'GEMINI_API_KEY tanımlı değil; derin analiz ajanları çalıştırılamadı.',
      503,
      'missing_key'
    );
  }

  const model = getGeminiModelName();
  const timeoutMs = params.timeoutMs ?? 45_000;
  const maxRetries = params.maxRetries ?? 1;
  const start = Date.now();
  let lastError: GeminiServiceError | null = null;

  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    try {
      const interaction = await withTimeout(
        ai.interactions.create({
          model,
          input: params.input,
          system_instruction: params.systemInstruction,
          response_format: {
            type: 'text',
            mime_type: 'application/json',
            schema: params.responseJsonSchema,
          },
          ...(params.thinkingLevel
            ? { generation_config: { thinking_level: params.thinkingLevel } }
            : {}),
          store: params.store === true,
        }),
        timeoutMs
      );

      const rawText = interaction.output_text?.trim();
      if (!rawText) {
        throw new GeminiServiceError(
          'Model boş yanıt döndürdü.',
          502,
          'invalid_response'
        );
      }

      let parsedJson: unknown;
      try {
        parsedJson = JSON.parse(rawText);
      } catch {
        throw new GeminiServiceError(
          'Model geçerli bir JSON çıktısı üretmedi.',
          502,
          'invalid_response'
        );
      }

      const validated = params.zodSchema.safeParse(parsedJson);
      if (!validated.success) {
        throw new GeminiServiceError(
          `Model yanıtı veri sözleşmesine uymadı: ${validated.error.issues[0]?.message ?? 'şema hatası'}`,
          502,
          'invalid_response'
        );
      }

      return {
        data: validated.data,
        durationMs: Date.now() - start,
        model,
      };
    } catch (err) {
      const classified = classifyGeminiError(err);
      lastError = classified;

      // Geçici hata ise sınırlı üstel geri çekilme ile tekrar dene
      if (attempt < maxRetries && (isRetryable(classified) || classified.code === 'invalid_response')) {
        await sleep(500 * (attempt + 1));
        continue;
      }
      throw classified;
    }
  }

  throw lastError ?? new GeminiServiceError('Bilinmeyen analiz hatası.', 502, 'upstream');
}

export async function callGeminiText(params: {
  systemInstruction: string;
  input: string;
  timeoutMs?: number;
  store?: boolean;
}): Promise<{ text: string; durationMs: number; model: string }> {
  const ai = createGeminiClient();
  if (!ai) {
    throw new GeminiServiceError(
      'GEMINI_API_KEY tanımlı değil; soru-cevap servisi kullanılamıyor.',
      503,
      'missing_key'
    );
  }

  const model = getGeminiModelName();
  const start = Date.now();
  const interaction = await withTimeout(
    ai.interactions.create({
      model,
      input: params.input,
      system_instruction: params.systemInstruction,
      store: params.store === true,
    }),
    params.timeoutMs ?? 35_000
  );

  return {
    text: interaction.output_text?.trim() || 'Yanıt üretilemedi.',
    durationMs: Date.now() - start,
    model,
  };
}

/**
 * Gerçek zamanlı SSE akışı için @google/genai Interactions API streaming çağrısı.
 * Metin ve varsa özet düşünce parçalarını anında callback üzerinden iletir.
 */
export async function streamGeminiText(params: {
  systemInstruction: string;
  input: string;
  thinkingLevel?: 'minimal' | 'low' | 'medium' | 'high';
  store?: boolean;
  timeoutMs?: number;
  shouldAbort?: () => boolean;
  onTextDelta: (delta: string) => void;
  onThoughtDelta?: (delta: string) => void;
}): Promise<{ text: string; durationMs: number; model: string }> {
  const ai = createGeminiClient();
  if (!ai) {
    throw new GeminiServiceError(
      'GEMINI_API_KEY tanımlı değil; canlı yapay zeka akışı başlatılamadı.',
      503,
      'missing_key'
    );
  }

  const model = getGeminiModelName();
  const timeoutMs = params.timeoutMs ?? 90_000;
  const start = Date.now();
  let fullText = '';

  const runStream = async () => {
    const stream = await ai.interactions.create({
      model,
      input: params.input,
      system_instruction: params.systemInstruction,
      stream: true,
      ...(params.thinkingLevel
        ? { generation_config: { thinking_level: params.thinkingLevel } }
        : {}),
      store: params.store === true,
    });

    for await (const event of stream) {
      if (params.shouldAbort?.()) {
        break;
      }
      if (event.event_type === 'step.delta') {
        const delta = event.delta as { type?: string; text?: string; content?: { type?: string; text?: string } } | undefined;
        if (delta?.type === 'text' && typeof delta.text === 'string' && delta.text.length > 0) {
          fullText += delta.text;
          params.onTextDelta(delta.text);
        } else if (
          delta?.type === 'thought_summary' &&
          delta.content?.type === 'text' &&
          typeof delta.content.text === 'string' &&
          delta.content.text.length > 0
        ) {
          params.onThoughtDelta?.(delta.content.text);
        }
      }
    }
  };

  try {
    await withTimeout(runStream(), timeoutMs);
    if (!fullText.trim() && !params.shouldAbort?.()) {
      throw new GeminiServiceError('Model canlı akışta boş yanıt döndürdü.', 502, 'invalid_response');
    }
    return {
      text: fullText,
      durationMs: Date.now() - start,
      model,
    };
  } catch (err) {
    throw classifyGeminiError(err);
  }
}

