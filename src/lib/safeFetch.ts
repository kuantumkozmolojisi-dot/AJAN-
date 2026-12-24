export async function fetchJsonSafe<T = unknown>(
  input: RequestInfo | URL,
  init?: RequestInit
): Promise<{ ok: boolean; status: number; data: T }> {
  const res = await fetch(input, init);
  let rawText = '';
  try {
    rawText = await res.text();
  } catch {
    throw new Error(`Sunucu yanıt gövdesi okunamadı (HTTP ${res.status}).`);
  }

  if (!rawText) {
    if (!res.ok) {
      throw new Error(`Sunucu boş yanıt döndürdü (HTTP ${res.status}).`);
    }
    return { ok: res.ok, status: res.status, data: {} as T };
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(rawText);
  } catch {
    const snippet = rawText.replace(/\s+/g, ' ').trim().slice(0, 140);
    if (res.status === 504 || /FUNCTION_INVOCATION_TIMEOUT|Task timed out/i.test(rawText)) {
      throw new Error(
        `Sunucu yanıt süresi doldu (HTTP ${res.status}). İlk soğuk başlatma sonrası Yenile butonuna basarak tekrar deneyin.`
      );
    }
    if (
      res.status === 404 ||
      res.status === 502 ||
      /The page could not be found|FUNCTION_INVOCATION_FAILED/i.test(rawText)
    ) {
      throw new Error(
        `Vercel API işlevi yanıt veremedi (HTTP ${res.status}): "${snippet}".`
      );
    }
    throw new Error(
      `Sunucudan geçersiz JSON yanıtı alındı (HTTP ${res.status}): "${snippet}".`
    );
  }

  if (!res.ok) {
    const errMsg =
      parsed && typeof parsed === 'object' && 'error' in parsed && typeof (parsed as { error?: unknown }).error === 'string'
        ? (parsed as { error: string }).error
        : `Sunucu hatası (HTTP ${res.status}).`;
    throw new Error(errMsg);
  }

  return { ok: res.ok, status: res.status, data: parsed as T };
}
