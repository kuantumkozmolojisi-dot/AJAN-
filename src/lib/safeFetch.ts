export async function fetchJsonSafe<T = unknown>(
  input: RequestInfo | URL,
  init?: RequestInit
): Promise<{ ok: boolean; status: number; data: T }> {
  const res = await fetch(input, init);
  const rawText = await res.text();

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
    throw new Error(
      `Sunucudan geçersiz JSON yanıtı alındı (HTTP ${res.status}): "${snippet}". Lütfen sunucu / Vercel API yönlendirmesini kontrol edin.`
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
