/**
 * Satır Bazlı Diff (Karşılaştırma) Hesaplayıcı
 *
 * Orijinal kod ile ajanın ürettiği düzeltilmiş kod arasındaki
 * eklenen, silinen ve değişmeyen satırları LCS (En Uzun Ortak Alt Dizi)
 * algoritmasıyla gerçek olarak karşılaştırır.
 */

import type { DiffLine } from '../types';

export function computeLineDiff(original: string, modified: string): DiffLine[] {
  const a = original.split('\n');
  const b = modified.split('\n');
  const m = a.length;
  const n = b.length;

  // Çok büyük dosyalarda belleği korumak için basit pozisyon karşılaştırması
  if (m * n > 90_000) {
    const out: DiffLine[] = [];
    const maxLen = Math.max(m, n);
    for (let i = 0; i < maxLen; i++) {
      if (i < m && i < n && a[i] === b[i]) {
        out.push({ type: 'same', oldLineNo: i + 1, newLineNo: i + 1, text: a[i] });
      } else {
        if (i < m) out.push({ type: 'removed', oldLineNo: i + 1, newLineNo: null, text: a[i] });
        if (i < n) out.push({ type: 'added', oldLineNo: null, newLineNo: i + 1, text: b[i] });
      }
    }
    return out;
  }

  const dp: number[][] = Array.from({ length: m + 1 }, () => new Array(n + 1).fill(0));
  for (let i = m - 1; i >= 0; i--) {
    for (let j = n - 1; j >= 0; j--) {
      if (a[i] === b[j]) {
        dp[i][j] = dp[i + 1][j + 1] + 1;
      } else {
        dp[i][j] = Math.max(dp[i + 1][j], dp[i][j + 1]);
      }
    }
  }

  const result: DiffLine[] = [];
  let i = 0;
  let j = 0;
  while (i < m && j < n) {
    if (a[i] === b[j]) {
      result.push({ type: 'same', oldLineNo: i + 1, newLineNo: j + 1, text: a[i] });
      i += 1;
      j += 1;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      result.push({ type: 'removed', oldLineNo: i + 1, newLineNo: null, text: a[i] });
      i += 1;
    } else {
      result.push({ type: 'added', oldLineNo: null, newLineNo: j + 1, text: b[j] });
      j += 1;
    }
  }

  while (i < m) {
    result.push({ type: 'removed', oldLineNo: i + 1, newLineNo: null, text: a[i] });
    i += 1;
  }
  while (j < n) {
    result.push({ type: 'added', oldLineNo: null, newLineNo: j + 1, text: b[j] });
    j += 1;
  }

  return result;
}
