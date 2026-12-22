/**
 * 1-0 (Binary) Kodlayıcı ve Çözücü
 *
 * Her metni gerçek UTF-8 byte dizisine, 8-bit 1-0 dizisine ve Hex koda çevirir.
 * Ayrıca tek bit çevirme (bit flip) ve basit XOR/Toplam checksum kontrolü yapar.
 * Böylece mesajın en küçük bir 0↔1 değişimi bile denetçi ajan tarafından yakalanır.
 */

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder('utf-8', { fatal: false });

/** Metni UTF-8 byte dizisine çevirir (0–255 arası sayılar). */
export function textToBytes(text: string): number[] {
  return Array.from(textEncoder.encode(text));
}

/** UTF-8 byte dizisini tekrar okunabilir metne çözer. */
export function bytesToText(bytes: number[]): string {
  return textDecoder.decode(new Uint8Array(bytes));
}

/** Tek bir byte'ı 8 karakterlik "01001010" dizisine çevirir. */
export function byteToBinary(byte: number): string {
  return (byte & 0xff).toString(2).padStart(8, '0');
}

/** Tek bir byte'ı 2 karakterlik hexadecimal ("4A") değerine çevirir. */
export function byteToHex(byte: number): string {
  return (byte & 0xff).toString(16).toUpperCase().padStart(2, '0');
}

/** Byte dizisinden tam 16-bit bütünlük kontrol değeri (checksum) üretir. */
export function computeChecksum(bytes: number[]): string {
  let sum = 0;
  for (let i = 0; i < bytes.length; i++) {
    // Pozisyon ağırlıklı basit kontrol toplamı: hem değer hem sıra değişimini yakalar
    sum = (sum + bytes[i] * ((i % 7) + 1)) & 0xffff;
  }
  return sum.toString(16).toUpperCase().padStart(4, '0');
}

/**
 * Bir byte dizisindeki belirli bir biti tersine çevirir (0 -> 1 veya 1 -> 0).
 * bitIndex: 0 = soldaki en büyük bit (128), 7 = sağdaki en küçük bit (1).
 */
export function flipBitInBytes(
  bytes: number[],
  byteIndex: number,
  bitIndex: number
): number[] {
  const copy = [...bytes];
  if (byteIndex < 0 || byteIndex >= copy.length) return copy;
  if (bitIndex < 0 || bitIndex > 7) return copy;
  const mask = 1 << (7 - bitIndex);
  copy[byteIndex] = (copy[byteIndex] ^ mask) & 0xff;
  return copy;
}

/**
 * Belirli bir byte'ın ekranda gösterilebilir ASCII/UTF-8 özetini üretir.
 * Kontrol karakterleri nokta (.) olarak gösterilir.
 */
export function bytePreviewChar(byte: number): string {
  if (byte >= 32 && byte <= 126) {
    return String.fromCharCode(byte);
  }
  if (byte === 10) return '↵';
  if (byte === 9) return '→';
  return '·';
}

/**
 * Verilen mesaj için bütünlüklü bir BinaryPacket oluşturur.
 * İsteğe bağlı bit bozma listesi verildiğinde, hata iletim sırasında uygulanır
 * ve denetçi ajanın bu bozulmayı yakalaması sağlanır.
 */
export function createBinaryPacket(params: {
  id: string;
  fromAgentId: string;
  toAgentId: string;
  label: string;
  text: string;
  faults?: Array<{ byteIndex: number; bitIndex: number }>;
}): {
  id: string;
  fromAgentId: string;
  toAgentId: string;
  label: string;
  timestamp: string;
  originalText: string;
  transmittedBytes: number[];
  originalChecksum: string;
  transmittedChecksum: string;
  corruptedBitPositions: Array<{ byteIndex: number; bitIndex: number }>;
  decodedText: string;
  isIntegrityValid: boolean;
} {
  const originalBytes = textToBytes(params.text);
  const originalChecksum = computeChecksum(originalBytes);

  let transmittedBytes = [...originalBytes];
  const validFaults: Array<{ byteIndex: number; bitIndex: number }> = [];

  if (params.faults && params.faults.length > 0) {
    for (const f of params.faults) {
      if (f.byteIndex >= 0 && f.byteIndex < transmittedBytes.length) {
        transmittedBytes = flipBitInBytes(transmittedBytes, f.byteIndex, f.bitIndex);
        validFaults.push(f);
      }
    }
  }

  const transmittedChecksum = computeChecksum(transmittedBytes);
  const decodedText = bytesToText(transmittedBytes);
  const isIntegrityValid = originalChecksum === transmittedChecksum;

  return {
    id: params.id,
    fromAgentId: params.fromAgentId,
    toAgentId: params.toAgentId,
    label: params.label,
    timestamp: new Date().toLocaleTimeString('tr-TR', { hour12: false }),
    originalText: params.text,
    transmittedBytes,
    originalChecksum,
    transmittedChecksum,
    corruptedBitPositions: validFaults,
    decodedText,
    isIntegrityValid,
  };
}
