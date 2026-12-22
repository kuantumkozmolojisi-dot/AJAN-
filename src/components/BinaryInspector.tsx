import { CheckCircle2, RotateCcw, XCircle } from 'lucide-react';
import type { BinaryPacket, BitFaultInjection } from '../types';
import {
  bytePreviewChar,
  byteToBinary,
  byteToHex,
  textToBytes,
} from '../engine/binaryCodec';

interface BinaryInspectorProps {
  packets: BinaryPacket[];
  selectedPacketId: string;
  onSelectPacket: (id: string) => void;
  faults: BitFaultInjection[];
  onToggleBitFault: (packetId: string, byteIndex: number, bitIndex: number) => void;
  onClearPacketFaults: (packetId: string) => void;
}

export function BinaryInspector({
  packets,
  selectedPacketId,
  onSelectPacket,
  faults,
  onToggleBitFault,
  onClearPacketFaults,
}: BinaryInspectorProps) {
  const activePacket = packets.find((p) => p.id === selectedPacketId) ?? packets[0];
  if (!activePacket) return null;

  const originalBytes = textToBytes(activePacket.originalText);
  const packetFaults = faults.filter((f) => f.packetId === activePacket.id);
  const maxVisibleBytes = 48;
  const visibleCount = Math.min(activePacket.transmittedBytes.length, maxVisibleBytes);
  const isTruncated = activePacket.transmittedBytes.length > maxVisibleBytes;

  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[#E2E5EA] pb-4">
        <div>
          <h2 className="font-display text-xl font-semibold tracking-tight text-[#111827]">
            1-0 İkili Kod İnceleyici
          </h2>
          <p className="mt-1 text-sm text-[#4B5563]">
            Ajanlar arasındaki her mesajın gerçek UTF-8 baytları ve 8-bit ikili dizisi. Herhangi bir
            0 veya 1 bitine tıklayarak tersine mühendislik ve hata yakalama testi yapın.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {packets.map((pkt) => (
            <button
              key={pkt.id}
              type="button"
              onClick={() => onSelectPacket(pkt.id)}
              className={`whitespace-nowrap shrink-0 rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors ${
                pkt.id === activePacket.id
                  ? 'border-[#1D4ED8] bg-[#EFF6FF] text-[#1E3A8A]'
                  : 'border-[#E2E5EA] bg-white text-[#374151] hover:border-[#94A3B8]'
              }`}
            >
              {pkt.label}
            </button>
          ))}
        </div>
      </div>

      {/* Bütünlük özeti ve metin karşılaştırma */}
      <section className="grid grid-cols-1 gap-6 rounded-xl border border-[#E2E5EA] bg-white p-5 lg:grid-cols-2">
        <div>
          <div className="flex items-center justify-between gap-3">
            <span className="text-xs font-semibold text-[#374151]">
              Orijinal Gönderilen Metin
            </span>
            <span className="font-mono text-xs text-[#64748B] tabular-nums">
              Checksum: 0x{activePacket.originalChecksum}
            </span>
          </div>
          <pre className="mt-2 max-h-36 overflow-auto rounded-lg bg-[#F8FAFC] p-3 font-mono text-xs leading-relaxed text-[#111827] whitespace-pre-wrap break-words lab-scroll">
            {activePacket.originalText}
          </pre>
        </div>

        <div>
          <div className="flex items-center justify-between gap-3">
            <span className="text-xs font-semibold text-[#374151]">
              Çözülen (Alıcı Ajanın Gördüğü) Metin
            </span>
            {activePacket.isIntegrityValid ? (
              <span className="inline-flex items-center gap-1.5 text-xs font-medium text-[#15803D] font-mono tabular-nums">
                <CheckCircle2 className="h-3.5 w-3.5" />
                0x{activePacket.transmittedChecksum} Doğrulandı
              </span>
            ) : (
              <span className="inline-flex items-center gap-1.5 text-xs font-medium text-[#B91C1C] font-mono tabular-nums">
                <XCircle className="h-3.5 w-3.5" />
                0x{activePacket.transmittedChecksum} Bozuk
              </span>
            )}
          </div>
          <pre
            className={`mt-2 max-h-36 overflow-auto rounded-lg p-3 font-mono text-xs leading-relaxed whitespace-pre-wrap break-words lab-scroll ${
              activePacket.isIntegrityValid
                ? 'bg-[#F8FAFC] text-[#111827]'
                : 'bg-[#FEF2F2] text-[#7F1D1D]'
            }`}
          >
            {activePacket.decodedText}
          </pre>
        </div>
      </section>

      {/* Etkileşimli Byte / Bit Matrisi */}
      <section className="rounded-xl border border-[#E2E5EA] bg-white">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#E2E5EA] px-5 py-3.5">
          <div className="text-sm font-semibold text-[#111827]">
            Byte ve Bit Tablosu{' '}
            <span className="ml-2 font-mono text-xs font-normal text-[#64748B] tabular-nums">
              ({visibleCount} / {activePacket.transmittedBytes.length} byte gösteriliyor)
            </span>
          </div>

          {packetFaults.length > 0 && (
            <button
              type="button"
              onClick={() => onClearPacketFaults(activePacket.id)}
              className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 text-xs font-medium text-[#B91C1C] hover:underline"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              <span>Tüm Bitleri Eski Haline Getir ({packetFaults.length})</span>
            </button>
          )}
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-[#E2E5EA] font-medium text-[#64748B]">
                <th className="px-4 py-2.5 text-right font-mono">#</th>
                <th className="px-3 py-2.5">Karakter</th>
                <th className="px-3 py-2.5 text-right font-mono">Ondalık</th>
                <th className="px-3 py-2.5 font-mono">Hex</th>
                <th className="px-4 py-2.5 font-mono">8-Bit İkili (tıklayıp çevirin)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#F1F5F9]">
              {activePacket.transmittedBytes.slice(0, visibleCount).map((byteVal, byteIdx) => {
                const origVal = originalBytes[byteIdx] ?? byteVal;
                const binStr = byteToBinary(byteVal);
                const rowModified = byteVal !== origVal;

                return (
                  <tr
                    key={`${activePacket.id}-${byteIdx}`}
                    className={rowModified ? 'bg-[#FEF2F2]/70' : 'hover:bg-[#F8FAFC]'}
                  >
                    <td className="px-4 py-2 text-right font-mono text-[#64748B] tabular-nums">
                      {String(byteIdx).padStart(2, '0')}
                    </td>
                    <td className="px-3 py-2 font-mono font-semibold text-[#111827]">
                      {bytePreviewChar(byteVal)}
                      {rowModified && (
                        <span className="ml-1.5 text-[11px] font-normal text-[#B91C1C]">
                          (eski: {bytePreviewChar(origVal)})
                        </span>
                      )}
                    </td>
                    <td className="px-3 py-2 text-right font-mono text-[#475569] tabular-nums">
                      {byteVal}
                    </td>
                    <td className="px-3 py-2 font-mono text-[#475569]">0x{byteToHex(byteVal)}</td>
                    <td className="px-4 py-1.5">
                      <div className="inline-flex items-center gap-1">
                        {binStr.split('').map((bit, bitIdx) => {
                          const isFlipped = packetFaults.some(
                            (f) => f.byteIndex === byteIdx && f.bitIndex === bitIdx
                          );
                          return (
                            <button
                              key={bitIdx}
                              type="button"
                              onClick={() => onToggleBitFault(activePacket.id, byteIdx, bitIdx)}
                              title={`Byte ${byteIdx}, Bit ${bitIdx} değerini tersine çevir`}
                              className={`h-7 w-7 rounded font-mono text-xs font-semibold transition-colors tabular-nums ${
                                isFlipped
                                  ? 'bg-[#B91C1C] text-white hover:bg-[#991B1B]'
                                  : bit === '1'
                                  ? 'bg-[#E0E7FF] text-[#1E3A8A] hover:bg-[#C7D2FE]'
                                  : 'bg-[#F1F5F9] text-[#475569] hover:bg-[#E2E8F0]'
                              }`}
                            >
                              {bit}
                            </button>
                          );
                        })}
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        {isTruncated && (
          <div className="border-t border-[#E2E5EA] px-5 py-3 text-xs text-[#64748B]">
            Performans için ilk {maxVisibleBytes} byte tablo olarak gösterildi. Toplam paket
            uzunluğu: <span className="font-mono">{activePacket.transmittedBytes.length}</span>{' '}
            byte.
          </div>
        )}
      </section>
    </div>
  );
}
