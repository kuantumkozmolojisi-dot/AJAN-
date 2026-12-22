import { useState } from 'react';
import { Check, Copy } from 'lucide-react';

// Gerçek depo kaynak dosyalarını Vite ?raw ile doğrudan içeri aktarıyoruz;
// böylece kullanıcı arayüzde her zaman deponun birebir güncel kodlarını görür.
import typesSource from '../types.ts?raw';
import binaryCodecSource from '../engine/binaryCodec.ts?raw';
import sandboxSource from '../engine/sandboxRuntime.ts?raw';
import presetsSource from '../engine/presets.ts?raw';
import agentEngineSource from '../engine/agentEngine.ts?raw';
import deployWorkflowSource from '../../.github/workflows/deploy.yml?raw';

interface SourceFileEntry {
  path: string;
  title: string;
  description: string;
  content: string;
}

const SOURCE_FILES: SourceFileEntry[] = [
  {
    path: 'src/engine/agentEngine.ts',
    title: 'Ajan Çalıştırma Motoru',
    description:
      'Soran, Bilgi, Kod Yazan, Terminal Yazıcı, Çalıştırıcı ve Denetçi ajanların tüm mantığını içerir.',
    content: agentEngineSource,
  },
  {
    path: 'src/engine/binaryCodec.ts',
    title: '1-0 (Binary) Kodlayıcı ve Checksum',
    description:
      'Metni gerçek UTF-8 baytlarına, 8-bit 0/1 dizisine ve Hex değere çevirir; tek bit çevirme (bit flip) yapar.',
    content: binaryCodecSource,
  },
  {
    path: 'src/engine/sandboxRuntime.ts',
    title: 'Canlı JavaScript Terminal Çalıştırıcısı',
    description:
      'Terminale yazılan kodu güvenlik filtresinden geçirir, console çıktılarını yakalar ve çalıştırır.',
    content: sandboxSource,
  },
  {
    path: 'src/engine/presets.ts',
    title: 'Elma Bilgileri ve Hazır Görevler',
    description:
      'Elma hakkında öğretilen kayıtlar, denetim kuralları ve örnek kod görevlerinin başlangıç değerleri.',
    content: presetsSource,
  },
  {
    path: 'src/types.ts',
    title: 'Veri Tipleri',
    description:
      'Ajan düğümü, ikili paket, kural ve terminal satırlarının TypeScript sözleşmeleri.',
    content: typesSource,
  },
  {
    path: '.github/workflows/deploy.yml',
    title: 'GitHub Pages Yayın Akışı',
    description:
      'main dalına her push yaptığınızda projeyi derleyip GitHub Pages üzerinde otomatik yayınlar.',
    content: deployWorkflowSource,
  },
];

export function CodeExplorer() {
  const [selectedPath, setSelectedPath] = useState(SOURCE_FILES[0].path);
  const [copied, setCopied] = useState(false);

  const activeFile = SOURCE_FILES.find((f) => f.path === selectedPath) ?? SOURCE_FILES[0];

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(activeFile.content);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  return (
    <div className="flex flex-col gap-5">
      <div className="border-b border-[#E2E5EA] pb-4">
        <h2 className="font-display text-xl font-semibold tracking-tight text-[#111827]">
          Depo Kaynak Kod Yapısı
        </h2>
        <p className="mt-1 text-sm text-[#4B5563]">
          Aşağıdaki dosyalar bu uygulamanın gerçek kaynak kodlarıdır. GitHub deponuza
          gönderdiğinizde aynı yapıyı inceleyip kendi ajan kurallarınızı ekleyebilirsiniz.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-[280px_minmax(0,1fr)]">
        {/* Dosya listesi */}
        <nav
          aria-label="Kaynak dosyaları"
          className="flex flex-col overflow-hidden rounded-xl border border-[#E2E5EA] bg-white self-start"
        >
          <div className="border-b border-[#E2E5EA] px-4 py-3 text-xs font-semibold text-[#374151]">
            Çekirdek Dosyalar
          </div>
          <ul className="divide-y divide-[#F1F5F9]">
            {SOURCE_FILES.map((file) => {
              const isSelected = file.path === activeFile.path;
              return (
                <li key={file.path}>
                  <button
                    type="button"
                    onClick={() => setSelectedPath(file.path)}
                    className={`w-full px-4 py-3 text-left transition-colors ${
                      isSelected ? 'bg-[#EFF6FF]' : 'hover:bg-[#F8FAFC]'
                    }`}
                  >
                    <div
                      className={`font-mono text-xs font-medium truncate ${
                        isSelected ? 'text-[#1D4ED8]' : 'text-[#111827]'
                      }`}
                    >
                      {file.path}
                    </div>
                    <div className="mt-0.5 text-xs text-[#64748B]">{file.title}</div>
                  </button>
                </li>
              );
            })}
          </ul>
        </nav>

        {/* Kod görüntüleyici */}
        <section className="overflow-hidden rounded-xl border border-[#1E293B] bg-[#0F172A] min-w-0">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#1E293B] px-5 py-3">
            <div className="min-w-0">
              <div className="font-mono text-xs font-semibold text-[#F8FAFC] truncate">
                {activeFile.path}
              </div>
              <p className="mt-0.5 text-xs text-[#94A3B8]">{activeFile.description}</p>
            </div>
            <button
              type="button"
              onClick={handleCopy}
              className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-md border border-[#334155] bg-[#1E293B] px-3 py-1.5 text-xs font-medium text-[#E2E8F0] hover:bg-[#334155]"
            >
              {copied ? (
                <>
                  <Check className="h-3.5 w-3.5 text-[#86EFAC]" />
                  <span>Kopyalandı</span>
                </>
              ) : (
                <>
                  <Copy className="h-3.5 w-3.5" />
                  <span>Kopyala</span>
                </>
              )}
            </button>
          </div>

          <pre className="max-h-[540px] overflow-auto p-5 font-mono text-xs leading-relaxed text-[#E2E8F0] lab-scroll-dark">
            {activeFile.content}
          </pre>
        </section>
      </div>
    </div>
  );
}
