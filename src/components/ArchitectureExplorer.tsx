import { useState } from 'react';
import { Check, Copy } from 'lucide-react';

import contractsSource from '../../shared/contracts.ts?raw';
import orchestratorSource from '../../server/orchestrator.ts?raw';
import astAnalyzerSource from '../../server/astAnalyzer.ts?raw';
import sandboxSource from '../../server/sandbox.ts?raw';
import geminiClientSource from '../../server/geminiClient.ts?raw';
import serverSource from '../../server.ts?raw';
import diffEngineSource from '../engine/diffEngine.ts?raw';

interface SourceEntry {
  path: string;
  title: string;
  description: string;
  content: string;
}

const SOURCE_FILES: SourceEntry[] = [
  {
    path: 'server/orchestrator.ts',
    title: '7 Ajanlı Orkestratör (A1 → A7)',
    description:
      'Her ajanın veri aktarımını, A6 bağımsız denetimini, en fazla 2 yeniden düzeltme döngüsünü ve SSE olay akışını yönetir.',
    content: orchestratorSource,
  },
  {
    path: 'server/astAnalyzer.ts',
    title: 'A1 Gerçek AST ve Tip Analiz Motoru',
    description:
      'JavaScript/JSX için Acorn AST, TypeScript için gerçek tsc --noEmit, Python için python3 ast.parse() ve dürüst dil desteği.',
    content: astAnalyzerSource,
  },
  {
    path: 'server/sandbox.ts',
    title: 'A5 İzole Sunucu Çalıştırma Ortamı',
    description:
      'Node.js --permission ve Python -I -B alt süreçlerinde boş env, bellek ve zaman aşımı sınırlarıyla testleri yürütür.',
    content: sandboxSource,
  },
  {
    path: 'shared/contracts.ts',
    title: 'Ortak Zod Sözleşmeleri',
    description:
      'A1–A7 ajanları, test sonuçları, SSE olayları ve API uç noktaları için çalışma zamanı doğrulamalı veri şemaları.',
    content: contractsSource,
  },
  {
    path: 'server/geminiClient.ts',
    title: 'Gemini API İstemcisi',
    description:
      'Sunucu tarafında model adı (GEMINI_MODEL), zaman aşımı, sınırlı yeniden deneme ve JSON şema doğrulaması uygular.',
    content: geminiClientSource,
  },
  {
    path: 'server.ts',
    title: 'Express API Sunucusu',
    description:
      '/api/health, /api/analyze, /api/analyze/stream (SSE), /api/execute ve /api/ask-agent uç noktaları ile hız sınırlama.',
    content: serverSource,
  },
  {
    path: 'src/engine/diffEngine.ts',
    title: 'Satır Bazlı Diff Motoru',
    description:
      'Orijinal ve düzeltilmiş kod arasındaki farkları LCS algoritmasıyla satır satır hesaplar.',
    content: diffEngineSource,
  },
];

export function ArchitectureExplorer() {
  const [selectedPath, setSelectedPath] = useState(SOURCE_FILES[0].path);
  const [copied, setCopied] = useState(false);

  const activeFile = SOURCE_FILES.find((f) => f.path === selectedPath) ?? SOURCE_FILES[0];

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(activeFile.content);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  return (
    <div className="flex flex-col gap-5">
      <div className="border-b border-[#E2E5EA] pb-4">
        <h2 className="font-display text-xl font-semibold tracking-tight text-[#111827]">
          Seviye 2 Mimari ve Kaynak Kodları
        </h2>
        <p className="mt-1 text-sm text-[#4B5563]">
          Aşağıdaki dosyalar bu uygulamanın gerçek çalışan kaynak kodlarıdır.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-[290px_minmax(0,1fr)]">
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
