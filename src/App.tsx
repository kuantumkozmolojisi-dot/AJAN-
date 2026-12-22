import { useEffect, useMemo, useState } from 'react';
import { Play } from 'lucide-react';
import type {
  ActiveTab,
  AppleScenarioConfig,
  BitFaultInjection,
  CodeScenarioConfig,
  ScenarioId,
  TerminalLine,
} from './types';
import { DEFAULT_APPLE_CONFIG, DEFAULT_CODE_CONFIG } from './engine/presets';
import { runApplePipeline, runCodePipeline } from './engine/agentEngine';
import { FlowStage } from './components/FlowStage';
import { RuleInspector } from './components/RuleInspector';
import { BinaryInspector } from './components/BinaryInspector';
import { TerminalPanel } from './components/TerminalPanel';
import { CodeExplorer } from './components/CodeExplorer';

const STORAGE_KEY_APPLE = 'ajan_lab_apple_config_v1';
const STORAGE_KEY_CODE = 'ajan_lab_code_config_v1';

function loadStoredConfig<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key);
    if (!raw) return fallback;
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}

const NAV_ITEMS: Array<{ id: ActiveTab; label: string }> = [
  { id: 'flow', label: 'Akış' },
  { id: 'binary', label: '1-0 İnceleyici' },
  { id: 'terminal', label: 'Terminal' },
  { id: 'code', label: 'Kod Yapısı' },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('flow');
  const [scenarioId, setScenarioId] = useState<ScenarioId>('apple');

  const [appleConfig, setAppleConfig] = useState<AppleScenarioConfig>(() =>
    loadStoredConfig(STORAGE_KEY_APPLE, DEFAULT_APPLE_CONFIG)
  );
  const [codeConfig, setCodeConfig] = useState<CodeScenarioConfig>(() =>
    loadStoredConfig(STORAGE_KEY_CODE, DEFAULT_CODE_CONFIG)
  );

  const [faults, setFaults] = useState<BitFaultInjection[]>([]);
  const [selectedAgentId, setSelectedAgentId] = useState<string>('agent-apple');
  const [selectedPacketId, setSelectedPacketId] = useState<string>('pkt-apple-q');
  const [isAnimating, setIsAnimating] = useState(false);

  const [manualTerminalLines, setManualTerminalLines] = useState<TerminalLine[]>([]);

  // Her çalıştırmada güncel yapılandırma ve bit bozmalarıyla deterministik motor çalışır
  const runResult = useMemo(() => {
    if (scenarioId === 'apple') {
      return runApplePipeline(appleConfig, faults);
    }
    return runCodePipeline(codeConfig, faults);
  }, [scenarioId, appleConfig, codeConfig, faults]);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY_APPLE, JSON.stringify(appleConfig));
    } catch {
      // Depolama doluysa veya engellenmişse sessizce devam et
    }
  }, [appleConfig]);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY_CODE, JSON.stringify(codeConfig));
    } catch {
      // Depolama doluysa veya engellenmişse sessizce devam et
    }
  }, [codeConfig]);

  const handleScenarioChange = (nextScenario: ScenarioId) => {
    setScenarioId(nextScenario);
    setManualTerminalLines([]);
    if (nextScenario === 'apple') {
      setSelectedAgentId('agent-apple');
      setSelectedPacketId('pkt-apple-q');
    } else {
      setSelectedAgentId('agent-coder');
      setSelectedPacketId('pkt-code-src');
    }
  };

  const handleRunAnimation = () => {
    setIsAnimating(true);
    window.setTimeout(() => {
      setIsAnimating(false);
    }, 360);
  };

  const handleInspectPacket = (packetId: string) => {
    setSelectedPacketId(packetId);
    setActiveTab('binary');
  };

  const handleToggleBitFault = (packetId: string, byteIndex: number, bitIndex: number) => {
    setFaults((prev) => {
      const exists = prev.some(
        (f) =>
          f.packetId === packetId &&
          f.byteIndex === byteIndex &&
          f.bitIndex === bitIndex
      );
      if (exists) {
        return prev.filter(
          (f) =>
            !(
              f.packetId === packetId &&
              f.byteIndex === byteIndex &&
              f.bitIndex === bitIndex
            )
        );
      }
      return [...prev, { packetId, byteIndex, bitIndex }];
    });
  };

  const handleClearPacketFaults = (packetId: string) => {
    setFaults((prev) => prev.filter((f) => f.packetId !== packetId));
  };

  const handleResetScenario = () => {
    setFaults([]);
    setManualTerminalLines([]);
    if (scenarioId === 'apple') {
      setAppleConfig(DEFAULT_APPLE_CONFIG);
      setSelectedAgentId('agent-apple');
    } else {
      setCodeConfig(DEFAULT_CODE_CONFIG);
      setSelectedAgentId('agent-coder');
    }
  };

  const selectedAgent =
    runResult.nodes.find((n) => n.id === selectedAgentId) ?? runResult.nodes[0];

  const combinedTerminalLines = [...runResult.terminalLines, ...manualTerminalLines];

  const currentScenarioFaultCount = faults.filter((f) =>
    runResult.packets.some((p) => p.id === f.packetId)
  ).length;

  return (
    <div className="flex min-h-screen flex-col bg-[#F5F6F8] text-[#111827]">
      {/* Üst Çubuk: Tek satır, 3 bölge */}
      <header className="sticky top-0 z-20 border-b border-[#E2E5EA] bg-white/95 backdrop-blur-xs">
        <div className="mx-auto flex h-16 max-w-[1400px] items-center justify-between gap-8 px-4 sm:px-6">
          {/* Bölge 1: Marka */}
          <a
            href="#top"
            onClick={(e) => {
              e.preventDefault();
              setActiveTab('flow');
            }}
            className="font-display text-lg font-bold tracking-tight text-[#111827] whitespace-nowrap shrink-0"
          >
            Ajan Laboratuvarı
          </a>

          {/* Bölge 2: Gezinti bağlantıları */}
          <nav
            className="hidden md:flex items-center gap-6 text-sm font-medium"
            aria-label="Ana gezinme"
          >
            {NAV_ITEMS.map((item) => {
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  className={`relative py-5 whitespace-nowrap shrink-0 transition-colors ${
                    active ? 'text-[#1D4ED8]' : 'text-[#4B5563] hover:text-[#111827]'
                  }`}
                >
                  {item.label}
                  {active && (
                    <span
                      className="absolute inset-x-0 bottom-0 h-0.5 bg-[#1D4ED8]"
                      aria-hidden="true"
                    />
                  )}
                </button>
              );
            })}
          </nav>

          {/* Bölge 3: Tek ana eylem */}
          <button
            type="button"
            onClick={handleRunAnimation}
            className="inline-flex items-center gap-2 whitespace-nowrap shrink-0 rounded-lg bg-[#1D4ED8] px-4 py-2 text-xs font-semibold text-white transition-colors hover:bg-[#1E40AF] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1D4ED8]"
          >
            <Play className="h-3.5 w-3.5" />
            <span>Çalıştır</span>
          </button>
        </div>

        {/* Mobil alt gezinti */}
        <nav
          className="flex md:hidden items-center gap-1 overflow-x-auto border-t border-[#E2E5EA] px-4 py-1.5"
          aria-label="Mobil gezinme"
        >
          {NAV_ITEMS.map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => setActiveTab(item.id)}
              className={`whitespace-nowrap shrink-0 rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                activeTab === item.id
                  ? 'bg-[#EFF6FF] text-[#1D4ED8]'
                  : 'text-[#4B5563] hover:text-[#111827]'
              }`}
            >
              {item.label}
            </button>
          ))}
        </nav>
      </header>

      {/* Ana İçerik */}
      <main className="mx-auto w-full max-w-[1400px] flex-1 px-4 py-6 sm:px-6 sm:py-8">
        {activeTab === 'flow' && (
          <div className="grid grid-cols-1 gap-6 xl:grid-cols-[minmax(0,1fr)_360px]">
            <FlowStage
              scenarioId={scenarioId}
              onScenarioChange={handleScenarioChange}
              nodes={runResult.nodes}
              packets={runResult.packets}
              logs={runResult.logs}
              selectedAgentId={selectedAgent?.id ?? ''}
              onSelectAgent={setSelectedAgentId}
              onInspectPacket={handleInspectPacket}
              isAnimating={isAnimating}
              errorCount={runResult.errorCount}
              warningCount={runResult.warningCount}
              faultCount={currentScenarioFaultCount}
              onClearFaults={() => setFaults([])}
              onResetScenario={handleResetScenario}
            />

            <RuleInspector
              scenarioId={scenarioId}
              selectedAgent={selectedAgent}
              appleConfig={appleConfig}
              onUpdateAppleConfig={setAppleConfig}
              codeConfig={codeConfig}
              onUpdateCodeConfig={setCodeConfig}
              onRunNow={handleRunAnimation}
            />
          </div>
        )}

        {activeTab === 'binary' && (
          <BinaryInspector
            packets={runResult.packets}
            selectedPacketId={selectedPacketId}
            onSelectPacket={setSelectedPacketId}
            faults={faults}
            onToggleBitFault={handleToggleBitFault}
            onClearPacketFaults={handleClearPacketFaults}
          />
        )}

        {activeTab === 'terminal' && (
          <TerminalPanel
            lines={combinedTerminalLines}
            blockUnsafePatterns={codeConfig.blockUnsafePatterns}
            onToggleSafety={(enabled) =>
              setCodeConfig({ ...codeConfig, blockUnsafePatterns: enabled })
            }
            onAppendLines={(newLines) =>
              setManualTerminalLines((prev) => [...prev, ...newLines])
            }
            onClearLines={() => setManualTerminalLines([])}
            onRunPipeline={() => {
              setScenarioId('code_terminal');
              setManualTerminalLines([]);
              handleRunAnimation();
            }}
          />
        )}

        {activeTab === 'code' && <CodeExplorer />}
      </main>

      <footer className="border-t border-[#E2E5EA] bg-white">
        <div className="mx-auto flex max-w-[1400px] flex-wrap items-center justify-between gap-3 px-4 py-4 text-xs text-[#64748B] sm:px-6">
          <span>
            Ajan Laboratuvarı · Tüm kurallar, 1-0 paketler ve terminal çalıştırmaları tarayıcıda
            gerçekleşir.
          </span>
          <span>Ayarlarınız tarayıcınızda saklanır · GitHub Pages uyumlu statik yapı</span>
        </div>
      </footer>
    </div>
  );
}
