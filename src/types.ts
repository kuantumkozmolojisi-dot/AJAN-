/**
 * Ajan Laboratuvarı — Temel Veri Tipleri
 *
 * Bu dosya sistemdeki tüm ajanların, 1-0 (binary) paketlerin,
 * kuralların, terminal çıktılarının ve senaryoların yapısını tanımlar.
 */

export type ScenarioId = 'apple' | 'code_terminal';

export type NodeStatus = 'idle' | 'running' | 'ok' | 'warning' | 'error';

export type ActiveTab = 'flow' | 'binary' | 'terminal' | 'code';

/**
 * Bir ajanın bilgi tabanındaki tek bir kayıt.
 * Örneğin: anahtar = "renk", değer = "Kırmızı, yeşil veya sarı olabilir."
 */
export interface KnowledgeFact {
  id: string;
  key: string;
  label: string;
  value: string;
  enabled: boolean;
}

/**
 * Denetçi ajanın kontrol ettiği kural.
 * Beklenen kelime cevapta (veya terminal çıktısında) yoksa hata üretir.
 */
export interface AuditRule {
  id: string;
  label: string;
  expectedTerm: string;
  target: 'question' | 'answer' | 'stdout';
  severity: 'error' | 'warning';
  enabled: boolean;
}

/**
 * Bir ajandan diğerine gönderilen 1-0 (binary) paket.
 * Tersine mühendislik inceleyicisi bu paketin byte ve bit dizisini açar.
 */
export interface BinaryPacket {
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
}

/**
 * Akış şemasındaki tek bir ajan düğümü.
 */
export interface AgentNodeDef {
  id: string;
  code: string;
  name: string;
  role: string;
  summary: string;
  status: NodeStatus;
  lastOutput: string;
  durationMs: number | null;
}

/**
 * Terminalde çalışan tek bir log satırı.
 */
export interface TerminalLine {
  id: string;
  kind: 'cmd' | 'code' | 'stdout' | 'stderr' | 'audit' | 'system';
  text: string;
  timestamp: string;
}

/**
 * Kod üreten ajanın seçebileceği hazır görev şablonu.
 */
export interface CodeTaskTemplate {
  id: string;
  title: string;
  prompt: string;
  code: string;
  expectedOutputIncludes: string;
}

/**
 * Çalıştırma sonunda üretilen adım günlüğü.
 */
export interface ExecutionLogEntry {
  id: string;
  stepIndex: number;
  agentId: string;
  agentName: string;
  status: Exclude<NodeStatus, 'idle' | 'running'>;
  message: string;
  detail?: string;
  timestamp: string;
}

/**
 * Elma senaryosunun düzenlenebilir yapılandırması.
 */
export interface AppleScenarioConfig {
  questionPrompt: string;
  expectedQuestionTerm: string;
  facts: KnowledgeFact[];
  auditRules: AuditRule[];
  requireChecksumMatch: boolean;
}

/**
 * Kod → Terminal senaryosunun düzenlenebilir yapılandırması.
 */
export interface CodeScenarioConfig {
  selectedTaskId: string;
  customCode: string;
  autoExecuteInTerminal: boolean;
  blockUnsafePatterns: boolean;
  expectedOutputTerm: string;
  auditRules: AuditRule[];
  requireChecksumMatch: boolean;
}

/**
 * Tek bir senaryo çalıştırmasının tam sonucu.
 */
export interface PipelineRunResult {
  scenarioId: ScenarioId;
  nodes: AgentNodeDef[];
  packets: BinaryPacket[];
  logs: ExecutionLogEntry[];
  terminalLines: TerminalLine[];
  overallStatus: 'ok' | 'warning' | 'error';
  errorCount: number;
  warningCount: number;
  runAt: string;
}

/**
 * Bit bozma (bit flip) ayarı. Kullanıcı 1-0 inceleyicide bir biti çevirdiğinde
 * o değişiklik burada saklanır ve bir sonraki çalıştırmada hatta enjekte edilir.
 */
export interface BitFaultInjection {
  packetId: string;
  byteIndex: number;
  bitIndex: number; // 0 = en anlamlı bit (MSB), 7 = en anlamsız bit (LSB)
}
