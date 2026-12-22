/**
 * Kod Analiz Ajanı — Temel Veri Tipleri
 *
 * Tüm analiz aşamaları (Statik Tarama, Derin Akıl Yürütme, Canlı Doğrulama,
 * Denetçi Sentezi) bu ortak sözleşme üzerinden haberleşir.
 */

export type AnalysisSeverity = 'critical' | 'high' | 'medium' | 'low' | 'info';

export type AnalysisCategory =
  | 'bug'
  | 'syntax'
  | 'logic'
  | 'security'
  | 'performance'
  | 'maintainability';

export type AnalysisFocus = 'all' | 'bugs' | 'security' | 'performance';

export type AnalysisVerdict = 'clean' | 'needs_attention' | 'critical';

export type AgentSource = 'static' | 'deep' | 'runtime';

export type PipelineStepStatus = 'idle' | 'running' | 'ok' | 'warning' | 'error' | 'skipped';

export type ActiveTab = 'analyze' | 'diff' | 'terminal' | 'architecture';

/**
 * Tek bir kod hatası / güvenlik açığı / iyileştirme bulgusu.
 */
export interface CodeIssue {
  id: string;
  source: AgentSource;
  title: string;
  severity: AnalysisSeverity;
  category: AnalysisCategory;
  line: number;
  endLine?: number;
  explanation: string;
  impact: string;
  fixSuggestion: string;
  fixedSnippet?: string;
}

/**
 * Statik tarama ajanının çıkardığı yapısal metrikler.
 */
export interface CodeMetrics {
  totalLines: number;
  nonEmptyLines: number;
  commentLines: number;
  estimatedFunctions: number;
  estimatedBranches: number;
  maxNestingDepth: number;
  detectedLanguage: string;
  hasSyntaxError: boolean;
}

/**
 * Çoklu ajan akışındaki tek bir aşamanın canlı durumu.
 */
export interface PipelineStepState {
  id: 'static' | 'deep' | 'runtime' | 'synthesizer';
  code: string;
  name: string;
  role: string;
  status: PipelineStepStatus;
  summary: string;
  durationMs: number | null;
}

/**
 * Sunucudan (/api/analyze) gelen yapılandırılmış derin analiz yanıtı.
 */
export interface DeepAnalysisResponse {
  detectedLanguage: string;
  summary: string;
  verdict: AnalysisVerdict;
  issues: Array<{
    title: string;
    severity: AnalysisSeverity;
    category: AnalysisCategory;
    line: number;
    endLine?: number;
    explanation: string;
    impact: string;
    fixSuggestion: string;
    fixedSnippet?: string;
  }>;
  fixedCode: string;
  improvements: string[];
  testIdeas: string[];
  durationMs?: number;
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
 * Kullanıcının tek tıkla deneyebileceği gerçekçi hatalı kod örnekleri.
 */
export interface CodeSample {
  id: string;
  title: string;
  language: string;
  summary: string;
  code: string;
}

/**
 * Geçmişte yapılan analiz kaydı (tarayıcıda localStorage üzerinde saklanır).
 */
export interface AnalysisHistoryItem {
  id: string;
  title: string;
  language: string;
  verdict: AnalysisVerdict;
  issueCount: number;
  criticalCount: number;
  createdAt: string;
  code: string;
}

/**
 * Satır bazlı diff sonucu.
 */
export interface DiffLine {
  type: 'same' | 'removed' | 'added';
  oldLineNo: number | null;
  newLineNo: number | null;
  text: string;
}
