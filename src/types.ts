/**
 * Ön yüz tipleri (shared/contracts.ts ile senkron)
 */

export type PrimaryWorkspace = 'brain' | 'analyze' | 'builder' | 'terminal';
export type AuditInspectorTab = 'findings' | 'diff' | 'tests' | 'trace' | 'architecture';
export type ActiveTab = PrimaryWorkspace | 'tests' | 'diff' | 'trace' | 'architecture';

export interface TerminalLine {
  id: string;
  kind: 'cmd' | 'code' | 'stdout' | 'stderr' | 'audit' | 'system';
  text: string;
  timestamp: string;
}

export interface CodeSample {
  id: string;
  title: string;
  language: string;
  summary: string;
  code: string;
}

export interface AnalysisHistoryItem {
  id: string;
  title: string;
  language: string;
  verdict: string;
  issueCount: number;
  retryCount: number;
  createdAt: string;
  code: string;
}

export interface DiffLine {
  type: 'same' | 'removed' | 'added';
  oldLineNo: number | null;
  newLineNo: number | null;
  text: string;
}

export interface CodeIssue {
  id: string;
  source: 'static' | 'deep' | 'runtime';
  title: string;
  severity: 'critical' | 'high' | 'medium' | 'low' | 'info';
  category: 'bug' | 'syntax' | 'type' | 'logic' | 'security' | 'performance' | 'maintainability';
  line: number;
  endLine?: number;
  explanation: string;
  impact: string;
  fixSuggestion: string;
  fixedSnippet?: string;
}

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

export type AnalysisFocus = 'all' | 'bugs' | 'security' | 'performance';
