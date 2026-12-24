/**
 * Ortak Seviye 2 Veri Sözleşmeleri (Zod + TypeScript)
 *
 * A1'den A7'ye tüm ajanların girdileri, çıktıları, veri aktarım paketleri,
 * test sonuçları ve SSE akış olayları bu dosyadaki şemalarla doğrulanır.
 */

import { z } from 'zod';

export const AgentIdSchema = z.enum(['A1', 'A2', 'A3', 'A4', 'A5', 'A6', 'A7']);
export type AgentId = z.infer<typeof AgentIdSchema>;

export const AgentStatusSchema = z.enum([
  'pending',
  'running',
  'completed',
  'warning',
  'failed',
  'skipped',
]);
export type AgentStatus = z.infer<typeof AgentStatusSchema>;

export const SeveritySchema = z.enum(['critical', 'high', 'medium', 'low', 'info']);
export type AnalysisSeverity = z.infer<typeof SeveritySchema>;

export const CategorySchema = z.enum([
  'bug',
  'syntax',
  'type',
  'logic',
  'security',
  'performance',
  'maintainability',
]);
export type AnalysisCategory = z.infer<typeof CategorySchema>;

export const ConfidenceSchema = z.enum(['high', 'medium', 'low']);
export type ConfidenceLevel = z.infer<typeof ConfidenceSchema>;

export const AnalysisFocusSchema = z.enum(['all', 'bugs', 'security', 'performance']);
export type AnalysisFocus = z.infer<typeof AnalysisFocusSchema>;

export const LanguageSupportLevelSchema = z.enum([
  'full_ast_and_exec',   // JavaScript, TypeScript (transpile/tsc + Acorn AST + Node isolated sandbox)
  'ast_and_exec',        // Python (python3 ast.parse + isolated subprocess)
  'syntax_only',         // JSON (gerçek JSON.parse)
  'heuristic_and_ai',    // SQL, Java, Go, Rust, C/C++, PHP, HTML (derin inceleme + sınırlı statik kural)
]);
export type LanguageSupportLevel = z.infer<typeof LanguageSupportLevelSchema>;

export const VerdictSchema = z.enum([
  'verified_clean',
  'fixed_and_verified',
  'needs_attention',
  'critical_unresolved',
  'partial_analysis',
]);
export type AnalysisVerdict = z.infer<typeof VerdictSchema>;

export const AnalysisEngineModeSchema = z.enum(['local', 'hybrid']);
export type AnalysisEngineMode = z.infer<typeof AnalysisEngineModeSchema>;

export const AnalyzeRequestSchema = z.object({
  code: z.string().min(1, 'Analiz edilecek kod boş olamaz.').max(60_000, 'Kod en fazla 60.000 karakter olabilir.'),
  language: z.string().trim().max(40).default('auto'),
  focus: AnalysisFocusSchema.default('all'),
  engineMode: AnalysisEngineModeSchema.optional().default('local'),
  storeData: z.boolean().optional().default(false),
});
export type AnalyzeRequest = z.infer<typeof AnalyzeRequestSchema>;

export const ExecuteRequestSchema = z.object({
  code: z.string().min(1, 'Çalıştırılacak kod boş olamaz.').max(40_000, 'Kod en fazla 40.000 karakter olabilir.'),
  language: z.enum(['JavaScript', 'TypeScript', 'Python']),
  timeoutMs: z.number().int().min(200).max(5000).optional().default(2000),
});
export type ExecuteRequest = z.infer<typeof ExecuteRequestSchema>;

export const AskAgentRequestSchema = z.object({
  code: z.string().min(1).max(60_000),
  question: z.string().min(2).max(2000),
  engineMode: AnalysisEngineModeSchema.optional().default('local'),
  contextSummary: z.string().max(4000).optional(),
});

// --- A1: Keşif ve Statik / AST Analiz Çıktısı ---
export const StaticEvidenceItemSchema = z.object({
  id: z.string(),
  ruleId: z.string(),
  analyzer: z.enum(['acorn_ast', 'tsc_typecheck', 'esbuild_parse', 'python_ast', 'json_parse', 'heuristic_rule']),
  title: z.string(),
  severity: SeveritySchema,
  category: CategorySchema,
  line: z.number().int().min(1),
  endLine: z.number().int().min(1).optional(),
  column: z.number().int().min(1).optional(),
  snippet: z.string(),
  evidence: z.string(),
  confidence: ConfidenceSchema,
  isDeterministic: z.boolean(),
});
export type StaticEvidenceItem = z.infer<typeof StaticEvidenceItemSchema>;

export const CodeMetricsSchema = z.object({
  totalLines: z.number().int().min(0),
  nonEmptyLines: z.number().int().min(0),
  commentLines: z.number().int().min(0),
  estimatedFunctions: z.number().int().min(0),
  estimatedBranches: z.number().int().min(0),
  maxNestingDepth: z.number().int().min(0),
  detectedLanguage: z.string(),
  supportLevel: LanguageSupportLevelSchema,
  supportNote: z.string(),
  parsersUsed: z.array(z.string()),
  hasSyntaxError: z.boolean(),
  hasTypeError: z.boolean(),
});
export type CodeMetrics = z.infer<typeof CodeMetricsSchema>;

export const A1OutputSchema = z.object({
  metrics: CodeMetricsSchema,
  findings: z.array(StaticEvidenceItemSchema),
  astSummary: z.string(),
  limitations: z.array(z.string()),
});
export type A1Output = z.infer<typeof A1OutputSchema>;

// --- A2: Kök Neden Araştırma Çıktısı ---
export const RootCauseFindingSchema = z.object({
  id: z.string(),
  title: z.string(),
  severity: SeveritySchema,
  category: CategorySchema,
  line: z.number().int().min(1),
  endLine: z.number().int().min(1).optional(),
  evidence: z.string(),
  rootCause: z.string(),
  impact: z.string(),
  relatedFindingIds: z.array(z.string()).default([]),
  confidence: ConfidenceSchema,
  sourceStaticIds: z.array(z.string()).default([]),
});
export type RootCauseFinding = z.infer<typeof RootCauseFindingSchema>;

export const DismissedFalsePositiveSchema = z.object({
  staticId: z.string(),
  reason: z.string(),
});

export const A2OutputSchema = z.object({
  summary: z.string(),
  findings: z.array(RootCauseFindingSchema),
  dismissedStaticFindings: z.array(DismissedFalsePositiveSchema).default([]),
  causalChains: z.array(z.string()).default([]),
});
export type A2Output = z.infer<typeof A2OutputSchema>;

// --- A3: Çözüm Geliştirme Çıktısı ---
export const PatchChangeSchema = z.object({
  findingId: z.string(),
  description: z.string(),
  lineRange: z.string(),
  rationale: z.string(),
});

export const A3OutputSchema = z.object({
  fixedCode: z.string(),
  minimalStrategySummary: z.string(),
  changes: z.array(PatchChangeSchema),
  preservedIntentNotes: z.string(),
});
export type A3Output = z.infer<typeof A3OutputSchema>;

// --- A4: Test Tasarım Çıktısı ---
export const DesignedTestCaseSchema = z.object({
  id: z.string(),
  name: z.string(),
  kind: z.enum(['reproduction', 'normal', 'edge', 'security', 'regression']),
  description: z.string(),
  code: z.string(),
  expectedBehavior: z.string(),
});
export type DesignedTestCase = z.infer<typeof DesignedTestCaseSchema>;

export const A4OutputSchema = z.object({
  runnableLanguage: z.enum(['JavaScript', 'TypeScript', 'Python', 'none']),
  reasonIfNotRunnable: z.string().default(''),
  tests: z.array(DesignedTestCaseSchema),
});
export type A4Output = z.infer<typeof A4OutputSchema>;

// --- A5: Güvenli Çalıştırma Çıktısı ---
export const TestExecutionResultSchema = z.object({
  testId: z.string(),
  name: z.string(),
  kind: z.enum(['reproduction', 'normal', 'edge', 'security', 'regression']),
  originalStatus: z.enum(['passed', 'failed', 'timeout', 'not_run']),
  originalOutput: z.string(),
  fixedStatus: z.enum(['passed', 'failed', 'timeout', 'not_run']),
  fixedOutput: z.string(),
  durationMs: z.number(),
});
export type TestExecutionResult = z.infer<typeof TestExecutionResultSchema>;

export const SandboxExecutionSummarySchema = z.object({
  executed: z.boolean(),
  status: z.enum(['executed', 'not_run']),
  reason: z.string(),
  isolationDetails: z.array(z.string()),
  runtimeName: z.string(),
  totalTests: z.number().int().min(0),
  originalPassed: z.number().int().min(0),
  originalFailed: z.number().int().min(0),
  fixedPassed: z.number().int().min(0),
  fixedFailed: z.number().int().min(0),
  results: z.array(TestExecutionResultSchema),
});
export type SandboxExecutionSummary = z.infer<typeof SandboxExecutionSummarySchema>;

// --- A6: Bağımsız Denetçi Çıktısı ---
export const AuditCheckItemSchema = z.object({
  findingId: z.string(),
  resolved: z.boolean(),
  evidence: z.string(),
});

export const A6OutputSchema = z.object({
  approved: z.boolean(),
  verdictSummary: z.string(),
  checkedFindings: z.array(AuditCheckItemSchema),
  newIssuesIntroduced: z.array(z.string()).default([]),
  feedbackForFixer: z.array(z.string()).default([]),
  confidence: ConfidenceSchema,
});
export type A6Output = z.infer<typeof A6OutputSchema>;

// --- Ajan Görev Geçmişi ve Veri Aktarımı ---
export interface AgentTraceEntry {
  stepId: string;
  agentId: AgentId;
  agentName: string;
  attempt: number;
  status: AgentStatus;
  inputSummary: string;
  outputSummary: string;
  handoffPayload: unknown;
  error: string | null;
  startedAt: string;
  durationMs: number;
}

export interface MergedFinding {
  id: string;
  title: string;
  severity: AnalysisSeverity;
  category: AnalysisCategory;
  line: number;
  endLine?: number;
  evidence: string;
  rootCause: string;
  impact: string;
  fixSuggestion?: string;
  confidence: ConfidenceLevel;
  sources: Array<'A1' | 'A2' | 'A5' | 'A6'>;
  resolvedByFix: boolean | null;
  disputeNote: string | null;
}

export interface FullAnalysisReport {
  runId: string;
  createdAt: string;
  totalDurationMs: number;
  retryCount: number;
  maxRetries: number;
  backendMode: 'local_full_pipeline' | 'full_pipeline' | 'static_only_no_key' | 'static_only_api_error';
  backendNotice: string | null;
  verdict: AnalysisVerdict;
  finalConfidence: ConfidenceLevel;
  confidenceReason: string;
  summary: string;
  metrics: CodeMetrics;
  findings: MergedFinding[];
  conflicts: string[];
  unresolvedIssues: string[];
  dismissedFalsePositives: Array<{ staticId: string; reason: string }>;
  causalChains: string[];
  fixedCode: string;
  patchChanges: Array<{
    findingId: string;
    description: string;
    lineRange: string;
    rationale: string;
  }>;
  a4Tests: A4Output | null;
  execution: SandboxExecutionSummary;
  auditorReview: A6Output | null;
  trace: AgentTraceEntry[];
  limitations: string[];
}

export type StreamEvent =
  | { type: 'run_started'; runId: string; maxRetries: number; createdAt: string }
  | { type: 'agent_status'; agentId: AgentId; attempt: number; status: AgentStatus; summary: string; durationMs?: number }
  | { type: 'agent_trace'; entry: AgentTraceEntry }
  | { type: 'retry_triggered'; attempt: number; reasons: string[] }
  | { type: 'report_ready'; report: FullAnalysisReport }
  | { type: 'run_error'; message: string };

export const AGENT_METADATA: Record<AgentId, { name: string; role: string }> = {
  A1: { name: 'Keşif ve Statik Analiz', role: 'Dil tespiti, gerçek AST/tip kontrolü ve kanıt çıkarma' },
  A2: { name: 'Kök Neden Araştırma', role: 'Yanlış pozitif eleme, neden-sonuç zinciri ve güven skoru' },
  A3: { name: 'Çözüm Geliştirme', role: 'Orijinal amacı koruyan en küçük güvenli yama' },
  A4: { name: 'Test Tasarım', role: 'Yeniden üretim, sınır, güvenlik ve regresyon testleri' },
  A5: { name: 'Güvenli Çalıştırma', role: 'İzole sunucu ortamında gerçek test çalıştırma' },
  A6: { name: 'Bağımsız Denetçi', role: 'Düzeltmeyi test ve bulgularla karşılaştırıp onay/ret verir' },
  A7: { name: 'Sonuç Sentez', role: 'Bulguları, çelişkileri ve nihai güven düzeyini birleştirir' },
};

// --- Sözle / Doğal Dille Kod İnşa Sözleşmeleri ---
export const BuilderTargetLanguageSchema = z.enum([
  'auto',
  'HTML',
  'JavaScript',
  'TypeScript',
  'Python',
  'SQL',
]);
export type BuilderTargetLanguage = z.infer<typeof BuilderTargetLanguageSchema>;

export const BuildRequestSchema = z.object({
  prompt: z.string().min(3, 'Lütfen inşa etmek istediğiniz şeyi birkaç kelimeyle anlatın.').max(6000),
  targetLanguage: BuilderTargetLanguageSchema.optional().default('auto'),
  engineMode: AnalysisEngineModeSchema.optional().default('local'),
  existingCode: z.string().max(60_000).optional(),
  existingLanguage: z.string().max(40).optional(),
  verifyWithPipeline: z.boolean().optional().default(true),
  storeData: z.boolean().optional().default(false),
});
export type BuildRequest = z.infer<typeof BuildRequestSchema>;

export const BuildPlanSchema = z.object({
  archetype: z.string(),
  title: z.string(),
  detectedLanguage: z.enum(['HTML', 'JavaScript', 'TypeScript', 'Python', 'SQL']),
  isModification: z.boolean().default(false),
  extractedFeatures: z.array(z.string()).default([]),
  extractedEntities: z.array(z.string()).default([]),
  extractedNumbers: z.array(z.string()).default([]),
  steps: z.array(z.string()).default([]),
  summary: z.string(),
  architecture: z.string().optional(),
  edgeCases: z.array(z.string()).optional(),
  verificationChecklist: z.array(z.string()).optional(),
});
export type BuildPlan = z.infer<typeof BuildPlanSchema>;

export const ArchitectPlanOutputSchema = z.object({
  title: z.string().min(1),
  language: z.enum(['HTML', 'JavaScript', 'TypeScript', 'Python', 'SQL']),
  filename: z.string().min(1),
  summary: z.string().min(1),
  architecture: z.string().min(1),
  features: z.array(z.string()).default([]),
  edgeCases: z.array(z.string()).default([]),
  steps: z.array(z.string()).default([]),
  verificationChecklist: z.array(z.string()).default([]),
  usageHint: z.string().default(''),
});
export type ArchitectPlanOutput = z.infer<typeof ArchitectPlanOutputSchema>;

export const BuilderModelOutputSchema = z.object({
  code: z.string().min(1),
  language: z.enum(['HTML', 'JavaScript', 'TypeScript', 'Python', 'SQL']),
  filename: z.string(),
  summary: z.string(),
  featuresImplemented: z.array(z.string()).default([]),
  steps: z.array(z.string()).default([]),
  usageHint: z.string().default(''),
});

export interface BrainPredictionCandidate {
  archetype: string;
  language: 'HTML' | 'JavaScript' | 'TypeScript' | 'Python' | 'SQL';
  probability: number;
}

export interface BrainRecalledEpisode {
  id: string;
  prompt: string;
  title: string;
  archetype: string;
  language: 'HTML' | 'JavaScript' | 'TypeScript' | 'Python' | 'SQL';
  score: number;
  cosineScore: number;
  bm25Score: number;
  userRating: number;
  source: 'seed' | 'build' | 'taught' | 'evolved';
  hasCustomCode: boolean;
  reuseCount: number;
}

export interface BrainInsight {
  generation: number;
  predictedArchetype: string;
  predictedLanguage: 'HTML' | 'JavaScript' | 'TypeScript' | 'Python' | 'SQL';
  confidence: number;
  usedBrainOverride: boolean;
  usedMemoryCode: boolean;
  appliedFixRules: string[];
  appliedPreferences: string[];
  topCandidates: BrainPredictionCandidate[];
  nearestEpisode: BrainRecalledEpisode | null;
  episodeIdSaved: string | null;
}

export interface BuildResult {
  buildId: string;
  createdAt: string;
  durationMs: number;
  engineUsed: 'local' | 'hybrid';
  fallbackNotice: string | null;
  filename: string;
  language: 'HTML' | 'JavaScript' | 'TypeScript' | 'Python' | 'SQL';
  code: string;
  previewable: boolean;
  plan: BuildPlan;
  usageHint: string;
  limitations: string[];
  verificationReport: FullAnalysisReport | null;
  brainInsight?: BrainInsight | null;
}

// --- API'siz Öz-Evrimleşen Yerel Zeka (Self-Learning Brain) Sözleşmeleri ---
export const BrainLanguageSchema = z.enum(['HTML', 'JavaScript', 'TypeScript', 'Python', 'SQL']);

export const BrainFeedbackRequestSchema = z.object({
  episodeId: z.string().max(80).optional(),
  prompt: z.string().min(2).max(4000),
  rating: z.enum(['up', 'down']),
  archetype: z.string().min(1).max(60),
  language: BrainLanguageSchema,
  correctedArchetype: z.string().min(1).max(60).optional(),
  correctedLanguage: BrainLanguageSchema.optional(),
  note: z.string().max(500).optional(),
  code: z.string().max(60_000).optional(),
  features: z.array(z.string().max(80)).max(20).optional(),
});
export type BrainFeedbackRequest = z.infer<typeof BrainFeedbackRequestSchema>;

export const BrainTeachRequestSchema = z.object({
  prompt: z.string().min(3, 'Öğretilecek istek en az 3 karakter olmalıdır.').max(4000),
  title: z.string().min(2).max(120).optional(),
  archetype: z.string().min(2).max(60).default('custom-taught'),
  language: BrainLanguageSchema.default('HTML'),
  code: z.string().max(60_000).optional(),
  features: z.array(z.string().max(80)).max(20).optional(),
  fixRule: z
    .object({
      ruleId: z.string().min(2).max(80),
      beforePattern: z.string().min(2).max(400),
      afterPattern: z.string().max(400),
      description: z.string().min(2).max(240),
    })
    .optional(),
});
export type BrainTeachRequest = z.infer<typeof BrainTeachRequestSchema>;

export const BrainEvolveRequestSchema = z.object({
  epochs: z.number().int().min(1).max(30).optional().default(8),
  mutationsPerCycle: z.number().int().min(4).max(40).optional().default(16),
});
export type BrainEvolveRequest = z.infer<typeof BrainEvolveRequestSchema>;

export const BrainQueryRequestSchema = z.object({
  prompt: z.string().min(2).max(4000),
  topK: z.number().int().min(1).max(10).optional().default(5),
});
export type BrainQueryRequest = z.infer<typeof BrainQueryRequestSchema>;

export const BrainSnapshotImportSchema = z.object({
  version: z.number().int().min(1).max(10),
  generation: z.number().int().min(0).max(100_000),
  episodes: z
    .array(
      z.object({
        id: z.string().min(1).max(80),
        prompt: z.string().min(1).max(4000),
        title: z.string().min(1).max(120),
        archetype: z.string().min(1).max(60),
        language: BrainLanguageSchema,
        code: z.string().max(60_000).optional().default(''),
        features: z.array(z.string().max(80)).max(20).optional().default([]),
        userRating: z.number().int().min(-10).max(100).optional().default(0),
        verdict: z.string().max(40).optional().default('verified_clean'),
        source: z.enum(['seed', 'build', 'taught', 'evolved']).optional().default('taught'),
      })
    )
    .max(500),
  fixRules: z
    .array(
      z.object({
        language: BrainLanguageSchema,
        ruleId: z.string().min(1).max(80),
        beforePattern: z.string().min(1).max(400),
        afterPattern: z.string().max(400),
        description: z.string().max(240),
        successCount: z.number().int().min(0).max(10_000).optional().default(1),
        failCount: z.number().int().min(0).max(10_000).optional().default(0),
      })
    )
    .max(200)
    .optional()
    .default([]),
});

export interface BrainEvolutionRunRecord {
  id: number;
  generation: number;
  createdAt: string;
  epochs: number;
  samplesTrained: number;
  mutationsTested: number;
  trainLossBefore: number;
  trainLossAfter: number;
  valAccuracyBefore: number;
  valAccuracyAfter: number;
  a1CleanCount: number;
  a1TotalCount: number;
  promoted: boolean;
  notes: string;
}

export interface BrainFixRuleRecord {
  id: string;
  language: 'HTML' | 'JavaScript' | 'TypeScript' | 'Python' | 'SQL';
  ruleId: string;
  beforePattern: string;
  afterPattern: string;
  description: string;
  successCount: number;
  failCount: number;
  confidence: number;
  updatedAt: string;
}

export interface BrainPreferenceRecord {
  key: string;
  value: string;
  score: number;
  evidenceCount: number;
  updatedAt: string;
}

export interface BrainStatusSnapshot {
  apiDependency: 'none';
  engineName: string;
  generation: number;
  featureDim: number;
  classCount: number;
  totalSamplesTrained: number;
  totalEpisodes: number;
  taughtEpisodes: number;
  learnedFixRules: number;
  positiveFeedbackCount: number;
  negativeFeedbackCount: number;
  trainLoss: number;
  valLoss: number;
  valAccuracy: number;
  a1BenchmarkPassRate: number;
  lastEvolvedAt: string | null;
  topClasses: Array<{ archetype: string; language: string; sampleCount: number; avgWeightNorm: number }>;
  evolutionRuns: BrainEvolutionRunRecord[];
  recentEpisodes: BrainRecalledEpisode[];
  fixRules: BrainFixRuleRecord[];
  preferences: BrainPreferenceRecord[];
}

// --- Sıfırdan Decoder-Only GPT Transformer Motoru (/api/transformer/*) ---
export const TransformerCorpusSchema = z.object({
  lines: z.array(z.string().min(2).max(600)).min(1, 'En az bir eğitim cümlesi gereklidir.').max(400),
  targetMerges: z.number().int().min(8).max(256).optional().default(64),
});

export const TransformerSplitsSchema = z.object({
  train: z.array(z.string().min(2).max(600)).min(1, 'En az bir eğitim (train) cümlesi gereklidir.').max(400),
  val: z.array(z.string().min(2).max(600)).max(120).optional(),
  test: z.array(z.string().min(2).max(600)).max(120).optional(),
  targetMerges: z.number().int().min(8).max(256).optional().default(64),
});

export const TransformerPresetIdSchema = z.enum([
  'compact-128',
  'frontier-256',
  'deep-256x12',
  'mega-256x20',
  'custom',
]);

export const TransformerArchitectureSchema = z.object({
  presetId: TransformerPresetIdSchema.optional(),
  dModel: z.number().int().min(24).max(512).optional(),
  nHeads: z.number().int().min(2).max(16).optional(),
  nKvHeads: z.number().int().min(1).max(16).optional(),
  nLayers: z.number().int().min(2).max(24).optional(),
  dFF: z.number().int().min(48).max(2048).optional(),
  maxSeqLen: z.number().int().min(32).max(512).optional(),
});

export const TransformerResetSchema = z.object({
  presetId: TransformerPresetIdSchema.optional(),
});

export const TransformerTrainSchema = z.object({
  steps: z.number().int().min(1).max(80).optional().default(12),
  lr: z.number().min(1e-4).max(0.25).optional().default(0.004),
  optimizer: z.enum(['sgd', 'adam', 'adamw']).optional().default('adamw'),
  weightDecay: z.number().min(0).max(0.2).optional().default(0.01),
  batchSize: z.number().int().min(1).max(32).optional(),
  accumSteps: z.number().int().min(1).max(8).optional().default(1),
  bucketBatching: z.boolean().optional().default(true),
  gradientCheckpointing: z.boolean().optional().default(false),
  warmupSteps: z.number().int().min(0).max(20).optional(),
  cosineSchedule: z.boolean().optional().default(true),
});

export const TransformerDistributedTrainSchema = z.object({
  steps: z.number().int().min(1).max(60).optional().default(10),
  lr: z.number().min(1e-4).max(0.25).optional().default(0.004),
  optimizer: z.enum(['sgd', 'adam', 'adamw']).optional().default('adamw'),
  weightDecay: z.number().min(0).max(0.2).optional().default(0.01),
  numWorkers: z.number().int().min(1).max(8).optional(),
  microBatchSize: z.number().int().min(1).max(16).optional().default(2),
  accumSteps: z.number().int().min(1).max(6).optional().default(1),
  bucketBatching: z.boolean().optional().default(true),
  gradientCheckpointing: z.boolean().optional().default(false),
  warmupSteps: z.number().int().min(0).max(20).optional(),
  cosineSchedule: z.boolean().optional().default(true),
});

export const TransformerBenchmarkSchema = z.object({
  includeLargeScale: z.boolean().optional().default(false),
});

export const TransformerInspectSchema = z.object({
  text: z.string().min(1, 'İncelenecek metin boş olamaz.').max(600).default("Türkiye'nin başkenti Ankara'dır."),
  probeLr: z.number().min(1e-4).max(0.2).optional().default(0.004),
});

export const TransformerGenerateSchema = z.object({
  prompt: z.string().min(1, 'Başlangıç metni boş olamaz.').max(400),
  maxNewTokens: z.number().int().min(1).max(64).optional().default(14),
  temperature: z.number().min(0.05).max(2.0).optional().default(0.6),
  topK: z.number().int().min(1).max(40).optional().default(5),
  useKvCache: z.boolean().optional().default(true),
});

export const TransformerSftSchema = z.object({
  prompt: z.string().min(1).max(240).optional(),
  response: z.string().min(1).max(240).optional(),
  steps: z.number().int().min(1).max(40).optional().default(8),
  lr: z.number().min(1e-4).max(0.15).optional().default(0.003),
});

export const TransformerDpoSchema = z.object({
  prompt: z.string().min(1, 'Soru/istem boş olamaz.').max(240),
  chosen: z.string().min(1, 'Tercih edilen yanıt boş olamaz.').max(240),
  rejected: z.string().min(1, 'Reddedilen yanıt boş olamaz.').max(240),
  beta: z.number().min(0.05).max(2.0).optional().default(0.4),
  lr: z.number().min(1e-4).max(0.1).optional().default(0.01),
});

export const TransformerVerifyGradSchema = z.object({
  epsilon: z.number().min(1e-7).max(1e-3).optional().default(1e-5),
});

export const TransformerFlashVerifySchema = z.object({
  seqLen: z.number().int().min(16).max(11520).optional().default(11520),
});

export const TransformerMoePresetIdSchema = z.enum(['moe-64m', 'moe-205m-45x']);

export const TransformerMoeInitSchema = z.object({
  presetId: TransformerMoePresetIdSchema.optional().default('moe-205m-45x'),
});

export const TransformerMoeTrainSchema = z.object({
  presetId: TransformerMoePresetIdSchema.optional(),
  steps: z.number().int().min(1).max(12).optional().default(4),
  lr: z.number().min(1e-4).max(0.05).optional().default(0.002),
  useMuon: z.boolean().optional().default(true),
  usePackedShards: z.boolean().optional().default(true),
});

export const TransformerRingZero2Schema = z.object({
  steps: z.number().int().min(1).max(16).optional().default(4),
  lr: z.number().min(1e-4).max(0.1).optional().default(0.002),
  numWorkers: z.number().int().min(2).max(4).optional().default(2),
  microBatchSize: z.number().int().min(1).max(8).optional().default(2),
  gradientCheckpointing: z.boolean().optional().default(false),
});

export const TransformerClusterPlanSchema = z.object({
  numGpus: z.number().int().min(1).max(4096).optional().default(64),
  gpuVramGb: z.number().int().min(16).max(192).optional().default(80),
  tp: z.number().int().min(1).max(8).optional().default(4),
  pp: z.number().int().min(1).max(16).optional().default(2),
  zeroStage: z.union([z.literal(1), z.literal(2), z.literal(3)]).optional().default(2),
  microBatchesPerStep: z.number().int().min(1).max(128).optional().default(16),
  targetParamsBillion: z.number().min(0.05).max(500).optional().default(7),
  targetTokensBillion: z.number().min(1).max(15000).optional().default(100),
});

export const TransformerRewardTrainSchema = z.object({
  steps: z.number().int().min(1).max(30).optional().default(12),
  lr: z.number().min(1e-3).max(0.5).optional().default(0.08),
});

export const TransformerGrpoSchema = z.object({
  prompt: z.string().min(1, 'GRPO istemi boş olamaz.').max(240).optional().default("Türkiye'nin başkenti"),
  expectedHint: z.string().max(120).optional(),
  groupSize: z.number().int().min(4).max(8).optional().default(4),
  maxNewTokens: z.number().int().min(4).max(16).optional().default(8),
  betaKl: z.number().min(0.01).max(1.0).optional().default(0.08),
  clipEps: z.number().min(0.05).max(0.5).optional().default(0.2),
  lr: z.number().min(1e-4).max(0.05).optional().default(0.004),
});

export const TransformerCurateCorpusSchema = z.object({
  applyToActiveModel: z.boolean().optional().default(false),
  targetMerges: z.number().int().min(16).max(256).optional().default(96),
  jaccardThreshold: z.number().min(0.3).max(0.99).optional().default(0.72),
});

export const TransformerTeachLiveSchema = z.object({
  text: z.string().min(1, 'Öğretilecek metin boş olamaz.').max(800),
  response: z.string().max(800).optional(),
  steps: z.number().int().min(1).max(32).optional().default(8),
  lr: z.number().min(1e-4).max(0.05).optional().default(0.005),
});

export const BrainTeachOpenSchema = z.object({
  input: z.string().min(1, 'Kavram girdisi boş olamaz.').max(400),
  answer: z.string().min(1, 'Kavram yanıtı boş olamaz.').max(1200),
  category: z.string().max(60).optional(),
  steps: z.number().int().min(2).max(24).optional().default(8),
  syncTransformer: z.boolean().optional().default(false),
});

export const BrainLearnTextSchema = z.object({
  text: z.string().min(3, 'Öğretilecek metin en az 3 karakter olmalıdır.').max(4000),
  category: z.string().max(60).optional(),
  steps: z.number().int().min(2).max(16).optional().default(6),
  syncTransformer: z.boolean().optional().default(false),
});

export const BrainAskOpenSchema = z.object({
  query: z.string().min(1, 'Soru veya kavram boş olamaz.').max(400),
  includeGpt: z.boolean().optional().default(false),
});

export const FrontierLoraSchema = z.object({
  dim: z.number().int().min(8).max(48).optional(),
  rank: z.number().int().min(1).max(24).optional(),
  alpha: z.number().min(1).max(64).optional(),
  steps: z.number().int().min(5).max(120).optional(),
  lr: z.number().min(1e-4).max(0.2).optional(),
  quantizeNf4: z.boolean().optional(),
});

export const FrontierDistillSchema = z.object({
  temperature: z.number().min(1).max(8).optional(),
  alpha: z.number().min(0.1).max(0.95).optional(),
  steps: z.number().int().min(10).max(100).optional(),
});

export const FrontierDataPipelineSchema = z.object({
  lines: z.array(z.string().max(600)).max(200).optional(),
  maxSeqLen: z.number().int().min(16).max(256).optional(),
  jaccardThreshold: z.number().min(0.4).max(0.98).optional(),
});

export const FrontierStepsSchema = z.object({
  steps: z.number().int().min(4).max(80).optional(),
  beta: z.number().min(0.05).max(1).optional(),
  temperature: z.number().min(0.08).max(1).optional(),
});

export const FrontierPpoSchema = z.object({
  steps: z.number().int().min(5).max(60).optional(),
  clipEps: z.number().min(0.05).max(0.4).optional(),
  betaKl: z.number().min(0.01).max(1).optional(),
});

export const FrontierSelfConsistencySchema = z.object({
  prompt: z.string().min(1).max(240).optional(),
  samples: z.number().int().min(3).max(11).optional(),
});

export const FrontierTreeSearchSchema = z.object({
  target: z.number().int().min(5).max(99).optional(),
  iterations: z.number().int().min(12).max(180).optional(),
  exploration: z.number().min(0.2).max(3).optional(),
});

export const FrontierEwcSchema = z.object({
  lambdaEwc: z.number().min(0.5).max(80).optional(),
  replayRatio: z.number().min(0).max(1).optional(),
});

export const FrontierActiveLearningSchema = z.object({
  topK: z.number().int().min(2).max(8).optional(),
});

export const FrontierConsolidationSchema = z.object({
  minConfidence: z.number().min(0.1).max(0.95).optional(),
  applyPrune: z.boolean().optional(),
});

export const FrontierRerankSchema = z.object({
  query: z.string().min(1).max(240).optional(),
  candidates: z.array(z.string().max(400)).max(20).optional(),
});

export const FrontierHallucinationSchema = z.object({
  text: z.string().min(1).max(1200).optional(),
});

export const NextGenChatSchema = z.object({
  message: z.string().min(1, 'Mesaj boş olamaz.').max(2000),
  sessionId: z.string().min(1).max(64).optional().default('default'),
});

export const NextGenFeedbackSchema = z.object({
  turnId: z.string().min(1).max(120),
  verdict: z.enum(['positive', 'negative']),
  correction: z.string().max(800).optional(),
  sessionId: z.string().min(1).max(64).optional().default('default'),
});

// --- Autonomous Real Learning Center (/api/learning-center/*) ---
export const LearningCenterConfigPatchSchema = z.object({
  schedulerEnabled: z.boolean().optional(),
  targetPerHour: z.number().int().min(5).max(120).optional(),
  language: z.enum(['en', 'tr', 'both']).optional(),
  allowLiveWeb: z.boolean().optional(),
  autoExpandTopics: z.boolean().optional(),
});

export const LearningCenterCycleSchema = z.object({
  count: z.number().int().min(1).max(20).optional().default(5),
  respectQuota: z.boolean().optional().default(false),
  allowLiveWeb: z.boolean().optional(),
});

export const LearningCenterTopicSchema = z.object({
  topic: z.string().min(2, 'Topic must be at least 2 characters.').max(100),
  domain: z.string().max(48).optional().default('User Topic'),
  priority: z.number().min(1).max(20).optional().default(12),
});

export const LearningCenterUrlSchema = z.object({
  url: z.string().url('Enter a valid HTTPS URL.').max(500),
  domain: z.string().max(48).optional(),
});

export const LearningCenterBridgeSchema = z.object({
  from: z.string().min(1).max(80),
  to: z.string().min(1).max(80),
});

export const LearningCenterReasonSchema = z.object({
  query: z.string().min(2, 'Enter a premise or question.').max(600),
});

export const LearningCenterCommunicateSchema = z.object({
  prompt: z.string().min(2, 'Enter a topic or question.').max(600),
  register: z.enum(['concise', 'explanatory', 'socratic', 'analytical']).optional().default('explanatory'),
});

// --- Unified Mind Hub (/api/unified/*) ---
export const UnifiedThinkSchema = z.object({
  message: z.string().min(1, 'Mesaj boş olamaz.').max(2400),
  sessionId: z.string().min(1).max(64).optional().default('default'),
});

export const UnifiedFeedbackSchema = z.object({
  turnId: z.string().min(1).max(120),
  verdict: z.enum(['positive', 'negative']),
  predictedConfidence: z.number().min(0).max(1).optional(),
  correction: z.string().max(800).optional(),
  sessionId: z.string().min(1).max(64).optional().default('default'),
});

export type BuildStreamEvent =
  | {
      type: 'build_started';
      buildId: string;
      engineUsed: 'local' | 'hybrid';
      modelName?: string;
      createdAt: string;
    }
  | {
      type: 'build_stage';
      stage: 'intent' | 'design' | 'coding' | 'verify' | 'complete';
      label: string;
      detail: string;
    }
  | {
      type: 'agent_thought';
      agentLabel: string;
      phase: 'architect' | 'coder' | 'repair';
      text: string;
    }
  | {
      type: 'plan_ready';
      plan: BuildPlan;
      language: BuildResult['language'];
      filename: string;
      previewable: boolean;
    }
  | {
      type: 'code_chunk';
      chunk: string;
      totalChars: number;
      progress: number;
    }
  | {
      type: 'code_ready';
      code: string;
      language: BuildResult['language'];
      filename: string;
      previewable: boolean;
    }
  | {
      type: 'code_repaired';
      code: string;
      language: BuildResult['language'];
      filename: string;
      reason: string;
      previewable: boolean;
    }
  | {
      type: 'agent_status';
      agentId: AgentId;
      attempt: number;
      status: AgentStatus;
      summary: string;
      durationMs?: number;
    }
  | {
      type: 'build_complete';
      result: BuildResult;
    }
  | {
      type: 'build_error';
      message: string;
    };

// --- İzole Geliştirici Kabuğu ve Çalışma Alanı Sözleşmeleri ---
export const WorkspaceFileSchema = z.object({
  path: z.string().min(1).max(200),
  content: z.string().max(262_144),
  language: z.string().max(40),
  updatedAt: z.string(),
});
export type WorkspaceFile = z.infer<typeof WorkspaceFileSchema>;

export const TerminalSessionSyncSchema = z.object({
  sessionId: z.string().min(4).max(80).optional(),
  activeEditorCode: z.string().max(262_144).optional(),
  activeEditorLanguage: z.string().max(40).optional(),
  restoreFiles: z.array(WorkspaceFileSchema).max(150).optional(),
  restoreFromCloud: z.boolean().optional(),
});

export const TerminalExecRequestSchema = z.object({
  sessionId: z.string().min(4).max(80),
  command: z.string().min(1, 'Komut boş olamaz.').max(12_000, 'Komut çok uzun.'),
  activeEditorCode: z.string().max(262_144).optional(),
  activeEditorLanguage: z.string().max(40).optional(),
});
export type TerminalExecRequest = z.infer<typeof TerminalExecRequestSchema>;

export const TerminalWriteFileSchema = z.object({
  sessionId: z.string().min(4).max(80),
  path: z.string().min(1).max(200),
  content: z.string().max(262_144),
});

export const TerminalUploadFileSchema = z.object({
  relativePath: z.string().min(1).max(200),
  content: z.string().max(262_144),
});
export type TerminalUploadFileInput = z.infer<typeof TerminalUploadFileSchema>;

export const TerminalUploadRequestSchema = z.object({
  sessionId: z.string().min(4).max(80).optional(),
  files: z.array(TerminalUploadFileSchema).min(1, 'En az bir dosya seçilmelidir.').max(25, 'Tek seferde en fazla 25 dosya yüklenebilir.'),
});
export type TerminalUploadRequest = z.infer<typeof TerminalUploadRequestSchema>;

export interface TerminalUploadResponse {
  sessionId: string;
  uploadedCount: number;
  totalBytes: number;
  durationMs: number;
  uploadedPaths: string[];
  rejected: Array<{ path: string; reason: string }>;
  files: WorkspaceFile[];
}

export interface TerminalExecResponse {
  sessionId: string;
  cwd: string;
  exitCode: number;
  stdout: string;
  stderr: string;
  outputKind: 'text' | 'files' | 'analysis' | 'test' | 'fix' | 'build' | 'ast';
  durationMs: number;
  clearScreen?: boolean;
  files: WorkspaceFile[];
  analysisReport?: FullAnalysisReport | null;
  buildResult?: BuildResult | null;
  editorLoad?: {
    path: string;
    code: string;
    language: string;
    targetTab: 'analyze' | 'builder';
  } | null;
  previewHtml?: {
    path: string;
    html: string;
  } | null;
}

export interface CloudExistingFileRecord {
  docId: string;
  content: string;
  language: string;
}

export interface CloudDesiredFileRecord {
  docId: string;
  path: string;
  content: string;
  language: string;
}

export interface CloudFileSyncPlan {
  creates: CloudDesiredFileRecord[];
  updates: CloudDesiredFileRecord[];
  deleteDocIds: string[];
}

/**
 * Yerel çalışma alanı dosyaları ile Firestore'daki mevcut belgeleri karşılaştırıp
 * oluşturulacak, güncellenecek ve silinecek belgeleri deterministik biçimde planlar.
 */
export function planCloudFileSync(
  existing: CloudExistingFileRecord[],
  desired: CloudDesiredFileRecord[]
): CloudFileSyncPlan {
  const existingById = new Map<string, CloudExistingFileRecord>();
  for (const item of existing) {
    existingById.set(item.docId, item);
  }

  const desiredIds = new Set<string>();
  const creates: CloudDesiredFileRecord[] = [];
  const updates: CloudDesiredFileRecord[] = [];

  for (const item of desired) {
    if (desiredIds.has(item.docId)) continue;
    desiredIds.add(item.docId);
    const prev = existingById.get(item.docId);
    if (!prev) {
      creates.push(item);
    } else if (prev.content !== item.content || prev.language !== item.language) {
      updates.push(item);
    }
  }

  const deleteDocIds: string[] = [];
  for (const item of existing) {
    if (!desiredIds.has(item.docId)) {
      deleteDocIds.push(item.docId);
    }
  }

  return { creates, updates, deleteDocIds };
}
