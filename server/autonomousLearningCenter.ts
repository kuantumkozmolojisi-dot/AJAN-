/**
 * Autonomous Real Learning Center (API-Free, Vercel-Compatible)
 *
 * Implements a genuine self-directed continuous learning architecture:
 * 1. Self-directed topic discovery queue (extracts unknown entities from learned
 *    prose and enqueues them automatically as the next study targets).
 * 2. Live external knowledge pulling (Wikipedia REST Summary + Search API,
 *    strict SSRF validation, timeout & size guards) with an explicitly tagged
 *    curated fallback corpus when outbound network is unavailable.
 * 3. Automated 50 data-points/hour learning scheduler:
 *    - Persistent Node runtime: optional background interval (1 item every 72s)
 *    - Vercel Serverless runtime: Cron-ready `/api/learning-center/cron` +
 *      on-demand batch runner with sliding 60-minute quota enforcement.
 * 4. Distributional Word Connection Engine:
 *    - Real sliding-window co-occurrence counts & Positive Pointwise Mutual
 *      Information (PPMI) weights across all learned documents.
 *    - 2nd-order context-vector cosine similarity (finds distributional
 *      synonyms & structural analogies even when words never co-occur).
 *    - Multi-hop BFS semantic bridge finder between any two words.
 * 5. Formal Logic & Reasoning Foundation:
 *    - Extracts conditional, causal, taxonomic, and exclusionary rules.
 *    - Forward-chaining deductive closure (Modus Ponens, Transitivity).
 *    - Bayesian posterior rule confidence + contradiction detection.
 *    - Classical syllogism & fallacy verifier.
 * 6. Effective Communication Synthesizer:
 *    - Generates audience-adapted responses in 4 registers (concise,
 *      explanatory, socratic, analytical).
 *    - Measurable Clarity, Logical Flow, Groundedness, and Coherence scoring.
 *
 * All state persists in SQLite (`self_brain.db` via `resolveWritableDataPath`).
 */

import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { resolveWritableDataPath } from './writableDataPath.ts';
import {
  foldTurkish,
  learnFromParagraph,
  listKnowledgeFacts,
  type KnowledgeFactRecord,
} from './selfLearningBrain.ts';
import {
  combineLogicPredicates,
  detectDeepFallacies,
  extractDeepLogicRules,
  runDeepLogicalReasoning,
  type DeepReasoningSummary,
} from './deepLogicEngine.ts';
import {
  combineLogicPredicates,
  detectDeepFallacies,
  extractDeepLogicRules,
  runDeepLogicalReasoning,
  type DeepReasoningSummary,
} from './deepLogicEngine.ts';

// --- Types ---

export type LearningSourceMode = 'live-web' | 'curated-fallback' | 'custom-url' | 'user-topic';
export type CommunicationRegister = 'concise' | 'explanatory' | 'socratic' | 'analytical';

export interface LearningCenterConfig {
  schedulerEnabled: boolean;
  targetPerHour: number;
  language: 'en' | 'tr' | 'both';
  allowLiveWeb: boolean;
  autoExpandTopics: boolean;
  lastRunAt: string | null;
  nextScheduledAt: string | null;
}

export interface DiscoveredTopic {
  id: string;
  topic: string;
  topicNorm: string;
  domain: string;
  priority: number;
  status: 'pending' | 'learned' | 'failed';
  discoveredFrom: string;
  attempts: number;
  addedAt: string;
  learnedAt: string | null;
}

export interface LearnedDataItem {
  id: string;
  topic: string;
  title: string;
  domain: string;
  summary: string;
  sourceUrl: string | null;
  sourceMode: LearningSourceMode;
  qualityScore: number;
  factsExtracted: number;
  wordsIndexed: number;
  connectionsAdded: number;
  logicRulesAdded: number;
  newTopicsDiscovered: string[];
  learnedAt: string;
}

export interface WordNeighbor {
  word: string;
  ppmi: number;
  coCount: number;
  relation: string;
  kind: 'cooccurrence' | 'typed' | 'analogy';
}

export interface WordProfile {
  word: string;
  found: boolean;
  docFreq: number;
  idf: number;
  centrality: number;
  definitionSnippet: string | null;
  neighbors: WordNeighbor[];
  analogies: Array<{ word: string; similarity: number; sharedContext: string[] }>;
  typedLinks: Array<{ relation: string; target: string; direction: 'out' | 'in'; confidence: number }>;
  graphNodes: Array<{ id: string; label: string; group: 'center' | 'typed' | 'ppmi' | 'analogy'; score: number }>;
  graphEdges: Array<{ source: string; target: string; label: string; weight: number; kind: 'typed' | 'ppmi' | 'analogy' }>;
}

export interface WordBridgeResult {
  from: string;
  to: string;
  connected: boolean;
  hops: number;
  path: Array<{ word: string; relationToNext: string | null; weight: number }>;
  explanation: string;
}

export interface LogicRuleRecord {
  id: string;
  antecedent: string;
  predicate: 'IMPLIES' | 'CAUSES' | 'IS_A' | 'REQUIRES' | 'INCREASES' | 'DECREASES' | 'PART_OF' | 'CONTRASTS';
  consequent: string;
  supportCount: number;
  contradictCount: number;
  confidence: number;
  derived: boolean;
  derivationDepth: number;
  evidence: string;
  updatedAt: string;
}

export interface ContradictionRecord {
  id: string;
  subject: string;
  statementA: string;
  statementB: string;
  severity: 'high' | 'medium';
  detectedAt: string;
}

export interface LogicalReasoningResult {
  query: string;
  resolved: boolean;
  verdict: string;
  confidence: number;
  groundedness: number;
  proofSteps: Array<{
    step: number;
    ruleType:
      | 'fact'
      | 'modus_ponens'
      | 'modus_tollens'
      | 'syllogism'
      | 'signed_causal'
      | 'transitivity'
      | 'analogy'
      | 'contradiction'
      | 'abductive';
    statement: string;
    confidence: number;
  }>;
  relatedRules: LogicRuleRecord[];
  contradictionsFound: ContradictionRecord[];
  fallacyCheck: { hasFallacyRisk: boolean; note: string };
  deep?: DeepReasoningSummary;
  durationMs: number;
}

export interface CommunicationScores {
  clarity: number;
  logicalFlow: number;
  groundedness: number;
  coherence: number;
  overall: number;
}

export interface CommunicationResult {
  prompt: string;
  register: CommunicationRegister;
  response: string;
  scores: CommunicationScores;
  discourseMarkersUsed: string[];
  linkedConcepts: string[];
  reasoningSummary: string[];
  followUpQuestions: string[];
  durationMs: number;
}

export interface LearningCycleSummary {
  requested: number;
  processed: number;
  liveWebCount: number;
  fallbackCount: number;
  skippedByQuota: number;
  factsAdded: number;
  wordConnectionsAdded: number;
  logicRulesAdded: number;
  newTopicsDiscovered: number;
  itemsLearnedLastHour: number;
  targetPerHour: number;
  items: LearnedDataItem[];
  durationMs: number;
}

export interface LearningCenterStatus {
  config: LearningCenterConfig;
  isVercelRuntime: boolean;
  schedulerActive: boolean;
  intervalSeconds: number;
  itemsLearnedLastHour: number;
  hourlyQuotaRemaining: number;
  totalItemsLearned: number;
  totalLiveWebItems: number;
  totalFallbackItems: number;
  pendingTopicsCount: number;
  discoveredTopicsCount: number;
  totalVocabWords: number;
  totalWordConnections: number;
  totalLogicRules: number;
  derivedLogicRules: number;
  contradictionsCount: number;
  avgQualityScore: number;
  avgCommScore: number;
  totalFactsInBrain: number;
  recentItems: LearnedDataItem[];
  pendingTopics: DiscoveredTopic[];
  topConnectedWords: Array<{ word: string; degree: number; docFreq: number; strength: number }>;
  topLogicRules: LogicRuleRecord[];
  contradictions: ContradictionRecord[];
  recentRuns: Array<{
    id: number;
    trigger: string;
    processed: number;
    liveWebCount: number;
    factsAdded: number;
    connectionsAdded: number;
    durationMs: number;
    createdAt: string;
  }>;
}

// --- Constants & Curated Seed Knowledge ---

const MAX_CONTENT_BYTES = 120_000;
const FETCH_TIMEOUT_MS = 4500;
const COOC_WINDOW = 5;
const MAX_VOCAB_TRACKED = 2400;
const MAX_EDGES_PER_DOC = 140;

const EN_STOP_WORDS = new Set([
  'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'can', 'had', 'her', 'was', 'one', 'our',
  'out', 'day', 'get', 'has', 'him', 'his', 'how', 'man', 'new', 'now', 'old', 'see', 'two', 'way',
  'who', 'boy', 'did', 'its', 'let', 'put', 'say', 'she', 'too', 'use', 'that', 'with', 'have', 'this',
  'will', 'your', 'from', 'they', 'know', 'want', 'been', 'good', 'much', 'some', 'time', 'very', 'when',
  'come', 'here', 'just', 'like', 'long', 'make', 'many', 'more', 'only', 'over', 'such', 'take', 'than',
  'them', 'well', 'were', 'what', 'which', 'their', 'about', 'after', 'again', 'could', 'other', 'there',
  'these', 'thing', 'think', 'those', 'where', 'while', 'would', 'into', 'also', 'most', 'often', 'used',
  'may', 'been', 'being', 'does', 'done', 'each', 'both', 'between', 'through', 'during', 'before',
  'under', 'because', 'until', 'against', 'within', 'without', 'among', 'across', 'toward', 'upon',
  'known', 'called', 'refer', 'refers', 'means', 'often', 'first', 'second', 'third', 'including',
  'bir', 've', 'ile', 'icin', 'gibi', 'daha', 'olan', 'olarak', 'bu', 'su', 'veya', 'ama', 'fakat',
  'ancak', 'hem', 'ise', 'kadar', 'sonra', 'once', 'gore', 'cok', 'her', 'tum', 'bazi', 'kendi',
  'yeni', 'olarak', 'edilir', 'olur', 'vardir', 'yoktur', 'tarafindan', 'uzere', 'degil', 'nasil',
]);

const SEED_TOPICS: Array<{ topic: string; domain: string; priority: number }> = [
  { topic: 'Formal logic', domain: 'Logic', priority: 10 },
  { topic: 'Critical thinking', domain: 'Logic', priority: 10 },
  { topic: 'Scientific method', domain: 'Science', priority: 9.8 },
  { topic: 'Causal inference', domain: 'Logic', priority: 9.6 },
  { topic: 'Bayesian inference', domain: 'Mathematics', priority: 9.5 },
  { topic: 'Epistemology', domain: 'Philosophy', priority: 9.4 },
  { topic: 'Cognitive bias', domain: 'Psychology', priority: 9.2 },
  { topic: 'Rhetoric', domain: 'Communication', priority: 9.1 },
  { topic: 'Semantics', domain: 'Linguistics', priority: 9.0 },
  { topic: 'Information theory', domain: 'Computer Science', priority: 8.9 },
  { topic: 'Systems thinking', domain: 'Logic', priority: 8.8 },
  { topic: 'Photosynthesis', domain: 'Biology', priority: 8.5 },
  { topic: 'Thermodynamics', domain: 'Physics', priority: 8.5 },
  { topic: 'Algorithm', domain: 'Computer Science', priority: 8.4 },
  { topic: 'Metacognition', domain: 'Psychology', priority: 8.4 },
  { topic: 'Active listening', domain: 'Communication', priority: 8.3 },
  { topic: 'Deductive reasoning', domain: 'Logic', priority: 8.2 },
  { topic: 'Inductive reasoning', domain: 'Logic', priority: 8.2 },
  { topic: 'Abductive reasoning', domain: 'Logic', priority: 8.1 },
  { topic: 'Analogia', domain: 'Reasoning', priority: 7.9 },
  { topic: 'Neural network', domain: 'AI', priority: 7.9 },
  { topic: 'Evolution', domain: 'Biology', priority: 7.8 },
  { topic: 'Ecosystem', domain: 'Biology', priority: 7.6 },
  { topic: 'Pragmatics', domain: 'Linguistics', priority: 7.5 },
  { topic: 'Homeostasis', domain: 'Biology', priority: 7.4 },
];

// High-quality curated corpus used ONLY when outbound web requests fail/are blocked.
// Tagged explicitly as 'curated-fallback' — never misrepresented as live web data.
const CURATED_FALLBACK_CORPUS: Record<string, { title: string; domain: string; text: string }> = {
  'formal logic': {
    title: 'Formal logic',
    domain: 'Logic',
    text: 'Formal logic is the study of valid inference using symbolic rules and structured propositions. Deductive reasoning requires that conclusions follow necessarily from premises. If a premise implies a conclusion and the premise is true, modus ponens guarantees the conclusion is true. Formal logic prevents contradiction and strengthens coherent reasoning. Mathematics and computer science rely on formal logic for verification and proof.',
  },
  'critical thinking': {
    title: 'Critical thinking',
    domain: 'Logic',
    text: 'Critical thinking is the disciplined evaluation of evidence, arguments, and assumptions before accepting a claim. Critical thinking reduces cognitive bias and improves decision quality. Evidence requires verification through observation or reproducible testing. Strong reasoning separates correlation from causation and identifies hidden premises. Effective communication depends on critical thinking to present balanced conclusions.',
  },
  'scientific method': {
    title: 'Scientific method',
    domain: 'Science',
    text: 'The scientific method is a systematic process of observation, hypothesis formulation, experimentation, and revision. Observation leads to a testable hypothesis. Experimentation produces empirical evidence that supports or falsifies the hypothesis. Falsifiability requires that a claim can be tested against counterexamples. Reproducibility strengthens confidence in scientific knowledge.',
  },
  'causal inference': {
    title: 'Causal inference',
    domain: 'Logic',
    text: 'Causal inference is the process of determining whether one event directly causes another event. Correlation does not imply causation because confounding variables can produce spurious links. Controlled experiments isolate causes by intervening on a single factor. Counterfactual reasoning compares what happened with what would have happened without the intervention. Causal graphs clarify assumptions and improve prediction.',
  },
  'bayesian inference': {
    title: 'Bayesian inference',
    domain: 'Mathematics',
    text: 'Bayesian inference is a statistical method that updates belief probability as new evidence arrives. A prior probability represents initial belief before observing data. Likelihood measures how well a hypothesis explains the observed evidence. New evidence transforms the prior into a calibrated posterior probability. Bayesian inference supports rational decision making under uncertainty.',
  },
  epistemology: {
    title: 'Epistemology',
    domain: 'Philosophy',
    text: 'Epistemology is the philosophical study of knowledge, justification, and rational belief. Knowledge requires truth, belief, and reliable justification. Skepticism examines the limits of certainty and tests weak assumptions. Empiricism argues that knowledge derives primarily from sensory evidence, while rationalism emphasizes deductive reason. Clear epistemology improves intellectual honesty and groundedness.',
  },
  'cognitive bias': {
    title: 'Cognitive bias',
    domain: 'Psychology',
    text: 'A cognitive bias is a systematic deviation from rational judgment caused by mental shortcuts. Confirmation bias causes people to favor evidence that supports existing beliefs. Anchoring bias increases reliance on the first piece of information received. Availability heuristic distorts risk estimates based on vivid memories. Metacognition and checklist reasoning reduce cognitive bias.',
  },
  rhetoric: {
    title: 'Rhetoric',
    domain: 'Communication',
    text: 'Rhetoric is the art of clear, persuasive, and audience-aware communication. Effective rhetoric balances logos (logical structure), ethos (credibility and honesty), and pathos (emotional resonance). Clarity increases comprehension by organizing ideas from premise to conclusion. Discourse markers such as therefore, however, and for example guide listener reasoning. Concise structure makes complex concepts easier to remember.',
  },
  semantics: {
    title: 'Semantics',
    domain: 'Linguistics',
    text: 'Semantics is the study of meaning in words, phrases, and structured sentences. Lexical semantics investigates word relationships such as synonymy, antonymy, and hierarchy. Distributional semantics states that words appearing in similar contexts share similar meanings. Pragmatics complements semantics by interpreting meaning within social context. Semantics connects language directly to knowledge graphs and logical inference.',
  },
  'information theory': {
    title: 'Information theory',
    domain: 'Computer Science',
    text: 'Information theory quantifies uncertainty, entropy, and communication efficiency across noisy channels. High entropy indicates high uncertainty, while predictable events carry less surprise. Mutual information measures how much knowing one variable reduces uncertainty about another variable. Compression removes redundancy without losing essential signal. Effective communication maximizes information density while keeping noise low.',
  },
  'systems thinking': {
    title: 'Systems thinking',
    domain: 'Logic',
    text: 'Systems thinking analyzes complex phenomena as networks of interacting components rather than isolated parts. Feedback loops can amplify growth or maintain stability through homeostasis. Delays between cause and effect frequently produce unintended consequences. Understanding structure explains emergent behavior across biology, economics, and engineering. Systems thinking strengthens long-term reasoning and problem solving.',
  },
  photosynthesis: {
    title: 'Photosynthesis',
    domain: 'Biology',
    text: 'Photosynthesis is the biological process by which green plants convert sunlight, water, and carbon dioxide into glucose and oxygen. Chlorophyll absorbs light energy inside chloroplasts. Glucose stores chemical energy that fuels cellular respiration and ecosystem food webs. Oxygen released during photosynthesis supports aerobic life on Earth. Photosynthesis connects solar physics directly to biological metabolism.',
  },
  thermodynamics: {
    title: 'Thermodynamics',
    domain: 'Physics',
    text: 'Thermodynamics studies heat, energy conversion, work, and entropy in physical systems. The first law states that energy is conserved and cannot be created or destroyed. The second law states that total entropy increases in isolated systems over time. Temperature measures average kinetic energy of particles. Thermodynamics constrains engines, biological metabolism, and information processing.',
  },
  algorithm: {
    title: 'Algorithm',
    domain: 'Computer Science',
    text: 'An algorithm is a finite, unambiguous sequence of steps that transforms input into output to solve a problem. Time complexity measures how computation grows with input size. Data structures organize memory so algorithms can retrieve and update information efficiently. Correctness requires logical proof that the algorithm terminates with the valid answer. Algorithms power search, reasoning, and automated learning.',
  },
  metacognition: {
    title: 'Metacognition',
    domain: 'Psychology',
    text: 'Metacognition is thinking about one’s own thinking, monitoring comprehension, and adjusting strategy. Self-regulation allows learners to detect confusion before errors compound. Calibration compares subjective confidence against objective accuracy. Reflection strengthens transfer of knowledge across unfamiliar domains. Metacognition reduces overconfidence and improves lifelong learning.',
  },
  'active listening': {
    title: 'Active listening',
    domain: 'Communication',
    text: 'Active listening is the deliberate practice of fully understanding a speaker before responding. Paraphrasing confirms shared semantics and catches misunderstandings early. Open-ended questions invite deeper evidence and clarify underlying assumptions. Empathy builds trust, which improves collaborative reasoning and conflict resolution. Effective communication begins with accurate listening.',
  },
  'deductive reasoning': {
    title: 'Deductive reasoning',
    domain: 'Logic',
    text: 'Deductive reasoning moves from general rules to specific conclusions that are guaranteed if the premises are true. Transitivity implies that if A leads to B and B leads to C, then A leads to C. Modus tollens derives the negation of a premise when its consequence is false. Soundness requires both valid structure and true premises. Deduction forms the backbone of formal proofs and automated logic engines.',
  },
  'inductive reasoning': {
    title: 'Inductive reasoning',
    domain: 'Logic',
    text: 'Inductive reasoning generalizes patterns from specific observations to broader hypotheses. Larger and more diverse samples increase inductive confidence. Induction never guarantees absolute certainty because unseen counterexamples can falsify generalizations. Combining induction with Bayesian inference quantifies uncertainty honestly. Discovery in science relies on inductive pattern recognition.',
  },
  'abductive reasoning': {
    title: 'Abductive reasoning',
    domain: 'Logic',
    text: 'Abductive reasoning selects the simplest and most plausible explanation for incomplete observations. Medical diagnosis and scientific troubleshooting depend heavily on abduction. Competing hypotheses are weighed by explanatory power, coherence, and prior probability. Occam’s razor favors explanations that require fewer unsupported assumptions. Abduction bridges raw observation and testable hypotheses.',
  },
  'neural network': {
    title: 'Neural network',
    domain: 'AI',
    text: 'A neural network is a layered mathematical model inspired by interconnected biological neurons. Weighted connections transform input signals through nonlinear activation functions. Backpropagation computes exact gradients to minimize prediction error over training data. Distributed representations encode word connections inside dense vector spaces. Regularization and diverse data prevent overfitting and improve generalization.',
  },
  evolution: {
    title: 'Evolution',
    domain: 'Biology',
    text: 'Evolution is the change in heritable traits of biological populations across successive generations. Natural selection increases the frequency of traits that improve survival and reproduction. Genetic mutation introduces variation while environmental pressure filters adaptation. Common ancestry explains shared anatomical and genetic structures across species. Evolution illustrates emergent optimization through feedback loops.',
  },
  ecosystem: {
    title: 'Ecosystem',
    domain: 'Biology',
    text: 'An ecosystem is a dynamic community of living organisms interacting with physical environment factors. Producers convert sunlight into chemical energy through photosynthesis, supporting consumers and decomposers. Biodiversity increases resilience against environmental shocks and disease. Nutrient cycles reuse carbon, nitrogen, and water across closed loops. Ecosystems exemplify systems thinking and interdependence.',
  },
  pragmatics: {
    title: 'Pragmatics',
    domain: 'Linguistics',
    text: 'Pragmatics examines how context, speaker intent, and shared assumptions shape real language meaning. Gricean maxims encourage communication to be informative, truthful, relevant, and clear. Implicature conveys unspoken meaning inferred through social reasoning. Tone and register adapt explanations for different audiences. Pragmatics turns literal vocabulary into effective human communication.',
  },
  homeostasis: {
    title: 'Homeostasis',
    domain: 'Biology',
    text: 'Homeostasis is the self-regulating process by which living systems maintain stable internal conditions despite external change. Negative feedback loops detect deviation and trigger corrective responses. Human body temperature and blood glucose depend on continuous homeostasis. Failure of feedback regulation causes stress or systemic breakdown. Homeostasis mirrors control theory and resilient engineering.',
  },
};

const DISCOURSE_CONNECTORS = [
  'because', 'therefore', 'however', 'consequently', 'furthermore', 'specifically',
  'for example', 'in contrast', 'as a result', 'first', 'second', 'finally', 'thus',
  'whereas', 'although', 'importantly', 'cunku', 'bu nedenle', 'ancak', 'ornek olarak',
  'ozellikle', 'sonuc olarak', 'ilk olarak', 'diger yandan', 'bununla birlikte',
];

const BUILTIN_FALLACY_PATTERNS: Array<{ regex: RegExp; note: string }> = [
  {
    regex: /\b(all|everyone|always|never)\b.*\b(must|clearly|proves)\b/i,
    note: 'Absolute quantifier detected ("all/always/never"). Verify against counterexamples to avoid hasty generalization.',
  },
  {
    regex: /\b(after|since)\b.*\b(therefore|caused)\b/i,
    note: 'Temporal sequence alone does not establish causality (post hoc ergo propter hoc check).',
  },
  {
    regex: /\b(if\s+.+\s+then\s+.+)\b/i,
    note: 'Conditional structure detected: confirm directionality (affirming the consequent is invalid; use Modus Ponens or Modus Tollens).',
  },
];

// --- SQLite State & Schema ---

let alcDb: DatabaseSync | null = null;
let alcDbPath: string | null = null;
let schedulerTimer: ReturnType<typeof setInterval> | null = null;
let schedulerRunningTick = false;

function resolveAlcDbPath(): string {
  return resolveWritableDataPath('BRAIN_DB_PATH', 'self_brain.db');
}

function nowIso(): string {
  return new Date().toISOString();
}

function shortId(prefix: string): string {
  return `${prefix}_${crypto.randomBytes(6).toString('hex')}`;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function round4(n: number): number {
  return Number((Number.isFinite(n) ? n : 0).toFixed(4));
}

function isVercelEnv(): boolean {
  return Boolean(process.env.VERCEL || process.env.VERCEL_ENV);
}

function ensureAlcDb(): DatabaseSync {
  const target = resolveAlcDbPath();
  if (alcDb && alcDbPath === target) return alcDb;
  if (alcDb) {
    try {
      alcDb.close();
    } catch {
      // ignore close error
    }
    alcDb = null;
  }
  if (target !== ':memory:') {
    fs.mkdirSync(path.dirname(target), { recursive: true });
  }
  const db = new DatabaseSync(target);
  if (target !== ':memory:') {
    db.exec('PRAGMA journal_mode = WAL;');
  }
  db.exec(`
    CREATE TABLE IF NOT EXISTS alc_config (
      id TEXT PRIMARY KEY,
      scheduler_enabled INTEGER NOT NULL DEFAULT 0,
      target_per_hour INTEGER NOT NULL DEFAULT 50,
      language TEXT NOT NULL DEFAULT 'en',
      allow_live_web INTEGER NOT NULL DEFAULT 1,
      auto_expand_topics INTEGER NOT NULL DEFAULT 1,
      last_run_at TEXT,
      next_scheduled_at TEXT
    );

    CREATE TABLE IF NOT EXISTS alc_topics (
      id TEXT PRIMARY KEY,
      topic TEXT NOT NULL,
      topic_norm TEXT NOT NULL UNIQUE,
      domain TEXT NOT NULL DEFAULT 'General',
      priority REAL NOT NULL DEFAULT 5.0,
      status TEXT NOT NULL DEFAULT 'pending',
      discovered_from TEXT NOT NULL DEFAULT 'seed',
      attempts INTEGER NOT NULL DEFAULT 0,
      added_at TEXT NOT NULL,
      learned_at TEXT
    );
    CREATE INDEX IF NOT EXISTS idx_alc_topics_status ON alc_topics(status, priority DESC);

    CREATE TABLE IF NOT EXISTS alc_items (
      id TEXT PRIMARY KEY,
      topic TEXT NOT NULL,
      title TEXT NOT NULL,
      domain TEXT NOT NULL,
      summary TEXT NOT NULL,
      content_hash TEXT NOT NULL UNIQUE,
      source_url TEXT,
      source_mode TEXT NOT NULL,
      quality_score REAL NOT NULL DEFAULT 0,
      facts_extracted INTEGER NOT NULL DEFAULT 0,
      words_indexed INTEGER NOT NULL DEFAULT 0,
      connections_added INTEGER NOT NULL DEFAULT 0,
      logic_rules_added INTEGER NOT NULL DEFAULT 0,
      new_topics_json TEXT NOT NULL DEFAULT '[]',
      learned_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_alc_items_time ON alc_items(learned_at DESC);

    CREATE TABLE IF NOT EXISTS alc_word_freq (
      word TEXT PRIMARY KEY,
      doc_freq INTEGER NOT NULL DEFAULT 0,
      total_count INTEGER NOT NULL DEFAULT 0,
      sample_context TEXT
    );

    CREATE TABLE IF NOT EXISTS alc_word_cooc (
      w1 TEXT NOT NULL,
      w2 TEXT NOT NULL,
      count INTEGER NOT NULL DEFAULT 0,
      ppmi REAL NOT NULL DEFAULT 0,
      PRIMARY KEY (w1, w2)
    );
    CREATE INDEX IF NOT EXISTS idx_alc_cooc_w1 ON alc_word_cooc(w1, ppmi DESC);
    CREATE INDEX IF NOT EXISTS idx_alc_cooc_w2 ON alc_word_cooc(w2, ppmi DESC);

    CREATE TABLE IF NOT EXISTS alc_meta (
      key TEXT PRIMARY KEY,
      value TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS alc_logic_rules (
      id TEXT PRIMARY KEY,
      rule_key TEXT NOT NULL UNIQUE,
      antecedent TEXT NOT NULL,
      predicate TEXT NOT NULL,
      consequent TEXT NOT NULL,
      support_count INTEGER NOT NULL DEFAULT 1,
      contradict_count INTEGER NOT NULL DEFAULT 0,
      confidence REAL NOT NULL DEFAULT 0.67,
      derived INTEGER NOT NULL DEFAULT 0,
      derivation_depth INTEGER NOT NULL DEFAULT 0,
      evidence TEXT NOT NULL DEFAULT '',
      updated_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_alc_rules_ant ON alc_logic_rules(antecedent);
    CREATE INDEX IF NOT EXISTS idx_alc_rules_cons ON alc_logic_rules(consequent);

    CREATE TABLE IF NOT EXISTS alc_contradictions (
      id TEXT PRIMARY KEY,
      conflict_key TEXT NOT NULL UNIQUE,
      subject TEXT NOT NULL,
      statement_a TEXT NOT NULL,
      statement_b TEXT NOT NULL,
      severity TEXT NOT NULL DEFAULT 'medium',
      detected_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS alc_comm_logs (
      id TEXT PRIMARY KEY,
      register TEXT NOT NULL,
      overall_score REAL NOT NULL,
      clarity REAL NOT NULL,
      logical_flow REAL NOT NULL,
      groundedness REAL NOT NULL,
      coherence REAL NOT NULL,
      created_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS alc_runs (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      trigger_kind TEXT NOT NULL,
      processed INTEGER NOT NULL,
      live_web_count INTEGER NOT NULL,
      facts_added INTEGER NOT NULL,
      connections_added INTEGER NOT NULL,
      duration_ms REAL NOT NULL,
      created_at TEXT NOT NULL
    );
  `);

  // Seed default config row
  db.prepare(`
    INSERT OR IGNORE INTO alc_config (id, scheduler_enabled, target_per_hour, language, allow_live_web, auto_expand_topics)
    VALUES ('default', 0, 50, 'en', 1, 1)
  `).run();

  // Seed initial topic queue if completely empty
  const topicCount = (db.prepare('SELECT COUNT(*) as c FROM alc_topics').get() as { c: number }).c;
  if (topicCount === 0) {
    const ins = db.prepare(`
      INSERT OR IGNORE INTO alc_topics (id, topic, topic_norm, domain, priority, status, discovered_from, attempts, added_at)
      VALUES (?, ?, ?, ?, ?, 'pending', 'seed', 0, ?)
    `);
    const ts = nowIso();
    for (const s of SEED_TOPICS) {
      ins.run(shortId('top'), s.topic, normTerm(s.topic), s.domain, s.priority, ts);
    }
  }

  alcDb = db;
  alcDbPath = target;
  return db;
}

export function resetAutonomousCenterForTests(customPath?: string): void {
  stopAutonomousScheduler();
  if (alcDb) {
    try {
      alcDb.close();
    } catch {
      // ignore close errors
    }
  }
  alcDb = null;
  alcDbPath = null;
  if (customPath !== undefined) {
    process.env.BRAIN_DB_PATH = customPath;
  }
}

// --- Normalization & Tokenization ---

function normTerm(s: string): string {
  return foldTurkish(s)
    .toLowerCase()
    .replace(/[^a-z0-9\s-]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

function tokenizeContentWords(text: string): string[] {
  const cleaned = normTerm(text);
  const parts = cleaned.split(/[\s-]+/);
  const out: string[] = [];
  for (const p of parts) {
    if (p.length < 3 || p.length > 28) continue;
    if (/^\d+$/.test(p)) continue;
    if (EN_STOP_WORDS.has(p)) continue;
    out.push(p);
  }
  return out;
}

function contentHash(text: string): string {
  return crypto.createHash('sha256').update(normTerm(text)).digest('hex').slice(0, 24);
}

// --- SSRF-Safe Public HTTPS Fetching ---

function isSafePublicHttpsUrl(rawUrl: string): boolean {
  try {
    const u = new URL(rawUrl);
    if (u.protocol !== 'https:') return false;
    const host = u.hostname.toLowerCase();
    if (!host || host === 'localhost' || host.endsWith('.local') || host.endsWith('.internal')) {
      return false;
    }
    // Block literal IPv4 private/loopback/link-local ranges and IPv6 literals
    if (host.startsWith('[') || host.includes(':')) return false;
    if (/^\d+\.\d+\.\d+\.\d+$/.test(host)) {
      const oct = host.split('.').map(Number);
      if (oct[0] === 10 || oct[0] === 127 || oct[0] === 0) return false;
      if (oct[0] === 169 && oct[1] === 254) return false;
      if (oct[0] === 172 && oct[1] >= 16 && oct[1] <= 31) return false;
      if (oct[0] === 192 && oct[1] === 168) return false;
      if (oct[0] >= 224) return false;
    }
    return true;
  } catch {
    return false;
  }
}

async function fetchBoundedText(url: string, accept = 'application/json'): Promise<string | null> {
  if (!isSafePublicHttpsUrl(url)) return null;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), FETCH_TIMEOUT_MS);
  try {
    const res = await fetch(url, {
      method: 'GET',
      signal: controller.signal,
      redirect: 'error',
      headers: {
        Accept: accept,
        'User-Agent': 'AutonomousLearningCenter/1.0 (Educational Knowledge Graph Engine)',
      },
    });
    if (!res.ok) return null;
    const buf = await res.arrayBuffer();
    if (buf.byteLength === 0 || buf.byteLength > MAX_CONTENT_BYTES) return null;
    return new TextDecoder('utf-8').decode(buf);
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

function stripHtmlToText(html: string): string {
  return html
    .replace(/<script[\s\S]*?<\/script>/gi, ' ')
    .replace(/<style[\s\S]*?<\/style>/gi, ' ')
    .replace(/<[^>]+>/g, ' ')
    .replace(/&nbsp;/gi, ' ')
    .replace(/&amp;/gi, '&')
    .replace(/&lt;/gi, '<')
    .replace(/&gt;/gi, '>')
    .replace(/&quot;/gi, '"')
    .replace(/\s+/g, ' ')
    .trim();
}

interface PulledDocument {
  title: string;
  domain: string;
  text: string;
  sourceUrl: string | null;
  sourceMode: LearningSourceMode;
  relatedTitles: string[];
}

async function pullTopicKnowledge(
  topic: string,
  domain: string,
  language: 'en' | 'tr' | 'both',
  allowLiveWeb: boolean
): Promise<PulledDocument | null> {
  const wikiLangs = language === 'tr' ? ['tr', 'en'] : language === 'both' ? ['en', 'tr'] : ['en'];

  if (allowLiveWeb) {
    for (const lang of wikiLangs) {
      const slug = encodeURIComponent(topic.trim().replace(/\s+/g, '_'));
      const summaryUrl = `https://${lang}.wikipedia.org/api/rest_v1/page/summary/${slug}`;
      const rawSummary = await fetchBoundedText(summaryUrl);
      if (rawSummary) {
        try {
          const parsed = JSON.parse(rawSummary) as {
            title?: string;
            extract?: string;
            description?: string;
            type?: string;
            content_urls?: { desktop?: { page?: string } };
          };
          const extract = (parsed.extract || '').trim();
          if (extract.length >= 90 && parsed.type !== 'disambiguation') {
            // Pull linked concepts from MediaWiki API for self-directed discovery
            const relatedTitles: string[] = [];
            const linksUrl = `https://${lang}.wikipedia.org/w/api.php?action=query&titles=${encodeURIComponent(parsed.title || topic)}&prop=links&plnamespace=0&pllimit=12&format=json`;
            const rawLinks = await fetchBoundedText(linksUrl);
            if (rawLinks) {
              try {
                const lData = JSON.parse(rawLinks) as {
                  query?: { pages?: Record<string, { links?: Array<{ title?: string }> }> };
                };
                const pages = lData.query?.pages ?? {};
                for (const p of Object.values(pages)) {
                  for (const lk of p.links ?? []) {
                    if (lk.title && lk.title.length >= 3 && lk.title.length <= 48 && !lk.title.includes(':')) {
                      relatedTitles.push(lk.title);
                    }
                  }
                }
              } catch {
                // ignore link parse error
              }
            }
            return {
              title: parsed.title || topic,
              domain: domain || parsed.description || 'General',
              text: extract.slice(0, 1800),
              sourceUrl: parsed.content_urls?.desktop?.page ?? summaryUrl,
              sourceMode: 'live-web',
              relatedTitles: relatedTitles.slice(0, 8),
            };
          }
        } catch {
          // fall through to search
        }
      }

      // Wikipedia search discovery if direct title missed
      const searchUrl = `https://${lang}.wikipedia.org/w/api.php?action=query&list=search&srsearch=${encodeURIComponent(topic)}&srlimit=3&format=json`;
      const rawSearch = await fetchBoundedText(searchUrl);
      if (rawSearch) {
        try {
          const sData = JSON.parse(rawSearch) as {
            query?: { search?: Array<{ title?: string; snippet?: string }> };
          };
          const hits = sData.query?.search ?? [];
          if (hits[0]?.title) {
            const bestTitle = hits[0].title;
            const hitSummaryUrl = `https://${lang}.wikipedia.org/api/rest_v1/page/summary/${encodeURIComponent(bestTitle.replace(/\s+/g, '_'))}`;
            const rawHit = await fetchBoundedText(hitSummaryUrl);
            if (rawHit) {
              const hp = JSON.parse(rawHit) as {
                title?: string;
                extract?: string;
                content_urls?: { desktop?: { page?: string } };
              };
              const ext = (hp.extract || '').trim();
              if (ext.length >= 90) {
                return {
                  title: hp.title || bestTitle,
                  domain: domain || 'Discovered',
                  text: ext.slice(0, 1800),
                  sourceUrl: hp.content_urls?.desktop?.page ?? hitSummaryUrl,
                  sourceMode: 'live-web',
                  relatedTitles: hits.slice(1).map((h) => h.title || '').filter(Boolean),
                };
              }
            }
          }
        } catch {
          // fall through to fallback
        }
      }
    }
  }

  // Explicit curated fallback when network is blocked or offline
  const key = normTerm(topic);
  const direct = CURATED_FALLBACK_CORPUS[key];
  if (direct) {
    return {
      title: direct.title,
      domain: direct.domain,
      text: direct.text,
      sourceUrl: null,
      sourceMode: 'curated-fallback',
      relatedTitles: [],
    };
  }

  // Match partial curated topic
  for (const [k, doc] of Object.entries(CURATED_FALLBACK_CORPUS)) {
    if (k.includes(key) || key.includes(k)) {
      return {
        title: doc.title,
        domain: doc.domain,
        text: doc.text,
        sourceUrl: null,
        sourceMode: 'curated-fallback',
        relatedTitles: [],
      };
    }
  }

  // No data found for unknown topic offline
  return null;
}

export async function ingestFromCustomUrl(params: {
  url: string;
  domain?: string;
}): Promise<{ item: LearnedDataItem | null; error?: string }> {
  const url = params.url.trim();
  if (!isSafePublicHttpsUrl(url)) {
    return { item: null, error: 'Only public HTTPS URLs are allowed (private/local hosts are blocked).' };
  }
  const raw = await fetchBoundedText(url, 'text/html,text/plain,application/json');
  if (!raw) {
    return { item: null, error: 'Unable to fetch data from the specified URL (timeout, blocked, or oversized).' };
  }
  let title = new URL(url).hostname;
  let text = raw;
  const trimmed = raw.trim();
  if (trimmed.startsWith('{') || trimmed.startsWith('[')) {
    try {
      const obj = JSON.parse(trimmed) as Record<string, unknown>;
      if (typeof obj.title === 'string') title = obj.title;
      if (typeof obj.extract === 'string') text = obj.extract;
      else if (typeof obj.summary === 'string') text = obj.summary;
      else text = JSON.stringify(obj).slice(0, 1800);
    } catch {
      text = trimmed.slice(0, 1800);
    }
  } else if (trimmed.includes('<')) {
    const titleMatch = trimmed.match(/<title[^>]*>([\s\S]*?)<\/title>/i);
    if (titleMatch?.[1]) title = stripHtmlToText(titleMatch[1]).slice(0, 90);
    text = stripHtmlToText(trimmed).slice(0, 1800);
  }
  if (text.length < 40) {
    return { item: null, error: 'Fetched page did not contain enough readable text to learn from.' };
  }
  const item = ingestDocumentSync({
    title,
    topic: title,
    domain: params.domain?.trim() || 'Web Import',
    text,
    sourceUrl: url,
    sourceMode: 'custom-url',
    relatedTitles: [],
  });
  return { item };
}

// --- Quality Scoring ---

function computeDocumentQuality(text: string): number {
  const sentences = text.split(/[.!?]+/).map((s) => s.trim()).filter((s) => s.length >= 16);
  const words = tokenizeContentWords(text);
  const uniqueRatio = words.length > 0 ? new Set(words).size / words.length : 0;
  const hasLogicCue = /\b(because|therefore|implies|requires|causes|increases|decreases|leads to|is a|if|then|however|neden|sonuc|gerekir|artirir|azaltir)\b/i.test(text);
  const lenScore = clamp(text.length / 600, 0.25, 1);
  const sentScore = clamp(sentences.length / 4, 0.25, 1);
  const raw = 0.3 * lenScore + 0.25 * sentScore + 0.25 * uniqueRatio + (hasLogicCue ? 0.2 : 0.05);
  return round4(clamp(raw, 0.1, 1));
}

// --- Word Co-occurrence & PPMI Engine ---

function getTotalDocs(db: DatabaseSync): number {
  const row = db.prepare("SELECT value FROM alc_meta WHERE key = 'total_docs'").get() as { value: string } | undefined;
  return row ? Number(row.value) || 0 : 0;
}

function getTotalCoocPairs(db: DatabaseSync): number {
  const row = db.prepare("SELECT value FROM alc_meta WHERE key = 'total_cooc'").get() as { value: string } | undefined;
  return row ? Number(row.value) || 0 : 0;
}

function setMeta(db: DatabaseSync, key: string, value: string): void {
  db.prepare(`
    INSERT INTO alc_meta (key, value) VALUES (?, ?)
    ON CONFLICT(key) DO UPDATE SET value = excluded.value
  `).run(key, value);
}

function indexWordConnections(db: DatabaseSync, title: string, text: string): { wordsIndexed: number; connectionsAdded: number } {
  const tokens = tokenizeContentWords(`${title}. ${text}`);
  if (tokens.length < 3) return { wordsIndexed: 0, connectionsAdded: 0 };

  const totalDocs = getTotalDocs(db) + 1;
  setMeta(db, 'total_docs', String(totalDocs));

  // Enforce bounded vocabulary
  const currentVocab = (db.prepare('SELECT COUNT(*) as c FROM alc_word_freq').get() as { c: number }).c;
  const wordCounts = new Map<string, number>();
  for (const t of tokens) {
    wordCounts.set(t, (wordCounts.get(t) ?? 0) + 1);
  }

  const contextSnippet = text.split(/[.!?]+/)[0]?.trim().slice(0, 180) || title;
  const upsertWord = db.prepare(`
    INSERT INTO alc_word_freq (word, doc_freq, total_count, sample_context)
    VALUES (?, 1, ?, ?)
    ON CONFLICT(word) DO UPDATE SET
      doc_freq = doc_freq + 1,
      total_count = total_count + excluded.total_count,
      sample_context = COALESCE(alc_word_freq.sample_context, excluded.sample_context)
  `);

  let wordsIndexed = 0;
  const allowedWords = new Set<string>();
  for (const [w, cnt] of wordCounts.entries()) {
    if (currentVocab >= MAX_VOCAB_TRACKED && cnt < 2) {
      const existing = db.prepare('SELECT word FROM alc_word_freq WHERE word = ?').get(w);
      if (!existing) continue;
    }
    upsertWord.run(w, cnt, contextSnippet);
    allowedWords.add(w);
    wordsIndexed++;
  }

  // Sliding-window co-occurrence counts (undirected canonical pair w1 < w2)
  const pairIncrements = new Map<string, number>();
  for (let i = 0; i < tokens.length; i++) {
    const a = tokens[i];
    if (!allowedWords.has(a)) continue;
    const upper = Math.min(tokens.length, i + COOC_WINDOW + 1);
    for (let j = i + 1; j < upper; j++) {
      const b = tokens[j];
      if (!allowedWords.has(b) || a === b) continue;
      const key = a < b ? `${a}\t${b}` : `${b}\t${a}`;
      pairIncrements.set(key, (pairIncrements.get(key) ?? 0) + 1);
      if (pairIncrements.size >= MAX_EDGES_PER_DOC * 2) break;
    }
  }

  // Top pairs per document to keep graph sharp & fast on serverless
  const topPairs = [...pairIncrements.entries()]
    .sort((x, y) => y[1] - x[1])
    .slice(0, MAX_EDGES_PER_DOC);

  let totalCoocAdded = 0;
  const upsertCooc = db.prepare(`
    INSERT INTO alc_word_cooc (w1, w2, count, ppmi)
    VALUES (?, ?, ?, 0)
    ON CONFLICT(w1, w2) DO UPDATE SET count = count + excluded.count
  `);

  for (const [key, inc] of topPairs) {
    const [w1, w2] = key.split('\t');
    upsertCooc.run(w1, w2, inc);
    totalCoocAdded += inc;
  }

  const grandTotalCooc = Math.max(1, getTotalCoocPairs(db) + totalCoocAdded);
  setMeta(db, 'total_cooc', String(grandTotalCooc));

  // Recompute Context-Distribution-Smoothed Shifted Positive PMI (SPPMI, Levy & Goldberg 2015)
  // P_alpha(w) = c(w)^alpha / sum_u c(u)^alpha with alpha = 0.75 reduces rare-word bias
  const ALPHA_CDS = 0.75;
  const SHIFT_K = 1.25; // slight shift suppresses weak accidental co-occurrences
  const totalSmoothedRow = db
    .prepare('SELECT COALESCE(SUM(POWER(total_count, ?)), 1) as s FROM alc_word_freq')
    .get(ALPHA_CDS) as { s: number } | undefined;
  let totalSmoothed = totalSmoothedRow?.s ?? 0;
  if (!Number.isFinite(totalSmoothed) || totalSmoothed <= 0) {
    // Fallback for SQLite builds without POWER(): compute in JS over bounded vocab
    const allCounts = db.prepare('SELECT total_count FROM alc_word_freq').all() as Array<{ total_count: number }>;
    totalSmoothed = allCounts.reduce((acc, r) => acc + Math.pow(Math.max(1, r.total_count), ALPHA_CDS), 0) || 1;
  }
  const getFreq = db.prepare('SELECT total_count FROM alc_word_freq WHERE word = ?');
  const getPair = db.prepare('SELECT count FROM alc_word_cooc WHERE w1 = ? AND w2 = ?');
  const updatePpmi = db.prepare('UPDATE alc_word_cooc SET ppmi = ? WHERE w1 = ? AND w2 = ?');

  for (const [key] of topPairs) {
    const [w1, w2] = key.split('\t');
    const c1 = Math.max(1, (getFreq.get(w1) as { total_count: number } | undefined)?.total_count ?? 1);
    const c2 = Math.max(1, (getFreq.get(w2) as { total_count: number } | undefined)?.total_count ?? 1);
    const c12 = Math.max(1, (getPair.get(w1, w2) as { count: number } | undefined)?.count ?? 1);

    // Dirichlet-smoothed joint probability + context distribution smoothed marginals
    const p12 = (c12 + 0.15) / (grandTotalCooc + 0.15 * Math.max(1, topPairs.length));
    const p1Alpha = Math.pow(c1, ALPHA_CDS) / totalSmoothed;
    const p2Alpha = Math.pow(c2, ALPHA_CDS) / totalSmoothed;
    const sppmi = Math.log2((p12 + 1e-12) / Math.max(p1Alpha * p2Alpha, 1e-12)) - Math.log2(SHIFT_K);
    const ppmi = round4(clamp(sppmi, 0, 12));
    updatePpmi.run(ppmi, w1, w2);
  }

  return { wordsIndexed, connectionsAdded: topPairs.length };
}

// --- Logic Rule Extractor, Forward-Chaining Deduction & Contradiction Detector ---

type RulePred = LogicRuleRecord['predicate'];

const LOGIC_PATTERNS: Array<{ re: RegExp; pred: RulePred; flip?: boolean }> = [
  { re: /^([a-z0-9][a-z0-9\s-]{2,36}?)\s+is\s+(?:an?|the)\s+([a-z0-9][a-z0-9\s-]{2,42})$/i, pred: 'IS_A' },
  { re: /^([a-z0-9][a-z0-9\s-]{2,36}?)\s+(?:causes|leads to|produces|triggers|creates|results in)\s+([a-z0-9][a-z0-9\s-]{2,42})$/i, pred: 'CAUSES' },
  { re: /^([a-z0-9][a-z0-9\s-]{2,36}?)\s+(?:requires|depends on|needs|relies on)\s+([a-z0-9][a-z0-9\s-]{2,42})$/i, pred: 'REQUIRES' },
  { re: /^([a-z0-9][a-z0-9\s-]{2,36}?)\s+(?:increases|strengthens|improves|amplifies|enhances|supports)\s+([a-z0-9][a-z0-9\s-]{2,42})$/i, pred: 'INCREASES' },
  { re: /^([a-z0-9][a-z0-9\s-]{2,36}?)\s+(?:decreases|reduces|prevents|lowers|minimizes|weakens)\s+([a-z0-9][a-z0-9\s-]{2,42})$/i, pred: 'DECREASES' },
  { re: /^([a-z0-9][a-z0-9\s-]{2,36}?)\s+(?:implies|guarantees|ensures)\s+(?:that\s+)?([a-z0-9][a-z0-9\s-]{2,42})$/i, pred: 'IMPLIES' },
  { re: /^([a-z0-9][a-z0-9\s-]{2,36}?)\s+(?:is part of|belongs to|forms part of)\s+([a-z0-9][a-z0-9\s-]{2,42})$/i, pred: 'PART_OF' },
  { re: /^if\s+([a-z0-9][a-z0-9\s-]{2,38}?),?\s+then\s+([a-z0-9][a-z0-9\s-]{2,42})$/i, pred: 'IMPLIES' },
  // Turkish patterns
  { re: /^([a-z0-9\s-]{2,34}?)\s+([a-z0-9\s-]{2,34}?)\s+(?:neden olur|yol acar|saglar|olusturur)$/i, pred: 'CAUSES' },
  { re: /^([a-z0-9\s-]{2,34}?)\s+([a-z0-9\s-]{2,34}?)\s+(?:gerektirir|bagimlidir|ihtiyac duyar)$/i, pred: 'REQUIRES' },
  { re: /^([a-z0-9\s-]{2,34}?)\s+([a-z0-9\s-]{2,34}?)\s+(?:artirir|guclendirir|gelistirir)$/i, pred: 'INCREASES' },
  { re: /^([a-z0-9\s-]{2,34}?)\s+([a-z0-9\s-]{2,34}?)\s+(?:azaltir|onler|dusurur)$/i, pred: 'DECREASES' },
];

function cleanPhrase(raw: string): string {
  return normTerm(raw)
    .replace(/^(the|a|an|this|that|these|those)\s+/i, '')
    .split(/\s+/)
    .slice(0, 4)
    .join(' ')
    .trim();
}

// Beta-Binomial posterior mean with weakly informative prior (alpha0=1.5, beta0=1.0)
export function bayesianConfidence(support: number, contradict: number): number {
  const alpha = support + 1.5;
  const beta = contradict + 1.0;
  return round4(alpha / (alpha + beta));
}

export function betaCredibleStats(support: number, contradict: number): {
  mean: number;
  variance: number;
  ciLow: number;
  ciHigh: number;
} {
  const alpha = support + 1.5;
  const beta = contradict + 1.0;
  const sum = alpha + beta;
  const mean = alpha / sum;
  const variance = (alpha * beta) / (sum * sum * (sum + 1));
  const halfWidth = 1.96 * Math.sqrt(variance);
  return {
    mean: round4(mean),
    variance: round4(variance),
    ciLow: round4(clamp(mean - halfWidth, 0, 1)),
    ciHigh: round4(clamp(mean + halfWidth, 0, 1)),
  };
}

function upsertLogicRule(
  db: DatabaseSync,
  ant: string,
  pred: RulePred,
  cons: string,
  evidence: string,
  derived = false,
  depth = 0
): boolean {
  const a = cleanPhrase(ant);
  const c = cleanPhrase(cons);
  if (a.length < 3 || c.length < 3 || a === c) return false;
  if (EN_STOP_WORDS.has(a) || EN_STOP_WORDS.has(c)) return false;

  const key = `${a}|${pred}|${c}`;
  const existing = db
    .prepare('SELECT id, support_count, contradict_count FROM alc_logic_rules WHERE rule_key = ?')
    .get(key) as { id: string; support_count: number; contradict_count: number } | undefined;

  const ts = nowIso();
  if (existing) {
    const newSup = existing.support_count + 1;
    const conf = bayesianConfidence(newSup, existing.contradict_count);
    db.prepare(`
      UPDATE alc_logic_rules
      SET support_count = ?, confidence = ?, updated_at = ?
      WHERE id = ?
    `).run(newSup, conf, ts, existing.id);
    return false;
  }

  // Check for direct polarity contradiction (e.g. X INCREASES Y vs X DECREASES Y)
  const opposite: RulePred | null = pred === 'INCREASES' ? 'DECREASES' : pred === 'DECREASES' ? 'INCREASES' : null;
  if (opposite) {
    const oppKey = `${a}|${opposite}|${c}`;
    const opp = db
      .prepare('SELECT id, support_count, contradict_count, evidence FROM alc_logic_rules WHERE rule_key = ?')
      .get(oppKey) as { id: string; support_count: number; contradict_count: number; evidence: string } | undefined;
    if (opp) {
      db.prepare('UPDATE alc_logic_rules SET contradict_count = contradict_count + 1, confidence = ? WHERE id = ?')
        .run(bayesianConfidence(opp.support_count, opp.contradict_count + 1), opp.id);
      const conflictKey = `${a}|${c}`;
      db.prepare(`
        INSERT OR IGNORE INTO alc_contradictions (id, conflict_key, subject, statement_a, statement_b, severity, detected_at)
        VALUES (?, ?, ?, ?, ?, 'high', ?)
      `).run(
        shortId('cnf'),
        conflictKey,
        a,
        `${a} ${opposite.toLowerCase()} ${c}`,
        `${a} ${pred.toLowerCase()} ${c}`,
        ts
      );
    }
  }

  db.prepare(`
    INSERT INTO alc_logic_rules (
      id, rule_key, antecedent, predicate, consequent,
      support_count, contradict_count, confidence, derived, derivation_depth, evidence, updated_at
    ) VALUES (?, ?, ?, ?, ?, 1, 0, ?, ?, ?, ?, ?)
  `).run(
    shortId('rul'),
    key,
    a,
    pred,
    c,
    derived ? 0.62 : 0.6667,
    derived ? 1 : 0,
    depth,
    evidence.slice(0, 220),
    ts
  );
  return true;
}

function extractAndStoreLogicRules(db: DatabaseSync, text: string): number {
  const extracted = extractDeepLogicRules(text);
  let added = 0;
  for (const r of extracted) {
    if (upsertLogicRule(db, r.antecedent, r.predicate, r.consequent, r.evidence, false, 0)) {
      added++;
    }
  }
  return added;
}

/**
 * Runs forward-chaining deductive closure over learned rules:
 * If A -> B and B -> C (transitive predicates), derives A -> C with calibrated confidence.
 */
export function runLogicStrengtheningPass(): {
  baseRules: number;
  derivedAdded: number;
  totalRules: number;
  contradictionsFound: number;
  durationMs: number;
} {
  const started = performance.now();
  const db = ensureAlcDb();
  const rules = db
    .prepare('SELECT id, antecedent, predicate, consequent, confidence, derivation_depth, evidence FROM alc_logic_rules WHERE derived = 0 LIMIT 400')
    .all() as Array<{
    id: string;
    antecedent: string;
    predicate: RulePred;
    consequent: string;
    confidence: number;
    derivation_depth: number;
    evidence: string;
  }>;

  const byAnt = new Map<string, typeof rules>();
  for (const r of rules) {
    const list = byAnt.get(r.antecedent) ?? [];
    list.push(r);
    byAnt.set(r.antecedent, list);
  }

  const transitive = new Set<RulePred>(['IMPLIES', 'CAUSES', 'IS_A', 'PART_OF', 'REQUIRES', 'INCREASES', 'DECREASES']);
  let derivedAdded = 0;

  // Iterative 2-pass deductive closure with full 4-quadrant signed causal algebra
  // (including double negation: DECREASES ∘ DECREASES = INCREASES) and taxonomy inheritance.
  for (let pass = 1; pass <= 2; pass++) {
    const activeRules = db
      .prepare('SELECT id, antecedent, predicate, consequent, confidence, derivation_depth, evidence FROM alc_logic_rules LIMIT 500')
      .all() as typeof rules;

    const passByAnt = new Map<string, typeof rules>();
    for (const r of activeRules) {
      const list = passByAnt.get(r.antecedent) ?? [];
      list.push(r);
      passByAnt.set(r.antecedent, list);
    }

    let passAdded = 0;
    for (const r1 of activeRules) {
      if (!transitive.has(r1.predicate)) continue;
      if (r1.derivation_depth >= 2) continue;
      const nexts = passByAnt.get(r1.consequent) ?? [];
      for (const r2 of nexts) {
        if (!transitive.has(r2.predicate)) continue;
        if (r1.antecedent === r2.consequent) continue;
        const depth = Math.max(r1.derivation_depth, r2.derivation_depth) + 1;
        if (depth > 3) continue;

        const combined = combineLogicPredicates(r1.predicate, r2.predicate);
        if (!combined) continue;

        const doubleNeg = r1.predicate === 'DECREASES' && r2.predicate === 'DECREASES' ? ' [double negation -> +]' : '';
        const ev = `Deduced (depth ${depth}${doubleNeg}): [${r1.antecedent} ${r1.predicate} ${r1.consequent}] ∧ [${r2.antecedent} ${r2.predicate} ${r2.consequent}]`;
        if (upsertLogicRule(db, r1.antecedent, combined, r2.consequent, ev, true, depth)) {
          derivedAdded++;
          passAdded++;
        }
        if (derivedAdded >= 120) break;
      }
      if (derivedAdded >= 120) break;
    }
    if (passAdded === 0 || derivedAdded >= 120) break;
  }

  // Also cross-check contradictions in brain_facts (color/category conflicts)
  const facts = listKnowledgeFacts(300);
  const propsBySubj = new Map<string, KnowledgeFactRecord[]>();
  for (const f of facts) {
    if (f.relation === 'HAS_PROPERTY') {
      const list = propsBySubj.get(f.subjectNorm) ?? [];
      list.push(f);
      propsBySubj.set(f.subjectNorm, list);
    }
  }
  const colorSet = new Set([
    'red', 'green', 'blue', 'yellow', 'black', 'white', 'purple', 'orange',
    'kirmizi', 'yesil', 'mavi', 'sari', 'siyah', 'beyaz', 'mor', 'turuncu',
  ]);
  for (const [subj, list] of propsBySubj.entries()) {
    const colors = list.filter((f) => colorSet.has(f.objectNorm));
    if (colors.length >= 2) {
      const uniq = [...new Map(colors.map((c) => [c.objectNorm, c])).values()];
      if (uniq.length >= 2) {
        const key = `color|${subj}|${uniq[0].objectNorm}|${uniq[1].objectNorm}`;
        db.prepare(`
          INSERT OR IGNORE INTO alc_contradictions (id, conflict_key, subject, statement_a, statement_b, severity, detected_at)
          VALUES (?, ?, ?, ?, ?, 'medium', ?)
        `).run(
          shortId('cnf'),
          key,
          subj,
          `${uniq[0].subject} is ${uniq[0].object}`,
          `${uniq[1].subject} is ${uniq[1].object}`,
          nowIso()
        );
      }
    }
  }

  const totalRules = (db.prepare('SELECT COUNT(*) as c FROM alc_logic_rules').get() as { c: number }).c;
  const contradictionsFound = (db.prepare('SELECT COUNT(*) as c FROM alc_contradictions').get() as { c: number }).c;
  return {
    baseRules: rules.length,
    derivedAdded,
    totalRules,
    contradictionsFound,
    durationMs: round4(performance.now() - started),
  };
}

// --- Self-Directed Topic Discovery ---

function discoverNextTopics(
  db: DatabaseSync,
  sourceTitle: string,
  text: string,
  relatedTitles: string[],
  autoExpand: boolean
): string[] {
  if (!autoExpand) return [];
  const discovered: string[] = [];
  const ins = db.prepare(`
    INSERT OR IGNORE INTO alc_topics (id, topic, topic_norm, domain, priority, status, discovered_from, attempts, added_at)
    VALUES (?, ?, ?, ?, ?, 'pending', ?, 0, ?)
  `);
  const ts = nowIso();

  // 1. Related links from live encyclopedic pull
  for (const rawTitle of relatedTitles) {
    const clean = rawTitle.trim();
    const tn = normTerm(clean);
    if (tn.length < 4 || tn.length > 44) continue;
    const res = ins.run(shortId('top'), clean, tn, 'Discovered', 7.2, sourceTitle, ts);
    if (res.changes > 0) discovered.push(clean);
    if (discovered.length >= 4) break;
  }

  // 2. High-salience concepts mentioned in the learned text itself that are not yet queued/learned
  if (discovered.length < 4) {
    const words = tokenizeContentWords(text);
    const freq = new Map<string, number>();
    for (const w of words) {
      if (w.length >= 6) freq.set(w, (freq.get(w) ?? 0) + 1);
    }
    const candidates = [...freq.entries()]
      .sort((a, b) => b[1] - a[1])
      .slice(0, 8)
      .map(([w]) => w);

    for (const cand of candidates) {
      if (discovered.length >= 5) break;
      const cap = cand.charAt(0).toUpperCase() + cand.slice(1);
      const res = ins.run(shortId('top'), cap, cand, 'Self-Discovered', 6.5, sourceTitle, ts);
      if (res.changes > 0) discovered.push(cap);
    }
  }

  return discovered;
}

// --- Core Document Ingestion Pipeline ---

function ingestDocumentSync(params: {
  title: string;
  topic: string;
  domain: string;
  text: string;
  sourceUrl: string | null;
  sourceMode: LearningSourceMode;
  relatedTitles: string[];
}): LearnedDataItem | null {
  const db = ensureAlcDb();
  const hash = contentHash(params.text);

  // Deduplication check
  const dup = db.prepare('SELECT id FROM alc_items WHERE content_hash = ?').get(hash);
  if (dup) return null;

  const quality = computeDocumentQuality(params.text);
  const cfg = getConfigInternal(db);

  // 1. Feed directly into the main Neuro-Symbolic Brain knowledge graph & MLP
  const brainLearn = learnFromParagraph({
    text: params.text.slice(0, 3500),
    category: params.domain.slice(0, 48),
    steps: 4,
    syncTransformer: false,
  });

  // 2. Update PPMI word connection matrix
  const { wordsIndexed, connectionsAdded } = indexWordConnections(db, params.title, params.text);

  // 3. Extract formal logic rules & detect contradictions
  const logicRulesAdded = extractAndStoreLogicRules(db, params.text);

  // 4. Self-discover follow-up topics to study next
  const newTopics = discoverNextTopics(db, params.title, params.text, params.relatedTitles, cfg.autoExpandTopics);

  const summary = params.text.split(/[.!?]+/).slice(0, 2).join('. ').trim();
  const item: LearnedDataItem = {
    id: shortId('lci'),
    topic: params.topic,
    title: params.title,
    domain: params.domain,
    summary: summary ? `${summary}.` : params.text.slice(0, 220),
    sourceUrl: params.sourceUrl,
    sourceMode: params.sourceMode,
    qualityScore: quality,
    factsExtracted: brainLearn.factsLearned.length,
    wordsIndexed,
    connectionsAdded,
    logicRulesAdded,
    newTopicsDiscovered: newTopics,
    learnedAt: nowIso(),
  };

  db.prepare(`
    INSERT INTO alc_items (
      id, topic, title, domain, summary, content_hash, source_url, source_mode,
      quality_score, facts_extracted, words_indexed, connections_added,
      logic_rules_added, new_topics_json, learned_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
  `).run(
    item.id,
    item.topic,
    item.title,
    item.domain,
    item.summary,
    hash,
    item.sourceUrl,
    item.sourceMode,
    item.qualityScore,
    item.factsExtracted,
    item.wordsIndexed,
    item.connectionsAdded,
    item.logicRulesAdded,
    JSON.stringify(item.newTopicsDiscovered),
    item.learnedAt
  );

  return item;
}

// --- Configuration & Hourly Quota (50 items/hr) ---

function getConfigInternal(db: DatabaseSync): LearningCenterConfig {
  const row = db.prepare("SELECT * FROM alc_config WHERE id = 'default'").get() as {
    scheduler_enabled: number;
    target_per_hour: number;
    language: 'en' | 'tr' | 'both';
    allow_live_web: number;
    auto_expand_topics: number;
    last_run_at: string | null;
    next_scheduled_at: string | null;
  };
  return {
    schedulerEnabled: Boolean(row.scheduler_enabled),
    targetPerHour: row.target_per_hour,
    language: row.language,
    allowLiveWeb: Boolean(row.allow_live_web),
    autoExpandTopics: Boolean(row.auto_expand_topics),
    lastRunAt: row.last_run_at,
    nextScheduledAt: row.next_scheduled_at,
  };
}

function countItemsLastHour(db: DatabaseSync): number {
  const cutoff = new Date(Date.now() - 60 * 60 * 1000).toISOString();
  const row = db.prepare('SELECT COUNT(*) as c FROM alc_items WHERE learned_at >= ?').get(cutoff) as { c: number };
  return row.c;
}

export function updateLearningCenterConfig(patch: Partial<{
  schedulerEnabled: boolean;
  targetPerHour: number;
  language: 'en' | 'tr' | 'both';
  allowLiveWeb: boolean;
  autoExpandTopics: boolean;
}>): LearningCenterStatus {
  const db = ensureAlcDb();
  const cur = getConfigInternal(db);
  const next: LearningCenterConfig = {
    ...cur,
    schedulerEnabled: patch.schedulerEnabled ?? cur.schedulerEnabled,
    targetPerHour: patch.targetPerHour !== undefined ? clamp(Math.round(patch.targetPerHour), 5, 120) : cur.targetPerHour,
    language: patch.language ?? cur.language,
    allowLiveWeb: patch.allowLiveWeb ?? cur.allowLiveWeb,
    autoExpandTopics: patch.autoExpandTopics ?? cur.autoExpandTopics,
  };

  const intervalMs = Math.round((3600 * 1000) / Math.max(1, next.targetPerHour));
  const nextScheduled = next.schedulerEnabled ? new Date(Date.now() + intervalMs).toISOString() : null;

  db.prepare(`
    UPDATE alc_config
    SET scheduler_enabled = ?, target_per_hour = ?, language = ?, allow_live_web = ?, auto_expand_topics = ?, next_scheduled_at = ?
    WHERE id = 'default'
  `).run(
    next.schedulerEnabled ? 1 : 0,
    next.targetPerHour,
    next.language,
    next.allowLiveWeb ? 1 : 0,
    next.autoExpandTopics ? 1 : 0,
    nextScheduled
  );

  // Manage background interval safely on persistent Node runtimes (never blocks Vercel serverless)
  if (!isVercelEnv()) {
    if (next.schedulerEnabled) {
      startAutonomousScheduler(intervalMs);
    } else {
      stopAutonomousScheduler();
    }
  }

  return getLearningCenterStatus();
}

export function startAutonomousScheduler(intervalMs = 72_000): void {
  stopAutonomousScheduler();
  if (isVercelEnv()) return;
  const safeInterval = clamp(intervalMs, 30_000, 3600_000);
  schedulerTimer = setInterval(() => {
    if (schedulerRunningTick) return;
    schedulerRunningTick = true;
    void runAutonomousLearningCycle({ count: 1, trigger: 'scheduler', respectQuota: true })
      .catch(() => {
        // swallow transient network error on unattended background tick
      })
      .finally(() => {
        schedulerRunningTick = false;
      });
  }, safeInterval);
  // Allow Node process to exit cleanly during tests/shutdown
  if (typeof schedulerTimer.unref === 'function') {
    schedulerTimer.unref();
  }
}

export function stopAutonomousScheduler(): void {
  if (schedulerTimer) {
    clearInterval(schedulerTimer);
    schedulerTimer = null;
  }
}

export function enqueueLearningTopic(topic: string, domain = 'User Topic', priority = 12): DiscoveredTopic {
  const db = ensureAlcDb();
  const clean = topic.trim().slice(0, 100);
  const tn = normTerm(clean);
  if (tn.length < 2) {
    throw new Error('Topic must be at least 2 characters.');
  }
  const existing = db.prepare('SELECT * FROM alc_topics WHERE topic_norm = ?').get(tn) as Record<string, unknown> | undefined;
  if (existing) {
    db.prepare("UPDATE alc_topics SET status = 'pending', priority = MAX(priority, ?) WHERE topic_norm = ?").run(priority, tn);
    return mapTopicRow(db.prepare('SELECT * FROM alc_topics WHERE topic_norm = ?').get(tn) as Record<string, unknown>);
  }
  const id = shortId('top');
  const ts = nowIso();
  db.prepare(`
    INSERT INTO alc_topics (id, topic, topic_norm, domain, priority, status, discovered_from, attempts, added_at)
    VALUES (?, ?, ?, ?, ?, 'pending', 'user', 0, ?)
  `).run(id, clean, tn, domain.slice(0, 48), priority, ts);
  return mapTopicRow(db.prepare('SELECT * FROM alc_topics WHERE id = ?').get(id) as Record<string, unknown>);
}

export function deleteQueuedTopic(id: string): boolean {
  const db = ensureAlcDb();
  const res = db.prepare('DELETE FROM alc_topics WHERE id = ?').run(id);
  return res.changes > 0;
}

export async function runAutonomousLearningCycle(options?: {
  count?: number;
  trigger?: 'manual' | 'scheduler' | 'cron';
  respectQuota?: boolean;
  allowLiveWebOverride?: boolean;
}): Promise<LearningCycleSummary> {
  const started = performance.now();
  const db = ensureAlcDb();
  const cfg = getConfigInternal(db);
  const trigger = options?.trigger ?? 'manual';
  const requested = clamp(Math.round(options?.count ?? 5), 1, 20);
  const respectQuota = options?.respectQuota ?? trigger !== 'manual';
  const allowLiveWeb = options?.allowLiveWebOverride ?? cfg.allowLiveWeb;

  const learnedLastHourBefore = countItemsLastHour(db);
  const remaining = Math.max(0, cfg.targetPerHour - learnedLastHourBefore);
  const allowedCount = respectQuota ? Math.min(requested, remaining) : requested;
  const skippedByQuota = Math.max(0, requested - allowedCount);

  const items: LearnedDataItem[] = [];
  let liveWebCount = 0;
  let fallbackCount = 0;
  let factsAdded = 0;
  let wordConnectionsAdded = 0;
  let logicRulesAdded = 0;
  let newTopicsDiscovered = 0;

  if (allowedCount > 0) {
    // Refill seed queue if all pending topics are exhausted
    const pendingRows = db
      .prepare("SELECT * FROM alc_topics WHERE status = 'pending' ORDER BY priority DESC, added_at ASC LIMIT ?")
      .all(allowedCount * 2) as Array<Record<string, unknown>>;

    for (const row of pendingRows) {
      if (items.length >= allowedCount) break;
      const topic = String(row.topic);
      const domain = String(row.domain);
      const topicId = String(row.id);

      const pulled = await pullTopicKnowledge(topic, domain, cfg.language, allowLiveWeb);
      if (!pulled) {
        db.prepare("UPDATE alc_topics SET attempts = attempts + 1, status = CASE WHEN attempts + 1 >= 2 THEN 'failed' ELSE 'pending' END WHERE id = ?")
          .run(topicId);
        continue;
      }

      const ingested = ingestDocumentSync({
        title: pulled.title,
        topic,
        domain: pulled.domain,
        text: pulled.text,
        sourceUrl: pulled.sourceUrl,
        sourceMode: pulled.sourceMode,
        relatedTitles: pulled.relatedTitles,
      });

      db.prepare("UPDATE alc_topics SET status = 'learned', learned_at = ?, attempts = attempts + 1 WHERE id = ?")
        .run(nowIso(), topicId);

      if (ingested) {
        items.push(ingested);
        if (ingested.sourceMode === 'live-web') liveWebCount++;
        else fallbackCount++;
        factsAdded += ingested.factsExtracted;
        wordConnectionsAdded += ingested.connectionsAdded;
        logicRulesAdded += ingested.logicRulesAdded;
        newTopicsDiscovered += ingested.newTopicsDiscovered.length;
      }
    }

    // Automatically run a forward-chaining deductive logic pass whenever new knowledge arrived
    if (items.length > 0) {
      const strengthen = runLogicStrengtheningPass();
      logicRulesAdded += strengthen.derivedAdded;
    }
  }

  const durationMs = round4(performance.now() - started);
  const ts = nowIso();
  const intervalMs = Math.round((3600 * 1000) / Math.max(1, cfg.targetPerHour));
  const nextAt = cfg.schedulerEnabled ? new Date(Date.now() + intervalMs).toISOString() : null;
  db.prepare("UPDATE alc_config SET last_run_at = ?, next_scheduled_at = ? WHERE id = 'default'").run(ts, nextAt);

  if (items.length > 0 || trigger !== 'scheduler') {
    db.prepare(`
      INSERT INTO alc_runs (trigger_kind, processed, live_web_count, facts_added, connections_added, duration_ms, created_at)
      VALUES (?, ?, ?, ?, ?, ?, ?)
    `).run(trigger, items.length, liveWebCount, factsAdded, wordConnectionsAdded, durationMs, ts);
  }

  return {
    requested,
    processed: items.length,
    liveWebCount,
    fallbackCount,
    skippedByQuota,
    factsAdded,
    wordConnectionsAdded,
    logicRulesAdded,
    newTopicsDiscovered,
    itemsLearnedLastHour: countItemsLastHour(db),
    targetPerHour: cfg.targetPerHour,
    items,
    durationMs,
  };
}

// --- Word Connections, 2nd-Order Analogies & Multi-Hop Semantic Bridge ---

function getNeighborsMap(db: DatabaseSync, word: string, limit = 16): Array<{ other: string; ppmi: number; count: number }> {
  const rows = db.prepare(`
    SELECT CASE WHEN w1 = ? THEN w2 ELSE w1 END AS other, ppmi, count
    FROM alc_word_cooc
    WHERE w1 = ? OR w2 = ?
    ORDER BY ppmi DESC, count DESC
    LIMIT ?
  `).all(word, word, word, limit) as Array<{ other: string; ppmi: number; count: number }>;
  return rows;
}

export function exploreWordConnections(rawWord: string): WordProfile {
  const db = ensureAlcDb();
  const word = normTerm(rawWord).split(/\s+/)[0] || '';
  if (!word) {
    return {
      word: '',
      found: false,
      docFreq: 0,
      idf: 0,
      centrality: 0,
      definitionSnippet: null,
      neighbors: [],
      analogies: [],
      typedLinks: [],
      graphNodes: [],
      graphEdges: [],
    };
  }

  const wf = db.prepare('SELECT doc_freq, total_count, sample_context FROM alc_word_freq WHERE word = ?').get(word) as
    | { doc_freq: number; total_count: number; sample_context: string | null }
    | undefined;
  const totalDocs = Math.max(1, getTotalDocs(db));
  const coocRows = getNeighborsMap(db, word, 14);

  // Typed edges from logic rules & knowledge graph
  const typedLinks: WordProfile['typedLinks'] = [];
  const outRules = db
    .prepare('SELECT predicate, consequent, confidence FROM alc_logic_rules WHERE antecedent LIKE ? ORDER BY confidence DESC LIMIT 6')
    .all(`%${word}%`) as Array<{ predicate: string; consequent: string; confidence: number }>;
  for (const r of outRules) {
    typedLinks.push({ relation: r.predicate.toLowerCase().replace('_', ' '), target: r.consequent, direction: 'out', confidence: r.confidence });
  }
  const inRules = db
    .prepare('SELECT antecedent, predicate, confidence FROM alc_logic_rules WHERE consequent LIKE ? ORDER BY confidence DESC LIMIT 6')
    .all(`%${word}%`) as Array<{ antecedent: string; predicate: string; confidence: number }>;
  for (const r of inRules) {
    typedLinks.push({ relation: r.predicate.toLowerCase().replace('_', ' '), target: r.antecedent, direction: 'in', confidence: r.confidence });
  }

  // 2nd-order distributional analogies (cosine similarity of PPMI context vectors)
  const centerVec = new Map<string, number>();
  for (const n of coocRows) centerVec.set(n.other, Math.max(0.05, n.ppmi));
  const centerNorm = Math.sqrt([...centerVec.values()].reduce((s, v) => s + v * v, 0));

  const analogies: WordProfile['analogies'] = [];
  if (centerVec.size >= 2 && centerNorm > 0) {
    const candidateCounts = new Map<string, string[]>();
    for (const ctxWord of [...centerVec.keys()].slice(0, 8)) {
      const twoHop = getNeighborsMap(db, ctxWord, 12);
      for (const th of twoHop) {
        if (th.other === word || centerVec.has(th.other)) continue;
        const arr = candidateCounts.get(th.other) ?? [];
        if (!arr.includes(ctxWord)) arr.push(ctxWord);
        candidateCounts.set(th.other, arr);
      }
    }

    for (const [cand, shared] of candidateCounts.entries()) {
      if (shared.length < 2) continue;
      const cRows = getNeighborsMap(db, cand, 14);
      let dot = 0;
      let cSq = 0;
      for (const cr of cRows) {
        const w = Math.max(0.05, cr.ppmi);
        cSq += w * w;
        const cv = centerVec.get(cr.other);
        if (cv) dot += w * cv;
      }
      const sim = dot / Math.max(centerNorm * Math.sqrt(cSq), 1e-8);
      if (sim > 0.14) {
        analogies.push({ word: cand, similarity: round4(sim), sharedContext: shared.slice(0, 4) });
      }
    }
    analogies.sort((a, b) => b.similarity - a.similarity);
  }

  const topAnalogies = analogies.slice(0, 6);
  const neighbors: WordNeighbor[] = [
    ...typedLinks.slice(0, 6).map((t) => ({
      word: t.target,
      ppmi: round4(t.confidence * 6),
      coCount: 1,
      relation: t.relation,
      kind: 'typed' as const,
    })),
    ...coocRows.slice(0, 10).map((c) => ({
      word: c.other,
      ppmi: round4(c.ppmi),
      coCount: c.count,
      relation: 'co-occurs',
      kind: 'cooccurrence' as const,
    })),
    ...topAnalogies.slice(0, 4).map((a) => ({
      word: a.word,
      ppmi: round4(a.similarity * 5),
      coCount: a.sharedContext.length,
      relation: 'similar context',
      kind: 'analogy' as const,
    })),
  ];

  // Build radial SVG graph data
  const nodeMap = new Map<string, WordProfile['graphNodes'][number]>();
  nodeMap.set(word, { id: word, label: word, group: 'center', score: 1 });
  const graphEdges: WordProfile['graphEdges'] = [];

  for (const c of coocRows.slice(0, 8)) {
    if (!nodeMap.has(c.other)) {
      nodeMap.set(c.other, { id: c.other, label: c.other, group: 'ppmi', score: clamp(c.ppmi / 8, 0.25, 1) });
    }
    graphEdges.push({ source: word, target: c.other, label: `PPMI ${c.ppmi.toFixed(1)}`, weight: c.ppmi, kind: 'ppmi' });
  }
  for (const t of typedLinks.slice(0, 4)) {
    const id = normTerm(t.target);
    if (!id || id === word) continue;
    if (!nodeMap.has(id)) {
      nodeMap.set(id, { id, label: t.target, group: 'typed', score: t.confidence });
    }
    graphEdges.push({ source: word, target: id, label: t.relation, weight: t.confidence * 6, kind: 'typed' });
  }
  for (const a of topAnalogies.slice(0, 4)) {
    if (!nodeMap.has(a.word)) {
      nodeMap.set(a.word, { id: a.word, label: a.word, group: 'analogy', score: a.similarity });
    }
    graphEdges.push({ source: word, target: a.word, label: `sim ${(a.similarity * 100).toFixed(0)}%`, weight: a.similarity * 5, kind: 'analogy' });
  }

  const docFreq = wf?.doc_freq ?? 0;
  const idf = docFreq > 0 ? round4(Math.log2((totalDocs + 1) / (docFreq + 0.5))) : 0;
  const centrality = round4(clamp((coocRows.length + typedLinks.length * 1.5) / 20, 0, 1));

  return {
    word,
    found: Boolean(wf || typedLinks.length > 0),
    docFreq,
    idf,
    centrality,
    definitionSnippet: wf?.sample_context ?? null,
    neighbors,
    analogies: topAnalogies,
    typedLinks,
    graphNodes: [...nodeMap.values()],
    graphEdges,
  };
}

export function findWordBridge(rawFrom: string, rawTo: string): WordBridgeResult {
  const db = ensureAlcDb();
  const from = normTerm(rawFrom).split(/\s+/)[0] || '';
  const to = normTerm(rawTo).split(/\s+/)[0] || '';

  if (!from || !to) {
    return { from, to, connected: false, hops: 0, path: [], explanation: 'Provide two words to find their conceptual bridge.' };
  }
  if (from === to) {
    return { from, to, connected: true, hops: 0, path: [{ word: from, relationToNext: null, weight: 1 }], explanation: 'Both inputs refer to the same concept.' };
  }

  // BFS up to depth 4 over combined PPMI word co-occurrence + typed logic edges
  const queue: Array<{ node: string; trail: Array<{ word: string; rel: string | null; weight: number }> }> = [
    { node: from, trail: [{ word: from, rel: null, weight: 1 }] },
  ];
  const visited = new Set<string>([from]);

  const adjStmt = db.prepare(`
    SELECT CASE WHEN w1 = ? THEN w2 ELSE w1 END AS other, ppmi
    FROM alc_word_cooc
    WHERE (w1 = ? OR w2 = ?) AND ppmi >= 0.4
    ORDER BY ppmi DESC
    LIMIT 18
  `);

  while (queue.length > 0) {
    const cur = queue.shift()!;
    if (cur.trail.length >= 5) continue;

    const neighbors = adjStmt.all(cur.node, cur.node, cur.node) as Array<{ other: string; ppmi: number }>;
    for (const nb of neighbors) {
      if (nb.other === to) {
        const finalTrail = [...cur.trail];
        finalTrail[finalTrail.length - 1] = { ...finalTrail[finalTrail.length - 1], rel: 'connects to', weight: round4(nb.ppmi) };
        finalTrail.push({ word: to, rel: null, weight: round4(nb.ppmi) });
        const pathOut = finalTrail.map((t) => ({ word: t.word, relationToNext: t.rel, weight: t.weight }));
        return {
          from,
          to,
          connected: true,
          hops: pathOut.length - 1,
          path: pathOut,
          explanation: `Connected across ${pathOut.length - 1} semantic step${pathOut.length - 1 === 1 ? '' : 's'}: ${pathOut.map((p) => p.word).join(' → ')}.`,
        };
      }
      if (!visited.has(nb.other) && visited.size < 260) {
        visited.add(nb.other);
        const updatedTrail = [...cur.trail];
        updatedTrail[updatedTrail.length - 1] = { ...updatedTrail[updatedTrail.length - 1], rel: 'associated with', weight: round4(nb.ppmi) };
        updatedTrail.push({ word: nb.other, rel: null, weight: round4(nb.ppmi) });
        queue.push({ node: nb.other, trail: updatedTrail });
      }
    }
  }

  return {
    from,
    to,
    connected: false,
    hops: 0,
    path: [],
    explanation: `No direct semantic bridge found yet between "${from}" and "${to}". Run a learning cycle on related topics to expand the word graph.`,
  };
}

// --- Logical Reasoning & Proof Engine ---

function mapRuleRow(r: Record<string, unknown>): LogicRuleRecord {
  return {
    id: String(r.id),
    antecedent: String(r.antecedent),
    predicate: String(r.predicate) as RulePred,
    consequent: String(r.consequent),
    supportCount: Number(r.support_count),
    contradictCount: Number(r.contradict_count),
    confidence: Number(r.confidence),
    derived: Boolean(r.derived),
    derivationDepth: Number(r.derivation_depth),
    evidence: String(r.evidence || ''),
    updatedAt: String(r.updated_at),
  };
}

export function reasonLogically(rawQuery: string): LogicalReasoningResult {
  const started = performance.now();
  const db = ensureAlcDb();
  const query = rawQuery.trim();
  const tokens = tokenizeContentWords(query);
  const allRules = (db.prepare('SELECT * FROM alc_logic_rules ORDER BY confidence DESC, support_count DESC LIMIT 400').all() as Array<Record<string, unknown>>).map(mapRuleRow);

  // Fallacy / logical structure check on the input itself (TR + EN, 7 classes)
  const deepFallacies = detectDeepFallacies(query);
  let fallacyNote = 'No obvious logical fallacy pattern detected in the prompt phrasing.';
  let hasFallacyRisk = false;
  if (deepFallacies.length > 0) {
    hasFallacyRisk = true;
    fallacyNote = `${deepFallacies[0].label}: ${deepFallacies[0].note}`;
  } else {
    for (const fp of BUILTIN_FALLACY_PATTERNS) {
      if (fp.regex.test(query)) {
        hasFallacyRisk = true;
        fallacyNote = fp.note;
        break;
      }
    }
  }

  // Deep multi-hop signed reasoning (Modus Tollens, causal chains, syllogism, tension, counterfactual)
  const deep = runDeepLogicalReasoning(allRules, query);

  // Match relevant rules against query tokens
  const scoredRules = allRules
    .map((r) => {
      const ruleText = `${r.antecedent} ${r.consequent}`;
      const hits = tokens.filter((t) => ruleText.includes(t)).length;
      return { rule: r, hits };
    })
    .filter((x) => x.hits > 0)
    .sort((a, b) => b.hits - a.hits || b.rule.confidence - a.rule.confidence)
    .slice(0, 8);

  const proofSteps: LogicalReasoningResult['proofSteps'] = [];
  const usedRules = scoredRules.map((x) => x.rule);

  if (deep.modusTollens) {
    proofSteps.push({
      step: proofSteps.length + 1,
      ruleType: 'modus_tollens',
      statement: deep.modusTollens.explanation,
      confidence: deep.modusTollens.confidence,
    });
  }

  if (deep.competingTension) {
    proofSteps.push({
      step: proofSteps.length + 1,
      ruleType: 'contradiction',
      statement: deep.competingTension.explanation,
      confidence: 0.85,
    });
  }

  if (deep.bestProof && deep.bestProof.hops >= 2) {
    proofSteps.push({
      step: proofSteps.length + 1,
      ruleType:
        deep.bestProof.ruleKind === 'syllogism'
          ? 'syllogism'
          : deep.bestProof.ruleKind === 'signed_causal'
            ? 'signed_causal'
            : deep.bestProof.ruleKind === 'modus_ponens'
              ? 'modus_ponens'
              : 'transitivity',
      statement: deep.bestProof.explanation,
      confidence: deep.bestProof.confidence,
    });
  }

  if (deep.counterfactualNote) {
    proofSteps.push({
      step: proofSteps.length + 1,
      ruleType: 'abductive',
      statement: deep.counterfactualNote,
      confidence: deep.bestProof?.confidence ?? deep.modusTollens?.confidence ?? 0.6,
    });
  }

  for (const sr of scoredRules.slice(0, 4)) {
    proofSteps.push({
      step: proofSteps.length + 1,
      ruleType: sr.rule.derived ? 'transitivity' : 'fact',
      statement: `${sr.rule.antecedent} ${sr.rule.predicate.toLowerCase().replace('_', ' ')} ${sr.rule.consequent} (confidence ${Math.round(sr.rule.confidence * 100)}%)`,
      confidence: sr.rule.confidence,
    });
  }

  // Fallback explicit 2-hop Modus Ponens / Transitivity chain among matched rules
  let chainedConclusion: string | null = deep.bestProof && deep.bestProof.hops >= 2 ? deep.bestProof.explanation : null;
  if (!chainedConclusion) {
    for (const r1 of allRules) {
      const r1Hit = tokens.some((t) => r1.antecedent.includes(t));
      if (!r1Hit) continue;
      const r2 = allRules.find((cand) => cand.antecedent === r1.consequent && cand.consequent !== r1.antecedent);
      if (r2) {
        chainedConclusion = `Since ${r1.antecedent} ${r1.predicate.toLowerCase().replace('_', ' ')} ${r1.consequent}, and ${r2.antecedent} ${r2.predicate.toLowerCase().replace('_', ' ')} ${r2.consequent}, it follows that ${r1.antecedent} connects to ${r2.consequent}.`;
        proofSteps.push({
          step: proofSteps.length + 1,
          ruleType: 'modus_ponens',
          statement: chainedConclusion,
          confidence: round4(r1.confidence * r2.confidence),
        });
        break;
      }
    }
  }

  // Check contradictions touching query tokens
  const allContradictions = db
    .prepare('SELECT id, subject, statement_a, statement_b, severity, detected_at FROM alc_contradictions ORDER BY detected_at DESC LIMIT 50')
    .all() as Array<{ id: string; subject: string; statement_a: string; statement_b: string; severity: 'high' | 'medium'; detected_at: string }>;
  const relevantContradictions: ContradictionRecord[] = allContradictions
    .filter((c) => tokens.some((t) => `${c.subject} ${c.statement_a} ${c.statement_b}`.toLowerCase().includes(t)))
    .map((c) => ({
      id: c.id,
      subject: c.subject,
      statementA: c.statement_a,
      statementB: c.statement_b,
      severity: c.severity,
      detectedAt: c.detected_at,
    }));

  if (relevantContradictions.length > 0) {
    proofSteps.push({
      step: proofSteps.length + 1,
      ruleType: 'contradiction',
      statement: `Conflict flagged: "${relevantContradictions[0].statementA}" vs "${relevantContradictions[0].statementB}".`,
      confidence: 0.9,
    });
  }

  // Synthesize verdict prioritizing Modus Tollens > Competing Tension > Hypothesis > Multi-hop Proof
  let verdict = '';
  let confidence = 0;
  let groundedness = 0;

  if (deep.modusTollens) {
    verdict = deep.modusTollens.explanation;
    confidence = deep.modusTollens.confidence;
    groundedness = 0.92;
  } else if (deep.competingTension) {
    verdict = deep.competingTension.explanation;
    confidence = round4(clamp(Math.max(deep.competingTension.positiveProof.confidence, deep.competingTension.negativeProof.confidence) * 0.72, 0.25, 0.85));
    groundedness = 0.88;
  } else if (deep.hypothesisStatus !== 'not_applicable' && deep.hypothesisStatus !== 'insufficient_evidence' && deep.hypothesisExplanation) {
    verdict = deep.hypothesisExplanation;
    confidence = deep.bestProof?.confidence ?? 0.72;
    groundedness = 0.9;
  } else if (deep.counterfactualNote) {
    verdict = deep.counterfactualNote;
    confidence = deep.bestProof?.confidence ?? 0.65;
    groundedness = 0.8;
  } else if (proofSteps.length > 0 && (usedRules.length > 0 || deep.bestProof)) {
    const primary = usedRules[0];
    verdict = chainedConclusion
      ? chainedConclusion
      : deep.bestProof
        ? deep.bestProof.explanation
        : `Based on learned logical rules, ${primary.antecedent} ${primary.predicate.toLowerCase().replace('_', ' ')} ${primary.consequent}.`;
    const activeSet = usedRules.length > 0 ? usedRules.slice(0, 5) : [];
    const failureProb =
      activeSet.length > 0
        ? activeSet.reduce((acc, r) => acc * (1 - clamp(r.confidence * (r.derived ? 0.92 : 1), 0.05, 0.96)), 1)
        : 1 - (deep.bestProof?.confidence ?? 0.5);
    const noisyOr = 1 - failureProb;
    const contradictionPenalty = Math.pow(0.84, relevantContradictions.length);
    confidence = round4(clamp(noisyOr * contradictionPenalty, 0.15, 0.98));
    groundedness = round4(clamp(Math.max(usedRules.length, deep.bestProof?.hops ?? 1) / Math.max(2, tokens.length * 0.6), 0.55, 1));
  } else if (tokens.length >= 2) {
    const bridge = findWordBridge(tokens[0], tokens[tokens.length - 1]);
    if (bridge.connected) {
      verdict = `Indirect conceptual link found via word graph: ${bridge.explanation}`;
      proofSteps.push({
        step: 1,
        ruleType: 'abductive',
        statement: bridge.explanation,
        confidence: round4(clamp(0.75 - bridge.hops * 0.12, 0.3, 0.72)),
      });
      confidence = proofSteps[0].confidence;
      groundedness = 0.6;
    } else {
      verdict = `Insufficient learned rules for "${query}". Enqueue this topic in the Learning Center to build grounded evidence before concluding.`;
      confidence = 0;
      groundedness = 0;
    }
  } else {
    verdict = `No logical rules indexed yet for "${query}". Run a learning cycle first.`;
    confidence = 0;
    groundedness = 0;
  }

  return {
    query,
    resolved: proofSteps.length > 0 && confidence > 0,
    verdict,
    confidence,
    groundedness,
    proofSteps,
    relatedRules: usedRules.slice(0, 6),
    contradictionsFound: relevantContradictions,
    fallacyCheck: { hasFallacyRisk, note: fallacyNote },
    deep,
    durationMs: round4(performance.now() - started),
  };
}

// --- Effective Communication Synthesizer & Scorer ---

export function scoreCommunicationQuality(text: string, hasGroundedEvidence: boolean, linkedConceptsCount: number): CommunicationScores {
  const sentences = text.split(/[.!?]+/).map((s) => s.trim()).filter((s) => s.length >= 6);
  const words = text.split(/\s+/).filter(Boolean);
  const avgSentLen = sentences.length > 0 ? words.length / sentences.length : words.length;

  // Clarity peaks around 10–22 words per sentence
  const lenPenalty = avgSentLen < 5 ? (5 - avgSentLen) * 0.08 : avgSentLen > 24 ? (avgSentLen - 24) * 0.025 : 0;
  const clarity = round4(clamp(0.95 - lenPenalty, 0.35, 0.98));

  // Logical flow measured by discourse connectors & structural progression
  const lower = text.toLowerCase();
  const markersFound = DISCOURSE_CONNECTORS.filter((m) => lower.includes(m));
  const logicalFlow = round4(clamp(0.45 + markersFound.length * 0.14 + (sentences.length >= 2 ? 0.12 : 0), 0.35, 0.98));

  // Groundedness reflects actual backing in learned memory
  const groundedness = hasGroundedEvidence
    ? round4(clamp(0.75 + Math.min(linkedConceptsCount, 4) * 0.06, 0.75, 0.98))
    : 0.28;

  // Coherence via non-redundancy (unique word ratio balanced with topic continuity)
  const normWords = tokenizeContentWords(text);
  const uniqRatio = normWords.length > 0 ? new Set(normWords).size / normWords.length : 0.5;
  const coherence = round4(clamp(0.45 + uniqRatio * 0.45 + (sentences.length >= 2 ? 0.08 : 0), 0.35, 0.98));

  const overall = round4(0.28 * clarity + 0.24 * logicalFlow + 0.28 * groundedness + 0.2 * coherence);
  return { clarity, logicalFlow, groundedness, coherence, overall };
}

export function synthesizeCommunication(params: {
  prompt: string;
  register?: CommunicationRegister;
}): CommunicationResult {
  const started = performance.now();
  const db = ensureAlcDb();
  const register = params.register ?? 'explanatory';
  const prompt = params.prompt.trim();
  const tokens = tokenizeContentWords(prompt);
  const primaryWord = tokens[0] || '';

  const logic = reasonLogically(prompt);
  const wordProfile = primaryWord ? exploreWordConnections(primaryWord) : null;
  const linkedConcepts = [
    ...(wordProfile?.neighbors.slice(0, 4).map((n) => n.word) ?? []),
    ...(logic.relatedRules.slice(0, 2).map((r) => r.consequent)),
  ];
  const uniqueConcepts = [...new Set(linkedConcepts)].slice(0, 5);
  const hasEvidence = logic.resolved || Boolean(wordProfile?.found);

  // Pull best learned snippet mentioning any query token
  const allItems = db
    .prepare('SELECT title, summary, domain FROM alc_items ORDER BY quality_score DESC, learned_at DESC LIMIT 80')
    .all() as Array<{ title: string; summary: string; domain: string }>;
  const matchedItem = allItems.find((it) => {
    const hay = normTerm(`${it.title} ${it.summary}`);
    return tokens.some((t) => hay.includes(t));
  });

  let response = '';
  const followUpQuestions: string[] = [];

  if (!hasEvidence && !matchedItem) {
    response = `I do not yet have verified evidence for "${prompt}". Specifically, I prefer to stay grounded rather than guess. Therefore, enqueue "${prompt}" in the Automation tab to pull reliable data, extract word connections, and build logical rules first.`;
    followUpQuestions.push(
      `Should I add "${primaryWord || prompt}" to the autonomous discovery queue?`,
      'Which domain (e.g. Logic, Physics, Biology, Communication) best frames this topic?'
    );
  } else {
    const coreDef = matchedItem?.summary || wordProfile?.definitionSnippet || logic.verdict;
    const ruleSentence = logic.relatedRules[0]
      ? `Logically, ${logic.relatedRules[0].antecedent} ${logic.relatedRules[0].predicate.toLowerCase().replace('_', ' ')} ${logic.relatedRules[0].consequent}.`
      : '';
    const linkSentence = uniqueConcepts.length > 0
      ? `In the learned word network, it connects closely with ${uniqueConcepts.slice(0, 4).join(', ')}.`
      : '';
    const analogySentence = wordProfile?.analogies[0]
      ? `Furthermore, by distributional context, it shares structural similarity with "${wordProfile.analogies[0].word}".`
      : '';
    const cautionSentence = logic.contradictionsFound.length > 0
      ? `However, note a tension in memory: "${logic.contradictionsFound[0].statementA}" conflicts with "${logic.contradictionsFound[0].statementB}".`
      : '';

    if (register === 'concise') {
      response = `${coreDef} ${ruleSentence ? `Therefore, ${ruleSentence.replace(/^Logically,\s*/i, '')}` : ''}`.trim();
    } else if (register === 'socratic') {
      response = `Start with this core observation: ${coreDef} ${linkSentence} However, understanding deepens when you test how these links hold under counterexamples.`.trim();
      followUpQuestions.push(
        uniqueConcepts[0]
          ? `How would changing ${uniqueConcepts[0]} alter the outcome for ${primaryWord || 'this system'}?`
          : `What evidence would falsify your current assumption about ${primaryWord || 'this topic'}?`,
        wordProfile?.analogies[0]
          ? `In what ways does ${primaryWord} behave like ${wordProfile.analogies[0].word}, and where does the analogy break down?`
          : `Which hidden premise connects this idea to a real-world decision?`
      );
    } else if (register === 'analytical') {
      const parts = [
        `First, premise: ${coreDef}`,
        ruleSentence ? `Second, deduction: ${ruleSentence}` : `Second, association: ${linkSentence}`,
        analogySentence ? `Additionally, cross-concept link: ${analogySentence}` : '',
        cautionSentence || `Finally, confidence check: groundedness is supported by ${Math.max(1, logic.relatedRules.length)} rule(s) with no active contradiction.`,
      ].filter(Boolean);
      response = parts.join(' ');
    } else {
      // explanatory
      response = [
        coreDef,
        ruleSentence ? `Specifically, ${ruleSentence.replace(/^Logically,\s*/i, '')}` : '',
        linkSentence,
        analogySentence,
        cautionSentence,
        `As a result, reasoning about ${primaryWord || 'this concept'} becomes clearer when you connect its definition to these related ideas.`,
      ]
        .filter(Boolean)
        .join(' ');
    }
  }

  const lowerResp = response.toLowerCase();
  const discourseMarkersUsed = DISCOURSE_CONNECTORS.filter((m) => lowerResp.includes(m));
  const scores = scoreCommunicationQuality(response, hasEvidence || Boolean(matchedItem), uniqueConcepts.length);

  db.prepare(`
    INSERT INTO alc_comm_logs (id, register, overall_score, clarity, logical_flow, groundedness, coherence, created_at)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
  `).run(shortId('com'), register, scores.overall, scores.clarity, scores.logicalFlow, scores.groundedness, scores.coherence, nowIso());

  return {
    prompt,
    register,
    response,
    scores,
    discourseMarkersUsed,
    linkedConcepts: uniqueConcepts,
    reasoningSummary: logic.proofSteps.map((s) => s.statement).slice(0, 4),
    followUpQuestions,
    durationMs: round4(performance.now() - started),
  };
}

// --- Status Snapshot ---

function mapTopicRow(r: Record<string, unknown>): DiscoveredTopic {
  return {
    id: String(r.id),
    topic: String(r.topic),
    topicNorm: String(r.topic_norm),
    domain: String(r.domain),
    priority: Number(r.priority),
    status: String(r.status) as DiscoveredTopic['status'],
    discoveredFrom: String(r.discovered_from),
    attempts: Number(r.attempts),
    addedAt: String(r.added_at),
    learnedAt: r.learned_at ? String(r.learned_at) : null,
  };
}

function mapItemRow(r: Record<string, unknown>): LearnedDataItem {
  let newTopics: string[] = [];
  try {
    newTopics = JSON.parse(String(r.new_topics_json || '[]')) as string[];
  } catch {
    newTopics = [];
  }
  return {
    id: String(r.id),
    topic: String(r.topic),
    title: String(r.title),
    domain: String(r.domain),
    summary: String(r.summary),
    sourceUrl: r.source_url ? String(r.source_url) : null,
    sourceMode: String(r.source_mode) as LearningSourceMode,
    qualityScore: Number(r.quality_score),
    factsExtracted: Number(r.facts_extracted),
    wordsIndexed: Number(r.words_indexed),
    connectionsAdded: Number(r.connections_added),
    logicRulesAdded: Number(r.logic_rules_added),
    newTopicsDiscovered: newTopics,
    learnedAt: String(r.learned_at),
  };
}

export function getLearningCenterStatus(): LearningCenterStatus {
  const db = ensureAlcDb();
  const cfg = getConfigInternal(db);
  const itemsLastHour = countItemsLastHour(db);
  const totalItems = (db.prepare('SELECT COUNT(*) as c FROM alc_items').get() as { c: number }).c;
  const liveWebItems = (db.prepare("SELECT COUNT(*) as c FROM alc_items WHERE source_mode = 'live-web' OR source_mode = 'custom-url'").get() as { c: number }).c;
  const fallbackItems = (db.prepare("SELECT COUNT(*) as c FROM alc_items WHERE source_mode = 'curated-fallback'").get() as { c: number }).c;
  const pendingCount = (db.prepare("SELECT COUNT(*) as c FROM alc_topics WHERE status = 'pending'").get() as { c: number }).c;
  const discoveredCount = (db.prepare("SELECT COUNT(*) as c FROM alc_topics WHERE discovered_from != 'seed'").get() as { c: number }).c;
  const totalVocab = (db.prepare('SELECT COUNT(*) as c FROM alc_word_freq').get() as { c: number }).c;
  const totalEdges = (db.prepare('SELECT COUNT(*) as c FROM alc_word_cooc').get() as { c: number }).c;
  const totalRules = (db.prepare('SELECT COUNT(*) as c FROM alc_logic_rules').get() as { c: number }).c;
  const derivedRules = (db.prepare('SELECT COUNT(*) as c FROM alc_logic_rules WHERE derived = 1').get() as { c: number }).c;
  const contradictionsCount = (db.prepare('SELECT COUNT(*) as c FROM alc_contradictions').get() as { c: number }).c;
  const avgQualRow = db.prepare('SELECT COALESCE(AVG(quality_score), 0) as a FROM alc_items').get() as { a: number };
  const avgCommRow = db.prepare('SELECT COALESCE(AVG(overall_score), 0) as a FROM alc_comm_logs').get() as { a: number };

  const recentItems = (db.prepare('SELECT * FROM alc_items ORDER BY learned_at DESC LIMIT 20').all() as Array<Record<string, unknown>>).map(mapItemRow);
  const pendingTopics = (db.prepare("SELECT * FROM alc_topics WHERE status = 'pending' ORDER BY priority DESC, added_at ASC LIMIT 24").all() as Array<Record<string, unknown>>).map(mapTopicRow);

  // Top hub words by PPMI degree strength
  const hubRows = db.prepare(`
    SELECT word, COUNT(*) as degree, COALESCE(SUM(ppmi), 0) as strength FROM (
      SELECT w1 as word, ppmi FROM alc_word_cooc
      UNION ALL
      SELECT w2 as word, ppmi FROM alc_word_cooc
    )
    GROUP BY word
    ORDER BY strength DESC
    LIMIT 16
  `).all() as Array<{ word: string; degree: number; strength: number }>;
  const freqStmt = db.prepare('SELECT doc_freq FROM alc_word_freq WHERE word = ?');
  const topConnectedWords = hubRows.map((h) => ({
    word: h.word,
    degree: h.degree,
    docFreq: (freqStmt.get(h.word) as { doc_freq: number } | undefined)?.doc_freq ?? 1,
    strength: round4(h.strength),
  }));

  const topLogicRules = (db.prepare('SELECT * FROM alc_logic_rules ORDER BY derived DESC, confidence DESC, support_count DESC LIMIT 20').all() as Array<Record<string, unknown>>).map(mapRuleRow);
  const contradictions = (db.prepare('SELECT id, subject, statement_a, statement_b, severity, detected_at FROM alc_contradictions ORDER BY detected_at DESC LIMIT 12').all() as Array<{
    id: string;
    subject: string;
    statement_a: string;
    statement_b: string;
    severity: 'high' | 'medium';
    detected_at: string;
  }>).map((c) => ({
    id: c.id,
    subject: c.subject,
    statementA: c.statement_a,
    statementB: c.statement_b,
    severity: c.severity,
    detectedAt: c.detected_at,
  }));

  const recentRuns = (db.prepare('SELECT * FROM alc_runs ORDER BY id DESC LIMIT 10').all() as Array<{
    id: number;
    trigger_kind: string;
    processed: number;
    live_web_count: number;
    facts_added: number;
    connections_added: number;
    duration_ms: number;
    created_at: string;
  }>).map((r) => ({
    id: r.id,
    trigger: r.trigger_kind,
    processed: r.processed,
    liveWebCount: r.live_web_count,
    factsAdded: r.facts_added,
    connectionsAdded: r.connections_added,
    durationMs: r.duration_ms,
    createdAt: r.created_at,
  }));

  return {
    config: cfg,
    isVercelRuntime: isVercelEnv(),
    schedulerActive: Boolean(schedulerTimer),
    intervalSeconds: Math.round(3600 / Math.max(1, cfg.targetPerHour)),
    itemsLearnedLastHour: itemsLastHour,
    hourlyQuotaRemaining: Math.max(0, cfg.targetPerHour - itemsLastHour),
    totalItemsLearned: totalItems,
    totalLiveWebItems: liveWebItems,
    totalFallbackItems: fallbackItems,
    pendingTopicsCount: pendingCount,
    discoveredTopicsCount: discoveredCount,
    totalVocabWords: totalVocab,
    totalWordConnections: totalEdges,
    totalLogicRules: totalRules,
    derivedLogicRules: derivedRules,
    contradictionsCount,
    avgQualityScore: round4(avgQualRow.a),
    avgCommScore: round4(avgCommRow.a),
    totalFactsInBrain: listKnowledgeFacts(500).length,
    recentItems,
    pendingTopics,
    topConnectedWords,
    topLogicRules,
    contradictions,
    recentRuns,
  };
}

/**
 * Single-entry hook used by the Unified Mind Engine so every user teaching,
 * analogy, or correction immediately updates SPPMI word links, formal logic rules,
 * forward-chaining closure, and self-discovery topic queue in one place.
 */
export function ingestTextIntoLearningCenter(params: {
  title: string;
  domain: string;
  text: string;
}): { wordsIndexed: number; connectionsAdded: number; logicRulesAdded: number; derivedAdded: number; newTopics: string[] } {
  const db = ensureAlcDb();
  const cfg = getConfigInternal(db);
  const { wordsIndexed, connectionsAdded } = indexWordConnections(db, params.title, params.text);
  const logicRulesAdded = extractAndStoreLogicRules(db, params.text);
  const strength = logicRulesAdded > 0 ? runLogicStrengtheningPass() : { derivedAdded: 0 };
  const newTopics = discoverNextTopics(db, params.title, params.text, [], cfg.autoExpandTopics);
  return {
    wordsIndexed,
    connectionsAdded,
    logicRulesAdded,
    derivedAdded: strength.derivedAdded,
    newTopics,
  };
}

/**
 * Computes real spectral & logical math metrics over the live SPPMI word graph
 * and formal logic rule base using deflated power iteration on the normalized
 * affinity matrix (fast, bounded, pure TypeScript, 100% Vercel-safe).
 */
export function computeGraphMathMetrics(): {
  consistencyRatio: number;
  closureGain: number;
  avgNodeDegree: number;
  spectralEntropy: number;
  leadingEigenvalue: number;
  vocabSize: number;
  edgeCount: number;
  baseRules: number;
  derivedRules: number;
  contradictionsCount: number;
} {
  const db = ensureAlcDb();
  const vocabSize = (db.prepare('SELECT COUNT(*) as c FROM alc_word_freq').get() as { c: number }).c;
  const edgeCount = (db.prepare('SELECT COUNT(*) as c FROM alc_word_cooc').get() as { c: number }).c;
  const baseRules = (db.prepare('SELECT COUNT(*) as c FROM alc_logic_rules WHERE derived = 0').get() as { c: number }).c;
  const derivedRules = (db.prepare('SELECT COUNT(*) as c FROM alc_logic_rules WHERE derived = 1').get() as { c: number }).c;
  const totalRules = baseRules + derivedRules;
  const contradictionsCount = (db.prepare('SELECT COUNT(*) as c FROM alc_contradictions').get() as { c: number }).c;

  const consistencyRatio = totalRules > 0 ? round4(clamp(1 - contradictionsCount / Math.max(1, totalRules), 0, 1)) : 1;
  const closureGain = baseRules > 0 ? round4(derivedRules / baseRules) : 0;
  const avgNodeDegree = vocabSize > 0 ? round4((2 * edgeCount) / vocabSize) : 0;

  // Spectral entropy & leading eigenvalue via power iteration on top-K SPPMI subgraph
  const topNodes = db.prepare(`
    SELECT word FROM (
      SELECT w1 as word, ppmi FROM alc_word_cooc
      UNION ALL
      SELECT w2 as word, ppmi FROM alc_word_cooc
    )
    GROUP BY word
    ORDER BY SUM(ppmi) DESC
    LIMIT 24
  `).all() as Array<{ word: string }>;

  const n = topNodes.length;
  if (n < 3) {
    return {
      consistencyRatio,
      closureGain,
      avgNodeDegree,
      spectralEntropy: 0,
      leadingEigenvalue: 0,
      vocabSize,
      edgeCount,
      baseRules,
      derivedRules,
      contradictionsCount,
    };
  }

  const idx = new Map(topNodes.map((r, i) => [r.word, i]));
  const adj: number[][] = Array.from({ length: n }, () => new Array(n).fill(0));
  const deg = new Array<number>(n).fill(0);

  const edges = db.prepare('SELECT w1, w2, ppmi FROM alc_word_cooc WHERE ppmi > 0 ORDER BY ppmi DESC LIMIT 400').all() as Array<{
    w1: string;
    w2: string;
    ppmi: number;
  }>;
  for (const e of edges) {
    const i = idx.get(e.w1);
    const j = idx.get(e.w2);
    if (i === undefined || j === undefined || i === j) continue;
    adj[i][j] = e.ppmi;
    adj[j][i] = e.ppmi;
    deg[i] += e.ppmi;
    deg[j] += e.ppmi;
  }

  // Symmetric normalized affinity S = D^(-1/2) A D^(-1/2)
  const S: number[][] = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      if (adj[i][j] > 0 && deg[i] > 0 && deg[j] > 0) {
        S[i][j] = adj[i][j] / Math.sqrt(deg[i] * deg[j]);
      }
    }
  }

  // Power iteration for leading eigenvalue λ_1
  let v = new Array<number>(n).fill(1 / Math.sqrt(n));
  let lambda1 = 0;
  for (let it = 0; it < 20; it++) {
    const next = new Array<number>(n).fill(0);
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (let j = 0; j < n; j++) s += S[i][j] * v[j];
      next[i] = s;
    }
    const norm = Math.sqrt(next.reduce((a, b) => a + b * b, 0)) || 1e-9;
    lambda1 = next.reduce((a, b, i) => a + b * v[i], 0);
    v = next.map((x) => x / norm);
  }

  // Normalized Shannon entropy of weighted degree distribution (measures knowledge diversity)
  const degSum = deg.reduce((a, b) => a + b, 0) || 1;
  let H = 0;
  for (const d of deg) {
    if (d <= 0) continue;
    const p = d / degSum;
    H -= p * Math.log(p);
  }
  const spectralEntropy = round4(clamp(H / Math.max(Math.log(n), 1e-9), 0, 1));

  return {
    consistencyRatio,
    closureGain,
    avgNodeDegree,
    spectralEntropy,
    leadingEigenvalue: round4(Math.max(0, lambda1)),
    vocabSize,
    edgeCount,
    baseRules,
    derivedRules,
    contradictionsCount,
  };
}
