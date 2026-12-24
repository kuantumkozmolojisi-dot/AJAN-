/**
 * Unified Mind Engine (Tek Merkezli Öğrenme, Mantık ve Matematiksel Kalibrasyon)
 *
 * Unifies all learning & reasoning pipelines into ONE coherent endpoint:
 * - Real multi-turn teaching, analogy inheritance & live contradiction correction (`nextGenBrain`)
 * - Knowledge graph triples & multi-hop inference (`selfLearningBrain`)
 * - Autonomous 50/hr discovery, SPPMI word graph & formal deductive logic (`autonomousLearningCenter`)
 * - Online Bayesian Calibration:
 *     * Brier Score: mean((p_hat - y)^2)
 *     * Expected Calibration Error (ECE) over 5 probability bins
 *     * Online Platt / Temperature Scaling (log-odds gradient update)
 *     * Noisy-OR evidence combination across independent channels (Graph, Logic, Word Network)
 *     * Beta-Binomial 95% Credible Interval & Spectral Graph Entropy
 */

import fs from 'node:fs';
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { resolveWritableDataPath } from './writableDataPath.ts';
import {
  clamp,
  murphyBrierDecomposition,
  roundN,
  runCoreMathAudit,
  safeLogit,
  safeSigmoid,
  wilsonScoreInterval,
  type MathAuditReport,
} from './mathCore.ts';
import {
  getNextGenState,
  processNextGenTurn,
  recordNextGenFeedback,
  resetNextGenSession,
  runRealWorldCurriculumBenchmark,
  type NextGenStateSnapshot,
} from './nextGenBrain.ts';
import {
  betaCredibleStats,
  computeGraphMathMetrics,
  enqueueLearningTopic,
  exploreWordConnections,
  getLearningCenterStatus,
  ingestTextIntoLearningCenter,
  reasonLogically,
  runAutonomousLearningCycle,
  runLogicStrengtheningPass,
  type LearningCenterStatus,
  type LogicalReasoningResult,
} from './autonomousLearningCenter.ts';
import { foldTurkish } from './selfLearningBrain.ts';

export interface CalibrationSnapshot {
  sampleCount: number;
  brierScore: number;
  reliability: number;
  resolution: number;
  uncertainty: number;
  ece: number;
  temperature: number;
  accuracy: number;
  accuracyCi: { ciLow: number; ciHigh: number };
  bins: Array<{ range: string; count: number; avgConf: number; avgAcc: number }>;
}

export interface UnifiedMathSnapshot {
  calibration: CalibrationSnapshot;
  consistencyRatio: number;
  closureGain: number;
  avgNodeDegree: number;
  spectralEntropy: number;
  leadingEigenvalue: number;
  betaPriorAlpha: number;
  betaPriorBeta: number;
  vocabSize: number;
  edgeCount: number;
  baseRules: number;
  derivedRules: number;
  contradictionsCount: number;
}

export interface UnifiedTurnEvidence {
  turnId: string;
  sessionId: string;
  kind: 'teach' | 'correction' | 'analogy' | 'answer' | 'discover' | 'unknown';
  content: string;
  rawConfidence: number;
  calibratedConfidence: number;
  noisyOrEvidence: number;
  credibleInterval: { ciLow: number; ciHigh: number };
  logicResult: LogicalReasoningResult | null;
  wordLinks: Array<{ word: string; weight: number; relation: string }>;
  factsLearned: number;
  logicRulesAdded: number;
  derivedAdded: number;
  newTopicsQueued: string[];
  reasoningSteps: string[];
  loraDeltaNorm: number | null;
  durationMs: number;
}

export interface UnifiedMindState {
  sessionId: string;
  chat: NextGenStateSnapshot;
  learning: LearningCenterStatus;
  math: UnifiedMathSnapshot;
}

// --- SQLite for Online Calibration ---

let umDb: DatabaseSync | null = null;
let umDbPath: string | null = null;

function resolveUmDbPath(): string {
  return resolveWritableDataPath('BRAIN_DB_PATH', 'self_brain.db');
}

function round4(n: number): number {
  return roundN(n, 4);
}

function logit(p: number): number {
  return safeLogit(p, 0.01);
}

function sigmoid(z: number): number {
  return safeSigmoid(z);
}

function ensureUmDb(): DatabaseSync {
  const target = resolveUmDbPath();
  if (umDb && umDbPath === target) return umDb;
  if (umDb) {
    try {
      umDb.close();
    } catch {
      // ignore close errors
    }
    umDb = null;
  }
  if (target !== ':memory:') {
    fs.mkdirSync(path.dirname(target), { recursive: true });
  }
  const db = new DatabaseSync(target);
  if (target !== ':memory:') {
    db.exec('PRAGMA journal_mode = WAL;');
  }
  db.exec(`
    CREATE TABLE IF NOT EXISTS um_calibration (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      turn_id TEXT NOT NULL,
      predicted_p REAL NOT NULL,
      outcome INTEGER NOT NULL,
      created_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS um_cal_params (
      id TEXT PRIMARY KEY,
      temperature REAL NOT NULL DEFAULT 1.0,
      updated_at TEXT NOT NULL
    );
  `);
  db.prepare(`
    INSERT OR IGNORE INTO um_cal_params (id, temperature, updated_at)
    VALUES ('default', 1.0, ?)
  `).run(new Date().toISOString());

  umDb = db;
  umDbPath = target;
  return db;
}

export function resetUnifiedMindForTests(customPath?: string): void {
  if (umDb) {
    try {
      umDb.close();
    } catch {
      // ignore
    }
  }
  umDb = null;
  umDbPath = null;
  if (customPath !== undefined) {
    process.env.BRAIN_DB_PATH = customPath;
  }
}

function getTemperature(db: DatabaseSync): number {
  const row = db.prepare("SELECT temperature FROM um_cal_params WHERE id = 'default'").get() as { temperature: number } | undefined;
  return clamp(row?.temperature ?? 1.0, 0.45, 2.5);
}

function applyTemperatureCalibration(rawP: number, temperature: number): number {
  return round4(clamp(sigmoid(logit(rawP) / Math.max(0.45, temperature)), 0.02, 0.98));
}

export function computeCalibrationSnapshot(): CalibrationSnapshot {
  const db = ensureUmDb();
  const temperature = getTemperature(db);
  const rows = db
    .prepare('SELECT predicted_p, outcome FROM um_calibration ORDER BY id DESC LIMIT 300')
    .all() as Array<{ predicted_p: number; outcome: number }>;

  const n = rows.length;
  const binEdges = [0, 0.2, 0.4, 0.6, 0.8, 1.01];
  const bins = Array.from({ length: 5 }, (_, i) => ({
    range: `${i * 20}–${(i + 1) * 20}%`,
    count: 0,
    sumConf: 0,
    sumAcc: 0,
  }));

  if (n === 0) {
    return {
      sampleCount: 0,
      brierScore: 0,
      reliability: 0,
      resolution: 0,
      uncertainty: 0,
      ece: 0,
      temperature: round4(temperature),
      accuracy: 0,
      accuracyCi: { ciLow: 0, ciHigh: 1 },
      bins: bins.map((b) => ({ range: b.range, count: 0, avgConf: 0, avgAcc: 0 })),
    };
  }

  let correctSum = 0;
  const pairs: Array<{ p: number; y: 0 | 1 }> = [];
  for (const r of rows) {
    const p = clamp(r.predicted_p, 0, 1);
    const y: 0 | 1 = r.outcome ? 1 : 0;
    pairs.push({ p, y });
    if ((p >= 0.5 ? 1 : 0) === y) correctSum++;
    for (let i = 0; i < 5; i++) {
      if (p >= binEdges[i] && p < binEdges[i + 1]) {
        bins[i].count++;
        bins[i].sumConf += p;
        bins[i].sumAcc += y;
        break;
      }
    }
  }

  const murphy = murphyBrierDecomposition(pairs, 5);
  const wAcc = wilsonScoreInterval(correctSum, n);
  const formattedBins = bins.map((b) => ({
    range: b.range,
    count: b.count,
    avgConf: round4(b.count > 0 ? b.sumConf / b.count : 0),
    avgAcc: round4(b.count > 0 ? b.sumAcc / b.count : 0),
  }));

  return {
    sampleCount: n,
    brierScore: round4(murphy.brierScore),
    reliability: round4(murphy.reliability),
    resolution: round4(murphy.resolution),
    uncertainty: round4(murphy.uncertainty),
    ece: round4(murphy.ece),
    temperature: round4(temperature),
    accuracy: wAcc.rate,
    accuracyCi: { ciLow: wAcc.ciLow, ciHigh: wAcc.ciHigh },
    bins: formattedBins,
  };
}

function recordCalibrationOutcome(turnId: string, rawConfidence: number, outcome: 0 | 1): CalibrationSnapshot {
  const db = ensureUmDb();
  const temp = getTemperature(db);
  const pHat = applyTemperatureCalibration(rawConfidence, temp);

  db.prepare(`
    INSERT INTO um_calibration (turn_id, predicted_p, outcome, created_at)
    VALUES (?, ?, ?, ?)
  `).run(turnId, pHat, outcome, new Date().toISOString());

  // Online temperature scaling gradient step on binary cross-entropy loss:
  // z = logit(rawConfidence) / T; dL/dT = (sigmoid(z) - y) * (-z / T)
  const zRaw = logit(rawConfidence);
  const zScaled = zRaw / temp;
  const pScaled = sigmoid(zScaled);
  const gradT = (pScaled - outcome) * (-zRaw / (temp * temp));
  const nextTemp = round4(clamp(temp - 0.08 * gradT, 0.45, 2.5));

  db.prepare(`
    UPDATE um_cal_params SET temperature = ?, updated_at = ? WHERE id = 'default'
  `).run(nextTemp, new Date().toISOString());

  return computeCalibrationSnapshot();
}

export function getUnifiedMathSnapshot(): UnifiedMathSnapshot {
  const calibration = computeCalibrationSnapshot();
  const gm = computeGraphMathMetrics();
  return {
    calibration,
    ...gm,
    betaPriorAlpha: 1.5,
    betaPriorBeta: 1.0,
  };
}

export function getUnifiedMindState(sessionId = 'default'): UnifiedMindState {
  return {
    sessionId,
    chat: getNextGenState(sessionId),
    learning: getLearningCenterStatus(),
    math: getUnifiedMathSnapshot(),
  };
}

function isDiscoveryCommand(text: string): string | null {
  const m = text.trim().match(/^(?:arastir|araştır|ogren|öğren|research|discover|learn about)\s*[:\-]?\s+(.{2,80})$/i);
  return m?.[1]?.trim() ?? null;
}

function extractMainWord(text: string): string {
  const tokens = foldTurkish(text)
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter((w) => w.length >= 3 && !['nedir', 'nasil', 'neden', 'peki', 'bunun', 'olan', 'what', 'how', 'why', 'does', 'the', 'and'].includes(w));
  return tokens[0] || '';
}

/**
 * Single unified entry point for teaching, questioning, analogies, corrections,
 * formal deductive reasoning, SPPMI word links, and self-directed discovery.
 */
export async function unifiedThinkAndLearn(params: {
  message: string;
  sessionId?: string;
}): Promise<{ evidence: UnifiedTurnEvidence; state: UnifiedMindState }> {
  const started = performance.now();
  const sessionId = params.sessionId ?? 'default';
  const message = params.message.trim();
  const db = ensureUmDb();
  const temp = getTemperature(db);

  // Explicit discovery trigger ("Araştır: Termodinamik" / "Research: Causal inference")
  const discoverTopic = isDiscoveryCommand(message);
  if (discoverTopic) {
    const cycle = await runAutonomousLearningCycle({
      count: 1,
      trigger: 'manual',
      respectQuota: false,
    });
    const learnedItem = cycle.items[0];
    const summaryText = learnedItem
      ? `"${learnedItem.title}" öğrenildi (${learnedItem.sourceMode === 'live-web' ? 'canlı kaynak' : 'yerel yedek'}). ${learnedItem.summary} +${learnedItem.factsExtracted} bilgi bağı, +${learnedItem.connectionsAdded} kelime bağlantısı ve +${learnedItem.logicRulesAdded} mantık kuralı eklendi.`
      : `"${discoverTopic}" için otomatik keşif çalıştırıldı ancak yeni veri bulunamadı. Kuyruktaki mevcut konular üzerinden öğrenmeye devam edebilirsiniz.`;
    const rawConf = learnedItem ? learnedItem.qualityScore : 0.3;
    const evidence: UnifiedTurnEvidence = {
      turnId: `uni_${Date.now()}`,
      sessionId,
      kind: 'discover',
      content: summaryText,
      rawConfidence: round4(rawConf),
      calibratedConfidence: applyTemperatureCalibration(rawConf, temp),
      noisyOrEvidence: round4(rawConf),
      credibleInterval: betaCredibleStats(cycle.factsAdded + 1, 0),
      logicResult: null,
      wordLinks: [],
      factsLearned: cycle.factsAdded,
      logicRulesAdded: cycle.logicRulesAdded,
      derivedAdded: 0,
      newTopicsQueued: learnedItem?.newTopicsDiscovered ?? [],
      reasoningSteps: [
        `Keşif komutu algılandı: "${discoverTopic}"`,
        `SPPMI kelime ağı ve mantık kuralları güncellendi (${cycle.wordConnectionsAdded} bağ, ${cycle.logicRulesAdded} kural).`,
      ],
      loraDeltaNorm: null,
      durationMs: round4(performance.now() - started),
    };
    return { evidence, state: getUnifiedMindState(sessionId) };
  }

  // 1. Run core multi-turn neuro-symbolic brain (knowledge graph, pronoun resolution, analogy, correction, DPO/LoRA)
  const ngRes = processNextGenTurn({ message, sessionId });
  const assistant = ngRes.assistantTurn;

  // 2. Keep SPPMI word network, formal logic rules & self-discovery queue strictly synchronized in ONE place
  let logicRulesAdded = 0;
  let derivedAdded = 0;
  let newTopicsQueued: string[] = [];
  if (assistant.kind === 'teach' || assistant.kind === 'correction' || assistant.kind === 'analogy') {
    const sync = ingestTextIntoLearningCenter({
      title: assistant.activeTopic || message.slice(0, 48),
      domain: assistant.kind === 'analogy' ? 'Analogy' : 'Conversation',
      text: message,
    });
    logicRulesAdded = sync.logicRulesAdded;
    derivedAdded = sync.derivedAdded;
    newTopicsQueued = sync.newTopics;
  }

  // 3. Cross-check with Deep Formal Logic Prover (Modus Tollens, multi-hop signed causal algebra,
  //    competing-path tension, counterfactuals, 7-class fallacy check) + SPPMI Word Graph
  const logicResult =
    assistant.kind === 'answer' || assistant.kind === 'unknown' ? reasonLogically(message) : null;
  const mainWord = extractMainWord(assistant.activeTopic || message);
  const wordProfile = mainWord ? exploreWordConnections(mainWord) : null;
  const wordLinks = (wordProfile?.neighbors ?? []).slice(0, 5).map((n) => ({
    word: n.word,
    weight: n.ppmi,
    relation: n.relation,
  }));

  // 4. Mathematical Evidence Fusion via Noisy-OR across independent reasoning channels:
  //    (a) Knowledge Graph / Neural MLP, (b) Formal Deductive Logic, (c) Word Network support
  const pGraph = clamp(assistant.confidence ?? 0, 0, 0.96);
  const pLogic = logicResult?.resolved ? clamp(logicResult.confidence, 0, 0.96) : 0;
  const pWord = wordLinks.length >= 2 ? clamp(Math.min(0.45, wordLinks.length * 0.08), 0, 0.45) : 0;
  const noisyOr = round4(1 - (1 - pGraph) * (1 - pLogic) * (1 - pWord * (assistant.kind === 'unknown' ? 0.2 : 0.7)));
  const rawConfidence = assistant.kind === 'teach' || assistant.kind === 'correction' || assistant.kind === 'analogy'
    ? round4(clamp(assistant.confidence ?? 0.9, 0.5, 0.98))
    : noisyOr;
  const calibratedConfidence = applyTemperatureCalibration(rawConfidence, temp);

  const supportHits = (assistant.factsLearnedCount || 0) + (logicResult?.relatedRules.length ?? 0) + (assistant.reasoningChain.length > 0 ? 2 : 0);
  const conflictHits = (logicResult?.contradictionsFound.length ?? 0) + (logicResult?.deep?.competingTension ? 1 : 0);
  const ci = betaCredibleStats(supportHits, conflictHits);

  // Promote verified deep logic findings into the unified response text when meaningful
  const deep = logicResult?.deep;
  let unifiedContent = assistant.content;
  let unifiedKind: UnifiedTurnEvidence['kind'] = assistant.kind;
  const hasHighSignalDeepLogic = Boolean(
    deep &&
      (deep.modusTollens ||
        deep.competingTension ||
        (deep.hypothesisStatus !== 'not_applicable' && deep.hypothesisStatus !== 'insufficient_evidence') ||
        deep.counterfactualNote ||
        (deep.bestProof && deep.bestProof.hops >= 2 && deep.bestProof.confidence >= 0.25))
  );

  if (assistant.kind === 'unknown' && logicResult?.resolved && hasHighSignalDeepLogic) {
    unifiedContent = logicResult.verdict;
    unifiedKind = 'answer';
  } else if (assistant.kind === 'answer' && hasHighSignalDeepLogic && logicResult?.verdict) {
    if (!unifiedContent.includes(logicResult.verdict.slice(0, 28))) {
      unifiedContent = `${unifiedContent}\n\nMantıksal doğrulama: ${logicResult.verdict}`;
    }
  }
  if (logicResult?.fallacyCheck.hasFallacyRisk && deep && deep.fallacies.length > 0) {
    unifiedContent = `${unifiedContent}\n\nAkıl yürütme uyarısı (${deep.fallacies[0].label}): ${deep.fallacies[0].note}`;
  }

  // If assistant doesn't know the topic and deep logic didn't resolve it, automatically enqueue it for autonomous discovery!
  if (assistant.kind === 'unknown' && message.length >= 3 && !hasHighSignalDeepLogic) {
    try {
      enqueueLearningTopic(message, 'Auto Chat Discovery', 16);
      const cycle = await runAutonomousLearningCycle({ count: 1, trigger: 'manual', respectQuota: false });
      const learned = cycle.items[0];
      if (learned) {
        unifiedContent = `"${message}" için verim yoktu, hemen otomatik keşif kuyruğuna ekledim ve öğrendim:\n\n${learned.summary} (+${learned.factsExtracted} bağ, +${learned.connectionsAdded} SPPMI bağı, +${learned.logicRulesAdded} mantık kuralı).`;
        unifiedKind = 'discover';
        newTopicsQueued = learned.newTopicsDiscovered;
      } else {
        unifiedContent = `"${message}" hakkında hafızamda yeterli veri bulunamadı. Bu konuyu otomatik keşif kuyruğuna ekledim — arka plandaki otomasyon döngüsü ilk fırsatta bu konuyu tarayıp öğrenecektir.`;
        unifiedKind = 'unknown';
        newTopicsQueued = [message];
      }
    } catch {
      // fallback if enqueue fails
    }
  }

  // Merge unified reasoning trace
  const reasoningSteps = [
    ...assistant.reasoningChain,
    ...(logicResult?.proofSteps.slice(0, 4).map((s) => `[Mantık/${s.ruleType}] ${s.statement}`) ?? []),
    ...(logicResult?.fallacyCheck.hasFallacyRisk ? [`[Geçerlilik] ${logicResult.fallacyCheck.note}`] : []),
    ...(logicRulesAdded > 0 ? [`+${logicRulesAdded} yeni mantık kuralı çıkarıldı${derivedAdded > 0 ? `, +${derivedAdded} türetilen kural eklendi` : ''}.`] : []),
    ...(wordLinks.length > 0 ? [`SPPMI bağlantıları (${mainWord}): ${wordLinks.slice(0, 4).map((w) => `${w.word}(${w.weight.toFixed(1)})`).join(', ')}`] : []),
    `Noisy-OR birleşik güven: %${Math.round(noisyOr * 100)} → Kalibre (T=${temp.toFixed(2)}): %${Math.round(calibratedConfidence * 100)} · Beta %95 GA: [%${Math.round(ci.ciLow * 100)}, %${Math.round(ci.ciHigh * 100)}]`,
  ];

  const evidence: UnifiedTurnEvidence = {
    turnId: assistant.id,
    sessionId,
    kind: unifiedKind,
    content: unifiedContent,
    rawConfidence,
    calibratedConfidence,
    noisyOrEvidence: noisyOr,
    credibleInterval: { ciLow: ci.ciLow, ciHigh: ci.ciHigh },
    logicResult,
    wordLinks,
    factsLearned: assistant.factsLearnedCount,
    logicRulesAdded,
    derivedAdded,
    newTopicsQueued,
    reasoningSteps,
    loraDeltaNorm: assistant.loraDeltaNorm,
    durationMs: round4(performance.now() - started),
  };

  return {
    evidence,
    state: getUnifiedMindState(sessionId),
  };
}

/**
 * Unified feedback loop: updates BOTH online DPO/LoRA preference weights AND
 * Bayesian calibration (Brier score, ECE, Platt temperature scaling).
 */
export function recordUnifiedFeedback(params: {
  turnId: string;
  verdict: 'positive' | 'negative';
  predictedConfidence?: number;
  correction?: string;
  sessionId?: string;
}): {
  loraDeltaNorm: number;
  dpoLossBefore: number;
  dpoLossAfter: number;
  calibration: CalibrationSnapshot;
  state: UnifiedMindState;
} {
  const sessionId = params.sessionId ?? 'default';
  const fb = recordNextGenFeedback({
    turnId: params.turnId,
    verdict: params.verdict,
    correction: params.correction,
    sessionId,
  });
  const predicted = clamp(params.predictedConfidence ?? 0.72, 0.05, 0.98);
  const calibration = recordCalibrationOutcome(params.turnId, predicted, params.verdict === 'positive' ? 1 : 0);

  return {
    loraDeltaNorm: fb.loraDeltaNorm,
    dpoLossBefore: fb.dpoLossBefore,
    dpoLossAfter: fb.dpoLossAfter,
    calibration,
    state: getUnifiedMindState(sessionId),
  };
}

export function runUnifiedStrengthening(): {
  logic: ReturnType<typeof runLogicStrengtheningPass>;
  math: UnifiedMathSnapshot;
  state: UnifiedMindState;
} {
  const logic = runLogicStrengtheningPass();
  const math = getUnifiedMathSnapshot();
  return { logic, math, state: getUnifiedMindState('default') };
}

export function runUnifiedBenchmark() {
  const run = runRealWorldCurriculumBenchmark();
  return { run, state: getUnifiedMindState('default') };
}

export function resetUnifiedSession(sessionId = 'default'): UnifiedMindState {
  resetNextGenSession(sessionId);
  return getUnifiedMindState(sessionId);
}

export function runUnifiedMathAudit(): MathAuditReport {
  return runCoreMathAudit();
}

export function analyzeUnifiedLogic(query: string): LogicalReasoningResult {
  return reasonLogically(query);
}


