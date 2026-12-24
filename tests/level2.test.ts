import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import assert from 'node:assert/strict';
import { createApp } from '../server.ts';
import { resetNextGenDbForTests } from '../server/nextGenBrain.ts';
import { resetAutonomousCenterForTests } from '../server/autonomousLearningCenter.ts';
import { resetUnifiedMindForTests } from '../server/unifiedMindEngine.ts';
import type { TokenVerifier } from '../server/auth.ts';
import { runA1StaticDiscovery } from '../server/astAnalyzer.ts';
import { buildCodeLocally } from '../server/localBuilder.ts';
import { runLocalA6Audit } from '../server/localAuditor.ts';
import { answerQuestionLocally, runLocalA2RootCause } from '../server/localEngine.ts';
import { executeInIsolatedSandbox, runTestSuiteInSandbox } from '../server/sandbox.ts';
import { classifyGeminiError } from '../server/geminiClient.ts';
import { SlidingWindowRateLimiter } from '../server/rateLimit.ts';
import { runLevel2Pipeline } from '../server/orchestrator.ts';
import { runUniversalStreamingBuild, stripCodeFences } from '../server/universalBuilder.ts';
import {
  applyLearnedFixRules,
  askOpenBrain,
  deleteOpenConcept,
  getBrainStatus,
  learnFixPattern,
  learnFromParagraph,
  listKnowledgeFacts,
  listOpenConcepts,
  predictIntentWithBrain,
  recordUserFeedback,
  resetBrainDbForTests,
  runSelfEvolutionCycle,
  stemTurkishWord,
  teachCustomKnowledge,
  teachOpenConcept,
} from '../server/selfLearningBrain.ts';
import {
  DEFAULT_CONFIG,
  bucketAndBatchSequences,
  chunkSequenceSlidingWindow,
  collectParamRefs,
  computeScheduledLr,
  computeSequenceLossAndGrad,
  createKvCache,
  createZeroGrads,
  decodeBpeIds,
  encodeBpe,
  encodeSplitsToWindows,
  ensureDb,
  evaluateDatasetLoss,
  evaluateIndependentTestSet,
  generateWithTransformer,
  getTransformerStatus,
  initWeights,
  inspectTransformerStep,
  loadEngine,
  normalizeConfig,
  resetTransformerDbForTests,
  restoreBestCheckpoint,
  runDpoPreferenceStep,
  runPretrainSteps,
  runSftSteps,
  teachOpenTextAndTrain,
  trainBpeTokenizer,
  transformerBackwardFromLogitGrad,
  transformerForward,
  transformerForwardAndBackwardCheckpointed,
  transformerStepWithKvCache,
  updateDatasetSplits,
  updateModelArchitecture,
  verifyAnalyticalGradientNumerical,
} from '../server/transformerEngine.ts';
import { runDistributedPretrain, runScalingBenchmark } from '../server/transformerDistributed.ts';
import { verifyFlashAttentionEquivalence } from '../server/flashAttention.ts';
import {
  buildPackedTokenShards,
  computeWsdLr,
  deduplicateCorpusMinHash,
  generateDiverseMultiDomainCorpus,
  readPackedShardBlock,
} from '../server/corpusCurator.ts';
import {
  MOE_PRESETS,
  analyzeClusterAndGenerateScript,
  estimateMoeParameters,
  getMoeStatus,
  initMoeModel,
  newtonSchulzOrthogonalize,
  releaseActiveMoeModel,
  runGrpoAlignmentStep,
  runMoeTrainSteps,
  runRingZero2DistributedTrain,
  testMoeLongContextFlashPass,
  trainBradleyTerryRewardModel,
  verifyMoeAnalyticalGradientNumerical,
} from '../server/advancedMathEngine.ts';
import { computeLineDiff } from '../src/engine/diffEngine.ts';
import { CODE_SAMPLES } from '../src/engine/codeSamples.ts';
import { runLocalA4DesignTests } from '../server/localTestDesigner.ts';
import {
  clearInMemorySessionsForTest,
  executeTerminalCommand,
  getOrCreateWorkspaceSession,
  resolveWorkspacePath,
  uploadWorkspaceFiles,
  WorkspaceOwnershipError,
} from '../server/shellWorkspace.ts';
import { resetWorkspaceDbForTests } from '../server/workspaceDb.ts';
import {
  AnalyzeRequestSchema,
  ArchitectPlanOutputSchema,
  BuildRequestSchema,
  ExecuteRequestSchema,
  type BuildStreamEvent,
  planCloudFileSync,
} from '../shared/contracts.ts';

resetWorkspaceDbForTests(':memory:');

test('1. JavaScript sözdizimi hatasını gerçek Acorn AST ile yakalar', async () => {
  const res = await runA1StaticDiscovery('function bozuk(a, b {\n  return a + b;\n}', 'JavaScript');
  assert.equal(res.metrics.hasSyntaxError, true);
  assert.ok(res.metrics.parsersUsed.includes('acorn_ast'));
  assert.ok(res.findings.some((f) => f.category === 'syntax' && f.analyzer === 'acorn_ast'));
});

test('2. TypeScript gerçek tip hatalarını tsc --noEmit ile yakalar', async () => {
  const tsCode = `function topla(a: number, b: number): number {\n  return a + b;\n}\nconst sonuc: number = topla("x", 2);`;
  const res = await runA1StaticDiscovery(tsCode, 'TypeScript');
  assert.ok(res.metrics.parsersUsed.includes('tsc_typecheck'));
  assert.equal(res.metrics.hasTypeError, true);
  assert.ok(res.findings.some((f) => f.category === 'type' && f.analyzer === 'tsc_typecheck'));
});

test('3. Python gerçek AST analizi ve desteklenmeyen dil (SQL) dürüstlük kontrolü', async () => {
  const pyCode = `def ekle(x, liste=[]):\n    liste.append(x)\n    return liste\n`;
  const pyRes = await runA1StaticDiscovery(pyCode, 'Python');
  assert.ok(pyRes.metrics.parsersUsed.includes('python_ast'));
  assert.ok(pyRes.findings.some((f) => f.ruleId === 'py-mutable-default'));

  const sqlCode = `SELECT id, email FROM users WHERE status = 'active';`;
  const sqlRes = await runA1StaticDiscovery(sqlCode, 'SQL');
  assert.equal(sqlRes.metrics.supportLevel, 'heuristic_and_ai');
  assert.ok(sqlRes.limitations.some((l) => l.includes('yerel derleyici/AST aracı bulunmuyor')));
});

test('4. SQL enjeksiyonu ve XSS açıklarını AST düzeyinde tespit eder', async () => {
  const vulnerable = `
    function getir(db, user, el) {
      const q = "SELECT * FROM users WHERE name = '" + user + "'";
      el.innerHTML = user;
      return db.query(q);
    }
  `;
  const res = await runA1StaticDiscovery(vulnerable, 'JavaScript');
  assert.ok(res.findings.some((f) => f.ruleId === 'sql-injection-concat'));
  assert.ok(res.findings.some((f) => f.ruleId === 'xss-innerhtml'));
});

test('5. Mantık ve sınır durumlarını (off-by-one, koşulda atama, sıfıra bölme, sonsuz while) yakalar', async () => {
  const buggy = `
    function f(arr, flag) {
      let s = 0;
      for (let i = 0; i <= arr.length; i++) s += arr[i];
      if (flag = true) return s / 0;
      while (true) { s += 1; }
    }
  `;
  const res = await runA1StaticDiscovery(buggy, 'JavaScript');
  const ruleIds = new Set(res.findings.map((f) => f.ruleId));
  assert.ok(ruleIds.has('off-by-one-length'));
  assert.ok(ruleIds.has('assignment-in-condition'));
  assert.ok(ruleIds.has('division-by-zero'));
  assert.ok(ruleIds.has('infinite-while'));
});

test('6. Düzeltilmiş kodun regresyon testini izole ortamda gerçekten doğrular', async () => {
  const original = `function sum(arr) { let t = 0; for (let i = 0; i <= arr.length; i++) t += arr[i]; return t; }`;
  const fixed = `function sum(arr) { let t = 0; for (let i = 0; i < arr.length; i++) t += arr[i]; return t; }`;

  const suite = await runTestSuiteInSandbox({
    language: 'JavaScript',
    originalCode: original,
    fixedCode: fixed,
    tests: [
      {
        id: 't1',
        name: 'Dizi toplamı NaN olmamalı',
        kind: 'regression',
        description: 'sum([1, 2, 3]) tam olarak 6 döndürmelidir.',
        code: 'assert.strictEqual(sum([1, 2, 3]), 6);',
        expectedBehavior: '6 döndürür',
      },
    ],
  });

  assert.equal(suite.executed, true);
  assert.equal(suite.originalFailed, 1);
  assert.equal(suite.fixedPassed, 1);
  assert.equal(suite.fixedFailed, 0);
});

test('7. GEMINI_API_KEY yokken sıfır API ile tam yerel A1–A7 hattını çalıştırır (JS sepet hatası)', async () => {
  const prevKey = process.env.GEMINI_API_KEY;
  delete process.env.GEMINI_API_KEY;
  try {
    const sample = CODE_SAMPLES.find((s) => s.id === 'js-checkout-bugs')!;
    const report = await runLevel2Pipeline({
      code: sample.code,
      languageHint: 'JavaScript',
      focus: 'all',
      engineMode: 'local',
    });
    assert.equal(report.backendMode, 'local_full_pipeline');
    assert.equal(report.auditorReview?.approved, true);
    assert.equal(report.execution.executed, true);
    assert.ok(report.execution.originalFailed >= 1, 'Orijinal hatalı kod en az 1 testte başarısız olmalı');
    assert.equal(report.execution.fixedFailed, 0, 'Düzeltilmiş kod tüm testleri geçmeli');
    assert.ok(report.execution.fixedPassed >= 2);
    assert.equal(report.verdict, 'fixed_and_verified');
    assert.equal(report.finalConfidence, 'high');
    assert.ok(report.causalChains.length >= 1);
  } finally {
    if (prevKey !== undefined) process.env.GEMINI_API_KEY = prevKey;
  }
});

test('8. API hata/kota sınıflandırması ve hız sınırlayıcı doğru çalışır', () => {
  const quotaErr = classifyGeminiError(new Error('RESOURCE_EXHAUSTED 429 quota exceeded'));
  assert.equal(quotaErr.status, 429);
  assert.equal(quotaErr.code, 'quota_exceeded');

  const keyErr = classifyGeminiError(new Error('API_KEY_INVALID'));
  assert.equal(keyErr.status, 400);
  assert.equal(keyErr.code, 'invalid_key');

  const limiter = new SlidingWindowRateLimiter(2, 5000);
  assert.equal(limiter.check('ip-1').allowed, true);
  assert.equal(limiter.check('ip-1').allowed, true);
  assert.equal(limiter.check('ip-1').allowed, false);
});

test('9. Güvenli izole çalıştırma: sır sızmaz, ağ kapalı, zaman aşımı durdurur ve Python çalışır', async () => {
  process.env.TEST_SECRET_SENTINEL = 'DO_NOT_LEAK';
  try {
    const envCheck = await executeInIsolatedSandbox({
      code: 'console.log("SECRET:", process.env.TEST_SECRET_SENTINEL || "EMPTY"); console.log("FETCH:", typeof fetch);',
      language: 'JavaScript',
      timeoutMs: 2000,
    });
    assert.equal(envCheck.ok, true);
    assert.ok(envCheck.stdout.includes('SECRET: EMPTY'));
    assert.ok(envCheck.stdout.includes('FETCH: undefined'));

    const timeoutCheck = await executeInIsolatedSandbox({
      code: 'while (true) {}',
      language: 'JavaScript',
      timeoutMs: 400,
    });
    assert.equal(timeoutCheck.ok, false);
    assert.equal(timeoutCheck.timedOut, true);

    const pyCheck = await executeInIsolatedSandbox({
      code: 'print("PY_OK", sum([1, 2, 3, 4]))',
      language: 'Python',
      timeoutMs: 2000,
    });
    assert.equal(pyCheck.ok, true);
    assert.ok(pyCheck.stdout.includes('PY_OK 10'));

    const sqlCheck = await executeInIsolatedSandbox({
      code: 'SELECT 1;',
      language: 'SQL',
      timeoutMs: 1000,
    });
    assert.equal(sqlCheck.ok, false);
    assert.ok(sqlCheck.notRunReason?.includes('çalıştırılmadı'));
  } finally {
    delete process.env.TEST_SECRET_SENTINEL;
  }
});

test('10. LCS diff motoru ve Zod istek doğrulaması çalışır', () => {
  const diff = computeLineDiff('a\nb\nc', 'a\nB\nc');
  assert.ok(diff.some((d) => d.type === 'removed' && d.text === 'b'));
  assert.ok(diff.some((d) => d.type === 'added' && d.text === 'B'));

  assert.equal(AnalyzeRequestSchema.safeParse({ code: '' }).success, false);
  assert.equal(ExecuteRequestSchema.safeParse({ code: 'SELECT 1', language: 'SQL' }).success, false);
});

test('11. Yerel motor TypeScript tip hatalarını (TS2322) düzeltir ve tsc + sandbox ile doğrular', async () => {
  const sample = CODE_SAMPLES.find((s) => s.id === 'ts-type-errors')!;
  const report = await runLevel2Pipeline({
    code: sample.code,
    languageHint: 'TypeScript',
    focus: 'all',
    engineMode: 'local',
  });
  assert.equal(report.backendMode, 'local_full_pipeline');
  assert.ok(report.fixedCode.includes('?? 0'));
  assert.ok(report.fixedCode.includes('Number('));
  assert.equal(report.execution.executed, true);
  assert.equal(report.execution.fixedFailed, 0);
  assert.equal(report.auditorReview?.approved, true);
});

test('12. Yerel motor SQLi, XSS, sabit parola ve boş catch açıklarını yamalar ve mock testlerle doğrular', async () => {
  const sample = CODE_SAMPLES.find((s) => s.id === 'node-security-audit')!;
  const report = await runLevel2Pipeline({
    code: sample.code,
    languageHint: 'JavaScript',
    focus: 'all',
    engineMode: 'local',
  });
  assert.equal(report.backendMode, 'local_full_pipeline');
  assert.ok(report.fixedCode.includes('process.env.DB_PASSWORD'));
  assert.ok(report.fixedCode.includes('$1'));
  assert.ok(report.fixedCode.includes('.textContent'));
  assert.ok(report.fixedCode.includes('console.error'));
  assert.equal(report.execution.executed, true);
  assert.equal(report.execution.fixedFailed, 0);
  assert.equal(report.auditorReview?.approved, true);
});

test('13. Yerel motor Python mutable default ve bare except hatalarını düzeltir ve izole Python ile doğrular', async () => {
  const sample = CODE_SAMPLES.find((s) => s.id === 'python-subtle-bugs')!;
  const report = await runLevel2Pipeline({
    code: sample.code,
    languageHint: 'Python',
    focus: 'all',
    engineMode: 'local',
  });
  assert.equal(report.backendMode, 'local_full_pipeline');
  assert.ok(report.fixedCode.includes('sepet=None'));
  assert.ok(report.fixedCode.includes('if sepet is None:'));
  assert.equal(report.execution.executed, true);
  assert.ok(report.execution.originalFailed >= 1);
  assert.equal(report.execution.fixedFailed, 0);
  assert.equal(report.auditorReview?.approved, true);
});

test('14. Yerel motor SQL GROUP BY ve NULL hatalarını tespit edip yamalar; sandbox çalışmadığında güveni medium ile sınırlar', async () => {
  const sqlSample = `SELECT u.id, u.email, SUM(o.total) AS toplam\nFROM users u\nJOIN orders o ON o.user_id = u.id\nWHERE u.deleted_at = NULL\nGROUP BY u.id\nORDER BY o.created_at DESC;`;
  const report = await runLevel2Pipeline({
    code: sqlSample,
    languageHint: 'SQL',
    focus: 'all',
    engineMode: 'local',
  });
  assert.equal(report.backendMode, 'local_full_pipeline');
  assert.ok(report.fixedCode.includes('IS NULL'));
  assert.ok(report.fixedCode.includes('u.email'));
  assert.ok(report.fixedCode.includes('MAX(o.created_at)'));
  assert.equal(report.execution.status, 'not_run');
  assert.notEqual(report.finalConfidence, 'high');
});

test('15. Yerel A6 bağımsız denetçisi bozuk yamayı ve yeni sözdizimi hatasını reddeder', async () => {
  const orig = `function f(arr) { for (let i = 0; i <= arr.length; i++) {} }`;
  const brokenPatch = `function f(arr) { for (let i = 0; i < arr.length; i++ {} }`;
  const a1 = await runA1StaticDiscovery(orig, 'JavaScript');
  const a2 = runLocalA2RootCause(orig, a1, 'all');
  const audit = await runLocalA6Audit({
    originalCode: orig,
    fixedCode: brokenPatch,
    languageHint: 'JavaScript',
    a1Original: a1,
    a2Output: a2,
    a5Output: {
      executed: false,
      status: 'not_run',
      reason: 'test edilmedi',
      isolationDetails: [],
      runtimeName: 'çalıştırılmadı',
      totalTests: 0,
      originalPassed: 0,
      originalFailed: 0,
      fixedPassed: 0,
      fixedFailed: 0,
      results: [],
    },
  });
  assert.equal(audit.approved, false);
  assert.ok(audit.newIssuesIntroduced.length >= 1);
});

test('16. Yerel soru-cevap motoru API anahtarı olmadan satır ve konu bazlı Türkçe yanıt üretir', async () => {
  const sample = CODE_SAMPLES.find((s) => s.id === 'js-checkout-bugs')!;
  const a1 = await runA1StaticDiscovery(sample.code, 'JavaScript');
  const a2 = runLocalA2RootCause(sample.code, a1, 'all');
  const lineAns = answerQuestionLocally({
    code: sample.code,
    question: 'Satır 3 neden hatalı?',
    a1Output: a1,
    a2Output: a2,
  });
  assert.ok(lineAns.includes('Satır 3'));
  assert.ok(/sınır|length|off-by-one/i.test(lineAns));

  const topicAns = answerQuestionLocally({
    code: sample.code,
    question: 'NaN neden oluşuyor?',
    a1Output: a1,
    a2Output: a2,
  });
  assert.ok(topicAns.includes('API anahtarı kullanılmadı'));
});

test('17. Yerel inşa motoru sözlü sepet/KDV/indirim/kargo kurallarını JS koduna döküp sandboxta doğrular', async () => {
  const built = buildCodeLocally({
    prompt: 'JavaScript ile sepet hesaplama fonksiyonu yaz: %18 KDV, %15 indirim ve 750 TL üzeri ücretsiz kargo olsun.',
    targetLanguage: 'auto',
  });
  assert.equal(built.language, 'JavaScript');
  assert.ok(built.code.includes('kdvOrani = 18'));
  assert.ok(built.code.includes('ucretsizKargoEsigi = 750'));
  assert.ok(built.code.includes('15 / 100'));

  const run = await executeInIsolatedSandbox({ code: built.code, language: 'JavaScript', timeoutMs: 2000 });
  assert.equal(run.ok, true, run.stderr);
  assert.ok(run.stdout.includes('genelToplam'));
});

test('18. Yerel inşa motoru özel Türkçe alanlarla güvenli HTML paneli üretir (eval/XSS yok)', async () => {
  const built = buildCodeLocally({
    prompt: 'Kitaplık takip paneli yap; alanları: Kitap Adı, Yazar, Sayfa, Durum. Koyu tema ve CSV indirme olsun.',
    targetLanguage: 'auto',
  });
  assert.equal(built.language, 'HTML');
  assert.ok(built.code.includes('data-theme="dark"'));
  assert.ok(built.code.includes('Kitap Adı'));
  assert.ok(built.code.includes('Yazar'));
  assert.ok(built.code.includes('csvBtn'));
  assert.ok(!/\beval\s*\(/.test(built.code));

  const scriptMatch = built.code.match(/<script>([\s\S]*?)<\/script>/i);
  assert.ok(scriptMatch);
  const a1 = await runA1StaticDiscovery(scriptMatch[1], 'JavaScript');
  assert.equal(a1.metrics.hasSyntaxError, false);
});

test('19. Yerel inşa motoru takip komutlarını mevcut kod üzerinde uygular (koyu tema, KDV %10, CSV)', () => {
  const initial = buildCodeLocally({
    prompt: 'Bütçe takip uygulaması yap.',
    targetLanguage: 'HTML',
  });
  assert.ok(initial.code.includes('data-theme="light"'));

  const dark = buildCodeLocally({
    prompt: 'Buna koyu tema yap',
    existingCode: initial.code,
    existingLanguage: 'HTML',
  });
  assert.equal(dark.plan.isModification, true);
  assert.ok(dark.code.includes('data-theme="dark"'));

  const withCsv = buildCodeLocally({
    prompt: 'Buna arama kutusu ve CSV indirme ekle',
    existingCode: dark.code,
    existingLanguage: 'HTML',
  });
  assert.ok(withCsv.code.includes('searchInput'));
  assert.ok(withCsv.code.includes('csvBtn'));
  assert.ok(withCsv.code.includes('data-theme="dark"'));

  const jsInitial = buildCodeLocally({
    prompt: 'JavaScript ile sepet hesaplama fonksiyonu yaz: %20 KDV',
  });
  const jsUpdated = buildCodeLocally({
    prompt: 'KDV oranını %10 yap ve indirimi %25 yap',
    existingCode: jsInitial.code,
    existingLanguage: 'JavaScript',
  });
  assert.ok(jsUpdated.code.includes('kdvOrani = 10'));
  assert.ok(jsUpdated.code.includes('25 / 100'));
});

test('20. Yerel inşa motoru TypeScript doğrulayıcıyı hatasız üretir (gerçek tsc --noEmit)', async () => {
  const built = buildCodeLocally({
    prompt: 'TypeScript ile e-posta ve en az 12 karakter şifre doğrulama modülü yaz.',
    targetLanguage: 'auto',
  });
  assert.equal(built.language, 'TypeScript');
  assert.ok(built.code.includes('minUzunluk: number = 12'));

  const a1 = await runA1StaticDiscovery(built.code, 'TypeScript');
  assert.equal(a1.metrics.hasSyntaxError, false);
  assert.equal(a1.metrics.hasTypeError, false);
});

test('21. Yerel inşa motoru Python istatistik modülünü hatasız üretir ve izole Python ortamında çalıştırır', async () => {
  const built = buildCodeLocally({
    prompt: 'Python ile ortalama ve medyan hesaplayan istatistik fonksiyonu yaz.',
    targetLanguage: 'auto',
  });
  assert.equal(built.language, 'Python');
  const a1 = await runA1StaticDiscovery(built.code, 'Python');
  assert.equal(a1.metrics.hasSyntaxError, false);
  assert.equal(a1.findings.some((f) => f.ruleId === 'py-mutable-default'), false);

  const run = await executeInIsolatedSandbox({ code: built.code, language: 'Python', timeoutMs: 2000 });
  assert.equal(run.ok, true, run.stderr);
  assert.ok(run.stdout.includes('ortalama'));
});

test('22. Yerel inşa motoru SQL şeması ve GROUP BY uyumlu sorgular üretir; Zod doğrulaması çalışır', async () => {
  const built = buildCodeLocally({
    prompt: 'SQL ile siparişler tablosu oluştur; alanları: musteri, email, tutar, tarih.',
    targetLanguage: 'auto',
  });
  assert.equal(built.language, 'SQL');
  assert.ok(built.code.includes('CREATE TABLE'));
  assert.ok(built.code.includes('GROUP BY'));
  assert.ok(built.code.includes('ORDER BY MAX('));

  const a1 = await runA1StaticDiscovery(built.code, 'SQL');
  assert.equal(a1.findings.some((f) => f.ruleId === 'sql-groupby-missing-column'), false);
  assert.equal(a1.findings.some((f) => f.ruleId === 'sql-null-equality'), false);
  assert.equal(BuildRequestSchema.safeParse({ prompt: 'a' }).success, false);
});

test('23. Yeni JS/TS AST kuralları (güvenlik, mantık, performans) düşük yanlış pozitif ile tespit edilir', async () => {
  const code = `
import { exec } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";

function riskli(req, arr, secim, diger) {
  const target = {};
  target.__proto__.polluted = true;
  exec("ls " + req.query.dir);
  fs.readFile(req.query.file, () => {});
  const weak = crypto.createHash("md5").update("x").digest("hex");
  const sessionToken = String(Math.random());
  const badRe = /(a+)+$/;
  const son = arr[-1];
  const sayi = parseInt("42");
  arr.sort();
  if (true) { console.log(weak, sessionToken, badRe, son, sayi); }
  for (let i = 0; i < arr.length; i++) {
    if (diger.includes(arr[i])) {
      console.log(i);
    }
  }
  switch (secim) {
    case 1:
      console.log("bir");
    case 1:
      console.log("tekrar");
      break;
    default:
      break;
  }
  return target;
}
`;
  const a1 = await runA1StaticDiscovery(code, 'JavaScript');
  const rules = new Set(a1.findings.map((f) => f.ruleId));
  for (const expected of [
    'prototype-pollution',
    'command-injection-exec',
    'path-traversal',
    'weak-crypto-hash',
    'math-random-security',
    'redos-risk',
    'negative-array-index',
    'parseint-missing-radix',
    'array-sort-lexicographic',
    'constant-condition',
    'nested-array-lookup-perf',
    'duplicate-switch-case',
    'missing-break-switch',
  ]) {
    assert.ok(rules.has(expected), `Beklenen A1 kuralı eksik: ${expected} (bulunan: ${[...rules].join(', ')})`);
  }
});

test('24. Yeni Python AST kuralları (weak hash, pickle, yaml, assert, open without with) yakalanır', async () => {
  const pyCode = `
import hashlib
import pickle
import yaml

def yukle(yol, veri, is_admin):
    f = open(yol, "r")
    h = hashlib.md5(veri.encode()).hexdigest()
    obj = pickle.loads(veri.encode())
    cfg = yaml.load(veri)
    assert is_admin == True
    return f, h, obj, cfg
`;
  const a1 = await runA1StaticDiscovery(pyCode, 'Python');
  const rules = new Set(a1.findings.map((f) => f.ruleId));
  for (const expected of [
    'py-open-without-with',
    'py-weak-hash',
    'py-pickle-unsafe',
    'py-assert-security',
  ]) {
    assert.ok(rules.has(expected), `Beklenen Python kuralı eksik: ${expected} (bulunan: ${[...rules].join(', ')})`);
  }
});

test('25. Yerel A3/A4/A5/A6 hattı negatif indeks, parseInt radix ve zayıf hash hatalarını otomatik düzeltip doğrular', async () => {
  const buggy = `import { createHash } from "node:crypto";

function sonEleman(dizi) {
  return dizi[-1];
}

function hashOzet(metin) {
  return createHash("md5").update(String(metin)).digest("hex");
}

function sayiCevir(s) {
  return parseInt(s);
}
`;
  const a1 = await runA1StaticDiscovery(buggy, 'JavaScript');
  const a2 = runLocalA2RootCause(buggy, a1, 'all');
  const report = await runLevel2Pipeline({
    code: buggy,
    languageHint: 'JavaScript',
    focus: 'all',
    engineMode: 'local',
  });
  assert.ok(a2.findings.length >= 3);
  assert.ok(report.fixedCode.includes('dizi.at(-1)'));
  assert.ok(report.fixedCode.includes('createHash("sha256")'));
  assert.ok(report.fixedCode.includes('parseInt(s, 10)'));
  assert.equal(report.auditorReview?.approved, true, report.auditorReview?.verdictSummary);
  assert.equal(report.execution.executed, true);
  assert.equal(report.execution.fixedFailed, 0);
});

test('26. Yeni HTML uygulamaları (Kanban, Quiz, Dönüştürücü, Form, yükseltilmiş CRUD) sıfır A1 bulgusuyla üretilir', async () => {
  const prompts = [
    'Koyu temalı 3 sütunlu Kanban görev panosu yap, arama ve JSON indirme olsun.',
    'İlerleme çubuklu quiz bilgi testi uygulaması yap.',
    'Uzunluk, ağırlık ve sıcaklık birim dönüştürücü uygulaması yap.',
    'E-posta, telefon ve şifre gücü göstergeli doğrulamalı kayıt formu yap.',
    'Kitaplık takip paneli yap; alanları: Kitap Adı, Yazar, Sayfa. CSV indirme olsun.',
  ];
  for (const prompt of prompts) {
    const built = buildCodeLocally({ prompt, targetLanguage: 'HTML' });
    assert.equal(built.language, 'HTML');
    const scriptMatch = built.code.match(/<script>([\s\S]*?)<\/script>/i);
    assert.ok(scriptMatch, `script etiketi bulunamadı: ${prompt}`);
    const a1 = await runA1StaticDiscovery(scriptMatch[1], 'JavaScript');
    assert.equal(a1.metrics.hasSyntaxError, false, `Sözdizimi hatası: ${prompt}`);
    assert.equal(
      a1.findings.length,
      0,
      `Beklenmeyen A1 bulgusu (${prompt}): ${a1.findings.map((f) => `${f.ruleId}@${f.line}`).join(', ')}`
    );
  }
  const crud = buildCodeLocally({
    prompt: 'Ürün takip paneli yap; alanları: Ürün, Fiyat. CSV olsun.',
    targetLanguage: 'HTML',
  });
  assert.ok(crud.code.includes('Düzenle'));
  assert.ok(crud.code.includes('sort-btn'));
  assert.ok(crud.code.includes('jsonBtn'));
});

test('27. Yeni JS/TS/Python arketipleri (auth-utils, csv-json, data-pipeline, date-utils) sıfır bulguyla derlenir ve çalışır', async () => {
  const cases = [
    'Node.js ile scrypt parola hash ve token üretme modülü yaz.',
    'JavaScript ile CSV ve JSON dönüştürücü fonksiyonları yaz.',
    'TypeScript ile anahtara göre gruplama, tekilleştirme ve sayfalama pipeline modülü yaz.',
    'JavaScript ile tarih farkı, iş günü ekleme ve yaş hesaplama modülü yaz.',
    'Python ile scrypt veya pbkdf2 parola hash ve token modülü yaz.',
    'Python ile CSV ve JSON dönüştürücü modülü yaz.',
    'Python ile anahtara göre gruplama ve sayfalama pipeline modülü yaz.',
  ];

  for (const prompt of cases) {
    const built = buildCodeLocally({ prompt, targetLanguage: 'auto' });
    const a1 = await runA1StaticDiscovery(built.code, built.language);
    assert.equal(a1.metrics.hasSyntaxError, false, `Syntax hatası: ${prompt}`);
    assert.equal(a1.metrics.hasTypeError, false, `TypeScript hatası: ${prompt}`);
    assert.equal(
      a1.findings.length,
      0,
      `Beklenmeyen A1 bulgusu (${prompt}): ${a1.findings.map((f) => `${f.ruleId}@${f.line}`).join(', ')}`
    );
    const run = await executeInIsolatedSandbox({
      code: built.code,
      language: built.language as 'JavaScript' | 'TypeScript' | 'Python',
      timeoutMs: 3000,
    });
    assert.equal(run.ok, true, `Sandbox hatası (${prompt}): ${run.stderr}`);
  }
});

test('28. İlişkisel 2 tablolu SQL şeması ve iteratif dil/şifre dönüşümleri çalışır', async () => {
  const sql = buildCodeLocally({
    prompt: 'SQL ile müşteri ve sipariş tablolarını Foreign Key ve JOIN ile oluştur.',
    targetLanguage: 'SQL',
  });
  assert.ok(sql.code.includes('REFERENCES musteriler(id)'));
  assert.ok(sql.code.includes('LEFT JOIN siparisler'));
  assert.ok(sql.code.includes('COALESCE('));
  const a1Sql = await runA1StaticDiscovery(sql.code, 'SQL');
  assert.equal(a1Sql.findings.length, 0, a1Sql.findings.map((f) => f.ruleId).join(', '));

  const jsAuth = buildCodeLocally({
    prompt: 'JavaScript ile parola hash ve token üretme modülü yaz.',
  });
  const updatedPw = buildCodeLocally({
    prompt: 'Şifre min 14 karakter yap',
    existingCode: jsAuth.code,
    existingLanguage: 'JavaScript',
  });
  assert.ok(updatedPw.code.includes('14'));

  const convertedPy = buildCodeLocally({
    prompt: "Bunu Python'a çevir",
    existingCode: jsAuth.code,
    existingLanguage: 'JavaScript',
  });
  assert.equal(convertedPy.language, 'Python');
  assert.ok(convertedPy.code.includes('pbkdf2_hmac'));
});

test('29. Genel amaçlı NLU (domain şemaları + algorithms/data-structures/http-client/state-machine/finance-calc) sıfır A1 hatasıyla üretilir ve çalışır', async () => {
  // Domain çıkarımı + KPI/breakdown içeren web panelleri
  const webDomains = [
    {
      prompt: 'Depo stok ve envanter takip paneli yap, CSV dışa aktarma olsun.',
      expectTokens: ['Ürün Adı', 'Stok', 'Fiyat', 'numSumVal', 'numAvgVal', 'renderBreakdown'],
    },
    {
      prompt: 'Klinik hasta randevu ve takip paneli yap.',
      expectTokens: ['Hasta Adı', 'Bölüm', 'Durum Dağılımı', 'renderBreakdown'],
    },
  ];
  for (const item of webDomains) {
    const built = buildCodeLocally({ prompt: item.prompt, targetLanguage: 'HTML' });
    assert.equal(built.language, 'HTML');
    for (const token of item.expectTokens) {
      assert.ok(built.code.includes(token), `Beklenen alan/bileşen eksik (${item.prompt}): ${token}`);
    }
    const scriptMatch = built.code.match(/<script>([\s\S]*?)<\/script>/i);
    assert.ok(scriptMatch);
    const a1 = await runA1StaticDiscovery(scriptMatch[1], 'JavaScript');
    assert.equal(a1.metrics.hasSyntaxError, false);
    assert.equal(a1.findings.length, 0, a1.findings.map((f) => `${f.ruleId}@${f.line}`).join(', '));
  }

  // Genel amaçlı backend/algoritma modülleri
  const modulePrompts = [
    'TypeScript ile O(1) çalışan kapasite sınırlı LRU Cache veri yapısı modülü yaz.',
    'Python ile ikili arama, merge sort ve asal sayı üretici algoritmaları yaz.',
    'JavaScript ile SSRF korumalı, timeout ve retry destekli güvenli HTTP istemcisi yaz.',
    'TypeScript ile sipariş yaşam döngüsü için State Machine (durum makinesi) modülü yaz.',
    'JavaScript ile aylık taksit ve amortisman tablosu çıkaran kredi ödeme planı hesaplayıcı yaz.',
    'JavaScript ile girdi değerlerini 50 eşiğine göre değerlendirip özet üreten yardımcı fonksiyon yaz.',
  ];
  for (const prompt of modulePrompts) {
    const built = buildCodeLocally({ prompt, targetLanguage: 'auto' });
    const a1 = await runA1StaticDiscovery(built.code, built.language);
    assert.equal(a1.metrics.hasSyntaxError, false, `Syntax hatası: ${prompt}`);
    assert.equal(a1.metrics.hasTypeError, false, `TypeScript hatası: ${prompt}`);
    assert.equal(
      a1.findings.length,
      0,
      `Beklenmeyen A1 bulgusu (${prompt}): ${a1.findings.map((f) => `${f.ruleId}@${f.line}`).join(', ')}`
    );
    const run = await executeInIsolatedSandbox({
      code: built.code,
      language: built.language as 'JavaScript' | 'TypeScript' | 'Python',
      timeoutMs: 3000,
    });
    assert.equal(run.ok, true, `Sandbox hatası (${prompt}): ${run.stderr}`);
  }
});

test('30. Genel A4 otomatik test sentezi ve yeni AST kuralları (async-promise-executor, array-delete-operator) çalışır', async () => {
  const userJs = `function ortalamaHesapla(notlar) {
  if (!Array.isArray(notlar) || notlar.length === 0) return 0;
  return notlar.reduce((t, n) => t + Number(n || 0), 0) / notlar.length;
}`;
  const a1Js = await runA1StaticDiscovery(userJs, 'JavaScript');
  const a2Js = runLocalA2RootCause(userJs, a1Js, 'all');
  const a4Js = runLocalA4DesignTests(userJs, a1Js, a2Js);
  assert.equal(a4Js.runnableLanguage, 'JavaScript');
  assert.ok(a4Js.tests.length >= 2, 'Keyfi kullanıcı JS fonksiyonu için A4 testi üretilmeli');
  const suiteJs = await runTestSuiteInSandbox({
    language: 'JavaScript',
    originalCode: userJs,
    fixedCode: userJs,
    tests: a4Js.tests,
  });
  assert.equal(suiteJs.executed, true);
  assert.equal(suiteJs.originalFailed, 0, JSON.stringify(suiteJs.results));
  assert.ok(suiteJs.originalPassed >= 2);

  const userPy = `def liste_toplami(sayilar):
    if not sayilar:
        return 0
    return sum(sayilar)`;
  const a1Py = await runA1StaticDiscovery(userPy, 'Python');
  const a2Py = runLocalA2RootCause(userPy, a1Py, 'all');
  const a4Py = runLocalA4DesignTests(userPy, a1Py, a2Py);
  assert.equal(a4Py.runnableLanguage, 'Python');
  assert.ok(a4Py.tests.length >= 2, 'Keyfi kullanıcı Python fonksiyonu için A4 testi üretilmeli');
  const suitePy = await runTestSuiteInSandbox({
    language: 'Python',
    originalCode: userPy,
    fixedCode: userPy,
    tests: a4Py.tests,
  });
  assert.equal(suitePy.executed, true);
  assert.equal(suitePy.originalFailed, 0, JSON.stringify(suitePy.results));

  // Yeni AST kuralları + A3 splice yaması + A6 onayı
  const buggyAsyncAndDelete = `function ogeleriTemizle(liste, indeks) {
  delete liste[indeks];
  return liste;
}
function asenkronIs() {
  return new Promise(async (resolve) => {
    resolve(42);
  });
}`;
  const a1Buggy = await runA1StaticDiscovery(buggyAsyncAndDelete, 'JavaScript');
  assert.ok(a1Buggy.findings.some((f) => f.ruleId === 'array-delete-operator'));
  assert.ok(a1Buggy.findings.some((f) => f.ruleId === 'async-promise-executor'));

  const fullReport = await runLevel2Pipeline({
    code: buggyAsyncAndDelete,
    languageHint: 'JavaScript',
    focus: 'all',
    engineMode: 'local',
  });
  assert.ok(fullReport.findings.some((f) => /delete/i.test(f.title)));
  assert.ok(fullReport.findings.some((f) => /Promise.*async/i.test(f.title)));
  assert.ok(fullReport.fixedCode.includes('.splice('));
});

test('31. İzole çalışma alanı sistem yollarını (/etc/passwd) ve kök dışı traversal denemelerini reddeder', async () => {
  const blockedSystem = resolveWorkspacePath('/', '/etc/passwd');
  assert.equal(blockedSystem.ok, false);
  const blockedProc = resolveWorkspacePath('/ornekler', '/proc/self/environ');
  assert.equal(blockedProc.ok, false);
  const blockedTraversal = resolveWorkspacePath('/ornekler', '../../etc/passwd');
  assert.equal(blockedTraversal.ok, false);
  const blockedRootEscape = resolveWorkspacePath('/', '../secret');
  assert.equal(blockedRootEscape.ok, false);

  // Kök içi güvenli gezinti serbest kalmalı
  const allowedSub = resolveWorkspacePath('/', 'ornekler');
  assert.equal(allowedSub.ok, true);
  if (allowedSub.ok) assert.equal(allowedSub.posixPath, '/ornekler');
  const allowedBack = resolveWorkspacePath('/ornekler', '..');
  assert.equal(allowedBack.ok, true);
  if (allowedBack.ok) assert.equal(allowedBack.posixPath, '/');

  const sess = getOrCreateWorkspaceSession({ sessionId: 'test-sec-session', ownerId: 'test-owner-sec' });
  const catRes = await executeTerminalCommand({
    sessionId: sess.id,
    ownerId: 'test-owner-sec',
    command: 'cat /etc/passwd',
  });
  assert.notEqual(catRes.exitCode, 0);
  assert.ok(catRes.stderr.includes('Güvenlik sınırı'));
});

test('32. Geliştirici kabuğu uçtan uca iş akışı (mkdir, echo, ls, node, analiz, fix --save, insa, python, env, pkg list)', async () => {
  const ownerId = 'test-owner-e2e';
  const sess = getOrCreateWorkspaceSession({ sessionId: 'test-e2e-shell', ownerId });

  const mk = await executeTerminalCommand({ sessionId: sess.id, ownerId, command: 'mkdir araclar' });
  assert.equal(mk.exitCode, 0);

  const wr = await executeTerminalCommand({
    sessionId: sess.id,
    ownerId,
    command: 'echo "console.log(21 * 2);" > araclar/carp.js',
  });
  assert.equal(wr.exitCode, 0);

  const runJs = await executeTerminalCommand({ sessionId: sess.id, ownerId, command: 'node araclar/carp.js' });
  assert.equal(runJs.exitCode, 0);
  assert.ok(runJs.stdout.includes('42'));

  // Hatalı örnek üzerinde analiz + fix --save + tekrar test
  const auditErr = await executeTerminalCommand({
    sessionId: sess.id,
    ownerId,
    command: 'analiz ornekler/sepet_hatali.js',
  });
  assert.equal(auditErr.exitCode, 0);
  assert.ok(auditErr.analysisReport);
  assert.ok(auditErr.analysisReport.findings.length >= 2);

  const fixSave = await executeTerminalCommand({
    sessionId: sess.id,
    ownerId,
    command: 'fix ornekler/sepet_hatali.js --save',
  });
  assert.equal(fixSave.exitCode, 0);
  assert.ok(fixSave.stdout.includes('Kaydedilen dosya:'));

  const testFixed = await executeTerminalCommand({
    sessionId: sess.id,
    ownerId,
    command: 'test ornekler/sepet_hatali.js',
  });
  assert.equal(testFixed.exitCode, 0);

  // Doğal dilden Python algoritması inşa edip hemen çalıştır
  const builtPy = await executeTerminalCommand({
    sessionId: sess.id,
    ownerId,
    command: 'insa "Python ile ikili arama ve asal sayı üretici yaz" --out=araclar/alg.py',
  });
  assert.equal(builtPy.exitCode, 0);
  assert.equal(builtPy.buildResult?.language, 'Python');

  const runPy = await executeTerminalCommand({ sessionId: sess.id, ownerId, command: 'python araclar/alg.py' });
  assert.equal(runPy.exitCode, 0, runPy.stderr);

  // env gizli değişken sızdırmaz; pkg list gerçek araçları döndürür
  const envRes = await executeTerminalCommand({ sessionId: sess.id, ownerId, command: 'env' });
  assert.equal(envRes.exitCode, 0);
  assert.ok(!envRes.stdout.includes('GEMINI_API_KEY='));

  const pkgRes = await executeTerminalCommand({ sessionId: sess.id, ownerId, command: 'pkg list' });
  assert.equal(pkgRes.exitCode, 0);
  assert.ok(pkgRes.stdout.includes('python3') || pkgRes.stdout.includes('node'));
});

test('33. Gerçek Linux Bash boru hatları, sed/awk, git, npm init ve kalıcı cd güvenlikle çalışır', async () => {
  const ownerId = 'test-owner-bash';
  const sess = getOrCreateWorkspaceSession({ sessionId: 'test-real-bash', ownerId });

  // Boru hattı + awk + grep
  const pipeRes = await executeTerminalCommand({
    sessionId: sess.id,
    ownerId,
    command: 'printf "elma 10\\narmut 25\\nelma 5\\n" | grep elma | awk \'{s+=$2} END {print s}\'',
  });
  assert.equal(pipeRes.exitCode, 0, pipeRes.stderr);
  assert.equal(pipeRes.stdout.trim(), '15');

  // Kalıcı cd + npm init -y + git init/add/commit
  const cdRes = await executeTerminalCommand({ sessionId: sess.id, ownerId, command: 'cd projeler && pwd' });
  assert.equal(cdRes.exitCode, 0, cdRes.stderr);
  assert.equal(cdRes.cwd, '/projeler');
  assert.ok(cdRes.stdout.includes('/workspace/projeler'));

  const npmInit = await executeTerminalCommand({ sessionId: sess.id, ownerId, command: 'npm init -y' });
  assert.equal(npmInit.exitCode, 0, npmInit.stderr);
  assert.ok(npmInit.files.some((f) => f.path === 'projeler/package.json'));

  const gitFlow = await executeTerminalCommand({
    sessionId: sess.id,
    ownerId,
    command: 'git init && git add package.json && git commit -m "ilk" && git log --oneline -n 1',
  });
  assert.equal(gitFlow.exitCode, 0, gitFlow.stderr);
  assert.ok(gitFlow.stdout.includes('ilk'));

  // Güvenlik: sembolik bağ ile /etc/passwd okuma girişimi temizlenip reddedilmeli
  const symRes = await executeTerminalCommand({
    sessionId: sess.id,
    ownerId,
    command: 'ln -s /etc/passwd sizinti.txt && cat sizinti.txt',
  });
  assert.notEqual(symRes.exitCode, 0);
  assert.ok(symRes.stderr.includes('Güvenlik sınırı'));
});

test('34. Harici dosya toplu yükleme (uploadWorkspaceFiles) traversal/binary engeller ve Bash + A1-A7 ile okunur', async () => {
  const ownerId = 'test-owner-upload';
  const sess = getOrCreateWorkspaceSession({ sessionId: 'test-upload-batch', ownerId });
  const uploadRes = uploadWorkspaceFiles({
    sessionId: sess.id,
    ownerId,
    files: [
      {
        relativePath: 'modul/hesap.js',
        content: 'function kare(x) { if (x == 0) return 0; return x * x; }\nconsole.log(kare(5));\n',
      },
      {
        relativePath: '../../etc/shadow',
        content: 'evil',
      },
      {
        relativePath: 'binary.dat',
        content: 'abc\0def',
      },
    ],
  });

  assert.equal(uploadRes.uploadedCount, 1);
  assert.deepEqual(uploadRes.uploadedPaths, ['yuklenenler/modul/hesap.js']);
  assert.equal(uploadRes.rejected.length, 2);

  const catUploaded = await executeTerminalCommand({
    sessionId: sess.id,
    ownerId,
    command: 'cat yuklenenler/modul/hesap.js | grep kare',
  });
  assert.equal(catUploaded.exitCode, 0, catUploaded.stderr);
  assert.ok(catUploaded.stdout.includes('function kare'));

  const auditUploaded = await executeTerminalCommand({
    sessionId: sess.id,
    ownerId,
    command: 'analiz yuklenenler/modul/hesap.js',
  });
  assert.ok(auditUploaded.analysisReport);
  assert.ok(auditUploaded.analysisReport.findings.some((f) => /==/.test(f.title) || /eşitlik/i.test(f.title)));
});

test('35. Yükseltilmiş HTML <script> AST analizi ile mantıklı A3 düzeltmeleri (missing-await, sql-template, sort, py timeout) çalışır', async () => {
  const htmlWithBug = `<!doctype html>
<html>
<body>
  <button onclick="calistir()">Tikla</button>
  <script>
    const notlar = [10, 2, 1];
    notlar.sort();
    const ad = "<strong>ali</strong>";
    document.getElementById("out").innerHTML = ad;
  </script>
</body>
</html>`;

  const htmlA1 = await runA1StaticDiscovery(htmlWithBug, 'HTML');
  assert.ok(htmlA1.metrics.parsersUsed.includes('acorn_ast'));
  assert.ok(htmlA1.findings.some((f) => f.ruleId === 'array-sort-lexicographic'));
  assert.ok(htmlA1.findings.some((f) => f.ruleId === 'xss-innerhtml'));

  const jsBugs = `async function veriCek() {
  return 1;
}
async function islem(db, id, sira) {
  const sonuc = veriCek();
  const q = \`SELECT * FROM users WHERE id = \${id}\`;
  await db.query(q);
  const liste = [10, 2, 5];
  liste.sort();
  return JSON.parse(sira);
}`;

  const report = await runLevel2Pipeline({
    code: jsBugs,
    languageHint: 'JavaScript',
    focus: 'all',
    engineMode: 'local',
  });

  assert.ok(report.fixedCode.includes('const sonuc = await veriCek()'), report.fixedCode);
  assert.ok(report.fixedCode.includes('$1') && report.fixedCode.includes('qParams'), report.fixedCode);
  assert.ok(report.fixedCode.includes('localeCompare'), report.fixedCode);
  assert.ok(report.fixedCode.includes('try { return JSON.parse(sira); }'), report.fixedCode);

  // Düzeltilen JS sözdizimi hatası içermemeli
  const postA1 = await runA1StaticDiscovery(report.fixedCode, 'JavaScript');
  assert.equal(postA1.metrics.hasSyntaxError, false);

  const pyBug = `import requests

def cek(db_cur, uid):
    db_cur.execute(f"SELECT id FROM users WHERE id = {uid}")
    return requests.get("https://example.com").text
`;
  const pyReport = await runLevel2Pipeline({
    code: pyBug,
    languageHint: 'Python',
    focus: 'all',
    engineMode: 'local',
  });
  assert.ok(pyReport.fixedCode.includes('timeout=10'), pyReport.fixedCode);
  assert.ok(pyReport.fixedCode.includes('(uid,)'), pyReport.fixedCode);
});

test('36. Yeni derin A1 kuralları (off-by-one-array-index, bitwise, secret-log, unhandled-then, HTML/Python) ve A3 düzeltmeleri çalışır', async () => {
  const jsDeep = `function denetle(arr, a, b, req, res, password, el, isim) {
  const son = arr[arr.length];
  if (a & b) {
    console.log("pw:", password);
  }
  fetchData().then((x) => x);
  el.innerHTML = \`<span>\${isim}</span>\`;
  res.redirect(req.query.next);
  return son;
}`;

  const a1Js = await runA1StaticDiscovery(jsDeep, 'JavaScript');
  const ruleSet = new Set(a1Js.findings.map((f) => f.ruleId));
  for (const expected of [
    'off-by-one-array-index',
    'bitwise-in-condition',
    'console-log-secret',
    'promise-unhandled-then',
    'xss-innerhtml',
    'open-redirect',
  ]) {
    assert.ok(ruleSet.has(expected), `Beklenen kural eksik: ${expected} (bulunan: ${[...ruleSet].join(', ')})`);
  }

  const reportJs = await runLevel2Pipeline({
    code: jsDeep,
    languageHint: 'JavaScript',
    focus: 'all',
    engineMode: 'local',
  });
  assert.ok(reportJs.fixedCode.includes('arr[arr.length - 1]'), reportJs.fixedCode);
  assert.ok(reportJs.fixedCode.includes('a && b'), reportJs.fixedCode);
  assert.ok(reportJs.fixedCode.includes('[GİZLENDİ]'), reportJs.fixedCode);
  assert.ok(reportJs.fixedCode.includes('.catch('), reportJs.fixedCode);
  assert.ok(reportJs.fixedCode.includes('textContent'), reportJs.fixedCode);
  assert.ok(reportJs.fixedCode.includes('startsWith("/")'), reportJs.fixedCode);

  const postJsA1 = await runA1StaticDiscovery(reportJs.fixedCode, 'JavaScript');
  assert.equal(postJsA1.metrics.hasSyntaxError, false);

  // HTML tabnabbing + HTTP script src + inline JS otomatik A3 tamiri
  const badHtml = `<!doctype html>
<html>
<head><script src="http://cdn.example.com/lib.js"></script></head>
<body>
  <a href="https://example.com" target="_blank">Harici</a>
  <script>
    const sayilar = [10, 2, 1];
    sayilar.sort();
  </script>
</body>
</html>`;
  const a1Html = await runA1StaticDiscovery(badHtml, 'HTML');
  assert.ok(a1Html.findings.some((f) => f.ruleId === 'html-noopener-missing'));
  assert.ok(a1Html.findings.some((f) => f.ruleId === 'html-insecure-script-src'));
  assert.ok(a1Html.findings.some((f) => f.ruleId === 'array-sort-lexicographic'));

  const reportHtml = await runLevel2Pipeline({
    code: badHtml,
    languageHint: 'HTML',
    focus: 'all',
    engineMode: 'local',
  });
  assert.ok(reportHtml.fixedCode.includes('rel="noopener noreferrer"'), reportHtml.fixedCode);
  assert.ok(reportHtml.fixedCode.includes('https://cdn.example.com/lib.js'), reportHtml.fixedCode);
  assert.ok(reportHtml.fixedCode.includes('localeCompare'), reportHtml.fixedCode);

  // Python verify=False TLS kuralı
  const pyTls = `import requests

def cek():
    return requests.get("https://api.example.com", verify=False, timeout=5)
`;
  const a1Py = await runA1StaticDiscovery(pyTls, 'Python');
  assert.ok(a1Py.findings.some((f) => f.ruleId === 'py-requests-verify-false'));
  const reportPy = await runLevel2Pipeline({
    code: pyTls,
    languageHint: 'Python',
    focus: 'all',
    engineMode: 'local',
  });
  assert.ok(reportPy.fixedCode.includes('verify=True'), reportPy.fixedCode);
});

test('37. Evrensel sıfır-çıkmaz inşa motoru yeni stüdyo araçlarını ve hiç görülmemiş istekleri hatasız üretir', async () => {
  const webPrompts = [
    'Canlı regex test aracı yap',
    'Base64 ve JSON biçimlendirici stüdyosu yap',
    'Kriptografik şifre ve UUID üreteci uygulaması yap',
    'Güvenli Markdown önizleyici web aracı yap',
    'Renk paleti ve WCAG kontrast hesaplayıcı yap',
    'Dinamik SVG çubuk grafik stüdyosu yap',
    'Bilgisayara karşı XOX oyunu yap',
    'Uzay roketi yakıt verimliliği simülatörü web uygulaması yap',
  ];

  for (const prompt of webPrompts) {
    const built = buildCodeLocally({ prompt, targetLanguage: 'auto' });
    assert.equal(built.language, 'HTML', `HTML bekleniyordu: ${prompt}`);
    const a1Full = await runA1StaticDiscovery(built.code, 'HTML');
    assert.equal(a1Full.metrics.hasSyntaxError, false, `HTML/JS sözdizimi hatası (${prompt})`);
    assert.equal(
      a1Full.findings.length,
      0,
      `Beklenmeyen A1 bulgusu (${prompt}): ${a1Full.findings.map((f) => `${f.ruleId}@${f.line}`).join(', ')}`
    );
  }

  const codePrompts = [
    'JavaScript ile matris çarpımı ve transpoz hesaplayan modül yaz',
    'TypeScript ile BFS en kısa yol graf çözümleyici yaz',
    'Python ile metinden e-posta ve tarih ayıklayan regex modülü yaz',
    'JavaScript ile uzay mekiği itki katsayısı 2.4 olan özel hesaplama motoru yaz',
    'Python ile akustik rezonans katsayısı 1.75 olan dalga hesaplayıcı yaz',
  ];

  for (const prompt of codePrompts) {
    const built = buildCodeLocally({ prompt, targetLanguage: 'auto' });
    const a1 = await runA1StaticDiscovery(built.code, built.language);
    assert.equal(a1.metrics.hasSyntaxError, false, `Syntax hatası: ${prompt}`);
    assert.equal(a1.metrics.hasTypeError, false, `TypeScript hatası: ${prompt}`);
    assert.equal(a1.findings.length, 0, `Bulgular (${prompt}): ${a1.findings.map((f) => f.ruleId).join(', ')}`);

    const run = await executeInIsolatedSandbox({
      code: built.code,
      language: built.language as 'JavaScript' | 'TypeScript' | 'Python',
      timeoutMs: 3000,
    });
    assert.equal(run.ok, true, `Sandbox hatası (${prompt}): ${run.stderr}`);
  }
});

test('38. Kabuk insa komutu HTML ve Python üzerinde tam A1–A7 orkestratörü ile temiz dosya üretir', async () => {
  const ownerId = 'test-owner-orch';
  const sess = getOrCreateWorkspaceSession({ sessionId: 'test-orch-shell', ownerId });
  const webRes = await executeTerminalCommand({
    sessionId: sess.id,
    ownerId,
    command: 'insa "WCAG kontrast ve renk paleti aracı yap" --out=projeler/renk.html',
  });
  assert.equal(webRes.exitCode, 0, webRes.stderr);
  assert.equal(webRes.buildResult?.language, 'HTML');
  assert.ok(webRes.buildResult?.verificationReport);
  assert.equal(webRes.buildResult?.verificationReport?.findings.length, 0);
  assert.ok(webRes.previewHtml?.html.includes('Kontrast'));

  const novelJs = await executeTerminalCommand({
    sessionId: sess.id,
    ownerId,
    command: 'insa "JavaScript ile fotovoltaik panel verim simülatörü yaz" --out=projeler/solar.js',
  });
  assert.equal(novelJs.exitCode, 0, novelJs.stderr);
  assert.equal(novelJs.buildResult?.language, 'JavaScript');
  assert.equal(novelJs.buildResult?.verificationReport?.verdict, 'verified_clean');

  const execSolar = await executeTerminalCommand({
    sessionId: sess.id,
    ownerId,
    command: 'node projeler/solar.js',
  });
  assert.equal(execSolar.exitCode, 0, execSolar.stderr);
  assert.ok(execSolar.stdout.includes('hesaplananDeger'));
});

test('39. Terminal API kimlik doğrulaması (401) ve oturum sahipliği (403) başka kullanıcının erişimini engeller', async () => {
  const tokenVerifier: TokenVerifier = async (authHeader) => {
    if (authHeader === 'Bearer token-alice') {
      return { uid: 'uid-alice', email: 'alice@example.com', emailVerified: true, name: 'Alice' };
    }
    if (authHeader === 'Bearer token-bob') {
      return { uid: 'uid-bob', email: 'bob@example.com', emailVerified: true, name: 'Bob' };
    }
    if (authHeader === 'Bearer token-unverified') {
      return { uid: 'uid-unverified', email: 'unverified@example.com', emailVerified: false, name: 'Unverified' };
    }
    return null;
  };

  const app = createApp({ tokenVerifier });
  const server = http.createServer(app);
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));

  try {
    const addr = server.address();
    assert.ok(addr && typeof addr !== 'string');
    const baseUrl = `http://127.0.0.1:${addr.port}`;

    // Kimlik doğrulamasız istekler 401 dönmeli
    const unauthSession = await fetch(`${baseUrl}/api/terminal/session`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sessionId: 'ws-owned-1' }),
    });
    assert.equal(unauthSession.status, 401);

    const unauthList = await fetch(`${baseUrl}/api/terminal/sessions`);
    assert.equal(unauthList.status, 401);

    // E-posta doğrulaması olmayan kullanıcı Firestore kurallarıyla paralel olarak 401 almalı
    const unverifiedSession = await fetch(`${baseUrl}/api/terminal/session`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: 'Bearer token-unverified',
      },
      body: JSON.stringify({ sessionId: 'ws-unverified-1' }),
    });
    assert.equal(unverifiedSession.status, 401);

    const unverifiedList = await fetch(`${baseUrl}/api/terminal/sessions`, {
      headers: { Authorization: 'Bearer token-unverified' },
    });
    assert.equal(unverifiedList.status, 401);

    // Alice kendi oturumunu oluşturup özel dosya yazar
    const aliceCreate = await fetch(`${baseUrl}/api/terminal/session`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: 'Bearer token-alice',
      },
      body: JSON.stringify({ sessionId: 'ws-owned-1' }),
    });
    assert.equal(aliceCreate.status, 200);

    const aliceWrite = await fetch(`${baseUrl}/api/terminal/file`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: 'Bearer token-alice',
      },
      body: JSON.stringify({
        sessionId: 'ws-owned-1',
        path: 'projeler/gizli.js',
        content: 'console.log("yalnizca-alice");\n',
      }),
    });
    assert.equal(aliceWrite.status, 200);

    // Bob oturum kimliğini bilse bile session, file, upload ve exec isteklerinde 403 almalı
    const bobSession = await fetch(`${baseUrl}/api/terminal/session`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: 'Bearer token-bob',
      },
      body: JSON.stringify({ sessionId: 'ws-owned-1' }),
    });
    assert.equal(bobSession.status, 403);

    const bobFile = await fetch(`${baseUrl}/api/terminal/file`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: 'Bearer token-bob',
      },
      body: JSON.stringify({
        sessionId: 'ws-owned-1',
        path: 'projeler/gizli.js',
        content: 'overwrite',
      }),
    });
    assert.equal(bobFile.status, 403);

    const bobUpload = await fetch(`${baseUrl}/api/terminal/upload`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: 'Bearer token-bob',
      },
      body: JSON.stringify({
        sessionId: 'ws-owned-1',
        files: [{ relativePath: 'sizma.txt', content: 'x' }],
      }),
    });
    assert.equal(bobUpload.status, 403);

    const bobExec = await fetch(`${baseUrl}/api/terminal/exec`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: 'Bearer token-bob',
      },
      body: JSON.stringify({
        sessionId: 'ws-owned-1',
        command: 'cat projeler/gizli.js',
      }),
    });
    assert.equal(bobExec.status, 403);

    // Alice oturum listesinde kendi oturumunu görür; Bob ise görmez
    const aliceListRes = await fetch(`${baseUrl}/api/terminal/sessions`, {
      headers: { Authorization: 'Bearer token-alice' },
    });
    const aliceListJson = (await aliceListRes.json()) as { sessions: Array<{ id: string }> };
    assert.ok(aliceListJson.sessions.some((s) => s.id === 'ws-owned-1'));

    const bobListRes = await fetch(`${baseUrl}/api/terminal/sessions`, {
      headers: { Authorization: 'Bearer token-bob' },
    });
    const bobListJson = (await bobListRes.json()) as { sessions: Array<{ id: string }> };
    assert.equal(bobListJson.sessions.some((s) => s.id === 'ws-owned-1'), false);
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
});

test('40. SQLite kalıcılığı sunucu yeniden başlatma simülasyonunda dosyaları, cwd ve sahipliği korur', async () => {
  const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'ajan-db-restart-'));
  const dbFile = path.join(tempDir, 'workspaces.db');
  const sessionId = 'ws-persist-restart-1';
  const ownerId = 'uid-persist-owner';

  try {
    resetWorkspaceDbForTests(dbFile);
    clearInMemorySessionsForTest();

    getOrCreateWorkspaceSession({ sessionId, ownerId });
    const cdRes = await executeTerminalCommand({
      sessionId,
      ownerId,
      command: 'cd projeler && echo "export const KALICI = 777;" > kalici.js',
    });
    assert.equal(cdRes.exitCode, 0, cdRes.stderr);
    assert.equal(cdRes.cwd, '/projeler');

    // Sunucu belleğini tamamen sıfırla ve DB bağlantısını kapat/yeniden aç
    clearInMemorySessionsForTest();
    resetWorkspaceDbForTests(dbFile);

    const restored = getOrCreateWorkspaceSession({ sessionId, ownerId });
    assert.equal(restored.cwd, '/projeler');
    const savedFile = restored.files.get('projeler/kalici.js');
    assert.ok(savedFile);
    assert.ok(savedFile.content.includes('KALICI = 777'));

    // Yeniden başlatma sonrasında bile başka bir kullanıcı bu oturuma erişemez
    assert.throws(
      () => getOrCreateWorkspaceSession({ sessionId, ownerId: 'uid-attacker' }),
      WorkspaceOwnershipError
    );
  } finally {
    clearInMemorySessionsForTest();
    resetWorkspaceDbForTests(':memory:');
    fs.rmSync(tempDir, { recursive: true, force: true });
  }
});

test('41. Bulut dosya silme senkronizasyon planlayıcısı (planCloudFileSync) ve restoreFromCloud diriltme koruması', () => {
  // Kısmi silme ve güncelleme/ekleme planı
  const partialPlan = planCloudFileSync(
    [
      { docId: 'doc_a', content: 'v1', language: 'JavaScript' },
      { docId: 'doc_b', content: 'old', language: 'JavaScript' },
      { docId: 'doc_deleted', content: 'legacy', language: 'JavaScript' },
    ],
    [
      { docId: 'doc_a', path: 'projeler/a.js', content: 'v1', language: 'JavaScript' },
      { docId: 'doc_b', path: 'projeler/b.js', content: 'new', language: 'JavaScript' },
      { docId: 'doc_c', path: 'projeler/c.js', content: 'fresh', language: 'JavaScript' },
    ]
  );

  assert.equal(partialPlan.creates.length, 1);
  assert.equal(partialPlan.creates[0].path, 'projeler/c.js');
  assert.equal(partialPlan.updates.length, 1);
  assert.equal(partialPlan.updates[0].docId, 'doc_b');
  assert.deepEqual(partialPlan.deleteDocIds, ['doc_deleted']);

  // Tüm dosyalar silindiğinde ([] desired) buluttaki tüm dokümanlar silinmek üzere planlanmalı
  const emptyPlan = planCloudFileSync(
    [
      { docId: 'doc_a', content: 'v1', language: 'JavaScript' },
      { docId: 'doc_b', content: 'v2', language: 'JavaScript' },
    ],
    []
  );
  assert.equal(emptyPlan.creates.length, 0);
  assert.equal(emptyPlan.updates.length, 0);
  assert.deepEqual(emptyPlan.deleteDocIds, ['doc_a', 'doc_b']);

  // Yeni sunucu konteynerinde restoreFromCloud: true ile silinmiş starter dosyalar geri gelmemeli
  clearInMemorySessionsForTest();
  resetWorkspaceDbForTests(':memory:');

  const restoredEmpty = getOrCreateWorkspaceSession({
    sessionId: 'ws-cloud-empty-1',
    ownerId: 'uid-cloud-owner',
    restoreFromCloud: true,
    restoreFiles: [],
  });
  assert.equal(restoredEmpty.files.size, 0);
  assert.equal(restoredEmpty.files.has('ornekler/sepet_hatali.js'), false);

  const restoredSubset = getOrCreateWorkspaceSession({
    sessionId: 'ws-cloud-subset-1',
    ownerId: 'uid-cloud-owner',
    restoreFromCloud: true,
    restoreFiles: [
      {
        path: 'projeler/ozel.js',
        content: 'console.log(42);\n',
        language: 'JavaScript',
        updatedAt: new Date().toISOString(),
      },
    ],
  });
  assert.equal(restoredSubset.files.size, 1);
  assert.ok(restoredSubset.files.has('projeler/ozel.js'));
  assert.equal(restoredSubset.files.has('ornekler/sepet_hatali.js'), false);
});

test('42. Evrensel istemden kod üretimi (HTML/JS/TS/Python) + API /api/build A1-A7 ajan izi ve Hibrit yedekleme', async () => {
  // Herhangi bir özgün alan takip isteği HTML CRUD + script ile üretilmeli ve A1'den temiz geçmeli
  const htmlTracker = buildCodeLocally({ prompt: 'Akvaryum su kalitesi ve pH dengeleme takip aracı yap' });
  assert.equal(htmlTracker.language, 'HTML');
  assert.ok(htmlTracker.code.toLowerCase().includes('<!doctype html>') && htmlTracker.code.includes('<script>'));
  const htmlTrackerA1 = await runA1StaticDiscovery(htmlTracker.code, 'HTML');
  assert.equal(htmlTrackerA1.metrics.hasSyntaxError, false);
  assert.equal(htmlTrackerA1.findings.length, 0);

  // Özgün simülatör/hesaplayıcı isteği evrensel stüdyo + <svg> grafik + localStorage ile üretilmeli
  const htmlSim = buildCodeLocally({ prompt: 'Akvaryum pH ve tuzluluk denge simülatörü aracı yap' });
  assert.equal(htmlSim.language, 'HTML');
  assert.ok(htmlSim.code.toLowerCase().includes('<!doctype html>') && htmlSim.code.includes('<svg'));
  const htmlSimA1 = await runA1StaticDiscovery(htmlSim.code, 'HTML');
  assert.equal(htmlSimA1.metrics.hasSyntaxError, false);
  assert.equal(htmlSimA1.findings.length, 0);

  // Özgün Python isteği AST + sandbox kontrolünden geçmeli
  const pyRes = buildCodeLocally({ prompt: 'Python ile sera nem sensörü kalibrasyon ve ortalama analiz aracı yaz' });
  assert.equal(pyRes.language, 'Python');
  const pyA1 = await runA1StaticDiscovery(pyRes.code, 'Python');
  assert.equal(pyA1.metrics.hasSyntaxError, false);
  const pyExec = await executeInIsolatedSandbox({ language: 'Python', code: pyRes.code });
  assert.equal(pyExec.exitCode, 0, pyExec.stderr);

  // Özgün TypeScript isteği tsc --noEmit ve sandbox execution kontrolünden geçmeli
  const tsRes = buildCodeLocally({ prompt: 'TypeScript ile lojistik kargo rota maliyet hesaplayıcı yaz' });
  assert.equal(tsRes.language, 'TypeScript');
  const tsA1 = await runA1StaticDiscovery(tsRes.code, 'TypeScript');
  assert.equal(tsA1.metrics.hasSyntaxError, false);
  assert.equal(tsA1.metrics.hasTypeError, false);
  const tsExec = await executeInIsolatedSandbox({ language: 'TypeScript', code: tsRes.code });
  assert.equal(tsExec.exitCode, 0, tsExec.stderr);

  // HTTP /api/build uç noktası A1-A7 ajan izini dönmeli ve API anahtarı yokken Hibrit seçilse bile yerel motora düşmeli
  const prevApiKey = process.env.GEMINI_API_KEY;
  delete process.env.GEMINI_API_KEY;
  const app = createApp();
  const server = http.createServer(app);
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));

  try {
    const addr = server.address();
    assert.ok(addr && typeof addr !== 'string');
    const baseUrl = `http://127.0.0.1:${addr.port}`;

    const buildHttp = await fetch(`${baseUrl}/api/build`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        prompt: 'JavaScript ile elektrikli araç şarj maliyeti ve menzil hesaplayıcı yaz',
        engineMode: 'hybrid',
      }),
    });
    assert.equal(buildHttp.status, 200);
    const buildJson = (await buildHttp.json()) as {
      language: string;
      engineUsed: string;
      fallbackNotice?: string | null;
      verificationReport?: {
        verdict: string;
        trace: Array<{ agentId: string; status: string }>;
      };
    };

    assert.equal(buildJson.language, 'JavaScript');
    assert.equal(buildJson.engineUsed, 'local');
    assert.ok(buildJson.fallbackNotice && buildJson.fallbackNotice.length > 0);
    assert.ok(buildJson.verificationReport);
    assert.equal(buildJson.verificationReport.verdict, 'verified_clean');
    const traceIds = buildJson.verificationReport.trace.map((t) => t.agentId);
    for (const id of ['A1', 'A2', 'A3', 'A4', 'A5', 'A6', 'A7']) {
      assert.ok(traceIds.includes(id), `Eksik ajan izi: ${id}`);
    }
  } finally {
    if (prevApiKey !== undefined) {
      process.env.GEMINI_API_KEY = prevApiKey;
    } else {
      delete process.env.GEMINI_API_KEY;
    }
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
});

test('43. Yeni interaktif önizleme arketipleri (mağaza, tanıtım, çizim canvas, hafıza oyunu, piyano ve keyfi istekler) sıfır A1 hatasıyla üretilir', async () => {
  const cases = [
    {
      prompt: 'Kahve dükkanı e-ticaret vitrini ve sepeti',
      archetype: 'storefront-app',
      expectToken: 'Sepet ve Ödeme Özeti',
    },
    {
      prompt: 'Yazılım stüdyosu tanıtım ve teklif hesaplama sayfası',
      archetype: 'landing-app',
      expectToken: 'Anlık Kapsam',
    },
    {
      prompt: 'Fırça rengi ve PNG indirmeli çizim tahtası',
      archetype: 'canvas-draw-app',
      expectToken: '<canvas id="drawCanvas"',
    },
    {
      prompt: '4x4 hafıza kart eşleştirme oyunu',
      archetype: 'memory-game-app',
      expectToken: 'memBoard',
    },
    {
      prompt: 'Klavyeden çalınan piyano ve BPM metronom',
      archetype: 'audio-synth-app',
      expectToken: 'AudioContext',
    },
    {
      prompt: 'Güneş sistemi yörünge enerji dengesi',
      archetype: 'universal-web-tool',
      expectToken: '<svg id="chartSvg"',
    },
  ];

  for (const item of cases) {
    const built = buildCodeLocally({ prompt: item.prompt, targetLanguage: 'auto' });
    assert.equal(built.language, 'HTML', `HTML önizleme bekleniyordu: ${item.prompt}`);
    assert.equal(built.plan.archetype, item.archetype, `Beklenen arketip (${item.prompt})`);
    assert.ok(built.code.includes(item.expectToken), `Eksik içerik (${item.prompt}): ${item.expectToken}`);

    const a1 = await runA1StaticDiscovery(built.code, 'HTML');
    assert.equal(a1.metrics.hasSyntaxError, false, `Syntax hatası: ${item.prompt}`);
    assert.equal(
      a1.findings.length,
      0,
      `Beklenmeyen A1 bulgusu (${item.prompt}): ${a1.findings.map((f) => `${f.ruleId}@${f.line}`).join(', ')}`
    );
  }
});

test('44. 3B fizik simülasyonu arketipi sıfır A1 hatası üretir ve POST /api/build/stream SSE canlı akışı tam çalışır', async () => {
  const physPrompt = '3D fizik simülasyonu yap; yerçekimi, esnek çarpışma, yörünge modu ve fareyle kamera döndürme olsun.';
  const built = buildCodeLocally({ prompt: physPrompt, targetLanguage: 'auto' });
  assert.equal(built.language, 'HTML');
  assert.equal(built.plan.archetype, 'physics-3d-sim');
  assert.ok(built.code.includes('<canvas id="physCanvas"'));
  assert.ok(built.code.includes('stepPhysics'));
  assert.ok(built.code.includes('restitution'));

  const a1 = await runA1StaticDiscovery(built.code, 'HTML');
  assert.equal(a1.metrics.hasSyntaxError, false);
  assert.equal(
    a1.findings.length,
    0,
    `Beklenmeyen A1 bulgusu (physics-3d-sim): ${a1.findings.map((f) => `${f.ruleId}@${f.line}`).join(', ')}`
  );

  const app = createApp();
  const server = http.createServer(app);
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));

  try {
    const addr = server.address();
    assert.ok(addr && typeof addr !== 'string');
    const baseUrl = `http://127.0.0.1:${addr.port}`;

    const resp = await fetch(`${baseUrl}/api/build/stream`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        prompt: physPrompt,
        engineMode: 'local',
      }),
    });

    assert.equal(resp.status, 200);
    assert.ok(resp.headers.get('content-type')?.includes('text/event-stream'));

    const rawBody = await resp.text();
    const events = rawBody
      .replace(/\r\n/g, '\n')
      .split('\n\n')
      .map((frame) =>
        frame
          .split('\n')
          .filter((l) => l.startsWith('data:'))
          .map((l) => l.slice(5).trim())
          .join('')
      )
      .filter(Boolean)
      .map((line) => JSON.parse(line) as {
        type: string;
        agentId?: string;
        result?: { verificationReport?: { verdict?: string } };
      });

    assert.ok(events.some((e) => e.type === 'build_started'));
    assert.ok(events.some((e) => e.type === 'plan_ready'));
    assert.ok(events.filter((e) => e.type === 'code_chunk').length >= 2);
    assert.ok(events.some((e) => e.type === 'code_ready'));

    const seenAgents = new Set(
      events.filter((e) => e.type === 'agent_status' && e.agentId).map((e) => e.agentId)
    );
    for (const id of ['A1', 'A2', 'A3', 'A4', 'A5', 'A6', 'A7']) {
      assert.ok(seenAgents.has(id), `SSE akışında eksik ajan durumu: ${id}`);
    }

    const doneEvent = events.find((e) => e.type === 'build_complete');
    assert.ok(doneEvent, 'build_complete olayı alınamadı');
    assert.equal(doneEvent.result?.verificationReport?.verdict, 'verified_clean');
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
});

test('45. Genel amaçlı çoklu ajan motoru (universalBuilder) kod çitlerini temizler, mimari şemayı doğrular ve anahtarsız Hibrit çağrıyı şeffafça bildirir', async () => {
  assert.equal(stripCodeFences('```html\n<!doctype html><html></html>\n```'), '<!doctype html><html></html>');
  assert.equal(stripCodeFences('```python\nprint(42)'), 'print(42)');
  assert.equal(stripCodeFences('const x = 1;'), 'const x = 1;');

  const archOk = ArchitectPlanOutputSchema.safeParse({
    title: 'A* Yol Bulma Görselleştirici',
    language: 'HTML',
    filename: 'astar_visualizer.html',
    summary: 'İnteraktif ızgara üzerinde A* ve Dijkstra karşılaştırması.',
    architecture: 'Izgara durumu tek veri modelinde tutulur; Canvas 2D ve requestAnimationFrame ile adım adım çizilir.',
    features: ['Engel çizme', 'Hız ayarı', 'Metrik paneli'],
    edgeCases: ['Başlangıç ve bitiş çakışması engellenir', 'innerHTML kullanılmaz'],
    steps: ['Izgara motorunu kur', 'A* ve Dijkstra çözücüsünü yaz', 'Canvas çizimini bağla'],
    verificationChecklist: ['Engeller yol seçimini güncellemeli', 'Sıfır A1 bulgusu olmalı'],
    usageHint: 'Izgarada sürükleyerek engel ekleyin.',
  });
  assert.equal(archOk.success, true);

  const prevKey = process.env.GEMINI_API_KEY;
  delete process.env.GEMINI_API_KEY;
  try {
    const emitted: BuildStreamEvent[] = [];
    const built = await runUniversalStreamingBuild({
      request: {
        prompt: 'İnteraktif A* yol bulma görselleştiricisi yap',
        targetLanguage: 'auto',
        engineMode: 'hybrid',
        verifyWithPipeline: true,
        storeData: false,
      },
      emit: (ev) => emitted.push(ev),
      shouldAbort: () => false,
    });

    assert.equal(built.engineUsed, 'local');
    assert.ok(built.fallbackNotice && built.fallbackNotice.includes('GEMINI_API_KEY'));
    assert.ok(emitted.some((e) => e.type === 'build_started' && Boolean(e.modelName)));
    assert.ok(emitted.some((e) => e.type === 'plan_ready'));
    assert.ok(emitted.some((e) => e.type === 'code_ready'));
    assert.equal(built.verificationReport?.verdict, 'verified_clean');
  } finally {
    if (prevKey !== undefined) process.env.GEMINI_API_KEY = prevKey;
    else delete process.env.GEMINI_API_KEY;
  }
});

test('46. API’siz yerel çoklu ajan motoru A*, Portföy ve Fourier laboratuvarlarını doğru yönlendirir, mimari plan + canlı düşünce akışı üretir ve sıfır A1 bulgusu verir', async () => {
  const cases = [
    {
      prompt: 'İnteraktif A* ve Dijkstra yol bulma algoritma görselleştiricisi yap; ızgara üzerinde duvar çizilebilsin',
      expectedArchetype: 'pathfinder-lab',
    },
    {
      prompt: 'Kişisel yatırım portföyü analiz paneli yap; varlık dağılımı, bileşik getiri eğrisi ve risk skoru olsun',
      expectedArchetype: 'portfolio-lab',
    },
    {
      prompt: 'Fourier / sinüs dalga girişim ve spektrum laboratuvarı yap; harmonik sürgüler ve canlı canvas osiloskop olsun',
      expectedArchetype: 'wave-signal-lab',
    },
  ];

  for (const c of cases) {
    const built = buildCodeLocally({ prompt: c.prompt, targetLanguage: 'auto' });
    assert.equal(built.language, 'HTML', `Yanlış dil: ${c.prompt}`);
    assert.equal(built.plan.archetype, c.expectedArchetype, `Yanlış arketip: ${c.prompt}`);
    assert.ok(built.plan.architecture && built.plan.architecture.length > 40, `Eksik mimari plan: ${c.expectedArchetype}`);
    assert.ok(Array.isArray(built.plan.edgeCases) && built.plan.edgeCases.length >= 2, `Eksik sınır durum: ${c.expectedArchetype}`);
    assert.ok(
      Array.isArray(built.plan.verificationChecklist) && built.plan.verificationChecklist.length >= 2,
      `Eksik doğrulama listesi: ${c.expectedArchetype}`
    );

    const a1 = await runA1StaticDiscovery(built.code, 'HTML');
    assert.equal(a1.metrics.hasSyntaxError, false, `Sözdizimi hatası (${c.expectedArchetype})`);
    assert.equal(
      a1.findings.length,
      0,
      `A1 bulgusu bulundu (${c.expectedArchetype}): ${a1.findings.map((f) => `${f.ruleId}@${f.line}`).join(', ')}`
    );
  }

  const emitted: BuildStreamEvent[] = [];
  const res = await runUniversalStreamingBuild({
    request: {
      prompt: 'İnteraktif A* ve Dijkstra yol bulma görselleştiricisi yap',
      targetLanguage: 'auto',
      engineMode: 'local',
      verifyWithPipeline: true,
      storeData: false,
    },
    emit: (ev) => emitted.push(ev),
    shouldAbort: () => false,
  });

  assert.equal(res.engineUsed, 'local');
  assert.equal(res.plan.archetype, 'pathfinder-lab');
  assert.ok(emitted.some((e) => e.type === 'agent_thought' && e.phase === 'architect'), 'Yerel mimar düşünce akışı eksik');
  assert.ok(emitted.some((e) => e.type === 'agent_thought' && e.phase === 'coder'), 'Yerel mühendis düşünce akışı eksik');
  assert.equal(res.verificationReport?.verdict, 'verified_clean');
});

test('47. API’siz Öz-Evrimleşen Yerel Zeka sıfırdan öğrenir, kalıcı saklanır, öğretilen kodu geri çağırır, onarım kuralı uygular ve öz-evrim döngüsünü tamamlar', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'brain-test-'));
  const dbPath = path.join(tmpDir, 'self_brain.db');
  const prevBrainPath = process.env.BRAIN_DB_PATH;
  resetBrainDbForTests(dbPath);

  try {
    // 1. Türkçe kök bulma + temel boot kontrolü
    assert.equal(stemTurkishWord('uygulamasi'), 'uygula');
    const initial = getBrainStatus();
    assert.equal(initial.apiDependency, 'none');
    assert.ok(initial.totalEpisodes >= 30);
    assert.ok(initial.valAccuracy >= 0.4);

    // 2. Yeni bir beceri ve çalışan HTML kodu öğret
    const dnaPrompt = 'DNA dizilim analizi ve GC oranı hesaplayan biyoinformatik laboratuvarı yap';
    const dnaHtml = `<!doctype html>
<html lang="tr">
<head><meta charset="utf-8"><title>DNA GC Analizi</title></head>
<body>
  <h1 id="title">DNA GC Analizi</h1>
  <script>
    const sample = 'ATGCGCTA';
    const gcCount = (sample.match(/[GC]/g) || []).length;
    document.getElementById('title').textContent = 'GC: ' + Math.round((gcCount / sample.length) * 100) + '%';
  </script>
</body>
</html>`;

    const taught = teachCustomKnowledge({
      prompt: dnaPrompt,
      title: 'DNA GC Analiz Laboratuvarı',
      archetype: 'dna-gc-lab',
      language: 'HTML',
      code: dnaHtml,
      features: ['GC Oranı', 'Biyoinformatik'],
    });
    assert.ok(
      taught.confidenceAfter > taught.confidenceBefore,
      `Öğretme sonrası olasılık artmalı (${taught.confidenceBefore} -> ${taught.confidenceAfter})`
    );

    // 3. Veritabanını kapatıp yeniden açarak kalıcılığı doğrula
    resetBrainDbForTests(dbPath);
    const reloadedPred = predictIntentWithBrain(dnaPrompt, 3);
    assert.equal(reloadedPred.topCandidates[0]?.archetype, 'dna-gc-lab');
    assert.equal(reloadedPred.recalled[0]?.source, 'taught');

    // 4. Öğretilen beceri inşa akışında doğrudan hafızadan geri çağrılmalı
    const builtFromMemory = await runUniversalStreamingBuild({
      request: {
        prompt: 'DNA dizilim analizi ve GC oranı hesaplama aracı',
        targetLanguage: 'auto',
        engineMode: 'local',
        verifyWithPipeline: true,
        storeData: false,
      },
      emit: () => {},
      shouldAbort: () => false,
    });
    assert.equal(builtFromMemory.brainInsight?.usedMemoryCode, true);
    assert.equal(builtFromMemory.plan.archetype, 'dna-gc-lab');
    assert.equal(builtFromMemory.verificationReport?.verdict, 'verified_clean');

    // 5. Öğrenilmiş Bayesçi onarım kuralı otomatik uygulanmalı
    learnFixPattern({
      language: 'JavaScript',
      ruleId: 'safe-equality-demo',
      beforePattern: 'if (val == 0)',
      afterPattern: 'if (val === 0)',
      description: 'Gevşek eşitlik yerine sıkı === kullanılır.',
    });
    const patched = applyLearnedFixRules('export function check(val) { if (val == 0) return true; return false; }', 'JavaScript');
    assert.ok(patched.patchedCode.includes('if (val === 0)'));
    assert.ok(patched.appliedDescriptions.length >= 1);

    // 6. Kullanıcı geri bildirimi ve otonom öz-evrim döngüsü
    const fb = recordUserFeedback({
      prompt: 'Koyu tema ve CSV dışa aktarımlı özel DNA takip paneli',
      rating: 'up',
      archetype: 'dna-gc-lab',
      language: 'HTML',
    });
    assert.equal(fb.updated, true);

    const evolved = await runSelfEvolutionCycle({
      epochs: 5,
      mutationsPerCycle: 10,
      synthesizeCode: (p, lang) => {
        const b = buildCodeLocally({ prompt: p, targetLanguage: lang });
        return { code: b.code, archetype: b.plan.archetype, language: b.language };
      },
      checkStaticA1: async (code, lang) => {
        const a1 = await runA1StaticDiscovery(code, lang);
        return { hasSyntaxError: a1.metrics.hasSyntaxError, findingsCount: a1.findings.length };
      },
    });
    assert.ok(evolved.samplesTrained > 50);
    assert.ok(evolved.a1TotalCount >= 4);
    assert.ok(evolved.a1CleanCount >= 1);
    assert.ok(evolved.status.evolutionRuns.length >= 2);
  } finally {
    resetBrainDbForTests(prevBrainPath);
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('48. Sıfırdan GPT Transformer (transformerEngine) BPE, analitik backpropagation, causal mask, dL/dz=p-y, AdamW, SFT/DPO ve SQLite kalıcılığını doğrular', () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'gpt-test-'));
  const dbPath = path.join(tmpDir, 'transformer_gpt.db');
  const prevPath = process.env.TRANSFORMER_DB_PATH;
  resetTransformerDbForTests(dbPath);

  try {
    // 1. BPE eğitim + encode/decode round-trip
    const sentence = "Türkiye'nin başkenti Ankara'dır.";
    const bpe = trainBpeTokenizer([sentence, "Fransa'nın başkenti Paris'tir."], 20);
    assert.ok(bpe.merges.length >= 1, 'BPE merge kuralı üretilmeli');
    const enc = encodeBpe(bpe, sentence, false);
    const decoded = decodeBpeIds(bpe, enc.ids);
    assert.equal(decoded, sentence);

    // 2. Analitik Backpropagation vs Sayısal Merkezi Sonlu Fark Doğrulaması
    const gradCheck = verifyAnalyticalGradientNumerical(1e-5);
    assert.ok(
      gradCheck.maxAbsError < 1e-3,
      `Gradyan doğrulama hatası yüksek: ${gradCheck.maxAbsError} (${JSON.stringify(gradCheck.checks)})`
    );

    // 3. İnceleme raporu: Causal mask (gelecek ağırlıkları = 0) ve dL/dz_i = p_i - y_i
    const insp = inspectTransformerStep(sentence, 0.004);
    assert.equal(insp.bpeTokens[0], '<BOS>');
    assert.ok(insp.lossAfterSingleStep <= insp.lossBeforeSingleStep + 0.05, 'Tek adım güncelleme kaybı artırmamalı');
    const attn = insp.layer0.attentionWeightsHead0;
    for (let i = 0; i < attn.length; i++) {
      for (let j = i + 1; j < attn[i].length; j++) {
        assert.equal(attn[i][j], 0, `Causal mask ihlali: [${i}][${j}] = ${attn[i][j]}`);
      }
    }
    for (const posItem of insp.nextTokenAnalysis) {
      assert.ok(
        Math.abs(posItem.dLdzTarget - (posItem.targetProb - 1)) < 1e-3,
        `dL/dz_target = p - 1 bağıntısı sağlanmadı`
      );
      for (const lg of posItem.topLogits) {
        assert.ok(Math.abs(lg.dLdz - (lg.prob - lg.y)) < 1e-3);
      }
    }

    // 4. Gerçek AdamW ön-eğitim (256d · 8L · 4.52M+ parametre): kayıp düşmeli
    const beforeTrain = getTransformerStatus();
    assert.equal(beforeTrain.apiDependency, 'none');
    assert.equal(beforeTrain.config.dModel, 256);
    assert.equal(beforeTrain.config.nLayers, 8);
    assert.equal(beforeTrain.config.nHeads, 8);
    assert.equal(beforeTrain.config.nKvHeads, 2);
    assert.ok(beforeTrain.totalParameters > 4_000_000, `Beklenen 4M+ parametre, gelen: ${beforeTrain.totalParameters}`);
    assert.ok(beforeTrain.capacityVsBaseline.paramMultiplier >= 250);

    const trained = runPretrainSteps({ steps: 8, batchSize: 2, lr: 0.004, optimizer: 'adamw', weightDecay: 0.01 });
    assert.ok(
      trained.lossAfter < trained.lossBefore,
      `AdamW kaybı düşürmeli: ${trained.lossBefore} -> ${trained.lossAfter}`
    );

    // 5. DPO tercih optimizasyonu (chosen-rejected margin artmalı) ve SFT
    const dpoRes = runDpoPreferenceStep({
      prompt: "İtalya'nın başkenti",
      chosen: " Roma'dır.",
      rejected: " Berlin'dir.",
      beta: 0.4,
      lr: 0.02,
    });
    assert.ok(
      dpoRes.marginAfter > dpoRes.marginBefore,
      `DPO margin artmalı: ${dpoRes.marginBefore} -> ${dpoRes.marginAfter}`
    );

    const sftRes = runSftSteps({
      prompt: "Türkiye'nin başkenti",
      response: " Ankara'dır.",
      steps: 4,
      lr: 0.003,
    });
    assert.ok(Number.isFinite(sftRes.lossAfter));

    // 6. Autoregressive token-by-token üretim
    const gen = generateWithTransformer({
      prompt: "Türkiye'nin başkenti",
      maxNewTokens: 6,
      temperature: 0.2,
      topK: 4,
    });
    assert.ok(gen.trace.length >= 1);
    assert.ok(gen.fullText.startsWith("Türkiye'nin başkenti"));

    // 7. SQLite kalıcılığı (DB kapatıp yeniden açma)
    const stepBeforeReload = getTransformerStatus().step;
    const lossBeforeReload = getTransformerStatus().currentLoss;
    resetTransformerDbForTests(dbPath);
    const reloaded = getTransformerStatus();
    assert.equal(reloaded.step, stepBeforeReload);
    assert.equal(reloaded.currentLoss, lossBeforeReload);
  } finally {
    resetTransformerDbForTests(prevPath);
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('49. İleri seviye GPT yükseltmeleri: 256d/8L (4.5M+) ve 256d/20L (11.2M+) ölçekleri, GQA KV-Cache, SwiGLU + RMSNorm Checkpointing, Bucket Batching, Cosine Warmup, sıfır BPE sızıntısı, worker_threads All-Reduce ve Scaling Benchmark', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'gpt-adv-'));
  const dbPath = path.join(tmpDir, 'transformer_adv.db');
  const prevPath = process.env.TRANSFORMER_DB_PATH;
  resetTransformerDbForTests(dbPath);

  try {
    // 1. DEFAULT_CONFIG: 256 boyut, 8 katman, GQA 8Q/2KV, 256 ctx ve kayan pencere
    assert.equal(DEFAULT_CONFIG.dModel, 256);
    assert.equal(DEFAULT_CONFIG.nLayers, 8);
    assert.equal(DEFAULT_CONFIG.nHeads, 8);
    assert.equal(DEFAULT_CONFIG.nKvHeads, 2);
    assert.equal(DEFAULT_CONFIG.maxSeqLen, 256);
    const longIds = Array.from({ length: 320 }, (_, i) => (i % 20) + 4);
    const chunks = chunkSequenceSlidingWindow(longIds, DEFAULT_CONFIG.maxSeqLen, 64);
    assert.ok(chunks.length >= 2, 'Uzun dizi kayan pencerelerle bölünmeli');
    assert.equal(chunks[0].length, 256);
    assert.equal(chunks[chunks.length - 1][chunks[chunks.length - 1].length - 1], longIds[longIds.length - 1]);

    // 1b. Seçilebilir Mega 10×10 ölçek profili (256d, 20 katman, 512 ctx -> 11M+ parametre)
    const megaStatus = updateModelArchitecture({ presetId: 'mega-256x20' });
    assert.equal(megaStatus.config.dModel, 256);
    assert.equal(megaStatus.config.nLayers, 20);
    assert.equal(megaStatus.config.maxSeqLen, 512);
    assert.ok(megaStatus.totalParameters > 10_000_000, `Mega profil 10M+ parametre olmalı: ${megaStatus.totalParameters}`);
    assert.ok(megaStatus.capacityVsBaseline.paramMultiplier >= 700);

    // Varsayılan frontier-256 (4.52M+) profiline geri dönüp eğitim/dağıtık adımları çalıştır
    const frontierStatus = updateModelArchitecture({ presetId: 'frontier-256' });
    assert.equal(frontierStatus.config.presetId, 'frontier-256');
    assert.equal(frontierStatus.config.dModel, 256);
    assert.equal(frontierStatus.config.nLayers, 8);

    // 2. Gradient Checkpointing == Standart Backpropagation (GQA 4Q/2KV + SwiGLU + RMSNorm birebir eşitlik)
    const smallCfg = normalizeConfig({
      presetId: 'custom',
      dModel: 16,
      nHeads: 4,
      nKvHeads: 2,
      nLayers: 2,
      dFF: 32,
      maxSeqLen: 16,
    });
    const V = 20;
    const seq = [1, 4, 9, 7, 11, 5, 2];
    const w = initWeights(smallCfg, V, 99);
    const gStd = createZeroGrads(w);
    const gCkpt = createZeroGrads(w);

    const stdCache = transformerForward(smallCfg, w, seq, V);
    const stdLoss = computeSequenceLossAndGrad(stdCache, V, 0, 1);
    transformerBackwardFromLogitGrad(smallCfg, w, gStd, stdCache, stdLoss.dLogits, V);

    const ckptRes = transformerForwardAndBackwardCheckpointed(smallCfg, w, gCkpt, seq, V, 0, 1);
    assert.ok(Math.abs(ckptRes.loss - stdLoss.loss) < 1e-12);

    const zero = createZeroGrads(w);
    const refsStd = collectParamRefs(w, gStd, zero, zero);
    const refsCkpt = collectParamRefs(w, gCkpt, zero, zero);
    let maxCkptErr = 0;
    for (let r = 0; r < refsStd.length; r++) {
      for (let i = 0; i < refsStd[r].grad.length; i++) {
        const diff = Math.abs(refsStd[r].grad[i] - refsCkpt[r].grad[i]);
        if (diff > maxCkptErr) maxCkptErr = diff;
      }
    }
    assert.ok(maxCkptErr < 1e-10, `Checkpointing gradyan sapması çok yüksek: ${maxCkptErr}`);

    // 3. GQA KV-Cache logits == Tam Dizi Forward logits (birebir eşitlik)
    const kv = createKvCache(smallCfg, 32);
    let maxKvErr = 0;
    for (let pos = 0; pos < seq.length; pos++) {
      const kvLogits = transformerStepWithKvCache(smallCfg, w, kv, seq[pos], V);
      const off = pos * V;
      for (let v = 0; v < V; v++) {
        const diff = Math.abs(kvLogits[v] - stdCache.logits[off + v]);
        if (diff > maxKvErr) maxKvErr = diff;
      }
    }
    assert.ok(maxKvErr < 1e-10, `KV-Cache logit sapması çok yüksek: ${maxKvErr}`);

    // 4. Length-Sorted Bucket Batching & Cosine Warmup LR eğrisi
    const varied = [
      [1, 2, 3],
      [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
      [1, 2, 3, 4],
      [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
    ];
    const bucketed = bucketAndBatchSequences(varied, 2, 7);
    assert.ok(bucketed.paddingWastePct < 15, `Bucket padding atığı düşük olmalı: ${bucketed.paddingWastePct}`);
    const lr0 = computeScheduledLr(0, 20, 0.004, 4, 0.1);
    const lrWarm = computeScheduledLr(3, 20, 0.004, 4, 0.1);
    const lrEnd = computeScheduledLr(19, 20, 0.004, 4, 0.1);
    assert.ok(lr0 < lrWarm && lrWarm >= lrEnd && lrEnd < lrWarm, 'Warmup -> Cosine decay sırası bozuk');

    // 5. Sıfır BPE Veri Sızıntısı: yalnızca val/test'te geçen çift BPE'ye birleşmemeli
    const splitStatus = updateDatasetSplits({
      train: [
        'Ankara başkenti Türkiye Cumhuriyeti şehridir.',
        'Paris başkenti Fransa şehridir.',
        'Berlin başkenti Almanya şehridir.',
        'Roma başkenti İtalya şehridir.',
      ],
      val: ['ZQWQ ZQWQ ZQWQ ZQWQ ZQWQ ZQWQ'],
      test: ['XJKY XJKY XJKY XJKY XJKY XJKY'],
      targetMerges: 40,
    });
    const leaked = splitStatus.bpeMerges.some(
      (m) => m.merged.includes('ZQ') || m.merged.includes('QW') || m.merged.includes('XJ') || m.merged.includes('JK')
    );
    assert.equal(leaked, false, 'Val/Test verisi BPE sözlüğüne sızmamalı!');

    // 6. Gerçek Post-Update lossAfter ölçümü (4.5M+ modelde gradient checkpointing + accumSteps)
    const runRes = runPretrainSteps({
      steps: 4,
      lr: 0.004,
      optimizer: 'adamw',
      batchSize: 2,
      accumSteps: 2,
      bucketBatching: true,
      gradientCheckpointing: true,
      warmupSteps: 1,
      cosineSchedule: true,
    });
    assert.ok(runRes.lossAfter < runRes.lossBefore, `Eğitim sonrası kayıp düşmeli: ${runRes.lossBefore} -> ${runRes.lossAfter}`);
    assert.equal(runRes.effectiveBatchSize, 4);
    assert.equal(runRes.usedGradientCheckpointing, true);
    const db = ensureDb();
    const stAfter = loadEngine(db);
    const { trainSeqs } = encodeSplitsToWindows(db, stAfter);
    const freshTrainEval = evaluateDatasetLoss(stAfter.cfg, stAfter.weights, trainSeqs, stAfter.bpe.vocab.length);
    assert.ok(
      Math.abs(runRes.lossAfter - freshTrainEval.loss) < 1e-4,
      `lossAfter (${runRes.lossAfter}) gerçek post-update kayba (${freshTrainEval.loss}) eşit olmalı!`
    );
    assert.ok(Number.isFinite(runRes.lastBatchPreUpdateLoss));

    // 7. KV-Cache üretim tasarruf raporu
    const genCached = generateWithTransformer({
      prompt: 'Ankara başkenti',
      maxNewTokens: 8,
      temperature: 0.2,
      useKvCache: true,
    });
    assert.equal(genCached.kvCacheEnabled, true);
    assert.ok(genCached.computeSavedPct > 0, `KV-Cache hesaplama tasarrufu > 0 olmalı: ${genCached.computeSavedPct}`);

    // 8. Gerçek Node.js worker_threads Data-Parallel All-Reduce (256d/8L 4.5M+ ağırlıkları ile)
    const distRes = await runDistributedPretrain({
      steps: 4,
      lr: 0.004,
      optimizer: 'adamw',
      numWorkers: 2,
      microBatchSize: 2,
      accumSteps: 1,
      bucketBatching: true,
      gradientCheckpointing: true,
    });
    assert.equal(distRes.workersUsed, 2);
    assert.equal(distRes.distributedBackend, 'node:worker_threads-allreduce');
    assert.ok(distRes.totalAllReduceMs >= 0);
    assert.ok(distRes.effectiveBatchSize === 4);
    assert.ok(distRes.lossAfter <= distRes.lossBefore + 0.05);
    assert.equal(distRes.status.hardware.gpuAvailable, false);

    // 9. Bağımsız Test değerlendirmesi & Best Checkpoint geri yükleme
    const testEval = evaluateIndependentTestSet();
    assert.ok(Number.isFinite(testEval.testLoss) && testEval.testTokens > 0);
    const restored = restoreBestCheckpoint();
    assert.ok(restored.bestStep !== null && restored.bestValLoss !== null);

    // 10. Ampirik Ölçekleme Benchmarkı + SQLite kalıcılığı
    const bench = runScalingBenchmark({ includeLargeScale: false });
    assert.equal(bench.record.points.length, 4);
    assert.ok(bench.record.points[3].totalParameters > bench.record.points[0].totalParameters);
    assert.ok(Number.isFinite(bench.record.corpusScalingExponent));
    assert.ok(bench.status.benchmarks.length >= 1);
  } finally {
    resetTransformerDbForTests(prevPath);
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('50. FlashAttention-2 O(T) matematiksel eşdeğerliği, 11.520 token (45× bağlam), Muon Newton-Schulz ortogonalizasyonu ve MinHash-LSH + sıfır-padding ikili disk shard doğrulaması', () => {
  // 1. FlashAttention-2 Online-Softmax vs O(T^2) Standart Dikkat birebir eşdeğerlik (forward, dQ, dK, dV)
  const eq = verifyFlashAttentionEquivalence(48);
  assert.ok(eq.maxForwardDiff < 1e-10, `Flash forward farkı yüksek: ${eq.maxForwardDiff}`);
  assert.ok(eq.maxDqDiff < 1e-10, `Flash dQ farkı yüksek: ${eq.maxDqDiff}`);
  assert.ok(eq.maxDkDiff < 1e-10, `Flash dK farkı yüksek: ${eq.maxDkDiff}`);
  assert.ok(eq.maxDvDiff < 1e-10, `Flash dV farkı yüksek: ${eq.maxDvDiff}`);
  assert.ok(eq.flashBytes < eq.denseBytes);

  // 2. 45× Bağlam Uzunluğu (11.520 token) O(T) FlashAttention-2 geçişi (~8.5 GB yerine <150 MB)
  const longCtx = testMoeLongContextFlashPass(11520);
  assert.equal(longCtx.seqLen, 11520);
  assert.equal(longCtx.contextMultiplierVs256, 45);
  assert.ok(longCtx.memorySavedPct > 99, `Beklenen >%99 bellek tasarrufu, gelen: ${longCtx.memorySavedPct}`);
  assert.ok(longCtx.flashBytesAllocated < longCtx.denseEquivalentBytes);

  // 3. Muon 5-adımlı Newton-Schulz Ortogonalizasyonu: ||X X^T - I||_F / sqrt(r) küçülmeli
  const r = 24;
  const mat = new Float64Array(r * r);
  for (let i = 0; i < r * r; i++) mat[i] = Math.sin(i * 0.73) * 0.8 + (i % (r + 1) === 0 ? 1.1 : 0);
  const ortho = newtonSchulzOrthogonalize(mat, r, r, 5);
  assert.ok(ortho.orthoError < 0.08, `Newton-Schulz ortogonallik hatası yüksek: ${ortho.orthoError}`);

  // 4. 7 Alanlı Külliyat + MinHash-LSH tekilleştirme + Sıfır-Padding İkili Disk Shard
  const raw7 = generateDiverseMultiDomainCorpus({ includeSyntheticVariations: true });
  const domainSet = new Set(raw7.map((e) => e.domain));
  assert.equal(domainSet.size, 7);
  const withDups = [...raw7, { ...raw7[0] }, { ...raw7[1], text: `${raw7[1].text} ` }, { ...raw7[5] }];
  const deduped = deduplicateCorpusMinHash(withDups, 0.72);
  assert.ok(deduped.duplicatesRemoved >= 3, `Yakın kopyalar elenmeli: ${deduped.duplicatesRemoved}`);
  assert.ok(deduped.uniqueCount < withDups.length);

  const syntheticSeqs = deduped.entries.slice(0, 32).map((e, idx) =>
    Array.from({ length: 18 + (idx % 12) }, (_, j) => ((idx * 7 + j + e.text.length) % 120) + 4)
  );
  const shardRep = buildPackedTokenShards(syntheticSeqs, 64, 3, 4);
  assert.equal(shardRep.paddingWastePct, 0);
  assert.ok(shardRep.shardFiles.length >= 1);
  const restoredBlocks = readPackedShardBlock(shardRep.shardDir, shardRep.shardFiles[0]);
  assert.ok(restoredBlocks.length >= 1);
  assert.equal(restoredBlocks[0].length, 64);
});

test('51. 45×+ Sparse MoE (211.7M+ param, 11.520 ctx) Float32/Adafactor/Muon eğitimi, gerçek Ring All-Reduce + ZeRO-Stage-2, 3D Küme Planı, Bradley-Terry RM ve GRPO hizalama doğrulanır', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'gpt-frontier45-'));
  const dbPath = path.join(tmpDir, 'transformer_frontier45.db');
  const prevPath = process.env.TRANSFORMER_DB_PATH;
  resetTransformerDbForTests(dbPath);

  try {
    // 1. 45×+ Sparse MoE Başlatma ve Eğitim (Adafactor Rank-1 + Muon + WSD + Disk Packed Shards)
    const moeInit = initMoeModel('moe-205m-45x');
    assert.equal(moeInit.initialized, true);
    assert.ok(
      moeInit.totalParameters > 203_500_000,
      `45× parametre (>203.5M) bekleniyordu, gelen: ${moeInit.totalParameters}`
    );
    assert.ok(moeInit.paramMultiplierVsFrontier256 >= 45, `Param çarpanı >=45 olmalı: ${moeInit.paramMultiplierVsFrontier256}`);
    assert.equal(moeInit.contextMultiplierVsFrontier256, 45);
    assert.ok(moeInit.activeParametersPerToken < moeInit.totalParameters * 0.25);

    const moeTrained = runMoeTrainSteps({
      presetId: 'moe-205m-45x',
      steps: 2,
      lr: 0.002,
      useMuon: true,
      usePackedShards: true,
    });
    assert.ok(Number.isFinite(moeTrained.lossBefore) && Number.isFinite(moeTrained.lossAfter));
    assert.ok(
      moeTrained.lossAfter < moeTrained.lossBefore,
      `Sparse MoE kaybı düşmeli: ${moeTrained.lossBefore} -> ${moeTrained.lossAfter}`
    );
    assert.ok(moeTrained.orthoErrorLast !== null && moeTrained.orthoErrorLast < 0.2);
    assert.ok(moeTrained.chinchilla.chinchillaOptimalTokens > 3e8);
    assert.ok(moeTrained.chinchilla.targetTokenBudget >= 1e9);

    // 45× MoE belleğini worker_threads aşamasından önce temizle
    assert.equal(releaseActiveMoeModel(), true);
    assert.equal(getMoeStatus().initialized, false);

    // 2. Gerçek worker_threads MessageChannel Ring All-Reduce + ZeRO-Stage-2
    const ringRes = await runRingZero2DistributedTrain({
      steps: 3,
      lr: 0.002,
      numWorkers: 2,
      microBatchSize: 2,
      gradientCheckpointing: false,
    });
    assert.equal(ringRes.workersUsed, 2);
    assert.equal(ringRes.ringRoundsPerStep, 2);
    assert.ok(ringRes.ringBytesSentTotal > 0);
    assert.ok(ringRes.optimizerMemorySavingPct >= 49, `ZeRO-2 >=%49 tasarruf sağlamalı: ${ringRes.optimizerMemorySavingPct}`);
    assert.ok(
      ringRes.lossAfter < ringRes.lossBefore,
      `Ring + ZeRO-2 kaybı düşmeli: ${ringRes.lossBefore} -> ${ringRes.lossAfter}`
    );

    // 3. Dış GPU Kümesi 3D Paralellik & PyTorch FSDP2 Üreticisi (0 yerel GPU dürüst notuyla)
    const cluster = analyzeClusterAndGenerateScript({
      numGpus: 64,
      gpuVramGb: 80,
      tp: 4,
      pp: 2,
      zeroStage: 2,
      targetParamsBillion: 7,
      targetTokensBillion: 140,
    });
    assert.equal(cluster.clusterSpec.dpSize, 8);
    assert.equal(cluster.analytics.fitsInVram, true);
    assert.ok(cluster.pytorchFsdp2Script.includes('fully_shard'));
    assert.ok(cluster.honestLocalNote.includes('GPU yoktur'));

    // 4. Bradley-Terry Ödül Modeli + DeepSeek-R1 GRPO Hizalama (Schulman Unbiased KL)
    const btRes = trainBradleyTerryRewardModel({ steps: 10, lr: 0.08 });
    assert.ok(btRes.lossAfter < btRes.lossBefore, `Bradley-Terry RM kaybı düşmeli: ${btRes.lossBefore} -> ${btRes.lossAfter}`);
    assert.ok(btRes.marginAfter > btRes.marginBefore);

    const grpoRes = runGrpoAlignmentStep({
      prompt: "Türkiye'nin başkenti",
      expectedHint: 'Ankara',
      groupSize: 4,
      maxNewTokens: 6,
      betaKl: 0.08,
      clipEps: 0.2,
      lr: 0.004,
    });
    assert.equal(grpoRes.candidates.length, 4);
    assert.ok(Number.isFinite(grpoRes.meanKlDiv) && grpoRes.meanKlDiv >= 0);
    const advSum = grpoRes.candidates.reduce((s, c) => s + c.advantage, 0);
    assert.ok(Math.abs(advSum) < 0.01, `GRPO grup avantaj toplamı ~0 olmalı: ${advSum}`);
  } finally {
    releaseActiveMoeModel();
    resetTransformerDbForTests(prevPath);
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('52. Matematiksel düzeltmeler (WSD/Cosine LR son adım, MoE birebir param & Float64 gradyan, ayrıştırılmış FlashAttention & Ring All-Reduce bant genişliği, ZeRO-1/2/3 küme sıralaması) doğrulanır', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'gpt-math-audit-'));
  const dbPath = path.join(tmpDir, 'transformer_math.db');
  const prevPath = process.env.TRANSFORMER_DB_PATH;
  resetTransformerDbForTests(dbPath);

  try {
    // 1. Kısa ve uzun eğitimlerde WSD & Cosine LR tam son adımda minimuma ulaşmalı
    for (const totalSteps of [2, 3, 4, 20]) {
      const peak = 0.01;
      const minFactor = 0.1;
      const finalWsd = computeWsdLr(totalSteps - 1, totalSteps, peak, 0.1, 0.7, minFactor);
      assert.ok(
        Math.abs(finalWsd - peak * minFactor) < 1e-6,
        `WSD T=${totalSteps} son adımda ${peak * minFactor} olmalı, gelen: ${finalWsd}`
      );
      if (totalSteps >= 3) {
        const midWsd = computeWsdLr(1, totalSteps, peak, 0.1, 0.7, minFactor);
        assert.ok(midWsd > finalWsd, `WSD T=${totalSteps} orta adım > son adım olmalı: ${midWsd} <= ${finalWsd}`);
      }
      const finalCos = computeScheduledLr(totalSteps - 1, totalSteps, peak, 0.1, minFactor);
      assert.ok(
        Math.abs(finalCos - peak * minFactor) < 1e-6,
        `Cosine T=${totalSteps} son adımda ${peak * minFactor} olmalı, gelen: ${finalCos}`
      );
    }

    // 2. Yoğun GPT & Sparse MoE (FlashAttention-2 + inverse RoPE + Switch Aux + Router) Float64 gradyan doğrulaması
    const denseCheck = verifyAnalyticalGradientNumerical(1e-5);
    assert.ok(denseCheck.maxAbsError < 1e-4, `Yoğun model maks |hata| yüksek: ${denseCheck.maxAbsError}`);
    assert.ok(denseCheck.maxRelError < 1e-3, `Yoğun model maks bağıl hata yüksek: ${denseCheck.maxRelError}`);
    assert.ok(denseCheck.cosineSimilarity > 0.9999, `Yoğun model kosinüs benzerliği düşük: ${denseCheck.cosineSimilarity}`);

    const moeCheck = verifyMoeAnalyticalGradientNumerical(1e-5);
    assert.ok(moeCheck.checks.length >= 15);
    assert.ok(moeCheck.maxAbsError < 1e-4, `MoE maks |hata| yüksek: ${moeCheck.maxAbsError}`);
    assert.ok(moeCheck.maxRelError < 1e-3, `MoE maks bağıl hata yüksek: ${moeCheck.maxRelError}`);
    assert.ok(moeCheck.cosineSimilarity > 0.9999, `MoE kosinüs benzerliği düşük: ${moeCheck.cosineSimilarity}`);
    for (const prefix of ['lmHeadW', 'wRouter', 'shared', 'expert', 'L0.wq', 'L0.wk', 'L0.wv', 'L0.wo', 'tokenEmb']) {
      assert.ok(moeCheck.checks.some((c) => c.name.includes(prefix)), `MoE check eksik: ${prefix}`);
    }

    // 3. MoE tahmini parametre sayısı == gerçek ayrılan Float32Array eleman sayısı
    const moeSnap = initMoeModel('moe-64m');
    assert.equal(moeSnap.parameterCountExactMatch, true);
    assert.ok(moeSnap.breakdown !== null);
    const estCompact = estimateMoeParameters(MOE_PRESETS['moe-64m'], moeSnap.vocabSize);
    assert.equal(moeSnap.totalParameters, estCompact.total);
    assert.equal(moeSnap.activeParametersPerToken, estCompact.activePerToken);
    assert.equal(releaseActiveMoeModel(), true);

    // 4. FlashAttention-2 çalışma alanı vs çıktı ayrımı + Ring All-Reduce dürüst bant genişliği karşılaştırması
    const flashLong = testMoeLongContextFlashPass(11520);
    assert.ok(flashLong.outputBytes > 0 && flashLong.flashWorkspaceBytes > 0);
    assert.equal(flashLong.flashBytesAllocated, flashLong.outputBytes + flashLong.flashWorkspaceBytes);
    assert.ok(flashLong.denseMatrixBytes > flashLong.flashWorkspaceBytes * 100);
    assert.ok(flashLong.workspaceSavingPct > 99, `Flash çalışma alanı kazancı >%99 olmalı: ${flashLong.workspaceSavingPct}`);

    updateModelArchitecture({ presetId: 'compact-128' });
    const ring = await runRingZero2DistributedTrain({ steps: 2, lr: 0.002, numWorkers: 3, microBatchSize: 1 });
    assert.equal(ring.workersUsed, 3);
    assert.ok(ring.ringBytesPerWorker < ring.paramServerRootBottleneckBytes);
    assert.ok(ring.bottleneckBandwidthSavingPct > 30);
    assert.ok(ring.totalClusterSavingVsAllToAllPct >= 0);

    // 5. 3D GPU Kümesi ZeRO-1 > ZeRO-2 > ZeRO-3 GPU bellek sıralaması ve used/idle GPU muhasebesi
    const z1 = analyzeClusterAndGenerateScript({ numGpus: 66, tp: 4, pp: 2, zeroStage: 1, targetParamsBillion: 7, targetTokensBillion: 100 });
    const z2 = analyzeClusterAndGenerateScript({ numGpus: 66, tp: 4, pp: 2, zeroStage: 2, targetParamsBillion: 7, targetTokensBillion: 100 });
    const z3 = analyzeClusterAndGenerateScript({ numGpus: 66, tp: 4, pp: 2, zeroStage: 3, targetParamsBillion: 7, targetTokensBillion: 100 });
    assert.equal(z1.clusterSpec.usedGpus + z1.clusterSpec.idleGpus, 66);
    assert.equal(z1.clusterSpec.usedGpus, 64);
    assert.equal(z1.clusterSpec.idleGpus, 2);
    assert.ok(z1.analytics.memoryPerGpuGb > z2.analytics.memoryPerGpuGb);
    assert.ok(z2.analytics.memoryPerGpuGb > z3.analytics.memoryPerGpuGb);
    assert.ok(z1.analytics.achievedTflopsPerGpu > 0);
  } finally {
    releaseActiveMoeModel();
    resetTransformerDbForTests(prevPath);
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('53. Açık uçlu sürekli öğrenme (0 <UNK> dinamik BPE, replay düzenli GPT canlı eğitim, karşıt örnekli öz-zeka kavram hafızası, open-set reddi ve HTTP API rotaları) doğrulanır', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'open-learn-'));
  const trDbPath = path.join(tmpDir, 'transformer_open.db');
  const brDbPath = path.join(tmpDir, 'brain_open.db');
  const prevTrPath = process.env.TRANSFORMER_DB_PATH;
  const prevBrPath = process.env.BRAIN_DB_PATH;
  resetTransformerDbForTests(trDbPath);
  resetBrainDbForTests(brDbPath);

  try {
    // 1. Henüz öğretilmemiş kavramda dürüst open-set reddi (zorla kod sınıfına atamama)
    const unknownQuery = 'kuantum dolanıklık elması';
    const beforeAsk = askOpenBrain({ query: unknownQuery, includeGpt: true });
    assert.equal(beforeAsk.known, false);
    assert.equal(beforeAsk.source, 'unknown');

    // 2. Doğrudan Transformer üzerinde yeni kelimelerle sıfır-<UNK> canlı eğitim + replay unutma kontrolü
    const liveTr = teachOpenTextAndTrain({
      text: 'nöronal plastiklik nedir?',
      response: 'Deneyimle sinaptik bağların güçlenme kapasitesidir.',
      steps: 8,
      lr: 0.006,
    });
    assert.equal(liveTr.unkCount, 0, 'Dinamik sözlük genişletme sonrası <UNK> kalmamalı');
    assert.ok(liveTr.vocabSizeAfter >= liveTr.vocabSizeBefore);
    assert.ok(
      liveTr.targetLossAfter < liveTr.targetLossBefore,
      `Canlı GPT eğitimi hedef kaybı düşürmeli: ${liveTr.targetLossBefore} -> ${liveTr.targetLossAfter}`
    );

    // 3. Öz-Zeka açık kavram öğretimi + GPT senkronizasyonu + gerçek geri çağırma
    const taughtConcept = teachOpenConcept({
      input: unknownQuery,
      answer: 'Dolanan parçacıkların ölçüm anında gösterdiği anlık kuantum korelasyonudur.',
      category: 'kuantum fizik',
      steps: 10,
      syncTransformer: true,
    });
    assert.ok(taughtConcept.lossAfter < taughtConcept.lossBefore, `Karşıt kavram kaybı düşmeli: ${taughtConcept.lossBefore} -> ${taughtConcept.lossAfter}`);
    assert.ok(taughtConcept.similarityAfter > taughtConcept.similarityBefore);
    assert.ok(taughtConcept.transformerSync !== null);
    assert.equal(taughtConcept.transformerSync.unkCount, 0);
    assert.ok(taughtConcept.transformerSync.targetLossAfter < taughtConcept.transformerSync.targetLossBefore);

    const afterAsk = askOpenBrain({ query: unknownQuery, includeGpt: true });
    assert.equal(afterAsk.known, true);
    assert.equal(afterAsk.source, 'open-concept');
    assert.ok(afterAsk.answer.includes('kuantum korelasyonudur'));
    assert.ok(afterAsk.confidence >= 0.8);

    // Kalıcılık: listeleme + yeniden açma + silme
    assert.ok(listOpenConcepts().some((c) => c.inputText === unknownQuery));
    resetBrainDbForTests(brDbPath);
    const afterReloadAsk = askOpenBrain({ query: unknownQuery, includeGpt: false });
    assert.equal(afterReloadAsk.known, true);
    assert.equal(afterReloadAsk.source, 'open-concept');

    // 4. Express HTTP uç noktaları JSON olarak 200 dönmeli
    const app = createApp();
    const server = http.createServer(app);
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    try {
      const addr = server.address();
      assert.ok(addr && typeof addr !== 'string');
      const baseUrl = `http://127.0.0.1:${addr.port}`;

      const resAsk = await fetch(`${baseUrl}/api/brain/ask-open`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: 'bilinmeyen xyz terimi 987', includeGpt: false }),
      });
      assert.equal(resAsk.status, 200);
      const askJson = (await resAsk.json()) as { known: boolean; source: string };
      assert.equal(askJson.known, false);
      assert.equal(askJson.source, 'unknown');

      const resTeach = await fetch(`${baseUrl}/api/brain/teach-open`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          input: 'hiperbolik geometri',
          answer: 'Sabit negatif eğrilikli Öklid-dışı geometridir.',
          category: 'matematik',
          steps: 6,
          syncTransformer: false,
        }),
      });
      assert.equal(resTeach.status, 200);
      const teachJson = (await resTeach.json()) as { lossBefore: number; lossAfter: number };
      assert.ok(teachJson.lossAfter < teachJson.lossBefore);

      const resTrLive = await fetch(`${baseUrl}/api/transformer/teach-live`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          text: 'otomat teorisi nedir?',
          response: 'Soyut makineleri ve biçimsel dilleri inceleyen kuramdır.',
          steps: 4,
          lr: 0.005,
        }),
      });
      assert.equal(resTrLive.status, 200);
      const trLiveJson = (await resTrLive.json()) as { unkCount: number; targetLossBefore: number; targetLossAfter: number };
      assert.equal(trLiveJson.unkCount, 0);
      assert.ok(trLiveJson.targetLossAfter < trLiveJson.targetLossBefore);

      const resMoeGrad = await fetch(`${baseUrl}/api/transformer/moe/verify-gradients`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ epsilon: 1e-5 }),
      });
      assert.equal(resMoeGrad.status, 200);
      const moeGradJson = (await resMoeGrad.json()) as { maxAbsError: number; cosineSimilarity: number };
      assert.ok(moeGradJson.maxAbsError < 1e-4);
      assert.ok(moeGradJson.cosineSimilarity > 0.9999);

      const resList = await fetch(`${baseUrl}/api/brain/concepts`);
      assert.equal(resList.status, 200);
      const listJson = (await resList.json()) as { concepts: Array<{ id: string }> };
      assert.ok(listJson.concepts.length >= 2);

      assert.equal(deleteOpenConcept(taughtConcept.concept.id), true);
    } finally {
      await new Promise<void>((resolve) => server.close(() => resolve()));
    }
  } finally {
    resetTransformerDbForTests(prevTrPath);
    resetBrainDbForTests(prevBrPath);
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('54. Gerçek öğrenme kanıtı (2-katmanlı SiLU MLP ağırlık değişimi, görülmemiş parafraz genellemesi, GPT held-out kayıp düşüşü, token doğruluğu artışı ve substring kestirmesi olmadan open-set reddi) doğrulanır', () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'real-learning-'));
  const trDbPath = path.join(tmpDir, 'transformer_real.db');
  const brDbPath = path.join(tmpDir, 'brain_real.db');
  const prevTrPath = process.env.TRANSFORMER_DB_PATH;
  const prevBrPath = process.env.BRAIN_DB_PATH;
  resetTransformerDbForTests(trDbPath);
  resetBrainDbForTests(brDbPath);

  try {
    const tr = teachOpenTextAndTrain({
      text: 'entropi artışı nedir?',
      response: 'Kapalı sistemlerde düzensizliğin zamanla yükselmesidir.',
      steps: 8,
      lr: 0.006,
    });
    assert.equal(tr.unkCount, 0);
    assert.ok(tr.weightDeltaNorm > 0, `Ağırlık değişim normu pozitif olmalı: ${tr.weightDeltaNorm}`);
    assert.ok(tr.targetLossAfter < tr.targetLossBefore, `Hedef kaybı düşmeli: ${tr.targetLossBefore} -> ${tr.targetLossAfter}`);
    assert.ok(
      tr.heldOutLossAfter < tr.heldOutLossBefore,
      `Görülmemiş parafraz kaybı düşmeli: ${tr.heldOutLossBefore} -> ${tr.heldOutLossAfter}`
    );
    assert.ok(
      tr.tokenAccuracyAfter >= tr.tokenAccuracyBefore,
      `Top-1 token doğruluğu gerilememeli: ${tr.tokenAccuracyBefore} -> ${tr.tokenAccuracyAfter}`
    );

    const taught = teachOpenConcept({
      input: 'kuantum dolanıklık elması',
      answer: 'İki parçacığın durumlarının mesafeden bağımsız eşzamanlı korelasyonudur.',
      category: 'kuantum fizik',
      steps: 10,
      syncTransformer: false,
    });
    assert.ok(taught.neuralWeightDelta > 0, `MLP ağırlık hareketi pozitif olmalı: ${taught.neuralWeightDelta}`);
    assert.ok(taught.lossAfter < taught.lossBefore, `Ortak kontrast kaybı düşmeli: ${taught.lossBefore} -> ${taught.lossAfter}`);
    assert.ok(
      taught.paraphraseSimAfter > taught.paraphraseSimBefore,
      `Görülmemiş parafraz benzerliği artmalı: ${taught.paraphraseSimBefore} -> ${taught.paraphraseSimAfter}`
    );

    const unseenParaphrase = 'dolanıklık kuantum elması özeti';
    assert.equal(unseenParaphrase.includes('kuantum dolanıklık elması'), false);
    const paraAsk = askOpenBrain({ query: unseenParaphrase, includeGpt: false });
    assert.equal(paraAsk.known, true, `Parafraz sorgusu sinirsel olarak hatırlanmalı (skor: ${paraAsk.confidence})`);
    assert.equal(paraAsk.source, 'open-concept');
    assert.ok(paraAsk.matchedConcept && paraAsk.matchedConcept.denseNeuralSimilarity > 0.5);

    for (const unrelated of ['kırmızı elma bahçesi tarifi', 'bilinmeyen xyz terimi 987']) {
      const unkAsk = askOpenBrain({ query: unrelated, includeGpt: false });
      assert.equal(unkAsk.known, false, `İlişkisiz sorgu reddedilmeli: "${unrelated}" (skor: ${unkAsk.confidence})`);
      assert.equal(unkAsk.source, 'unknown');
    }
  } finally {
    resetTransformerDbForTests(prevTrPath);
    resetBrainDbForTests(prevBrPath);
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('55. Vercel serverless uyumluluğu: api/index.ts işleyicisi, JSON 404 koruması, VERCEL=1 işçi yedeği, TS tip denetimi ve yapılandırma bütünlüğü doğrulanır', async () => {
  const pkgJson = JSON.parse(fs.readFileSync(path.resolve(process.cwd(), 'package.json'), 'utf8')) as {
    engines?: { node?: string };
    scripts?: { start?: string; build?: string };
    dependencies?: Record<string, string>;
  };
  assert.equal(pkgJson.engines?.node, '22.x');
  assert.equal(pkgJson.scripts?.start, 'node server.ts');
  assert.ok(pkgJson.dependencies?.esbuild, 'esbuild Vercel çalışma zamanı için dependencies içinde olmalı');
  assert.ok(pkgJson.dependencies?.typescript, 'typescript Vercel çalışma zamanı için dependencies içinde olmalı');

  const vercelJson = JSON.parse(fs.readFileSync(path.resolve(process.cwd(), 'vercel.json'), 'utf8')) as {
    functions?: Record<string, { maxDuration?: number }>;
    rewrites?: Array<{ source: string; destination: string }>;
  };
  assert.equal(vercelJson.functions?.['api/index.ts']?.maxDuration, 60);
  assert.ok(vercelJson.rewrites?.some((r) => r.source === '/api/(.*)' && r.destination === '/api/index.ts'));

  const tsconfigJson = JSON.parse(fs.readFileSync(path.resolve(process.cwd(), 'tsconfig.json'), 'utf8')) as {
    compilerOptions?: { allowImportingTsExtensions?: boolean };
    include?: string[];
  };
  assert.notEqual(tsconfigJson.compilerOptions?.allowImportingTsExtensions, true);
  assert.ok(tsconfigJson.include?.includes('api/**/*.ts'));

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'vercel-compat-'));
  const trDbPath = path.join(tmpDir, 'tr_vercel.db');
  const brDbPath = path.join(tmpDir, 'br_vercel.db');
  const prevVercel = process.env.VERCEL;
  const prevTrPath = process.env.TRANSFORMER_DB_PATH;
  const prevBrPath = process.env.BRAIN_DB_PATH;

  process.env.VERCEL = '1';
  resetTransformerDbForTests(trDbPath);
  resetBrainDbForTests(brDbPath);

  try {
    const apiMod = await import('../api/index.ts');
    assert.equal(apiMod.maxDuration, 60);
    assert.equal(typeof apiMod.default, 'function');

    const server = http.createServer((req, res) => {
      void apiMod.default(req as never, res as never);
    });
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));

    try {
      const addr = server.address();
      assert.ok(addr && typeof addr !== 'string');
      const baseUrl = `http://127.0.0.1:${addr.port}`;

      const resHealth = await fetch(`${baseUrl}/api/health`);
      assert.equal(resHealth.status, 200);
      const healthJson = (await resHealth.json()) as { ok: boolean; sandbox?: { nodePermission?: boolean } };
      assert.equal(healthJson.ok, true);
      assert.equal(typeof healthJson.sandbox?.nodePermission, 'boolean');

      const resBrain = await fetch(`${baseUrl}/api/brain/status`);
      assert.equal(resBrain.status, 200);

      const resTr = await fetch(`${baseUrl}/api/transformer/status`);
      assert.equal(resTr.status, 200);
      const trJson = (await resTr.json()) as { totalParameters: number };
      assert.ok(trJson.totalParameters > 4_000_000);

      const resNotFound = await fetch(`${baseUrl}/api/olmayan-uc-nokta`);
      assert.equal(resNotFound.status, 404);
      const notFoundJson = (await resNotFound.json()) as { error: string };
      assert.ok(notFoundJson.error.includes('bulunamadı'));

      const resAuth = await fetch(`${baseUrl}/api/terminal/session`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({}),
      });
      assert.equal(resAuth.status, 401);
    } finally {
      await new Promise<void>((resolve) => server.close(() => resolve()));
    }

    // VERCEL=1 altında işçi parçacığı olmadan in-process All-Reduce yedek akışı çökmeden çalışmalı
    const distRes = await runDistributedPretrain({
      steps: 2,
      numWorkers: 2,
      microBatchSize: 1,
      lr: 0.004,
      gradientCheckpointing: true,
    });
    assert.equal(distRes.stepsRun, 2);

    const zeroRes = await runRingZero2DistributedTrain({
      steps: 2,
      numWorkers: 2,
      microBatchSize: 1,
      lr: 0.004,
    });
    assert.equal(zeroRes.stepsRun, 2);

    // TypeScript tip kontrolü Vercel altında da deterministik hata yakalamalı
    const tsCheck = await runA1StaticDiscovery('const sayi: number = "metin";\nconsole.log(sayi);', 'TypeScript');
    assert.ok(tsCheck.findings.some((f) => f.ruleId === 'TS2322'));
  } finally {
    if (prevVercel !== undefined) process.env.VERCEL = prevVercel;
    else delete process.env.VERCEL;
    resetTransformerDbForTests(prevTrPath);
    resetBrainDbForTests(prevBrPath);
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('56. Gerçek anlamsal öğrenme: serbest paragraftan üçlü çıkarımı, çok adımlı çıkarım zinciri, karşılaştırma, tersine arama, hız ve HTTP uç noktaları doğrulanır', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'semantic-graph-'));
  const brDbPath = path.join(tmpDir, 'brain_graph.db');
  const prevBrPath = process.env.BRAIN_DB_PATH;
  const prevVercel = process.env.VERCEL;
  resetBrainDbForTests(brDbPath);
  process.env.VERCEL = '1';

  try {
    // 1. Soru-cevap yazmadan serbest Türkçe paragraftan öğrenme
    const paragraph =
      'Elma kırmızı ve tatlı bir meyvedir. Armut yeşil ve tatlı bir meyvedir. Meyveler vitamin içerir. Vitamin bağışıklığı güçlendirir.';
    const learnRes = learnFromParagraph({ text: paragraph, category: 'besin' });
    assert.ok(learnRes.factsLearned.length >= 6, `En az 6 bilgi bağı çıkarılmalı, bulunan: ${learnRes.factsLearned.length}`);
    assert.ok(learnRes.inferredFacts.length >= 2, `Dolaylı çıkarım üretilmeli, bulunan: ${learnRes.inferredFacts.length}`);
    assert.ok(learnRes.durationMs < 2000, `Paragraf öğrenme hızlı olmalı: ${learnRes.durationMs} ms`);

    // 2. Çok adımlı geçişli çıkarım: elma -> meyve -> vitamin -> bağışıklığı güçlendirir
    const tAsk0 = performance.now();
    const multiHop = askOpenBrain({ query: 'elma bağışıklığı güçlendirir mi?' });
    const askMs = performance.now() - tAsk0;
    assert.equal(multiHop.known, true);
    assert.equal(multiHop.reasoningMode, 'inferred');
    assert.ok(multiHop.answer.toLocaleLowerCase('tr-TR').includes('evet'), `Evet yanıtı bekleniyor: ${multiHop.answer}`);
    assert.ok(multiHop.reasoningChain.length >= 2, `Akıl yürütme zinciri dönmeli: ${JSON.stringify(multiHop.reasoningChain)}`);
    assert.ok(askMs < 250, `Hızlı varsayılan yanıt <250ms olmalı: ${askMs.toFixed(1)} ms`);

    // 3. Karşılaştırma sorgusu
    const cmp = askOpenBrain({ query: 'elma ve armut ortak özelliği nedir?' });
    assert.equal(cmp.known, true);
    assert.equal(cmp.reasoningMode, 'composed');
    assert.ok(cmp.answer.toLocaleLowerCase('tr-TR').includes('meyve'));
    assert.ok(cmp.answer.toLocaleLowerCase('tr-TR').includes('tatlı'));

    // 4. Tersine arama
    const rev = askOpenBrain({ query: 'kırmızı meyve hangisi?' });
    assert.equal(rev.known, true);
    assert.ok(rev.answer.toLocaleLowerCase('tr-TR').includes('elma'));
    assert.equal(rev.answer.toLocaleLowerCase('tr-TR').includes('armut'), false);

    // 5. Çelişki kontrolü
    const contra = askOpenBrain({ query: 'elma mavi mi?' });
    assert.equal(contra.known, true);
    assert.ok(contra.answer.toLocaleLowerCase('tr-TR').includes('hayır'));
    assert.ok(contra.answer.toLocaleLowerCase('tr-TR').includes('kırmızı'));

    // 6. Bilinmeyen konu için dürüst open-set reddi
    const unk = askOpenBrain({ query: 'mars kolonisi roket motoru?' });
    assert.equal(unk.known, false);
    assert.equal(unk.source, 'unknown');

    // 7. HTTP uç noktaları (Vercel uyumlu hızlı JSON)
    const app = createApp();
    const server = http.createServer(app);
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    try {
      const addr = server.address();
      assert.ok(addr && typeof addr !== 'string');
      const baseUrl = `http://127.0.0.1:${addr.port}`;

      const resLearn = await fetch(`${baseUrl}/api/brain/learn-text`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: 'Muz sarı ve tatlı bir meyvedir.' }),
      });
      assert.equal(resLearn.status, 200);
      const learnJson = (await resLearn.json()) as { factsLearned: unknown[]; totalFacts: number };
      assert.ok(learnJson.factsLearned.length >= 2);
      assert.ok(listKnowledgeFacts().length >= 8);

      const resFacts = await fetch(`${baseUrl}/api/brain/facts`);
      assert.equal(resFacts.status, 200);
      const factsJson = (await resFacts.json()) as { facts: unknown[] };
      assert.ok(factsJson.facts.length >= 8);

      const resAsk = await fetch(`${baseUrl}/api/brain/ask-open`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: 'muz ne içerir?' }),
      });
      assert.equal(resAsk.status, 200);
      const askJson = (await resAsk.json()) as { known: boolean; reasoningMode: string; answer: string };
      assert.equal(askJson.known, true);
      assert.equal(askJson.reasoningMode, 'inferred');
      assert.ok(askJson.answer.toLocaleLowerCase('tr-TR').includes('vitamin'));
    } finally {
      await new Promise<void>((resolve) => server.close(() => resolve()));
    }
  } finally {
    if (prevVercel !== undefined) process.env.VERCEL = prevVercel;
    else delete process.env.VERCEL;
    resetBrainDbForTests(prevBrPath);
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('57. İleri öğrenme motorları (LoRA/QLoRA, Distillation, Veri Hattı, Instruction Tuning, PPO/RLHF, RLAIF, Self-Consistency, MCTS, EWC, Active Learning, Memory Consolidation, Reranking, Hallucination Detection, Multimodal InfoNCE, Red Teaming) VERCEL=1 altında doğrulanır', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'frontier-16-'));
  const brDbPath = path.join(tmpDir, 'brain_frontier.db');
  const prevBrPath = process.env.BRAIN_DB_PATH;
  const prevVercel = process.env.VERCEL;
  resetBrainDbForTests(brDbPath);
  process.env.VERCEL = '1';

  const app = createApp();
  const server = http.createServer(app);
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));

  try {
    const addr = server.address();
    assert.ok(addr && typeof addr !== 'string');
    const baseUrl = `http://127.0.0.1:${addr.port}`;
    const post = async (route: string, body: Record<string, unknown> = {}) => {
      const r = await fetch(`${baseUrl}${route}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      assert.equal(r.status, 200, `${route} HTTP 200 dönmeli (aldı: ${r.status})`);
      return (await r.json()) as Record<string, any>;
    };

    // Bilgi tabanını tohumla (Self-Consistency, Hallucination, Rerank, Consolidation, Red Team için)
    learnFromParagraph({
      text: 'Elma kırmızı ve tatlı bir meyvedir. Armut yeşil ve tatlı bir meyvedir. Meyveler vitamin içerir. Vitamin bağışıklığı güçlendirir.',
      category: 'besin',
    });

    // 1. LoRA / QLoRA
    const lora = await post('/api/frontier/lora', { dim: 24, rank: 4, steps: 45, quantizeNf4: true });
    assert.ok(lora.lossAfter < lora.lossBefore, `LoRA kaybı düşmeli: ${lora.lossBefore} -> ${lora.lossAfter}`);
    assert.ok(lora.memorySavingsPct > 50, `QLoRA bellek tasarrufu >%50 olmalı (gerçek: ${lora.memorySavingsPct})`);
    assert.ok(lora.quantizationRmse > 0);

    // 2. Knowledge Distillation
    const distill = await post('/api/frontier/distill', { temperature: 3, alpha: 0.65, steps: 40 });
    assert.ok(distill.klAfter < distill.klBefore, `Damıtma KL düşmeli: ${distill.klBefore} -> ${distill.klAfter}`);
    assert.ok(distill.sizeReductionPct > 50);

    // 3. Büyük Ölçekli Veri Hattı
    const pipe = await post('/api/frontier/data-pipeline', { maxSeqLen: 48, jaccardThreshold: 0.72 });
    assert.ok(pipe.exactDupesRemoved >= 1);
    assert.ok(pipe.lowQualityRemoved >= 1);
    assert.ok(pipe.packingEfficiencyPct > 0);

    // 4. Instruction Tuning (maskeli kayıp)
    const inst = await post('/api/frontier/instruction-tuning', { steps: 28 });
    assert.ok(inst.maskedLossAfter < inst.maskedLossBefore);
    assert.ok(inst.maskedPromptTokens > 0 && inst.activeAssistantTokens > 0);

    // 5. PPO + RLHF
    const ppo = await post('/api/frontier/ppo-rlhf', { steps: 24, clipEps: 0.2, betaKl: 0.08 });
    assert.ok(ppo.rewardAfter > ppo.rewardBefore, `PPO ödülü artmalı: ${ppo.rewardBefore} -> ${ppo.rewardAfter}`);

    // 6. RLAIF
    const rlaif = await post('/api/frontier/rlaif', { steps: 16, beta: 0.25 });
    assert.ok(rlaif.dpoLossAfter < rlaif.dpoLossBefore);
    assert.ok(rlaif.pairsGenerated >= 3);

    // 7. Self-Consistency
    const sc = await post('/api/frontier/self-consistency', { prompt: 'elma bağışıklığı güçlendirir mi?', samples: 7 });
    assert.ok(sc.samplesRun === 7);
    assert.ok(sc.agreementRate >= 0.4);

    // 8. Tree Search (MCTS)
    const mcts = await post('/api/frontier/tree-search', { target: 24, iterations: 60 });
    assert.ok(mcts.nodesExplored > 10);
    assert.ok(mcts.rootVisits === 60);

    // 9 & 10. EWC & Catastrophic Forgetting Prevention
    const ewc = await post('/api/frontier/ewc', { lambdaEwc: 28, replayRatio: 0.35 });
    assert.ok(
      ewc.taskARetentionEwc >= ewc.taskARetentionNaive,
      `EWC eski görevi daha iyi korumalı: ewc=${ewc.taskARetentionEwc}, naive=${ewc.taskARetentionNaive}`
    );

    // 11. Active Learning
    const al = await post('/api/frontier/active-learning', { topK: 4 });
    assert.equal(al.selectedToLabel.length, 4);
    assert.ok(al.meanSelectedEntropy >= al.meanPoolEntropy);

    // 12. Memory Consolidation
    const mc = await post('/api/frontier/memory-consolidation', { minConfidence: 0.45, applyPrune: false });
    assert.ok(mc.factsBefore >= 6);
    assert.ok(mc.centralHubs.length >= 1);

    // 13. Reranking
    const rr = await post('/api/frontier/rerank', { query: 'elma vitamin bağışıklık' });
    assert.ok(rr.reranked.length >= 3);
    assert.ok(rr.reranked[0].rerankScore >= rr.reranked[rr.reranked.length - 1].rerankScore);

    // 14. Hallucination Detection
    const hd = await post('/api/frontier/hallucination', {
      text: 'Elma kırmızı bir meyvedir. Elma mavi renktedir. Elma uzayda yakıt üretir.',
    });
    assert.equal(hd.totalClaims, 3);
    assert.ok(hd.contradictedCount >= 1);
    assert.ok(hd.hallucinationRisk > 0.3);

    // 15. Multimodal Learning (InfoNCE)
    const mm = await post('/api/frontier/multimodal', { steps: 36, temperature: 0.25 });
    assert.ok(mm.lossAfter < mm.lossBefore);
    assert.ok(mm.retrievalTop1After >= mm.retrievalTop1Before);

    // 16. Otomatik Red Teaming
    const rt = await post('/api/frontier/red-team');
    assert.ok(rt.totalProbes >= 6);
    assert.equal(rt.passCount, rt.totalProbes, `Tüm red team probları geçmeli: ${JSON.stringify(rt.results)}`);
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
    if (prevVercel !== undefined) process.env.VERCEL = prevVercel;
    else delete process.env.VERCEL;
    resetBrainDbForTests(prevBrPath);
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('58. Yeni nesil birleşik öğrenme döngüsü (çok turlu sohbet, zamir çözümleme, analoji, canlı düzeltme + DPO/LoRA güncellemesi, geri bildirim ve çok alanlı held-out kıyaslama) VERCEL=1 altında doğrulanır', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'nextgen-brain-'));
  const brDbPath = path.join(tmpDir, 'brain_nextgen.db');
  const prevBrPath = process.env.BRAIN_DB_PATH;
  const prevVercel = process.env.VERCEL;
  resetBrainDbForTests(brDbPath);
  resetNextGenDbForTests(brDbPath);
  process.env.VERCEL = '1';

  const app = createApp();
  const server = http.createServer(app);
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));

  try {
    const addr = server.address();
    assert.ok(addr && typeof addr !== 'string');
    const baseUrl = `http://127.0.0.1:${addr.port}`;
    const chat = async (message: string) => {
      const r = await fetch(`${baseUrl}/api/nextgen/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message, sessionId: 't58' }),
      });
      assert.equal(r.status, 200);
      return (await r.json()) as { assistantTurn: Record<string, any>; state: Record<string, any> };
    };

    // 1. Doğal öğretme
    const t1 = await chat('Elma kırmızı ve tatlı bir meyvedir. Meyveler vitamin içerir. Vitamin bağışıklığı güçlendirir.');
    assert.equal(t1.assistantTurn.kind, 'teach');
    assert.ok(t1.assistantTurn.factsLearnedCount >= 4);

    // 2. Zamirle takip sorusu ("peki o ...") -> çok adımlı çıkarım
    const t2 = await chat('Peki o bağışıklığı güçlendirir mi?');
    assert.equal(t2.assistantTurn.kind, 'answer');
    assert.equal(t2.assistantTurn.reasoningMode, 'inferred');
    assert.ok(t2.assistantTurn.content.toLocaleLowerCase('tr-TR').includes('evet'));
    assert.ok(t2.assistantTurn.groundedness >= 0.8);

    // 3. Analoji ile öğrenme ("Armut da elma gibi meyvedir.")
    const t3 = await chat('Armut da elma gibi meyvedir.');
    assert.equal(t3.assistantTurn.kind, 'analogy');
    const armutAsk = await chat('Armut ne içerir?');
    assert.ok(armutAsk.assistantTurn.content.toLocaleLowerCase('tr-TR').includes('vitamin'));

    // 4. Canlı düzeltme -> eski bağ silinir, DPO/LoRA güncellenir
    const t4 = await chat('Hayır, elma kırmızı değil yeşildir.');
    assert.equal(t4.assistantTurn.kind, 'correction');
    assert.ok(t4.assistantTurn.loraDeltaNorm > 0, 'LoRA adaptör ağırlıkları değişmeli');
    assert.ok(t4.state.preferencePairsCount >= 1);

    const colorCheck = await chat('Elma ne renk?');
    assert.ok(
      colorCheck.assistantTurn.content.toLocaleLowerCase('tr-TR').includes('yeşil'),
      `Düzeltme sonrası elma yeşil olmalı: ${colorCheck.assistantTurn.content}`
    );

    // 5. Açık kullanıcı geri bildirimi -> DPO kaybı düşer & LoRA güncellenir
    const fbRes = await fetch(`${baseUrl}/api/nextgen/feedback`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ turnId: colorCheck.assistantTurn.id, verdict: 'positive', sessionId: 't58' }),
    });
    assert.equal(fbRes.status, 200);
    const fbJson = (await fbRes.json()) as { loraDeltaNorm: number; dpoLossBefore: number; dpoLossAfter: number };
    assert.ok(fbJson.loraDeltaNorm > 0);
    assert.ok(fbJson.dpoLossAfter < fbJson.dpoLossBefore);

    // 6. Gerçek dünya held-out benchmark (temiz veritabanı ile eğitim öncesi -> sonrası)
    resetBrainDbForTests(path.join(tmpDir, 'brain_bench.db'));
    resetNextGenDbForTests(path.join(tmpDir, 'brain_bench.db'));
    const benchRes = await fetch(`${baseUrl}/api/nextgen/benchmark`, { method: 'POST' });
    assert.equal(benchRes.status, 200);
    const benchJson = (await benchRes.json()) as {
      run: {
        accuracyBefore: number;
        accuracyAfter: number;
        groundednessBefore: number;
        groundednessAfter: number;
        hallucinationRiskBefore: number;
        hallucinationRiskAfter: number;
      };
    };
    assert.ok(
      benchJson.run.accuracyAfter > benchJson.run.accuracyBefore,
      `Held-out doğruluk artmalı: ${benchJson.run.accuracyBefore} -> ${benchJson.run.accuracyAfter}`
    );
    assert.ok(benchJson.run.accuracyAfter >= 0.8, `Hedef doğruluk >=%80 olmalı (gerçek: ${benchJson.run.accuracyAfter})`);
    assert.ok(benchJson.run.hallucinationRiskAfter <= benchJson.run.hallucinationRiskBefore);
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
    if (prevVercel !== undefined) process.env.VERCEL = prevVercel;
    else delete process.env.VERCEL;
    resetNextGenDbForTests(prevBrPath);
    resetBrainDbForTests(prevBrPath);
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('59. Autonomous Real Learning Center: 50/hr automation, self-discovery, PPMI word graph, deductive logic, 4-register communication, SSRF guard & VERCEL=1', async () => {
  const prevBrPath = process.env.BRAIN_DB_PATH;
  const prevVercel = process.env.VERCEL;
  const prevCron = process.env.CRON_SECRET;
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'alc-t59-'));
  const dbPath = path.join(tmpDir, 'brain_t59.db');
  process.env.BRAIN_DB_PATH = dbPath;
  process.env.VERCEL = '1';
  process.env.CRON_SECRET = 'test-cron-token-59';
  resetBrainDbForTests(dbPath);
  resetAutonomousCenterForTests(dbPath);

  const app = createApp();
  const server = http.createServer(app);
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));

  try {
    const addr = server.address();
    assert.ok(addr && typeof addr !== 'string');
    const baseUrl = `http://127.0.0.1:${addr.port}`;

    // 1. Default status checks: 50/hr target & Vercel serverless awareness
    const stRes = await fetch(`${baseUrl}/api/learning-center/status`);
    assert.equal(stRes.status, 200);
    const st0 = (await stRes.json()) as Record<string, any>;
    assert.equal(st0.config.targetPerHour, 50);
    assert.equal(st0.isVercelRuntime, true);
    assert.equal(st0.intervalSeconds, 72);
    assert.ok(st0.pendingTopicsCount >= 10);

    // 2. Run automated cycle (offline mode deterministic test)
    const cycRes = await fetch(`${baseUrl}/api/learning-center/run-cycle`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ count: 6, respectQuota: true, allowLiveWeb: false }),
    });
    assert.equal(cycRes.status, 200);
    const cycJson = (await cycRes.json()) as { cycle: Record<string, any>; status: Record<string, any> };
    assert.equal(cycJson.cycle.processed, 6);
    assert.ok(cycJson.cycle.wordConnectionsAdded >= 50, 'PPMI word links must be indexed');
    assert.ok(cycJson.cycle.logicRulesAdded >= 4, 'Logic rules must be extracted');
    assert.ok(cycJson.cycle.newTopicsDiscovered >= 1, 'Self-discovery must enqueue new topics');
    assert.equal(cycJson.status.itemsLearnedLastHour, 6);
    assert.equal(cycJson.status.hourlyQuotaRemaining, 44);

    // 3. Cron endpoint auth guard + quota-aware run
    const cronUnauth = await fetch(`${baseUrl}/api/learning-center/cron`);
    assert.equal(cronUnauth.status, 401);
    const cronOk = await fetch(`${baseUrl}/api/learning-center/cron`, {
      headers: { Authorization: 'Bearer test-cron-token-59' },
    });
    assert.equal(cronOk.status, 200);

    // 4. Word connections & semantic bridge
    const wRes = await fetch(`${baseUrl}/api/learning-center/word-connections?word=evidence`);
    assert.equal(wRes.status, 200);
    const wJson = (await wRes.json()) as { found: boolean; neighbors: Array<unknown>; graphNodes: Array<unknown> };
    assert.equal(wJson.found, true);
    assert.ok(wJson.neighbors.length >= 3);
    assert.ok(wJson.graphNodes.length >= 4);

    const brRes = await fetch(`${baseUrl}/api/learning-center/word-bridge`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ from: 'logic', to: 'evidence' }),
    });
    assert.equal(brRes.status, 200);
    const brJson = (await brRes.json()) as { connected: boolean; path: Array<{ word: string }> };
    assert.equal(brJson.connected, true);
    assert.ok(brJson.path.length >= 2);

    // 5. Logic strengthening & deductive reasoning
    const strRes = await fetch(`${baseUrl}/api/learning-center/logic/strengthen`, { method: 'POST' });
    assert.equal(strRes.status, 200);
    const rsRes = await fetch(`${baseUrl}/api/learning-center/logic/reason`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query: 'What does critical thinking reduce?' }),
    });
    assert.equal(rsRes.status, 200);
    const rsJson = (await rsRes.json()) as { resolved: boolean; proofSteps: Array<unknown>; groundedness: number };
    assert.equal(rsJson.resolved, true);
    assert.ok(rsJson.proofSteps.length >= 1);
    assert.ok(rsJson.groundedness >= 0.5);

    // 6. Communication synthesizer across registers
    for (const register of ['concise', 'explanatory', 'socratic', 'analytical'] as const) {
      const cRes = await fetch(`${baseUrl}/api/learning-center/communicate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt: 'Explain Bayesian inference and evidence', register }),
      });
      assert.equal(cRes.status, 200);
      const cJson = (await cRes.json()) as { response: string; scores: { overall: number; clarity: number }; followUpQuestions: string[] };
      assert.ok(cJson.response.length >= 40);
      assert.ok(cJson.scores.overall >= 0.55);
      if (register === 'socratic') {
        assert.ok(cJson.followUpQuestions.length >= 1);
      }
    }

    // 7. SSRF guard blocks private/localhost URLs
    const ssrfRes = await fetch(`${baseUrl}/api/learning-center/ingest-url`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ url: 'https://127.0.0.1:8080/secret' }),
    });
    assert.equal(ssrfRes.status, 400);
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
    if (prevVercel !== undefined) process.env.VERCEL = prevVercel;
    else delete process.env.VERCEL;
    if (prevCron !== undefined) process.env.CRON_SECRET = prevCron;
    else delete process.env.CRON_SECRET;
    resetAutonomousCenterForTests(prevBrPath);
    resetBrainDbForTests(prevBrPath);
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('60. Birleşik Zeka Tek Merkez: öğrenme+mantık+kelime bağı tek akışta, SPPMI α=0.75, Beta-Binomial GA, Noisy-OR, Brier/ECE/Platt kalibrasyon ve spektral entropi (VERCEL=1)', async () => {
  const prevBrPath = process.env.BRAIN_DB_PATH;
  const prevVercel = process.env.VERCEL;
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'um-t60-'));
  const dbPath = path.join(tmpDir, 'brain_t60.db');
  process.env.BRAIN_DB_PATH = dbPath;
  process.env.VERCEL = '1';
  resetBrainDbForTests(dbPath);
  resetNextGenDbForTests(dbPath);
  resetAutonomousCenterForTests(dbPath);
  resetUnifiedMindForTests(dbPath);

  const app = createApp();
  const server = http.createServer(app);
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));

  try {
    const addr = server.address();
    assert.ok(addr && typeof addr !== 'string');
    const baseUrl = `http://127.0.0.1:${addr.port}`;

    // 1. Tek giriş noktasından doğal öğretme -> hem bilgi ağı hem SPPMI hem mantık güncellenmeli
    const t1 = await fetch(`${baseUrl}/api/unified/think`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        message: 'Critical thinking reduces cognitive bias. Cognitive bias causes poor judgment. Elma kırmızı bir meyvedir.',
        sessionId: 't60',
      }),
    });
    assert.equal(t1.status, 200);
    const j1 = (await t1.json()) as {
      evidence: {
        kind: string;
        factsLearned: number;
        logicRulesAdded: number;
        calibratedConfidence: number;
        credibleInterval: { ciLow: number; ciHigh: number };
      };
      state: {
        learning: { totalWordConnections: number; totalLogicRules: number };
        math: { consistencyRatio: number; spectralEntropy: number; leadingEigenvalue: number };
      };
    };
    assert.equal(j1.evidence.kind, 'teach');
    assert.ok(j1.evidence.factsLearned >= 1);
    assert.ok(j1.state.learning.totalWordConnections >= 10, 'Tek girişten SPPMI kelime ağı güncellenmeli');
    assert.ok(j1.state.learning.totalLogicRules >= 1, 'Tek girişten mantık kuralları çıkarılmalı');
    assert.ok(j1.evidence.credibleInterval.ciLow >= 0 && j1.evidence.credibleInterval.ciHigh <= 1);
    assert.ok(j1.evidence.credibleInterval.ciLow <= j1.evidence.credibleInterval.ciHigh);

    // 2. Mantık güçlendirme + spektral/graf metrikleri doğrulaması
    const stRes = await fetch(`${baseUrl}/api/unified/strengthen`, { method: 'POST' });
    assert.equal(stRes.status, 200);
    const stJson = (await stRes.json()) as {
      math: { consistencyRatio: number; closureGain: number; spectralEntropy: number; leadingEigenvalue: number };
    };
    assert.ok(stJson.math.consistencyRatio >= 0 && stJson.math.consistencyRatio <= 1);
    assert.ok(stJson.math.spectralEntropy >= 0 && stJson.math.spectralEntropy <= 1);
    assert.ok(stJson.math.leadingEigenvalue >= 0);

    // 3. Birleşik çıkarım sorgusu -> Noisy-OR birleşik güven + Beta %95 GA + mantık izi
    const t2 = await fetch(`${baseUrl}/api/unified/think`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: 'What does critical thinking reduce?', sessionId: 't60' }),
    });
    assert.equal(t2.status, 200);
    const j2 = (await t2.json()) as {
      evidence: {
        turnId: string;
        noisyOrEvidence: number;
        calibratedConfidence: number;
        reasoningSteps: string[];
      };
    };
    assert.ok(j2.evidence.noisyOrEvidence > 0.3);
    assert.ok(j2.evidence.reasoningSteps.length >= 2);

    // 4. Online Platt/Brier/ECE kalibrasyon geri bildirimi
    const fb1 = await fetch(`${baseUrl}/api/unified/feedback`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        turnId: j2.evidence.turnId,
        verdict: 'positive',
        predictedConfidence: j2.evidence.calibratedConfidence,
        sessionId: 't60',
      }),
    });
    assert.equal(fb1.status, 200);
    const fbj = (await fb1.json()) as {
      loraDeltaNorm: number;
      calibration: { sampleCount: number; brierScore: number; ece: number; temperature: number };
    };
    assert.equal(fbj.calibration.sampleCount, 1);
    assert.ok(fbj.calibration.brierScore >= 0 && fbj.calibration.brierScore <= 1);
    assert.ok(fbj.calibration.ece >= 0 && fbj.calibration.ece <= 1);
    assert.ok(fbj.calibration.temperature >= 0.45 && fbj.calibration.temperature <= 2.5);
    assert.ok(fbj.loraDeltaNorm > 0);
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
    if (prevVercel !== undefined) process.env.VERCEL = prevVercel;
    else delete process.env.VERCEL;
    resetUnifiedMindForTests(prevBrPath);
    resetAutonomousCenterForTests(prevBrPath);
    resetNextGenDbForTests(prevBrPath);
    resetBrainDbForTests(prevBrPath);
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('62. Derin çift dilli mantık düşünme: Türkçe kural çıkarımı, çift negatif (−×−=+), hipotez doğrulama/çürütme, Modus Tollens, tasım, nedensel gerilim ve safsata tespiti (VERCEL=1)', async () => {
  const prevBrPath = process.env.BRAIN_DB_PATH;
  const prevVercel = process.env.VERCEL;
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'um-t62-'));
  const dbPath = path.join(tmpDir, 'brain_t62.db');
  process.env.BRAIN_DB_PATH = dbPath;
  process.env.VERCEL = '1';
  resetBrainDbForTests(dbPath);
  resetNextGenDbForTests(dbPath);
  resetAutonomousCenterForTests(dbPath);
  resetUnifiedMindForTests(dbPath);

  const app = createApp();
  const server = http.createServer(app);
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));

  try {
    const addr = server.address();
    assert.ok(addr && typeof addr !== 'string');
    const baseUrl = `http://127.0.0.1:${addr.port}`;

    // 1. Türkçe çift negatif nedensel zincir:
    //    Egzersiz stresi azaltır (−), Stres odaklanmayı azaltır (−) ⊢ Egzersiz odaklanmayı artırır (+)
    const t1 = await fetch(`${baseUrl}/api/unified/think`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        message: 'Egzersiz stresi azaltır. Stres odaklanmayı azaltır. Odaklanma başarıyı gerektirir. Tüm insanlar ölümlüdür. Sokrates bir insandır.',
        sessionId: 't62',
      }),
    });
    assert.equal(t1.status, 200);
    const j1 = (await t1.json()) as {
      evidence: { logicRulesAdded: number };
    };
    assert.ok(j1.evidence.logicRulesAdded >= 3, `Türkçe mantık kuralları çıkarılmalı, bulunan: ${j1.evidence.logicRulesAdded}`);

    // Mantık güçlendirme (2 geçişli tümdengelim + çift negatif cebiri)
    const stRes = await fetch(`${baseUrl}/api/unified/strengthen`, { method: 'POST' });
    assert.equal(stRes.status, 200);

    // 2. Hipotez destekleme: "Egzersiz odaklanmayı artırır mı?" -> supported, netPolarity +1
    const hPos = await fetch(`${baseUrl}/api/unified/logic-check`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query: 'Egzersiz odaklanmayı artırır mı?' }),
    });
    assert.equal(hPos.status, 200);
    const hPosJson = (await hPos.json()) as {
      resolved: boolean;
      verdict: string;
      deep: { hypothesisStatus: string; bestProof: { netPolarity: number; hops: number } | null };
    };
    assert.equal(hPosJson.resolved, true);
    assert.equal(hPosJson.deep.hypothesisStatus, 'supported', `Beklenen supported, alınan: ${hPosJson.deep.hypothesisStatus} (${hPosJson.verdict})`);
    assert.equal(hPosJson.deep.bestProof?.netPolarity, 1);

    // 3. Hipotez çürütme: "Egzersiz odaklanmayı azaltır mı?" -> refuted
    const hNeg = await fetch(`${baseUrl}/api/unified/logic-check`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query: 'Egzersiz odaklanmayı azaltır mı?' }),
    });
    assert.equal(hNeg.status, 200);
    const hNegJson = (await hNeg.json()) as { deep: { hypothesisStatus: string } };
    assert.equal(hNegJson.deep.hypothesisStatus, 'refuted');

    // 4. Modus Tollens: "Odaklanma başarıyı gerektirir" + "Başarı olmazsa?" -> ¬odaklanma
    const mtRes = await fetch(`${baseUrl}/api/unified/logic-check`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query: 'Başarı olmazsa?' }),
    });
    assert.equal(mtRes.status, 200);
    const mtJson = (await mtRes.json()) as {
      resolved: boolean;
      deep: { reasoningMode: string; modusTollens: { inferredNegatedAntecedent: string } | null };
    };
    assert.equal(mtJson.resolved, true);
    assert.equal(mtJson.deep.reasoningMode, 'modus_tollens');
    assert.ok(mtJson.deep.modusTollens?.inferredNegatedAntecedent.includes('odaklan'));

    // 5. Safsata (Aşırı genelleme) tespiti — Türkçe
    const falRes = await fetch(`${baseUrl}/api/unified/logic-check`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query: 'Herkes her zaman yanılır bu kesin kanıtlar.' }),
    });
    assert.equal(falRes.status, 200);
    const falJson = (await falRes.json()) as {
      fallacyCheck: { hasFallacyRisk: boolean; note: string };
      deep: { fallacies: Array<{ code: string }> };
    };
    assert.equal(falJson.fallacyCheck.hasFallacyRisk, true);
    assert.ok(falJson.deep.fallacies.some((f) => f.code === 'hasty_generalization'));

    // 6. Tek merkezden doğrudan soru sorulduğunda derin mantık sonucu sohbete de yükselmeli
    const tMtChat = await fetch(`${baseUrl}/api/unified/think`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query: 'ignored', message: 'Başarı olmazsa?', sessionId: 't62' }),
    });
    assert.equal(tMtChat.status, 200);
    const jMtChat = (await tMtChat.json()) as {
      evidence: { content: string; logicResult: { deep: { reasoningMode: string } } | null };
    };
    assert.ok(jMtChat.evidence.content.includes('Modus Tollens'));
    assert.equal(jMtChat.evidence.logicResult?.deep.reasoningMode, 'modus_tollens');
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
    if (prevVercel !== undefined) process.env.VERCEL = prevVercel;
    else delete process.env.VERCEL;
    resetUnifiedMindForTests(prevBrPath);
    resetAutonomousCenterForTests(prevBrPath);
    resetNextGenDbForTests(prevBrPath);
    resetBrainDbForTests(prevBrPath);
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});


test('61. Strengthened math foundation: 10-check invariant audit, GRPO gradient sign, Murphy Brier decomposition, Wilson CI, LoRA trace identity (VERCEL=1)', async () => {
  const prevBrPath = process.env.BRAIN_DB_PATH;
  const prevVercel = process.env.VERCEL;
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'um-t61-'));
  const dbPath = path.join(tmpDir, 'brain_t61.db');
  process.env.BRAIN_DB_PATH = dbPath;
  process.env.VERCEL = '1';
  resetBrainDbForTests(dbPath);
  resetNextGenDbForTests(dbPath);
  resetAutonomousCenterForTests(dbPath);
  resetUnifiedMindForTests(dbPath);

  const app = createApp();
  const server = http.createServer(app);
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));

  try {
    const addr = server.address();
    assert.ok(addr && typeof addr !== 'string');
    const baseUrl = `http://127.0.0.1:${addr.port}`;

    // 1. Live 10-check mathematical invariant audit endpoint
    const auditRes = await fetch(`${baseUrl}/api/unified/math-audit`);
    assert.equal(auditRes.status, 200);
    const audit = (await auditRes.json()) as {
      allPassed: boolean;
      passedCount: number;
      totalChecks: number;
      maxRelativeError: number;
      vercelCompatible: boolean;
      checks: Array<{ id: string; passed: boolean; errorValue: number }>;
    };
    assert.equal(audit.vercelCompatible, true);
    assert.equal(audit.totalChecks, 10);
    assert.equal(
      audit.allPassed,
      true,
      `Math audit failed checks: ${audit.checks.filter((c) => !c.passed).map((c) => `${c.id}(${c.errorValue})`).join(', ')}`
    );
    assert.equal(audit.passedCount, 10);
    assert.ok(audit.checks.some((c) => c.id === 'grpo-grad-sign' && c.passed));
    assert.ok(audit.checks.some((c) => c.id === 'lora-frobenius-trace' && c.passed));
    assert.ok(audit.checks.some((c) => c.id === 'murphy-brier' && c.passed));

    // 2. Teach + query + multiple feedback rounds to verify Murphy Brier & Wilson CI
    const tTeach = await fetch(`${baseUrl}/api/unified/think`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: 'Solar panels convert sunlight into electricity.', sessionId: 't61' }),
    });
    assert.equal(tTeach.status, 200);

    const tQ = await fetch(`${baseUrl}/api/unified/think`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: 'What do solar panels convert?', sessionId: 't61' }),
    });
    assert.equal(tQ.status, 200);
    const qJson = (await tQ.json()) as { evidence: { turnId: string; calibratedConfidence: number } };

    const verdicts: Array<{ verdict: 'positive' | 'negative'; conf: number }> = [
      { verdict: 'positive', conf: 0.9 },
      { verdict: 'positive', conf: 0.8 },
      { verdict: 'negative', conf: 0.65 },
      { verdict: 'positive', conf: 0.72 },
    ];
    type CalResult = {
      sampleCount: number;
      brierScore: number;
      reliability: number;
      resolution: number;
      uncertainty: number;
      accuracy: number;
      accuracyCi: { ciLow: number; ciHigh: number };
    };
    let lastCal: CalResult | null = null;

    for (const v of verdicts) {
      const fbRes = await fetch(`${baseUrl}/api/unified/feedback`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          turnId: qJson.evidence.turnId,
          verdict: v.verdict,
          predictedConfidence: v.conf,
          sessionId: 't61',
        }),
      });
      assert.equal(fbRes.status, 200);
      const fbJson = (await fbRes.json()) as { calibration: CalResult };
      lastCal = fbJson.calibration;
    }

    assert.ok(lastCal);
    assert.equal(lastCal.sampleCount, 4);
    assert.ok(lastCal.reliability >= 0 && lastCal.resolution >= 0 && lastCal.uncertainty >= 0);
    assert.ok(lastCal.accuracyCi.ciLow >= 0 && lastCal.accuracyCi.ciLow <= lastCal.accuracy);
    assert.ok(lastCal.accuracy <= lastCal.accuracyCi.ciHigh && lastCal.accuracyCi.ciHigh <= 1);
    assert.ok(Math.abs(lastCal.accuracy - 0.75) < 1e-3);

    // 3. Verify enriched calibration also surfaces on /api/unified/state
    const stateRes = await fetch(`${baseUrl}/api/unified/state?sessionId=t61`);
    assert.equal(stateRes.status, 200);
    const stateJson = (await stateRes.json()) as {
      math: {
        calibration: {
          sampleCount: number;
          reliability: number;
          resolution: number;
          uncertainty: number;
          accuracyCi: { ciLow: number; ciHigh: number };
        };
      };
    };
    assert.equal(stateJson.math.calibration.sampleCount, 4);
    assert.ok(Number.isFinite(stateJson.math.calibration.reliability));
    assert.ok(Number.isFinite(stateJson.math.calibration.accuracyCi.ciLow));
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
    if (prevVercel !== undefined) process.env.VERCEL = prevVercel;
    else delete process.env.VERCEL;
    resetUnifiedMindForTests(prevBrPath);
    resetAutonomousCenterForTests(prevBrPath);
    resetNextGenDbForTests(prevBrPath);
    resetBrainDbForTests(prevBrPath);
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('62. Derin çift dilli mantık düşünme: Türkçe kural çıkarımı, çift negatif (−×−=+), hipotez doğrulama/çürütme, Modus Tollens, tasım, nedensel gerilim ve safsata tespiti (VERCEL=1)', async () => {
  const prevBrPath = process.env.BRAIN_DB_PATH;
  const prevVercel = process.env.VERCEL;
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'um-t62-'));
  const dbPath = path.join(tmpDir, 'brain_t62.db');
  process.env.BRAIN_DB_PATH = dbPath;
  process.env.VERCEL = '1';
  resetBrainDbForTests(dbPath);
  resetNextGenDbForTests(dbPath);
  resetAutonomousCenterForTests(dbPath);
  resetUnifiedMindForTests(dbPath);

  const app = createApp();
  const server = http.createServer(app);
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));

  try {
    const addr = server.address();
    assert.ok(addr && typeof addr !== 'string');
    const baseUrl = `http://127.0.0.1:${addr.port}`;

    // 1. Türkçe çift negatif nedensel zincir:
    //    Egzersiz stresi azaltır (−), Stres odaklanmayı azaltır (−) ⊢ Egzersiz odaklanmayı artırır (+)
    const t1 = await fetch(`${baseUrl}/api/unified/think`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        message: 'Egzersiz stresi azaltır. Stres odaklanmayı azaltır. Odaklanma başarıyı gerektirir. Tüm insanlar ölümlüdür. Sokrates bir insandır.',
        sessionId: 't62',
      }),
    });
    assert.equal(t1.status, 200);
    const j1 = (await t1.json()) as {
      evidence: { logicRulesAdded: number };
    };
    assert.ok(j1.evidence.logicRulesAdded >= 3, `Türkçe mantık kuralları çıkarılmalı, bulunan: ${j1.evidence.logicRulesAdded}`);

    // Mantık güçlendirme (2 geçişli tümdengelim + çift negatif cebiri)
    const stRes = await fetch(`${baseUrl}/api/unified/strengthen`, { method: 'POST' });
    assert.equal(stRes.status, 200);

    // 2. Hipotez destekleme: "Egzersiz odaklanmayı artırır mı?" -> supported, netPolarity +1
    const hPos = await fetch(`${baseUrl}/api/unified/logic-check`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query: 'Egzersiz odaklanmayı artırır mı?' }),
    });
    assert.equal(hPos.status, 200);
    const hPosJson = (await hPos.json()) as {
      resolved: boolean;
      verdict: string;
      deep: { hypothesisStatus: string; bestProof: { netPolarity: number; hops: number } | null };
    };
    assert.equal(hPosJson.resolved, true);
    assert.equal(hPosJson.deep.hypothesisStatus, 'supported', `Beklenen supported, alınan: ${hPosJson.deep.hypothesisStatus} (${hPosJson.verdict})`);
    assert.equal(hPosJson.deep.bestProof?.netPolarity, 1);

    // 3. Hipotez çürütme: "Egzersiz odaklanmayı azaltır mı?" -> refuted
    const hNeg = await fetch(`${baseUrl}/api/unified/logic-check`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query: 'Egzersiz odaklanmayı azaltır mı?' }),
    });
    assert.equal(hNeg.status, 200);
    const hNegJson = (await hNeg.json()) as { deep: { hypothesisStatus: string } };
    assert.equal(hNegJson.deep.hypothesisStatus, 'refuted');

    // 4. Modus Tollens: "Odaklanma başarıyı gerektirir" + "Başarı olmazsa?" -> ¬odaklanma
    const mtRes = await fetch(`${baseUrl}/api/unified/logic-check`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query: 'Başarı olmazsa?' }),
    });
    assert.equal(mtRes.status, 200);
    const mtJson = (await mtRes.json()) as {
      resolved: boolean;
      deep: { reasoningMode: string; modusTollens: { inferredNegatedAntecedent: string } | null };
    };
    assert.equal(mtJson.resolved, true);
    assert.equal(mtJson.deep.reasoningMode, 'modus_tollens');
    assert.ok(mtJson.deep.modusTollens?.inferredNegatedAntecedent.includes('odaklan'));

    // 5. Safsata (Aşırı genelleme) tespiti — Türkçe
    const falRes = await fetch(`${baseUrl}/api/unified/logic-check`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query: 'Herkes her zaman yanılır bu kesin kanıtlar.' }),
    });
    assert.equal(falRes.status, 200);
    const falJson = (await falRes.json()) as {
      fallacyCheck: { hasFallacyRisk: boolean; note: string };
      deep: { fallacies: Array<{ code: string }> };
    };
    assert.equal(falJson.fallacyCheck.hasFallacyRisk, true);
    assert.ok(falJson.deep.fallacies.some((f) => f.code === 'hasty_generalization'));

    // 6. Tek merkezden doğrudan soru sorulduğunda derin mantık sonucu sohbete de yükselmeli
    const tMtChat = await fetch(`${baseUrl}/api/unified/think`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query: 'ignored', message: 'Başarı olmazsa?', sessionId: 't62' }),
    });
    assert.equal(tMtChat.status, 200);
    const jMtChat = (await tMtChat.json()) as {
      evidence: { content: string; logicResult: { deep: { reasoningMode: string } } | null };
    };
    assert.ok(jMtChat.evidence.content.includes('Modus Tollens'));
    assert.equal(jMtChat.evidence.logicResult?.deep.reasoningMode, 'modus_tollens');
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
    if (prevVercel !== undefined) process.env.VERCEL = prevVercel;
    else delete process.env.VERCEL;
    resetUnifiedMindForTests(prevBrPath);
    resetAutonomousCenterForTests(prevBrPath);
    resetNextGenDbForTests(prevBrPath);
    resetBrainDbForTests(prevBrPath);
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

