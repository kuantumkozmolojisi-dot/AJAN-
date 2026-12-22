import test from 'node:test';
import assert from 'node:assert/strict';
import { runA1StaticDiscovery } from '../server/astAnalyzer.ts';
import { buildCodeLocally } from '../server/localBuilder.ts';
import { runLocalA6Audit } from '../server/localAuditor.ts';
import { answerQuestionLocally, runLocalA2RootCause } from '../server/localEngine.ts';
import { executeInIsolatedSandbox, runTestSuiteInSandbox } from '../server/sandbox.ts';
import { classifyGeminiError } from '../server/geminiClient.ts';
import { SlidingWindowRateLimiter } from '../server/rateLimit.ts';
import { runLevel2Pipeline } from '../server/orchestrator.ts';
import { computeLineDiff } from '../src/engine/diffEngine.ts';
import { CODE_SAMPLES } from '../src/engine/codeSamples.ts';
import { AnalyzeRequestSchema, BuildRequestSchema, ExecuteRequestSchema } from '../shared/contracts.ts';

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

