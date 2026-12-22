import test from 'node:test';
import assert from 'node:assert/strict';
import { runA1StaticDiscovery } from '../server/astAnalyzer.ts';
import { executeInIsolatedSandbox, runTestSuiteInSandbox } from '../server/sandbox.ts';
import { classifyGeminiError } from '../server/geminiClient.ts';
import { SlidingWindowRateLimiter } from '../server/rateLimit.ts';
import { runLevel2Pipeline } from '../server/orchestrator.ts';
import { computeLineDiff } from '../src/engine/diffEngine.ts';
import { AnalyzeRequestSchema, ExecuteRequestSchema } from '../shared/contracts.ts';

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

test('7. GEMINI_API_KEY yokken sahte AI yanıtı üretmeden static_only_no_key döner', async () => {
  const prevKey = process.env.GEMINI_API_KEY;
  delete process.env.GEMINI_API_KEY;
  try {
    const report = await runLevel2Pipeline({
      code: 'for (let i = 0; i <= [1,2].length; i++) {}',
      languageHint: 'JavaScript',
      focus: 'all',
    });
    assert.equal(report.backendMode, 'static_only_no_key');
    assert.equal(report.verdict, 'partial_analysis');
    assert.equal(report.fixedCode, '');
    assert.equal(report.execution.status, 'not_run');
    assert.ok(report.trace.some((t) => t.agentId === 'A2' && t.status === 'skipped'));
    assert.ok(report.findings.some((f) => f.title.includes('sınır taşması')));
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
