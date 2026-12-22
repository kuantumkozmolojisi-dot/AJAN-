/**
 * Yerel A4 — Deterministik Test Tasarım Ajanı (API Gerekmez)
 *
 * Kodun fonksiyon imzalarını ve A1/A2 bulgularını inceleyerek:
 * - JavaScript / TypeScript / Python için gerçekten izole sandbox'ta çalıştırılabilir
 *   yeniden üretim, normal, sınır, güvenlik ve regresyon testleri üretir.
 * - Dış bağımlılık (`db`, `document`) varsa test içinde güvenli mock nesneler kurar.
 * - Çalıştırılamayan diller (SQL, C, PHP, JSON vb.) için dürüstçe `runnableLanguage: 'none'`
 *   döner.
 */

import type { A1Output, A2Output, A4Output, DesignedTestCase } from '../shared/contracts.ts';
import { extractFunctionSignatures } from './astAnalyzer.ts';

function buildJsTsTests(code: string, a1: A1Output): DesignedTestCase[] {
  const tests: DesignedTestCase[] = [];
  const sigs = extractFunctionSignatures(code, a1.metrics.detectedLanguage);
  const rules = new Set(a1.findings.map((f) => f.ruleId));
  const hasTopLevelConsole = /\bconsole\.log\s*\(/.test(code);

  // 1) Sepet / fiyat / toplam hesaplama tarzı fonksiyonlar için hedefli testler
  const cartFn = sigs.find((s) => /sepet|toplam|cart|total/i.test(s.name) && s.params.length >= 1);
  if (cartFn) {
    const returnsSummaryObj = /ozet|summary/i.test(cartFn.name) || /genelToplam/.test(code);
    const secondArg = cartFn.params.length >= 2 ? ', ""' : '';
    if (returnsSummaryObj) {
      tests.push({
        id: 'T1',
        name: `${cartFn.name} — özet nesnesi ve sayısal doğruluk testi`,
        kind: 'normal',
        description: 'Hesaplanan özet nesnesinin geçerli ve NaN olmayan sayısal alanlar döndürdüğünü doğrular.',
        code: `const __urunler = [{ ad: "Kalem", fiyat: 100, adet: 2 }, { ad: "Defter", fiyat: 50, adet: 1 }];
const __ozet = ${cartFn.name}(__urunler${secondArg});
assert.ok(__ozet && typeof __ozet === "object", "Özet nesnesi dönmeli");
assert.ok(typeof __ozet.genelToplam === "number" && !Number.isNaN(__ozet.genelToplam), "genelToplam geçerli sayı olmalı");
assert.strictEqual(__ozet.araToplam, 250, "İndirim kodu boşken araToplam 250 olmalı");`,
        expectedBehavior: 'araToplam = 250 ve genelToplam geçerli sayı olmalı.',
      });
      tests.push({
        id: 'T2',
        name: `${cartFn.name} — boş sepet sınır durumu`,
        kind: 'edge',
        description: 'Boş sepet verildiğinde tüm toplamlar 0 olmalı.',
        code: `const __bos = ${cartFn.name}([]${secondArg});
assert.strictEqual(__bos.araToplam, 0, "Boş sepette araToplam 0 olmalı");
assert.strictEqual(__bos.genelToplam, 0, "Boş sepette genelToplam 0 olmalı");`,
        expectedBehavior: 'Boş sepet için araToplam ve genelToplam 0 dönmeli.',
      });
    } else {
      tests.push({
        id: 'T1',
        name: `${cartFn.name} — temel hesaplama ve sınır taşması kontrolü`,
        kind: 'reproduction',
        description: 'Orijinal koddaki off-by-one (`<= .length`) hatasını yeniden üretir ve düzeltmenin doğru toplamı döndürdüğünü doğrular.',
        code: `const __urunler = [{ ad: "Kalem", fiyat: 100, adet: 2 }, { ad: "Defter", fiyat: 50, adet: 1 }];
const __sonuc = ${cartFn.name}(__urunler${secondArg});
assert.ok(typeof __sonuc === "number" && !Number.isNaN(__sonuc), "Sonuç geçerli bir sayı olmalı");
assert.strictEqual(__sonuc, 250, "İndirim kodu boşken toplam 250 olmalı (beklenen: 250, gelen: " + __sonuc + ")");`,
        expectedBehavior: 'Hatasız çalışmalı, NaN veya TypeError üretmemeli ve 250 döndürmeli.',
      });

      if (cartFn.params.length >= 2) {
        tests.push({
          id: 'T2',
          name: `${cartFn.name} — geçersiz indirim kodu dalı`,
          kind: 'regression',
          description: 'Koşulda atama (`=`) hatası nedeniyle yanlış çalışan indirim dalını test eder.',
          code: `const __u2 = [{ ad: "Kitap", fiyat: 200, adet: 1 }];
const __indirimYok = ${cartFn.name}(__u2, "GECERSIZ");
assert.strictEqual(__indirimYok, 200, "Geçersiz indirim kodu fiyatı değiştirmemeli");`,
          expectedBehavior: 'Geçersiz indirim kodu girildiğinde toplam 200 olarak kalmalı.',
        });
      }

      tests.push({
        id: 'T3',
        name: `${cartFn.name} — boş dizi sınır durumu`,
        kind: 'edge',
        description: 'Boş liste verildiğinde çökmeden 0 dönmeli.',
        code: `assert.strictEqual(${cartFn.name}([]${secondArg}), 0, "Boş sepet 0 döndürmeli");`,
        expectedBehavior: 'Boş dizi için 0 döndürmeli.',
      });
    }
  }

  // 2) TypeScript opsiyonel indirimOrani / fiyatHesapla kontrolü
  const priceFn = sigs.find((s) => /fiyat|price|calc/i.test(s.name) && s.params.length >= 2);
  if (priceFn && !cartFn && /indirimOrani/i.test(code)) {
    tests.push({
      id: 'T1',
      name: `${priceFn.name} — undefined opsiyonel alan koruması`,
      kind: 'reproduction',
      description: '`indirimOrani` verilmediğinde sonucun NaN olmamasını ve sayı dönmesini doğrular.',
      code: `const __res = ${priceFn.name}(200, { id: 9, ad: "Test" });
assert.strictEqual(typeof __res, "number", "Dönüş tipi number olmalı (toFixed string dönmemeli)");
assert.ok(!Number.isNaN(__res), "Sonuç NaN olmamalı");
assert.strictEqual(__res, 200, "İndirim yoksa sonuç 200 olmalı");`,
      expectedBehavior: 'Dönüş tipi number olmalı ve NaN üretmemeli.',
    });
    tests.push({
      id: 'T2',
      name: `${priceFn.name} — tanımlı indirim oranı`,
      kind: 'normal',
      description: 'Geçerli indirim oranıyla sayısal hesaplama doğru yapılmalı.',
      code: `const __res2 = ${priceFn.name}(100, { id: 10, ad: "Ali", indirimOrani: 0.2 });
assert.strictEqual(typeof __res2, "number", "Dönüş tipi number olmalı");
assert.strictEqual(__res2, 80, "100 * (1 - 0.2) = 80 olmalı");`,
      expectedBehavior: '80 (number) döndürmeli.',
    });
  }

  // 3) SQL enjeksiyonu güvenlik testi (mock db ile)
  if (rules.has('sql-injection-concat') || rules.has('sql-injection-template')) {
    const dbFn = sigs.find((s) => s.params.some((p) => /db|conn|client/i.test(p)));
    if (dbFn) {
      const argList = ['__mockDb', `"admin' OR '1'='1"`, '"x"'].slice(0, dbFn.params.length).join(', ');
      tests.push({
        id: `T${tests.length + 1}`,
        name: `${dbFn.name} — SQL enjeksiyonu parametreleştirme testi`,
        kind: 'security',
        description: 'Saldırgan girdisinin doğrudan SQL sorgu metnine yapıştırılmadığını ve parametre dizisi olarak geçirildiğini doğrular.',
        code: `let __capturedSql = "";
let __capturedParams = null;
const __mockDb = {
  async query(sql, params) {
    __capturedSql = String(sql);
    __capturedParams = params;
    return { rows: [{ id: 1 }] };
  }
};
const __run = async () => {
  await ${dbFn.name}(${argList});
  assert.ok(!__capturedSql.includes("OR '1'='1'"), "Kullanıcı girdisi SQL metnine doğrudan eklenmemeli!");
  assert.ok(Array.isArray(__capturedParams) && __capturedParams.length > 0, "Sorgu parametreleri ayrı bir dizi olarak iletilmeli!");
};
await __run();`,
        expectedBehavior: 'Kullanıcı girdisi SQL metnine değil, parametre dizisine aktarılmalı.',
      });
    }
  }

  // 4) XSS innerHTML güvenlik testi (mock document ile)
  if (rules.has('xss-innerhtml')) {
    const domFn = sigs.find((s) => /html|profil|render|dom|ui|goster|olustur/i.test(s.name));
    if (domFn) {
      tests.push({
        id: `T${tests.length + 1}`,
        name: `${domFn.name} — XSS (innerHTML) koruma testi`,
        kind: 'security',
        description: 'Kullanıcı adı `<script>` etiketi içerdiğinde innerHTML yerine textContent kullanıldığını doğrular.',
        code: `const __el = { innerHTML: "", textContent: "" };
const document = { getElementById() { return __el; } };
${domFn.name}({ ad: "<script>alert(1)</script>" });
assert.strictEqual(__el.innerHTML, "", "innerHTML kullanılmamalı (XSS riski)!");
assert.ok(__el.textContent.includes("<script>"), "Metin textContent içinde kaçışlı/düz metin olarak saklanmalı.");`,
        expectedBehavior: 'innerHTML boş kalmalı ve içerik güvenli textContent alanına yazılmalı.',
      });
    }
  }

  // 5) Negatif dizi indeksi regresyon testi
  if (rules.has('negative-array-index')) {
    const lastFn = sigs.find((s) => /son|last|tail|bitis/i.test(s.name) && s.params.length >= 1);
    if (lastFn) {
      tests.push({
        id: `T${tests.length + 1}`,
        name: `${lastFn.name} — negatif indeks (.at) regresyon testi`,
        kind: 'reproduction',
        description: 'Son elemanın undefined yerine doğru değer döndüğünü doğrular.',
        code: `assert.strictEqual(${lastFn.name}([10, 20, 30]), 30, "Son eleman 30 olmalı");
assert.strictEqual(${lastFn.name}([]), undefined, "Boş dizi undefined dönmeli");`,
        expectedBehavior: '[10, 20, 30] için 30, boş dizi için undefined dönmeli.',
      });
    }
  }

  // 6) Zayıf özet (md5/sha1) regresyon testi
  if (rules.has('weak-crypto-hash')) {
    const hashFn = sigs.find((s) => /hash|ozet|digest|imza/i.test(s.name) && s.params.length >= 1);
    if (hashFn) {
      tests.push({
        id: `T${tests.length + 1}`,
        name: `${hashFn.name} — SHA-256 özet uzunluğu güvenlik testi`,
        kind: 'security',
        description: 'Dönen özetin MD5/SHA-1 (32/40 hex) değil SHA-256 (64 hex karakter) olduğunu doğrular.',
        code: `const __ozet = ${hashFn.name}("deneme");
assert.strictEqual(typeof __ozet, "string", "Özet string olmalı");
assert.strictEqual(__ozet.length, 64, "SHA-256 hex çıktısı 64 karakter olmalı (gelen: " + __ozet.length + ")");`,
        expectedBehavior: '64 karakterlik SHA-256 hex özeti döndürmeli.',
      });
    }
  }

  // 7) Genel amaçlı fonksiyon imza testi: bilinen şablonlar dışında kalan saf fonksiyonlar için otomatik normal + sınır testi üret
  if (tests.length === 0 && sigs.length > 0) {
    const inferJsArg = (param: string, isEdge: boolean): string => {
      const p = param.toLowerCase();
      if (/^(db|conn|client|req|res|next|app|el|dom|document|window|callback|cb|fn|islem)$/i.test(p)) return '__SKIP__';
      if (/arr|dizi|liste|items|veriler|sayilar|numbers|nums/.test(p)) return isEdge ? '[]' : '[10, 20, 30]';
      if (/mail|eposta|email/.test(p)) return isEdge ? '""' : '"ornek@alanadi.com"';
      if (/sifre|parola|password/.test(p)) return isEdge ? '""' : '"Guclu123!"';
      if (/tel|phone/.test(p)) return isEdge ? '""' : '"05551234567"';
      if (/tarih|date|baslangic|bitis|dogum/.test(p)) return '"2026-01-15"';
      if (/url|link/.test(p)) return '"https://example.com"';
      if (/str|metin|text|kelime|csv|kod|anahtar|key|ad|name|sorgu|query/.test(p)) return isEdge ? '""' : '"ornek"';
      if (/hedef|target/.test(p)) return '20';
      if (/esik|limit|sinir|sayi|adet|fiyat|tutar|oran|gun|yas|anapara|faiz|vade|boyut|sayfa|n\b|a\b|b\b|x\b|y\b/.test(p)) {
        return isEdge ? '0' : '10';
      }
      return isEdge ? 'null' : '10';
    };

    for (const sig of sigs.slice(0, 2)) {
      if (sig.isAsync) continue;
      if (/fetch|http|guvenliUrl/i.test(sig.name) && sig.params.some((p) => /secenek|opt/i.test(p))) continue;
      const normalArgs = sig.params.map((p) => inferJsArg(p, false));
      if (normalArgs.includes('__SKIP__')) continue;
      const edgeArgs = sig.params.map((p) => inferJsArg(p, true));
      tests.push({
        id: `T${tests.length + 1}`,
        name: `${sig.name} — otomatik normal girdi testi`,
        kind: 'normal',
        description: `${sig.name}(${sig.params.join(', ')}) fonksiyonunun tipik geçerli girdilerle hata vermeden anlamlı bir sonuç döndürdüğünü doğrular.`,
        code: `const __autoRes = ${sig.name}(${normalArgs.join(', ')});
assert.ok(__autoRes !== undefined, "${sig.name} tanımlı bir sonuç döndürmeli");
if (typeof __autoRes === "number") assert.ok(!Number.isNaN(__autoRes), "${sig.name} NaN döndürmemeli");`,
        expectedBehavior: 'Tanımlı ve NaN olmayan geçerli bir sonuç dönmeli.',
      });
      if (sig.params.length >= 1 && edgeArgs.join(',') !== normalArgs.join(',')) {
        tests.push({
          id: `T${tests.length + 1}`,
          name: `${sig.name} — sınır girdi (boş/sıfır) kararlılık testi`,
          kind: 'edge',
          description: `${sig.name} fonksiyonunun boş/sıfır sınır girdilerinde yakalanmamış hata veya NaN üretmediğini test eder.`,
          code: `try {
  const __edgeRes = ${sig.name}(${edgeArgs.join(', ')});
  if (typeof __edgeRes === "number") assert.ok(!Number.isNaN(__edgeRes), "Sınır girdide NaN dönmemeli");
} catch (err) {
  assert.ok(err instanceof Error, "Hata fırlatılacaksa kontrollü Error sınıfı olmalı");
}`,
          expectedBehavior: 'Çökmemeli; sayısal dönüyorsa NaN üretmemeli veya kontrollü doğrulama hatası fırlatmalı.',
        });
      }
    }
  }

  // 8) Genel smoke / sözdizimi + çalışma testi (her zaman en az 1 gerçek test olsun)
  if (tests.length === 0) {
    tests.push({
      id: 'T1',
      name: hasTopLevelConsole ? 'Çalışma zamanı duman (smoke) testi' : 'Modül yükleme ve ayrıştırma testi',
      kind: 'normal',
      description: 'Kodun izole Node.js ortamında beklenmeyen çalışma zamanı hatası fırlatmadan yüklendiğini doğrular.',
      code: 'assert.ok(true, "Kod hatasız yüklendi ve çalıştırıldı.");',
      expectedBehavior: 'Kod herhangi bir yakalanmamış hata fırlatmadan tamamlanmalı.',
    });
  }

  return tests;
}

function buildPythonTests(code: string, a1: A1Output): DesignedTestCase[] {
  const tests: DesignedTestCase[] = [];
  const sigs = extractFunctionSignatures(code, 'Python');
  const rules = new Set(a1.findings.map((f) => f.ruleId));

  // 1) Değişken varsayılan argüman (mutable default) testi
  if (rules.has('py-mutable-default')) {
    const mutFn = sigs.find((s) => {
      const fnLine = code.split('\n')[s.line - 1] ?? '';
      return /=\s*(\[\]|\{\})/.test(fnLine);
    });
    if (mutFn) {
      const firstCallArg = mutFn.params.length >= 2 ? '"Elma"' : '';
      const secondCallArg = mutFn.params.length >= 2 ? '"Armut"' : '';
      if (mutFn.params.length >= 2) {
        tests.push({
          id: 'T1',
          name: `${mutFn.name} — değişken varsayılan argüman izolasyon testi`,
          kind: 'reproduction',
          description: 'İki bağımsız çağrıda aynı varsayılan listenin paylaşılmadığını doğrular.',
          code: `r1 = ${mutFn.name}(${firstCallArg})
r2 = ${mutFn.name}(${secondCallArg})
assert len(r2) == 1, f"İkinci çağrıda yalnızca 1 eleman olmalı, gelen: {r2}"
assert ${firstCallArg} not in r2, f"Önceki çağrının elemanı sızmamalı: {r2}"`,
          expectedBehavior: 'İkinci çağrı yalnızca kendi elemanını döndürmeli (len == 1).',
        });
      }
    }
  }

  // 2) Çıplak except / sayı bölme testi
  const divFn = sigs.find((s) => /sayi|bol|div|oku|parse/i.test(s.name) && s.params.length >= 1);
  if (divFn && /100\s*\//.test(code)) {
    tests.push({
      id: `T${tests.length + 1}`,
      name: `${divFn.name} — normal ve sıfıra bölme testi`,
      kind: 'edge',
      description: 'Geçerli sayı girdisi için doğru sonucu, "0" ve geçersiz metin için None dönüşünü doğrular.',
      code: `assert ${divFn.name}("25") == 4.0, "100 / 25 sonucu 4.0 olmalı"
assert ${divFn.name}("0") is None, "0 girdisi None döndürmeli"
assert ${divFn.name}("abc") is None, "Geçersiz metin None döndürmeli"`,
      expectedBehavior: '"25" -> 4.0, "0" -> None, "abc" -> None dönmeli.',
    });
  }

  // 3) Genel amaçlı Python fonksiyon imza testi
  if (tests.length === 0 && sigs.length > 0) {
    const inferPyArg = (param: string, isEdge: boolean): string => {
      const p = param.toLowerCase();
      if (/^(db|conn|req|yol|path|file|dosya)$/.test(p)) return '__SKIP__';
      if (/dizi|liste|sayilar|items|kayitlar|urunler/.test(p)) return isEdge ? '[]' : '[10, 20, 30]';
      if (/mail|eposta|email/.test(p)) return isEdge ? '""' : '"ornek@alanadi.com"';
      if (/sifre|parola/.test(p)) return isEdge ? '""' : '"Guclu123!"';
      if (/tarih|iso/.test(p)) return '"2026-01-15"';
      if (/metin|str|csv|kod|sorgu|anahtar/.test(p)) return isEdge ? '""' : '"ornek"';
      if (/hedef/.test(p)) return '20';
      if (/esik|sinir|limit|sayi|adet|fiyat|tutar|oran|gun|anapara|faiz|vade|boyut|sayfa|n\b|x\b|y\b/.test(p)) {
        return isEdge ? '0' : '10';
      }
      return isEdge ? '0' : '10';
    };

    for (const sig of sigs.slice(0, 2)) {
      if (sig.name.startsWith('__') || sig.isAsync) continue;
      const normalArgs = sig.params.map((p) => inferPyArg(p, false));
      if (normalArgs.includes('__SKIP__')) continue;
      tests.push({
        id: `T${tests.length + 1}`,
        name: `${sig.name} — otomatik Python çağrı testi`,
        kind: 'normal',
        description: `${sig.name}(${sig.params.join(', ')}) fonksiyonunun tipik girdilerle istisna fırlatmadan çalıştığını doğrular.`,
        code: `__py_res = ${sig.name}(${normalArgs.join(', ')})
assert __py_res is not None, "${sig.name} None döndürmemeli"`,
        expectedBehavior: 'Fonksiyon hatasız çalışmalı ve None olmayan sonuç döndürmeli.',
      });

      const edgeArgs = sig.params.map((p) => inferPyArg(p, true));
      if (!edgeArgs.includes('__SKIP__') && edgeArgs.join(', ') !== normalArgs.join(', ')) {
        tests.push({
          id: `T${tests.length + 1}`,
          name: `${sig.name} — Python sınır durum (boş/sıfır) testi`,
          kind: 'edge',
          description: `${sig.name} fonksiyonunun boş dizi veya sıfır sınır girdilerinde çökmeden çalıştığını doğrular.`,
          code: `__py_edge = ${sig.name}(${edgeArgs.join(', ')})
assert __py_edge is not None or __py_edge == 0 or __py_edge == [] or __py_edge == ""`,
          expectedBehavior: 'Sınır girdide işlenmeyen istisna oluşmamalı.',
        });
      }
    }
  }

  // 4) Genel smoke test
  if (tests.length === 0) {
    tests.push({
      id: 'T1',
      name: 'Python yükleme ve ayrıştırma testi',
      kind: 'normal',
      description: 'Python kodunun izole ortamda hatasız yüklendiğini doğrular.',
      code: 'assert True',
      expectedBehavior: 'Kod herhangi bir istisna fırlatmadan tamamlanmalı.',
    });
  }

  return tests;
}

export function runLocalA4DesignTests(
  code: string,
  a1Output: A1Output,
  _a2Output: A2Output
): A4Output {
  const lang = a1Output.metrics.detectedLanguage;

  if (lang === 'JavaScript' || lang === 'TypeScript') {
    const hasSyntaxError = a1Output.metrics.hasSyntaxError;
    if (hasSyntaxError) {
      return {
        runnableLanguage: 'none',
        reasonIfNotRunnable: 'Kodda sözdizimi hatası (SyntaxError) bulunduğundan test paketi güvenli biçimde çalıştırılamaz.',
        tests: [],
      };
    }

    // Dış bağımlılık (`document`) kullanılan ama testin mock sağlamadığı tekil üst seviye çağrı varsa koru
    const tests = buildJsTsTests(code, a1Output);
    return {
      runnableLanguage: lang,
      reasonIfNotRunnable: '',
      tests,
    };
  }

  if (lang === 'Python') {
    if (a1Output.metrics.hasSyntaxError) {
      return {
        runnableLanguage: 'none',
        reasonIfNotRunnable: 'Python kodunda sözdizimi hatası bulunduğundan test paketi çalıştırılamaz.',
        tests: [],
      };
    }
    return {
      runnableLanguage: 'Python',
      reasonIfNotRunnable: '',
      tests: buildPythonTests(code, a1Output),
    };
  }

  return {
    runnableLanguage: 'none',
    reasonIfNotRunnable: `${lang} dili için bu çalışma ortamında yerel derleyici/izole test çalıştırıcısı bulunmuyor; testler çalıştırılmadı.`,
    tests: [],
  };
}
