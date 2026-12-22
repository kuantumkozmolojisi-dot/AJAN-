/**
 * Gerçek Statik Kod Analiz Motoru (Tarayıcı İçi Deterministik Ajan)
 *
 * Bu modül herhangi bir sunucu veya API çağrısı olmadan doğrudan tarayıcıda çalışır:
 * 1) Dil tespiti yapar (JS, TS, Python, SQL, C/C++, Java, Go, PHP, JSON, HTML).
 * 2) Parantez / süslü parantez / köşeli parantez eşleşme ve satır numaralı sözdizimi kontrolü yapar.
 * 3) JavaScript / JSON için gerçek sözdizimi ayrıştırma (parser) hatasını yakalar.
 * 4) Güvenlik, mantık hatası, performans ve hata yönetimi kurallarını satır satır tarar.
 * 5) Kod karmaşıklığı ve iç içe geçme (nesting) metriklerini hesaplar.
 */

import type { CodeIssue, CodeMetrics } from '../types';

export interface StaticAnalysisResult {
  metrics: CodeMetrics;
  issues: CodeIssue[];
  durationMs: number;
}

/** Kodun dilini anahtar kelimeler ve sözdizimi işaretlerine göre tahmin eder. */
export function detectLanguage(code: string, hint: string = 'auto'): string {
  if (hint && hint !== 'auto') return hint;
  const trimmed = code.trim();
  if (!trimmed) return 'unknown';

  if (
    (trimmed.startsWith('{') && trimmed.endsWith('}')) ||
    (trimmed.startsWith('[') && trimmed.endsWith(']'))
  ) {
    try {
      JSON.parse(trimmed);
      return 'JSON';
    } catch {
      if (/"[^"]+"\s*:/.test(trimmed) && !/\bfunction\b|\bconst\b|\blet\b/.test(trimmed)) {
        return 'JSON';
      }
    }
  }

  if (/\bSELECT\b[\s\S]+\bFROM\b/i.test(code) || /\bINSERT\s+INTO\b/i.test(code) || /\bCREATE\s+TABLE\b/i.test(code)) {
    if (!/\b(const|let|var|def|function)\b/.test(code)) return 'SQL';
  }
  if (/<\?php\b/i.test(code)) return 'PHP';
  if (/\bdef\s+\w+\s*\([^)]*\)\s*:|\bimport\s+\w+\b[\s\S]*\bprint\s*\(/.test(code) && !/;\s*$/m.test(code)) {
    return 'Python';
  }
  if (/\bpackage\s+main\b|\bfunc\s+\w+\s*\(/.test(code) && /\bfmt\./.test(code)) return 'Go';
  if (/\bfn\s+\w+\s*\(|\blet\s+mut\s+\w+/.test(code)) return 'Rust';
  if (/\bpublic\s+class\s+\w+|\bSystem\.out\.println/.test(code)) return 'Java';
  if (/#include\s*<[\w.]+>|\bint\s+main\s*\(/.test(code)) return 'C/C++';
  if (/\binterface\s+\w+\s*\{|:\s*(string|number|boolean|any|unknown)\b/.test(code)) {
    return 'TypeScript';
  }
  if (/\b(const|let|var|function|async|await|export|import)\b|=>/.test(code)) {
    return 'JavaScript';
  }
  if (/<\/?(html|div|script|body|section|button)\b/i.test(code)) return 'HTML';

  return 'JavaScript';
}

/**
 * Tek satırda parantez/dizge eşleşmesini kontrol etmek için yorum ve string içeriklerini
 * güvenli biçimde maskeleyerek gerçek sözdizimi karakterlerini bırakır.
 */
function stripStringsAndComments(code: string): string {
  let result = '';
  let i = 0;
  let mode: 'code' | 'single' | 'double' | 'template' | 'lineComment' | 'blockComment' = 'code';

  while (i < code.length) {
    const ch = code[i];
    const next = code[i + 1];

    if (mode === 'code') {
      if (ch === '/' && next === '/') {
        mode = 'lineComment';
        result += '  ';
        i += 2;
        continue;
      }
      if (ch === '/' && next === '*') {
        mode = 'blockComment';
        result += '  ';
        i += 2;
        continue;
      }
      if (ch === "'") {
        mode = 'single';
        result += ' ';
        i += 1;
        continue;
      }
      if (ch === '"') {
        mode = 'double';
        result += ' ';
        i += 1;
        continue;
      }
      if (ch === '`') {
        mode = 'template';
        result += ' ';
        i += 1;
        continue;
      }
      result += ch;
      i += 1;
    } else if (mode === 'lineComment') {
      if (ch === '\n') {
        mode = 'code';
        result += '\n';
      } else {
        result += ' ';
      }
      i += 1;
    } else if (mode === 'blockComment') {
      if (ch === '*' && next === '/') {
        mode = 'code';
        result += '  ';
        i += 2;
      } else {
        result += ch === '\n' ? '\n' : ' ';
        i += 1;
      }
    } else {
      const quote = mode === 'single' ? "'" : mode === 'double' ? '"' : '`';
      if (ch === '\\' && i + 1 < code.length) {
        result += next === '\n' ? ' \n' : '  ';
        i += 2;
      } else if (ch === quote) {
        mode = 'code';
        result += ' ';
        i += 1;
      } else {
        result += ch === '\n' ? '\n' : ' ';
        i += 1;
      }
    }
  }

  return result;
}

/**
 * Parantez/ayraç dengesini ve maksimum iç içe geçme derinliğini kontrol eder.
 */
function checkBracketsAndNesting(
  stripped: string,
  issues: CodeIssue[]
): { maxDepth: number; bracketError: boolean } {
  const stack: Array<{ char: string; line: number }> = [];
  const pairs: Record<string, string> = { ')': '(', '}': '{', ']': '[' };
  const openChars = new Set(['(', '{', '[']);
  let line = 1;
  let maxDepth = 0;
  let currentBraceDepth = 0;
  let bracketError = false;

  for (let i = 0; i < stripped.length; i++) {
    const ch = stripped[i];
    if (ch === '\n') {
      line += 1;
      continue;
    }
    if (openChars.has(ch)) {
      stack.push({ char: ch, line });
      if (ch === '{') {
        currentBraceDepth += 1;
        if (currentBraceDepth > maxDepth) maxDepth = currentBraceDepth;
      }
    } else if (ch in pairs) {
      if (ch === '}') currentBraceDepth = Math.max(0, currentBraceDepth - 1);
      const top = stack.pop();
      if (!top || top.char !== pairs[ch]) {
        bracketError = true;
        issues.push({
          id: `static-bracket-${line}-${i}`,
          source: 'static',
          title: `Eşleşmeyen '${ch}' ayracı`,
          severity: 'critical',
          category: 'syntax',
          line,
          explanation: top
            ? `${top.line}. satırda açılan '${top.char}' yerine '${ch}' ile kapatılmış.`
            : `Bu satırdaki '${ch}' karakterini açan bir parantez bulunamadı.`,
          impact: 'Kod ayrıştırılamaz ve çalışma zamanına geçmeden çöker.',
          fixSuggestion: `Parantez ve süslü parantez eşleşmesini ${top ? `${top.line}. ve ${line}.` : `${line}.`} satırda düzeltin.`,
        });
        break;
      }
    }
  }

  if (!bracketError && stack.length > 0) {
    const unclosed = stack[stack.length - 1];
    bracketError = true;
    issues.push({
      id: `static-unclosed-${unclosed.line}`,
      source: 'static',
      title: `Kapatılmamış '${unclosed.char}' ayracı`,
      severity: 'critical',
      category: 'syntax',
      line: unclosed.line,
      explanation: `${unclosed.line}. satırda açılan '${unclosed.char}' dosya sonuna kadar kapatılmadı.`,
      impact: 'Sözdizimi hatası oluşur ve kod çalışmaz.',
      fixSuggestion: `İlgili blok veya ifadenin sonunda '${unclosed.char === '(' ? ')' : unclosed.char === '{' ? '}' : ']'}' ekleyin.`,
    });
  }

  return { maxDepth, bracketError };
}

/**
 * Satır bazlı statik güvenlik, mantık ve kalite kuralları.
 */
interface StaticRule {
  id: string;
  pattern: RegExp;
  languages?: string[];
  title: string;
  severity: CodeIssue['severity'];
  category: CodeIssue['category'];
  explanation: string;
  impact: string;
  fixSuggestion: string;
}

const STATIC_RULES: StaticRule[] = [
  {
    id: 'sql-concat',
    pattern: /(SELECT|INSERT|UPDATE|DELETE)[^;\n]*(\+\s*\w+|\$\{[^}]+\}|f["'])/i,
    title: 'Olası SQL enjeksiyonu',
    severity: 'critical',
    category: 'security',
    explanation: 'SQL sorgusu kullanıcıdan gelebilecek değişkenlerle metin birleştirerek oluşturuluyor.',
    impact: 'Saldırgan sorgu yapısını değiştirip tüm veritabanını okuyabilir veya silebilir.',
    fixSuggestion: 'Parametreli sorgu (prepared statement / placeholder `?` veya `$1`) kullanın.',
  },
  {
    id: 'xss-innerhtml',
    pattern: /\b(innerHTML|outerHTML|document\.write)\s*[=(]|dangerouslySetInnerHTML/,
    title: 'Doğrudan HTML enjeksiyon riski (XSS)',
    severity: 'critical',
    category: 'security',
    explanation: 'Doğrulanmamış verinin doğrudan DOM HTML yapısına yazılması zararlı betik çalıştırılmasına yol açabilir.',
    impact: 'Oturum bilgileri çalınabilir veya kullanıcı arayüzü manipüle edilebilir.',
    fixSuggestion: 'Güvenli metin bağlama (`textContent`, React JSX) kullanın veya HTML çıktısını temizleyin.',
  },
  {
    id: 'eval-usage',
    pattern: /\b(eval|exec)\s*\(|new\s+Function\s*\(/,
    title: 'Güvensiz dinamik kod çalıştırma',
    severity: 'critical',
    category: 'security',
    explanation: '`eval()`, `exec()` veya `new Function()` ile dinamik kod yürütülüyor.',
    impact: 'Girdi denetimi zayıfsa uzaktan kod çalıştırma açığı doğurur.',
    fixSuggestion: 'Dinamik çalıştırma yerine açık bir veri ayrıştırıcı (`JSON.parse`) veya eşleme tablosu (switch/Map) kullanın.',
  },
  {
    id: 'hardcoded-secret',
    pattern: /(api[_-]?key|secret|password|token|private[_-]?key)\s*[:=]\s*["'][A-Za-z0-9_\-./+=]{8,}["']/i,
    title: 'Kod içine sabitlenmiş gizli bilgi',
    severity: 'high',
    category: 'security',
    explanation: 'Parola, token veya API anahtarı doğrudan kaynak kodda düz metin olarak yer alıyor.',
    impact: 'Depo paylaşıldığında veya sızdığında yetkisiz erişim sağlanabilir.',
    fixSuggestion: 'Değeri ortam değişkenine (`process.env` / `.env`) taşıyın ve sızmış anahtarı yenileyin.',
  },
  {
    id: 'assignment-in-condition',
    pattern: /\bif\s*\(\s*[a-zA-Z_$][\w$]*\s*=\s*[^=]/,
    title: 'Koşul içinde karşılaştırma yerine atama',
    severity: 'high',
    category: 'logic',
    explanation: '`if (x = y)` ifadesi eşitlik kontrolü değil, atama yapar.',
    impact: 'Koşul neredeyse her zaman yanlış değerlendirilir ve değişken beklenmedik şekilde ezilir.',
    fixSuggestion: 'Eşitlik kontrolü için `===` (veya Python/diğer dillerde `==`) kullanın.',
  },
  {
    id: 'loose-equality',
    languages: ['JavaScript', 'TypeScript'],
    pattern: /[^=!]==[^=]|!=[^=]/,
    title: 'Tip dönüşümlü gevşek eşitlik (`==` / `!=`)',
    severity: 'medium',
    category: 'bug',
    explanation: 'JavaScript gevşek eşitlikte `"0" == 0`, `"" == false` gibi şaşırtıcı dönüşümler yapar.',
    impact: 'Beklenmedik mantık hataları ve doğrulama atlatmaları oluşabilir.',
    fixSuggestion: 'Kesin karşılaştırma için `===` ve `!==` kullanın.',
  },
  {
    id: 'empty-catch',
    pattern: /catch\s*(\([^)]*\))?\s*\{\s*\}/,
    title: 'Boş catch bloğu (hata yutma)',
    severity: 'medium',
    category: 'maintainability',
    explanation: 'Yakalanan hata hiç kaydedilmiyor veya kullanıcıya/çağırana iletilmiyor.',
    impact: 'Sistem sessizce bozulur; hata ayıklama imkansız hale gelir.',
    fixSuggestion: 'Hatayı uygun şekilde loglayın veya anlamlı bir hata mesajıyla yeniden fırlatın.',
  },
  {
    id: 'off-by-one-loop',
    pattern: /for\s*\([^;]*;\s*\w+\s*<=\s*[\w.]+\.length\b/,
    languages: ['JavaScript', 'TypeScript', 'Java', 'C/C++'],
    title: 'Olası sınır taşması (off-by-one) döngüsü',
    severity: 'high',
    category: 'logic',
    explanation: 'Dizi indeksleri 0’dan `length - 1`’e kadar gider; `<= .length` son turda dizi dışına taşar.',
    impact: 'Son adımda `undefined` döner veya IndexOutOfBounds hatası oluşur.',
    fixSuggestion: 'Koşulu `< array.length` olarak değiştirin.',
  },
  {
    id: 'infinite-while-true',
    pattern: /\bwhile\s*\(\s*(true|1)\s*\)/,
    title: 'Koşulsuz sonsuz döngü riski',
    severity: 'medium',
    category: 'performance',
    explanation: '`while (true)` döngüsünün her yolunda garantili bir `break` veya `return` bulunmalıdır.',
    impact: 'Çıkış koşulu sağlanmazsa işlemci %100’e çıkar ve uygulama kilitlenir.',
    fixSuggestion: 'Açık bir bitiş koşulu veya maksimum deneme sınırı ekleyin.',
  },
  {
    id: 'var-declaration',
    languages: ['JavaScript', 'TypeScript'],
    pattern: /^\s*var\s+\w+/,
    title: 'Eski `var` değişken tanımı',
    severity: 'low',
    category: 'maintainability',
    explanation: '`var` blok kapsamlı değildir (function-scoped) ve hoisting nedeniyle kafa karıştırır.',
    impact: 'Döngü ve asenkron kapanımlarda (closure) beklenmeyen değerler okunabilir.',
    fixSuggestion: 'Değişmeyen değerler için `const`, değişenler için `let` kullanın.',
  },
  {
    id: 'py-bare-except',
    languages: ['Python'],
    pattern: /^\s*except\s*:/,
    title: 'Genel (çıplak) `except:` bloğu',
    severity: 'medium',
    category: 'bug',
    explanation: 'Çıplak `except:` KeyboardInterrupt ve SystemExit dahil tüm sistem hatalarını yakalar.',
    impact: 'Programın durdurulmasını zorlaştırır ve gerçek hataları gizler.',
    fixSuggestion: 'Özgül istisna tipi belirtin (ör. `except ValueError as err:`).',
  },
  {
    id: 'py-mutable-default',
    languages: ['Python'],
    pattern: /def\s+\w+\s*\([^)]*=\s*(\[\s*\]|\{\s*\})/,
    title: 'Python değişken (mutable) varsayılan argüman',
    severity: 'high',
    category: 'bug',
    explanation: 'Varsayılan `[]` veya `{}` nesnesi fonksiyon çağrıları arasında ortak paylaşılır.',
    impact: 'Önceki çağrılarda eklenen veriler sonraki çağrılara sızar.',
    fixSuggestion: 'Varsayılanı `None` yapın ve fonksiyon içinde yeni liste/sözlük oluşturun.',
  },
  {
    id: 'division-check',
    pattern: /\/\s*0(?!\.)\b/,
    title: 'Doğrudan sıfıra bölme',
    severity: 'high',
    category: 'bug',
    explanation: 'Sayısal ifade doğrudan `0` değerine bölünüyor.',
    impact: 'JavaScript’te `Infinity`/`NaN`, diğer dillerde çalışma zamanı çökmesi üretir.',
    fixSuggestion: 'Bölme işleminden önce bölenin sıfır olmadığını doğrulayın.',
  },
  {
    id: 'async-await-missing-return-check',
    languages: ['JavaScript', 'TypeScript'],
    pattern: /JSON\.parse\s*\(/,
    title: 'Kontrolsüz JSON.parse kullanımı',
    severity: 'low',
    category: 'bug',
    explanation: 'Bozuk JSON girdisinde `JSON.parse()` yakalanmayan bir `SyntaxError` fırlatır.',
    impact: 'Dışarıdan gelen bozuk veri uygulamayı durdurabilir.',
    fixSuggestion: 'Çağrıyı `try { ... } catch` bloğu içinde güvenli biçimde sarın.',
  },
];

/**
 * Verilen kodu deterministik statik analiz ajanıyla tarar.
 */
export function runStaticAnalysis(code: string, languageHint: string = 'auto'): StaticAnalysisResult {
  const start = performance.now();
  const issues: CodeIssue[] = [];
  const detectedLanguage = detectLanguage(code, languageHint);
  const lines = code.split('\n');
  const nonEmptyLines = lines.filter((l) => l.trim().length > 0).length;
  const commentLines = lines.filter((l) => /^\s*(\/\/|#|\/\*|\*|--)/.test(l)).length;

  const stripped = stripStringsAndComments(code);

  // 1) Parantez / süslü parantez eşleşme ve iç içe geçme analizi
  const { maxDepth, bracketError } = checkBracketsAndNesting(stripped, issues);
  let hasSyntaxError = bracketError;

  // 2) JavaScript / JSON için gerçek parser doğrulaması
  if (detectedLanguage === 'JSON' && code.trim()) {
    try {
      JSON.parse(code);
    } catch (err) {
      hasSyntaxError = true;
      const msg = err instanceof Error ? err.message : String(err);
      issues.push({
        id: 'static-json-parse',
        source: 'static',
        title: 'Geçersiz JSON sözdizimi',
        severity: 'critical',
        category: 'syntax',
        line: 1,
        explanation: `JSON ayrıştırma hatası: ${msg}`,
        impact: 'Veri hiçbir uygulama tarafından okunamaz.',
        fixSuggestion: 'Son elemandaki fazla virgülleri, eksik tırnakları veya kapanmamış ayraçları düzeltin.',
      });
    }
  } else if (detectedLanguage === 'JavaScript' && code.trim() && !bracketError) {
    try {
      // AsyncFunction kullanmak üst düzey await içeren modern JS örneklerini de doğru ayrıştırır.
      const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
      // eslint-disable-next-line @typescript-eslint/no-unsafe-call
      new AsyncFunction(code);
    } catch (err) {
      hasSyntaxError = true;
      const msg = err instanceof Error ? err.message : String(err);
      const lineMatch = msg.match(/line\s+(\d+)/i);
      issues.push({
        id: 'static-js-syntax',
        source: 'static',
        title: 'JavaScript sözdizimi hatası',
        severity: 'critical',
        category: 'syntax',
        line: lineMatch ? Number(lineMatch[1]) : 1,
        explanation: `JavaScript ayrıştırıcı kodu kabul etmedi: ${msg}`,
        impact: 'Dosya yüklenirken çalışma zamanı başlamadan hata verir.',
        fixSuggestion: 'Hatalı satırdaki noktalama, operatör veya anahtar kelime kullanımını düzeltin.',
      });
    }
  }

  // 3) Satır bazlı kural taraması
  const seenKeys = new Set<string>();
  lines.forEach((lineText, idx) => {
    const trimmed = lineText.trim();
    if (!trimmed || /^\s*(\/\/|#|\/\*|\*|--)/.test(lineText)) return;
    const lineNo = idx + 1;

    for (const rule of STATIC_RULES) {
      if (rule.languages && !rule.languages.includes(detectedLanguage)) continue;
      if (rule.pattern.test(lineText)) {
        // JSON.parse zaten try bloğu içindeyse gereksiz uyarı verme
        if (rule.id === 'async-await-missing-return-check') {
          const prevContext = lines.slice(Math.max(0, idx - 5), idx + 1).join('\n');
          if (/\btry\s*\{/.test(prevContext)) continue;
        }
        const key = `${rule.id}:${lineNo}`;
        if (seenKeys.has(key)) continue;
        seenKeys.add(key);

        issues.push({
          id: `static-${rule.id}-${lineNo}`,
          source: 'static',
          title: rule.title,
          severity: rule.severity,
          category: rule.category,
          line: lineNo,
          explanation: rule.explanation,
          impact: rule.impact,
          fixSuggestion: rule.fixSuggestion,
        });
      }
    }
  });

  // 4) Çok satırlı boş catch taraması
  const emptyCatchRegex = /catch\s*(?:\([^)]*\))?\s*\{\s*\n\s*\}/g;
  let match: RegExpExecArray | null;
  while ((match = emptyCatchRegex.exec(code)) !== null) {
    const lineNo = code.slice(0, match.index).split('\n').length;
    const key = `empty-catch:${lineNo}`;
    if (!seenKeys.has(key)) {
      seenKeys.add(key);
      issues.push({
        id: `static-multiline-catch-${lineNo}`,
        source: 'static',
        title: 'Boş catch bloğu (hata yutma)',
        severity: 'medium',
        category: 'maintainability',
        line: lineNo,
        explanation: 'Yakalanan istisna hiçbir işlem yapılmadan yutuluyor.',
        impact: 'Hata kaynakları gizlenir ve beklenmeyen durumlar fark edilmez.',
        fixSuggestion: 'Hatayı loglayın veya uygun biçimde yukarı fırlatın.',
      });
    }
  }

  // 5) Yapısal metrikler
  const estimatedFunctions = (
    stripped.match(/\b(function\b|def\s+\w+|fn\s+\w+|func\s+\w+)|=>/g) ?? []
  ).length;
  const estimatedBranches = (
    stripped.match(/\b(if|else\s+if|elif|for|while|switch|case|catch)\b|\?/g) ?? []
  ).length;

  if (maxDepth >= 5) {
    issues.push({
      id: 'static-deep-nesting',
      source: 'static',
      title: `Aşırı iç içe blok derinliği (${maxDepth} seviye)`,
      severity: 'low',
      category: 'maintainability',
      line: 1,
      explanation: 'Kod içinde çok derin iç içe bloklar bulunuyor.',
      impact: 'Okunabilirlik düşer ve mantık hatası yapma ihtimali yükselir.',
      fixSuggestion: 'Erken dönüş (guard clause) kullanın veya alt blokları yardımcı fonksiyonlara bölün.',
    });
  }

  return {
    metrics: {
      totalLines: lines.length,
      nonEmptyLines,
      commentLines,
      estimatedFunctions,
      estimatedBranches,
      maxNestingDepth: maxDepth,
      detectedLanguage,
      hasSyntaxError,
    },
    issues,
    durationMs: Math.max(1, Math.round((performance.now() - start) * 100) / 100),
  };
}
