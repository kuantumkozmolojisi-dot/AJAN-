/**
 * Yerel A3 — Deterministik Minimal Kod Düzeltme Ajanı (API Gerekmez)
 *
 * A1 AST/tip/SQL bulguları ve A2 kök nedenleriyle en küçük, güvenli ve
 * orijinal amacı koruyan yamaları uygular.
 *
 * Yeniden deneme (attempt > 1) sırasında A6 Denetçisinin veya A5 testlerinin
 * reddettiği dönüşümlere karşı konservatif geri alma (rollback) stratejisi uygular.
 */

import * as acorn from 'acorn';
import type { A1Output, A2Output, A3Output } from '../shared/contracts.ts';

interface PatchChange {
  findingId: string;
  description: string;
  lineRange: string;
  rationale: string;
}

function findingIdFor(a2: A2Output, staticId: string): string {
  const match = a2.findings.find((f) => f.sourceStaticIds.includes(staticId));
  return match?.id ?? staticId;
}

function toEnvKey(varName: string): string {
  return varName
    .replace(/([a-z0-9])([A-Z])/g, '$1_$2')
    .replace(/[^a-zA-Z0-9_]/g, '_')
    .toUpperCase();
}

function findMatchingQuoteOrVar(raw: string): string {
  const trimmed = raw.trim();
  return trimmed || 'userValue';
}

function shouldSkipRuleOnRetry(ruleId: string, feedback: string[]): boolean {
  if (feedback.length === 0) return false;
  const joined = feedback.join(' ').toLowerCase();
  if (ruleId === 'legacy-var' && /var|let|const|redeclare|temporal|tdz/i.test(joined)) return true;
  if (ruleId === 'unguarded-json-parse' && /json\.parse|syntax/i.test(joined)) return true;
  return false;
}

function fixSqlConcatLine(line: string): { updated: string; changed: boolean } {
  const indentMatch = line.match(/^(\s*)/);
  const indent = indentMatch ? indentMatch[1] : '';
  const varNameMatch = line.match(/^\s*(?:const|let|var)\s+([a-zA-Z_$][\w$]*)\s*=\s*(.+?)\s*;?\s*$/);
  if (!varNameMatch) return { updated: line, changed: false };

  const varName = varNameMatch[1];
  const rhs = varNameMatch[2];
  if (!/\+/.test(rhs) || !/(SELECT|INSERT|UPDATE|DELETE)/i.test(rhs)) {
    return { updated: line, changed: false };
  }

  const tokens: Array<{ type: 'str' | 'expr'; val: string }> = [];
  let i = 0;
  while (i < rhs.length) {
    while (i < rhs.length && (rhs[i] === ' ' || rhs[i] === '+')) i++;
    if (i >= rhs.length) break;
    if (rhs[i] === '"' || rhs[i] === "'") {
      const q = rhs[i++];
      let s = '';
      while (i < rhs.length && rhs[i] !== q) {
        if (rhs[i] === '\\' && i + 1 < rhs.length) {
          s += rhs[i] + rhs[i + 1];
          i += 2;
        } else {
          s += rhs[i++];
        }
      }
      if (i < rhs.length) i++;
      tokens.push({ type: 'str', val: s });
    } else {
      let expr = '';
      while (i < rhs.length && rhs[i] !== '+') {
        expr += rhs[i++];
      }
      const clean = findMatchingQuoteOrVar(expr);
      if (clean) tokens.push({ type: 'expr', val: clean });
    }
  }

  const params: string[] = [];
  let sql = '';
  for (let t = 0; t < tokens.length; t++) {
    const tok = tokens[t];
    if (tok.type === 'str') {
      sql += tok.val;
    } else {
      params.push(tok.val);
      // Etrafındaki tek tırnakları temizle: `' ` + var + ` '` -> `$1`
      if (sql.endsWith("'")) sql = sql.slice(0, -1);
      sql += `$${params.length}`;
      if (t + 1 < tokens.length && tokens[t + 1].type === 'str' && tokens[t + 1].val.startsWith("'")) {
        tokens[t + 1].val = tokens[t + 1].val.slice(1);
      }
    }
  }

  if (params.length === 0) return { updated: line, changed: false };
  const safeSql = sql.replace(/"/g, '\\"');
  const updated = `${indent}const ${varName} = "${safeSql}";\n${indent}const ${varName}Params = [${params.join(', ')}];`;
  return { updated, changed: true };
}

function isValidJsSyntax(code: string): boolean {
  try {
    acorn.parse(code, { ecmaVersion: 'latest', sourceType: 'module' });
    return true;
  } catch {
    try {
      acorn.parse(code, { ecmaVersion: 'latest', sourceType: 'script' });
      return true;
    } catch {
      return false;
    }
  }
}

function fixSqlTemplateLine(line: string): { updated: string; varName: string; changed: boolean } {
  const indent = line.match(/^(\s*)/)?.[1] ?? '';
  const m = line.match(/^\s*(?:const|let|var)\s+([a-zA-Z_$][\w$]*)\s*=\s*`([\s\S]+)`\s*;?\s*$/);
  if (!m) return { updated: line, varName: '', changed: false };
  const varName = m[1];
  const tpl = m[2];
  if (!/\$\{[^}]+\}/.test(tpl) || !/(SELECT|INSERT|UPDATE|DELETE)/i.test(tpl)) {
    return { updated: line, varName, changed: false };
  }

  const params: string[] = [];
  let sql = tpl.replace(/'?\$\{([^}]+)\}'?/g, (_full, expr: string) => {
    params.push(expr.trim());
    return `$${params.length}`;
  });
  sql = sql.replace(/"/g, '\\"');
  if (params.length === 0) return { updated: line, varName, changed: false };

  const updated = `${indent}const ${varName} = "${sql}";\n${indent}const ${varName}Params = [${params.join(', ')}];`;
  return { updated, varName, changed: true };
}

function fixJsTsCode(
  code: string,
  a1Output: A1Output,
  a2Output: A2Output,
  feedback: string[],
  lang: string
): { fixedCode: string; changes: PatchChange[] } {
  const lines = code.split('\n');
  const changes: PatchChange[] = [];
  const findingsByRule = new Map<string, typeof a1Output.findings>();

  for (const f of a1Output.findings) {
    const arr = findingsByRule.get(f.ruleId) ?? [];
    arr.push(f);
    findingsByRule.set(f.ruleId, arr);
  }

  const trackedLines = lines.slice();
  const skipSet = new Set<string>();
  for (const f of a1Output.findings) {
    if (shouldSkipRuleOnRetry(f.ruleId, feedback)) {
      skipSet.add(f.ruleId);
    }
  }

  const record = (lineIdx: number, staticId: string, description: string, rationale: string) => {
    changes.push({
      findingId: findingIdFor(a2Output, staticId),
      description,
      lineRange: String(lineIdx + 1),
      rationale,
    });
  };

  // Satır içi doğrudan güvenli AST yamaları
  let needCryptoImport = false;
  for (const f of a1Output.findings) {
    if (skipSet.has(f.ruleId)) continue;
    const idx = f.line - 1;
    if (idx < 0 || idx >= trackedLines.length) continue;
    const orig = trackedLines[idx];
    const snapshotLines = trackedLines.slice();
    const prevChangesLen = changes.length;

    switch (f.ruleId) {
      case 'off-by-one-length': {
        const next = orig.replace(/<=\s*([a-zA-Z0-9_$.[\]]+\.length)\b/, '< $1');
        if (next !== orig) {
          trackedLines[idx] = next;
          record(idx, f.id, 'Döngü koşulu `<= .length` yerine `< .length` yapıldı.', 'Dizi sınırının 1 adım aşılmasını (undefined / NaN) engeller.');
        }
        break;
      }
      case 'assignment-in-condition': {
        const next = orig.replace(
          /\b(if|while)\s*\(\s*([^=!<>()]+?)\s*=\s*(?!=)([^)]+)\)/,
          '$1 ($2 === $3)'
        );
        if (next !== orig) {
          trackedLines[idx] = next;
          record(idx, f.id, 'Koşul içindeki atama (`=`) katı karşılaştırmaya (`===`) çevrildi.', 'Değişkenin sessizce ezilmesini ve her zaman true çalışmasını önler.');
        }
        break;
      }
      case 'loose-equality': {
        if (/[!=]=\s*null\b/.test(orig)) break;
        const next = orig
          .replace(/(?<![=!])==(?!=)/g, '===')
          .replace(/(?<![=!])!=(?!=)/g, '!==');
        if (next !== orig) {
          trackedLines[idx] = next;
          record(idx, f.id, 'Gevşek eşitlik (`==`/`!=`) katı eşitliğe (`===`/`!==`) yükseltildi.', 'Örtük tip dönüşümü (coercion) hatalarını önler.');
        }
        break;
      }
      case 'nan-equality-check': {
        const next = orig
          .replace(/([a-zA-Z_$][\w$.[\]]*)\s*={2,3}\s*NaN\b/g, 'Number.isNaN($1)')
          .replace(/NaN\s*={2,3}\s*([a-zA-Z_$][\w$.[\]]*)/g, 'Number.isNaN($1)')
          .replace(/([a-zA-Z_$][\w$.[\]]*)\s*!={1,2}\s*NaN\b/g, '!Number.isNaN($1)');
        if (next !== orig) {
          trackedLines[idx] = next;
          record(idx, f.id, '`NaN` karşılaştırması `Number.isNaN(...)` ile değiştirildi.', '`NaN === NaN` her zaman false döndüğü için doğru kontrol eklendi.');
        }
        break;
      }
      case 'debugger-statement': {
        if (/^\s*debugger\s*;?\s*$/.test(orig)) {
          trackedLines[idx] = '';
          record(idx, f.id, '`debugger;` ifadesi kaldırıldı.', 'Üretim kodunda yürütmenin durmasını önler.');
        }
        break;
      }
      case 'empty-catch': {
        const indent = orig.match(/^(\s*)/)?.[1] ?? '';
        const errVar = orig.match(/catch\s*\(\s*([a-zA-Z_$][\w$]*)\s*\)/)?.[1] ?? 'err';
        if (/catch\s*\([^)]*\)\s*\{\s*\}/.test(orig)) {
          trackedLines[idx] = orig.replace(
            /catch\s*\(([^)]*)\)\s*\{\s*\}/,
            `catch ($1) { console.error("İşlem hatası:", ${errVar}); }`
          );
          record(idx, f.id, 'Boş `catch` bloğuna hata kaydı eklendi.', 'Hataların sessizce yutulmasını önler.');
        } else if (/catch\s*\{\s*\}/.test(orig)) {
          trackedLines[idx] = orig.replace(
            /catch\s*\{\s*\}/,
            'catch (err) { console.error("İşlem hatası:", err); }'
          );
          record(idx, f.id, 'Boş `catch` bloğuna hata kaydı eklendi.', 'Hataların sessizce yutulmasını önler.');
        } else if (idx + 1 < trackedLines.length && /^\s*\}\s*$/.test(trackedLines[idx + 1])) {
          trackedLines[idx + 1] = `${indent}  console.error("İşlem hatası:", ${errVar});\n${trackedLines[idx + 1]}`;
          record(idx, f.id, 'Boş `catch` bloğuna `console.error` kaydı eklendi.', 'Çalışma zamanı hatalarının gizlenmesini önler.');
        }
        break;
      }
      case 'xss-innerhtml': {
        const next = orig
          .replace(/\.innerHTML\s*=\s*/, '.textContent = ')
          .replace(/\.outerHTML\s*=\s*/, '.textContent = ');
        if (next !== orig) {
          const eqIdx = next.indexOf('.textContent =');
          if (eqIdx >= 0) {
            const prefix = next.slice(0, eqIdx + '.textContent ='.length);
            const rhs = next.slice(eqIdx + '.textContent ='.length);
            const cleanedRhs = rhs
              .replace(/"([^"]*)"/g, (_m, inner: string) => `"${inner.replace(/<\/?[a-zA-Z][^>]*>/g, '')}"`)
              .replace(/'([^']*)'/g, (_m, inner: string) => `'${inner.replace(/<\/?[a-zA-Z][^>]*>/g, '')}'`)
              .replace(/`([^`]*)`/g, (_m, inner: string) => `\`${inner.replace(/<\/?[a-zA-Z][^>]*>/g, '')}\``)
              .replace(/\s*\+\s*""(?=\s*;|\s*$)/g, '')
              .replace(/\s*\+\s*''(?=\s*;|\s*$)/g, '');
            trackedLines[idx] = prefix + cleanedRhs;
          } else {
            trackedLines[idx] = next;
          }
          record(idx, f.id, '`innerHTML` yerine güvenli `textContent` kullanıldı.', 'Kullanıcı verisinin HTML/script olarak yürütülmesini (XSS) engeller.');
        }
        break;
      }
      case 'hardcoded-secret': {
        const m = orig.match(/^(\s*(?:const|let|var)\s+([a-zA-Z_$][\w$]*)\s*=\s*)(["'`])[^"'`]+\3(.*)$/);
        if (m) {
          const envKey = toEnvKey(m[2]);
          trackedLines[idx] = `${m[1]}process.env.${envKey} ?? ""${m[4]}`;
          record(idx, f.id, `Sabit gizli değer \`process.env.${envKey}\` ortam değişkenine taşındı.`, 'Kimlik bilgilerinin kaynak koda gömülmesini engeller.');
        }
        break;
      }
      case 'sql-injection-concat': {
        const sqlRes = fixSqlConcatLine(orig);
        if (sqlRes.changed) {
          const varName = orig.match(/(?:const|let|var)\s+([a-zA-Z_$][\w$]*)\s*=/)?.[1] ?? 'query';
          trackedLines[idx] = sqlRes.updated;
          // Bir sonraki birkaç satırda `db.query(varName)` varsa `db.query(varName, varNameParams)` yap
          for (let k = idx + 1; k < Math.min(trackedLines.length, idx + 5); k++) {
            const callRe = new RegExp(`(\\.query\\s*\\(\\s*)${varName}(\\s*\\))`);
            if (callRe.test(trackedLines[k])) {
              trackedLines[k] = trackedLines[k].replace(callRe, `$1${varName}, ${varName}Params$2`);
              break;
            }
          }
          record(idx, f.id, 'SQL string birleştirme parametreli sorguya (`$1, $2`) dönüştürüldü.', 'Kullanıcı girdisinin SQL sözdizimine karışmasını (SQLi) engeller.');
        }
        break;
      }
      case 'sql-injection-template': {
        const tplRes = fixSqlTemplateLine(orig);
        if (tplRes.changed) {
          const varName = tplRes.varName;
          trackedLines[idx] = tplRes.updated;
          for (let k = idx + 1; k < Math.min(trackedLines.length, idx + 5); k++) {
            const callRe = new RegExp(`(\\.query\\s*\\(\\s*)${varName}(\\s*\\))`);
            if (callRe.test(trackedLines[k])) {
              trackedLines[k] = trackedLines[k].replace(callRe, `$1${varName}, ${varName}Params$2`);
              break;
            }
          }
          record(idx, f.id, 'SQL template literal (`${...}`) parametreli sorguya (`$1, $2`) çevrildi.', 'SQL enjeksiyonunu (SQLi) engeller.');
        }
        break;
      }
      case 'missing-await': {
        if (!/\bawait\b/.test(orig) && !/\.then\s*\(/.test(orig)) {
          let next = orig;
          if (/=\s*(?!await\b)([a-zA-Z_$][\w$.]*\s*\()/.test(orig)) {
            next = orig.replace(/=\s*(?!await\b)([a-zA-Z_$][\w$.]*\s*\()/, '= await $1');
          } else if (/^(\s*)(?!await\b|return\b|const\b|let\b|var\b|if\b|while\b|for\b)([a-zA-Z_$][\w$.]*\s*\()/.test(orig)) {
            next = orig.replace(/^(\s*)([a-zA-Z_$][\w$.]*\s*\()/, '$1await $2');
          }
          if (next !== orig) {
            trackedLines[idx] = next;
            record(idx, f.id, 'Asenkron fonksiyon çağrısının önüne `await` eklendi.', 'İşlemin tamamlanmadan sonraki satıra geçmesini ve yakalanmamış Promise hatalarını önler.');
          }
        }
        break;
      }
      case 'legacy-var': {
        const next = orig.replace(/\bvar\s+/, 'let ');
        if (next !== orig) {
          trackedLines[idx] = next;
          record(idx, f.id, '`var` bildirimi blok kapsamlı `let` ile değiştirildi.', 'Hoisting ve blok sızıntısı hatalarını önler.');
        }
        break;
      }
      case 'typeof-typo': {
        const fixes: Record<string, string> = {
          undefiend: 'undefined',
          undefind: 'undefined',
          strng: 'string',
          stirng: 'string',
          numbr: 'number',
          nubmer: 'number',
          bollean: 'boolean',
          booleen: 'boolean',
          obect: 'object',
          ojbect: 'object',
          functon: 'function',
          funtion: 'function',
        };
        let next = orig;
        for (const [wrong, right] of Object.entries(fixes)) {
          next = next.replace(new RegExp(`(["'])${wrong}\\1`, 'i'), `$1${right}$1`);
        }
        if (next !== orig) {
          trackedLines[idx] = next;
          record(idx, f.id, '`typeof` karşılaştırmasındaki yazım hatası düzeltildi.', 'Koşulun her zaman false/true dönmesini önler.');
        }
        break;
      }
      case 'unguarded-json-parse': {
        const m = orig.match(/^(\s*)(const|let|var)\s+([a-zA-Z_$][\w$]*)\s*=\s*(JSON\.parse\([^;]+\))\s*;?\s*$/);
        if (m) {
          trackedLines[idx] = `${m[1]}let ${m[3]} = null;\n${m[1]}try { ${m[3]} = ${m[4]}; } catch { ${m[3]} = null; }`;
          record(idx, f.id, '`JSON.parse()` çağrısı `try/catch` ile korundu.', 'Bozuk JSON girdisinde uygulamanın çökmesini önler.');
        } else {
          const retMatch = orig.match(/^(\s*)return\s+(JSON\.parse\([^;]+\))\s*;?\s*$/);
          if (retMatch) {
            trackedLines[idx] = `${retMatch[1]}try { return ${retMatch[2]}; } catch { return null; }`;
            record(idx, f.id, '`return JSON.parse()` çağrısı `try/catch` ile güvenli hâle getirildi.', 'Bozuk JSON girdisinde istisna fırlatılmasını önler.');
          }
        }
        break;
      }
      case 'TS2322': {
        // 1) `const oran: number = kullanici.indirimOrani;` -> `?? 0`
        if (/undefined/i.test(f.evidence) && /=\s*([^;]+);/.test(orig) && !/\?\?/.test(orig)) {
          const next = orig.replace(/=\s*([^;]+);/, '= $1 ?? 0;');
          if (next !== orig) {
            trackedLines[idx] = next;
            record(idx, f.id, 'Opsiyonel sayısal değere `?? 0` varsayılanı eklendi.', '`undefined` değerinin aritmetik işlemde `NaN` üretmesini engeller.');
          }
        }
        // 2) `return sonuc.toFixed(2);` -> `return Number(sonuc.toFixed(2));`
        if (/string.*number/i.test(f.evidence) && /return\s+([^;]+\.toFixed\([^)]*\))\s*;/.test(orig)) {
          const next = orig.replace(/return\s+([^;]+\.toFixed\([^)]*\))\s*;/, 'return Number($1);');
          if (next !== orig) {
            trackedLines[idx] = next;
            record(idx, f.id, '`.toFixed(...)` dönüşü `Number(...)` ile sayısal tipe çevrildi.', 'Fonksiyonun bildirilen `number` dönüş tipine sadık kalmasını sağlar.');
          }
        }
        break;
      }
      case 'TS18048':
      case 'TS2532': {
        // `x * (1 - oran)` benzeri basit undefined koruması: `const x = obj.prop;` ise ?? 0 ekle
        if (!/\?\?|\?\./.test(orig) && /return\s+[a-zA-Z_$][\w$]*\.toFixed/.test(orig)) {
          trackedLines[idx] = orig.replace(/return\s+([^;]+\.toFixed\([^)]*\))\s*;/, 'return Number($1);');
          record(idx, f.id, 'Sayısal dönüş tipi güvenli hâle getirildi.', 'Tip uyuşmazlığını giderir.');
        }
        break;
      }
      case 'negative-array-index': {
        const next = orig.replace(/([a-zA-Z_$][\w$.]*)\[\s*(-\d+)\s*\]/g, '$1.at($2)');
        if (next !== orig) {
          trackedLines[idx] = next;
          record(idx, f.id, 'Negatif indeks `arr[-n]` güvenli `arr.at(-n)` metoduna çevrildi.', 'JavaScript\'te `arr[-1]` her zaman `undefined` döndürür.');
        }
        break;
      }
      case 'parseint-missing-radix': {
        const next = orig.replace(/\bparseInt\(\s*([^,)]+)\s*\)/g, 'parseInt($1, 10)');
        if (next !== orig) {
          trackedLines[idx] = next;
          record(idx, f.id, '`parseInt(...)` çağrısına onluk taban (`10`) eklendi.', 'Öngörülebilir sayısal ayrıştırma sağlar.');
        }
        break;
      }
      case 'weak-crypto-hash': {
        const next = orig.replace(
          /(createHash\s*\(\s*["'])(md5|sha1)(["']\s*\))/gi,
          '$1sha256$3'
        );
        if (next !== orig) {
          trackedLines[idx] = next;
          record(idx, f.id, 'Zayıf özet algoritması (`md5`/`sha1`) `sha256` ile değiştirildi.', 'Çakışma saldırılarına karşı daha güçlü özet algoritması sağlar.');
        }
        break;
      }
      case 'array-delete-operator': {
        const next = orig.replace(/\bdelete\s+([a-zA-Z_$][\w$.]*)\[([^\]]+)\]/, '$1.splice($2, 1)');
        if (next !== orig) {
          trackedLines[idx] = next;
          record(idx, f.id, '`delete arr[i]` yerine `arr.splice(i, 1)` kullanıldı.', 'Dizide undefined boşluk (sparse hole) kalmasını önler.');
        }
        break;
      }
      case 'array-sort-lexicographic': {
        const next = orig.replace(
          /\.sort\(\s*\)/,
          '.sort((a, b) => (typeof a === "number" && typeof b === "number" ? a - b : String(a).localeCompare(String(b))))'
        );
        if (next !== orig) {
          trackedLines[idx] = next;
          record(idx, f.id, 'Parametresiz `.sort()` tip güvenli karşılaştırıcı ile güncellendi.', 'Sayıların alfabetik sıraya göre yanlış dizilmesini (10 < 2) engeller.');
        }
        break;
      }
      case 'math-random-security': {
        if (/Math\.random\(\)\.toString\([^)]*\)(?:\.(?:slice|substring|substr)\([^)]*\))?/.test(orig)) {
          const next = orig.replace(
            /Math\.random\(\)\.toString\([^)]*\)(?:\.(?:slice|substring|substr)\([^)]*\))?/g,
            'crypto.randomBytes(16).toString("hex")'
          );
          if (next !== orig) {
            trackedLines[idx] = next;
            needCryptoImport = true;
            record(idx, f.id, '`Math.random()` token üretimi kriptografik `crypto.randomBytes(16)` ile değiştirildi.', 'Tahmin edilebilir sözde rastgele sayı üretecinin güvenlik açıklarına yol açmasını önler.');
          }
        }
        break;
      }
      case 'off-by-one-array-index': {
        const next = orig.replace(/([a-zA-Z_$][\w$]*)\[\s*\1\.length\s*\]/g, '$1[$1.length - 1]');
        if (next !== orig) {
          trackedLines[idx] = next;
          record(idx, f.id, '`dizi[dizi.length]` indeksi `dizi[dizi.length - 1]` olarak düzeltildi.', 'Dizi sınırının 1 adım dışından `undefined` okunmasını engeller.');
        }
        break;
      }
      case 'bitwise-in-condition': {
        const next = orig
          .replace(/(\b(?:if|while)\s*\([^()]*?)\s&\s(?![&=])([^()]*?\))/, '$1 && $2')
          .replace(/(\b(?:if|while)\s*\([^()]*?)\s\|\s(?![|=])([^()]*?\))/, '$1 || $2');
        if (next !== orig) {
          trackedLines[idx] = next;
          record(idx, f.id, 'Koşul içindeki bitsel operatör mantıksal operatöre (`&&`/`||`) çevrildi.', 'Kısa devre mantıksal değerlendirmeyi geri kazandırır.');
        }
        break;
      }
      case 'console-log-secret': {
        const next = orig.replace(
          /(\bconsole\.(?:log|info|debug|warn|error)\s*\()(.*)$/gi,
          (_m, prefix: string, rest: string) => {
            const sanitized = rest.replace(
              /(?<![."'`\w$])((?:[a-zA-Z_$][\w$]*\.)*(?:[a-zA-Z_$][\w$]*)?(?:password|passwd|secret|api_?key|private_?key|token)[\w$]*)(?!["'`\w$:])/gi,
              '"[GİZLENDİ]"'
            );
            return `${prefix}${sanitized}`;
          }
        );
        if (next !== orig) {
          trackedLines[idx] = next;
          record(idx, f.id, 'Günlüğe yazılan hassas değişken maskelendi (`[GİZLENDİ]`).', 'Gizli anahtar/parola bilgisinin log çıktısına sızmasını engeller.');
        }
        break;
      }
      case 'open-redirect': {
        const redMatch = orig.match(/^(\s*[a-zA-Z_$][\w$]*\.redirect\s*\(\s*)(req\.(?:query|body|params)\.[a-zA-Z_$][\w$.]*)\s*(\)\s*;?\s*)$/);
        if (redMatch) {
          const targetExpr = redMatch[2];
          trackedLines[idx] = `${redMatch[1]}(typeof ${targetExpr} === "string" && ${targetExpr}.startsWith("/") && !${targetExpr}.startsWith("//") ? ${targetExpr} : "/")${redMatch[3]}`;
          record(idx, f.id, '`res.redirect()` hedefi yalnızca güvenli göreli `/` yollarıyla sınırlandı.', 'Saldırganların harici oltalama sitelerine yönlendirme yapmasını (Open Redirect) engeller.');
        }
        break;
      }
      case 'promise-unhandled-then': {
        if (/\.then\s*\([^;]*\)\s*;?\s*$/.test(orig) && !/\.catch\s*\(/.test(orig)) {
          const next = orig.replace(/\)\s*;?\s*$/, ').catch((err) => console.error(err));');
          if (next !== orig) {
            trackedLines[idx] = next;
            record(idx, f.id, '`.then()` zincirine `.catch()` hata yakalayıcı eklendi.', 'Yakalanmamış Promise reddi (unhandled rejection) riskini önler.');
          }
        }
        break;
      }
      default:
        break;
    }

    // JavaScript dosyalarında her yamadan sonra Acorn sözdizimi doğrulaması yap; bozuksa yamayı geri al
    if (lang === 'JavaScript' && changes.length > prevChangesLen) {
      if (!isValidJsSyntax(trackedLines.join('\n'))) {
        trackedLines.splice(0, trackedLines.length, ...snapshotLines);
        changes.length = prevChangesLen;
      }
    }
  }

  if (needCryptoImport && !trackedLines.some((l) => /['"](?:node:)?crypto['"]/.test(l))) {
    const usesRequire = trackedLines.some((l) => /\brequire\s*\(/.test(l));
    const importLine = usesRequire
      ? 'const crypto = require("node:crypto");'
      : 'import crypto from "node:crypto";';
    const candidate = [importLine, ...trackedLines].join('\n');
    if (lang !== 'JavaScript' || isValidJsSyntax(candidate)) {
      trackedLines.unshift(importLine);
    }
  }

  // Satırlar arası temizlik: SQL değişen satırdan dolayı `db.query(q)` sonrası ekstra boşluk veya çifte satır bırakma
  let fixedCode = trackedLines.join('\n');

  // Boş kalan `debugger;` satırlarını temizle (yalnızca bizim boşalttıklarımız)
  if (findingsByRule.has('debugger-statement')) {
    fixedCode = fixedCode.replace(/\n{3,}/g, '\n\n');
  }

  return { fixedCode, changes };
}

function fixPythonCode(
  code: string,
  a1Output: A1Output,
  a2Output: A2Output
): { fixedCode: string; changes: PatchChange[] } {
  const lines = code.split('\n');
  const changes: PatchChange[] = [];

  const record = (lineIdx: number, staticId: string, description: string, rationale: string) => {
    changes.push({
      findingId: findingIdFor(a2Output, staticId),
      description,
      lineRange: String(lineIdx + 1),
      rationale,
    });
  };

  // Satır ekleme kaynaklı kaymaları önlemek için aşağıdan yukarıya işle
  const sorted = [...a1Output.findings].sort((a, b) => b.line - a.line);

  for (const f of sorted) {
    const idx = f.line - 1;
    if (idx < 0 || idx >= lines.length) continue;
    const orig = lines[idx];
    const indent = orig.match(/^(\s*)/)?.[1] ?? '';

    switch (f.ruleId) {
      case 'py-mutable-default': {
        // def foo(urun, sepet=[]): -> def foo(urun, sepet=None): + if sepet is None: sepet = []
        const listMatch = orig.match(/([a-zA-Z_]\w*)\s*=\s*(\[\]|\{\})/);
        if (listMatch) {
          const argName = listMatch[1];
          const initExpr = listMatch[2];
          lines[idx] = orig.replace(
            new RegExp(`${argName}\\s*=\\s*(?:\\[\\]|\\{\\})`),
            `${argName}=None`
          );
          const bodyIndent = indent + '    ';
          lines.splice(
            idx + 1,
            0,
            `${bodyIndent}if ${argName} is None:`,
            `${bodyIndent}    ${argName} = ${initExpr}`
          );
          record(
            idx,
            f.id,
            `\`${argName}=${initExpr}\` yerine \`${argName}=None\` ve fonksiyon başında yeni nesne oluşturma eklendi.`,
            'Çağrılar arasında paylaşılan durum (state leak) hatasını giderir.'
          );
        }
        break;
      }
      case 'py-bare-except': {
        const next = orig.replace(/except\s*:/, 'except (ValueError, ZeroDivisionError, TypeError) as err:');
        if (next !== orig) {
          lines[idx] = next;
          record(
            idx,
            f.id,
            'Çıplak `except:` yerine spesifik istisna listesi (`ValueError`, `ZeroDivisionError`, `TypeError`) eklendi.',
            'Sistem sinyalleri (KeyboardInterrupt) ve beklenmeyen kod hatalarının gizlenmesini önler.'
          );
        }
        break;
      }
      case 'py-swallow-except': {
        if (idx + 1 < lines.length && /^\s*pass\s*$/.test(lines[idx + 1])) {
          const pIndent = lines[idx + 1].match(/^(\s*)/)?.[1] ?? indent + '    ';
          lines[idx + 1] = `${pIndent}raise`;
          record(
            idx + 1,
            f.id,
            'Hata yutan `pass` ifadesi `raise` ile değiştirildi.',
            'İstisnanın sessizce kaybolmasını önler.'
          );
        }
        break;
      }
      case 'py-range-len-off-by-one': {
        const next = orig.replace(/range\(\s*len\(([^)]+)\)\s*\+\s*1\s*\)/, 'range(len($1))');
        if (next !== orig) {
          lines[idx] = next;
          record(
            idx,
            f.id,
            '`range(len(...) + 1)` yerine `range(len(...))` kullanıldı.',
            'Son yinelemedeki `IndexError` hatasını giderir.'
          );
        }
        break;
      }
      case 'py-is-literal': {
        const next = orig
          .replace(/\bis\s+not\s+(["'\d])/g, '!= $1')
          .replace(/\bis\s+(["'\d])/g, '== $1');
        if (next !== orig) {
          lines[idx] = next;
          record(
            idx,
            f.id,
            'Değer karşılaştırmasında `is` / `is not` yerine `==` / `!=` kullanıldı.',
            'Kimlik yerine değer eşitliğinin güvenilir kontrolünü sağlar.'
          );
        }
        break;
      }
      case 'py-hardcoded-secret': {
        const m = orig.match(/^(\s*)([a-zA-Z_]\w*)\s*=\s*(["'])[^"']+\3\s*$/);
        if (m) {
          const envKey = toEnvKey(m[2]);
          lines[idx] = `${m[1]}${m[2]} = os.environ.get("${envKey}", "")`;
          if (!lines.some((l) => /^\s*import\s+os\b/.test(l))) {
            lines.unshift('import os');
          }
          record(
            idx,
            f.id,
            `Sabit parola/anahtar \`os.environ.get("${envKey}", "")\` ile değiştirildi.`,
            'Gizli verilerin kaynak koda yazılmasını engeller.'
          );
        }
        break;
      }
      case 'py-weak-hash': {
        const next = orig.replace(/\bhashlib\.(md5|sha1)\s*\(/g, 'hashlib.sha256(');
        if (next !== orig) {
          lines[idx] = next;
          record(
            idx,
            f.id,
            '`hashlib.md5`/`sha1` çağrısı `hashlib.sha256` ile değiştirildi.',
            'Çakışma saldırılarına karşı güvenli özet algoritması kullanılmasını sağlar.'
          );
        }
        break;
      }
      case 'py-sql-fstring': {
        const execMatch = orig.match(/^(\s*[a-zA-Z_][\w.]*\.execute\s*\(\s*)f(["'])(.+?)\2(\s*\)\s*)$/);
        if (execMatch) {
          const params: string[] = [];
          const safeSql = execMatch[3].replace(/'?\{([^}]+)\}'?/g, (_m, expr: string) => {
            params.push(expr.trim());
            return '?';
          });
          if (params.length > 0) {
            const paramTuple = params.length === 1 ? `(${params[0]},)` : `(${params.join(', ')})`;
            lines[idx] = `${execMatch[1]}"${safeSql.replace(/"/g, '\\"')}", ${paramTuple}${execMatch[4]}`;
            record(
              idx,
              f.id,
              'SQL f-string sorgusu parametreli `cursor.execute(..., (...))` biçimine çevrildi.',
              'Kullanıcı girdisinin SQL sözdizimine karışmasını (SQL enjeksiyonu) engeller.'
            );
          }
        } else {
          const assignMatch = orig.match(/^(\s*)([a-zA-Z_]\w*)\s*=\s*f(["'])(.+?)\3\s*$/);
          if (assignMatch && /(SELECT|INSERT|UPDATE|DELETE)/i.test(assignMatch[4])) {
            const params: string[] = [];
            const safeSql = assignMatch[4].replace(/'?\{([^}]+)\}'?/g, (_m, expr: string) => {
              params.push(expr.trim());
              return '?';
            });
            if (params.length > 0) {
              const paramTuple = params.length === 1 ? `(${params[0]},)` : `(${params.join(', ')})`;
              lines[idx] = `${assignMatch[1]}${assignMatch[2]} = "${safeSql.replace(/"/g, '\\"')}"\n${assignMatch[1]}${assignMatch[2]}_params = ${paramTuple}`;
              record(
                idx,
                f.id,
                'SQL f-string ataması parametreli sorgu ve parametre demetine ayrıldı.',
                'SQL enjeksiyonu riskini ortadan kaldırır.'
              );
            }
          }
        }
        break;
      }
      case 'py-requests-no-timeout': {
        if (!/\btimeout\s*=/.test(orig) && /\brequests\.(?:get|post|put|delete|patch|head|request)\s*\([^)]*\)/.test(orig)) {
          const next = orig.replace(
            /(\brequests\.(?:get|post|put|delete|patch|head|request)\s*\([^)]*?)(\))/,
            '$1, timeout=10$2'
          );
          if (next !== orig) {
            lines[idx] = next;
            record(
              idx,
              f.id,
              '`requests` çağrısına `timeout=10` eklendi.',
              'Yanıt vermeyen uzak sunucularda işlemin süresiz kilitlenmesini önler.'
            );
          }
        }
        break;
      }
      case 'py-requests-verify-false': {
        const next = orig.replace(/(\bverify\s*=\s*)False\b/, '$1True');
        if (next !== orig) {
          lines[idx] = next;
          record(
            idx,
            f.id,
            '`verify=False` ayarı güvenli `verify=True` olarak güncellendi.',
            'TLS/SSL sertifika doğrulamasını yeniden etkinleştirerek ortadaki adam (MITM) saldırısını önler.'
          );
        }
        break;
      }
      default:
        break;
    }
  }

  return { fixedCode: lines.join('\n'), changes };
}

function fixSqlCode(
  code: string,
  a1Output: A1Output,
  a2Output: A2Output
): { fixedCode: string; changes: PatchChange[] } {
  const lines = code.split('\n');
  const changes: PatchChange[] = [];

  const record = (lineIdx: number, staticId: string, description: string, rationale: string) => {
    changes.push({
      findingId: findingIdFor(a2Output, staticId),
      description,
      lineRange: String(lineIdx + 1),
      rationale,
    });
  };

  for (const f of a1Output.findings) {
    const idx = f.line - 1;
    if (idx < 0 || idx >= lines.length) continue;
    const orig = lines[idx];

    if (f.ruleId === 'sql-null-equality') {
      const next = orig
        .replace(/(!=|<>)\s*NULL\b/gi, 'IS NOT NULL')
        .replace(/=\s*NULL\b/gi, 'IS NULL');
      if (next !== orig) {
        lines[idx] = next;
        record(idx, f.id, '`= NULL` / `!= NULL` ifadeleri `IS NULL` / `IS NOT NULL` yapıldı.', 'SQL üç değerli mantığında NULL eşleşmesinin doğru çalışmasını sağlar.');
      }
    }

    if (f.ruleId === 'sql-groupby-missing-column') {
      const colMatch =
        f.title.match(/`([a-zA-Z0-9_.]+)`\s*$/) ||
        f.evidence.match(/`([a-zA-Z0-9_.]+)`\s+sütunu/) ||
        f.evidence.match(/"([a-zA-Z0-9_.]+)"/);
      const colName = colMatch?.[1];
      const groupIdx = lines.findIndex((l) => /\bGROUP\s+BY\b/i.test(l));
      if (colName && groupIdx >= 0 && !new RegExp(`\\b${colName.replace('.', '\\.')}\\b`, 'i').test(lines[groupIdx])) {
        lines[groupIdx] = lines[groupIdx].replace(/(\bGROUP\s+BY\s+[^;\n]+)/i, `$1, ${colName}`);
        record(groupIdx, f.id, `\`${colName}\` sütunu \`GROUP BY\` listesine eklendi.`, 'ANSI SQL (PostgreSQL / ONLY_FULL_GROUP_BY) uyumluluğunu sağlar.');
      }
    }

    if (f.ruleId === 'sql-orderby-non-grouped') {
      const colMatch =
        f.evidence.match(/ORDER\s+BY\s+([a-zA-Z0-9_.]+)/i) ||
        f.title.match(/`([a-zA-Z0-9_.]+)`\s*$/) ||
        f.evidence.match(/"([a-zA-Z0-9_.]+)"/);
      const colName = colMatch?.[1];
      const orderIdx = lines.findIndex((l) => /\bORDER\s+BY\b/i.test(l));
      if (colName && orderIdx >= 0) {
        const escaped = colName.replace('.', '\\.');
        const next = lines[orderIdx].replace(new RegExp(`\\b${escaped}\\b`, 'i'), `MAX(${colName})`);
        if (next !== lines[orderIdx]) {
          lines[orderIdx] = next;
          record(orderIdx, f.id, `\`ORDER BY ${colName}\` ifadesi \`ORDER BY MAX(${colName})\` yapıldı.`, 'Gruplanmış sonuç kümesinde belirsiz sıralamayı giderir.');
        }
      }
    }
  }

  return { fixedCode: lines.join('\n'), changes };
}

function fixHtmlCode(
  code: string,
  a1Output: A1Output,
  a2Output: A2Output
): { fixedCode: string; changes: PatchChange[] } {
  const lines = code.split('\n');
  const changes: PatchChange[] = [];

  const record = (lineIdx: number, staticId: string, description: string, rationale: string) => {
    changes.push({
      findingId: findingIdFor(a2Output, staticId),
      description,
      lineRange: String(lineIdx + 1),
      rationale,
    });
  };

  for (const f of a1Output.findings) {
    const idx = f.line - 1;
    if (idx < 0 || idx >= lines.length) continue;
    const orig = lines[idx];

    if (f.ruleId === 'html-noopener-missing') {
      const next = orig.replace(
        /(<a\b[^>]*\btarget\s*=\s*["']_blank["'][^>]*)(>)/i,
        '$1 rel="noopener noreferrer"$2'
      );
      if (next !== orig) {
        lines[idx] = next;
        record(idx, f.id, 'Dış bağlantıya `rel="noopener noreferrer"` eklendi.', 'Yeni sekmede açılan sayfanın `window.opener` üzerinden ana sekmeyi yönlendirmesini engeller.');
      }
    } else if (f.ruleId === 'html-insecure-script-src') {
      const next = orig.replace(/(<script\b[^>]*\bsrc\s*=\s*["'])http:\/\//i, '$1https://');
      if (next !== orig) {
        lines[idx] = next;
        record(idx, f.id, 'Harici `<script>` kaynağı `http://` yerine `https://` protokolüne yükseltildi.', 'Şifresiz bağlantı üzerinden betik kurcalanmasını (MITM) engeller.');
      }
    }
  }

  let workingHtml = lines.join('\n');
  // Satır içi <script> blokları içindeki JavaScript hatalarını da Acorn-güvenli fixJsTsCode ile düzelt
  const scriptRe = /(<script\b[^>]*>)([\s\S]*?)(<\/script>)/gi;
  workingHtml = workingHtml.replace(scriptRe, (full, openTag: string, body: string, closeTag: string, offset: number) => {
    if (/type\s*=\s*["']application\/json["']/i.test(openTag) || !body.trim()) return full;
    const lineOffset = workingHtml.slice(0, offset + openTag.length).split('\n').length - 1;
    const bodyLineCount = body.split('\n').length;
    const scopedFindings = a1Output.findings
      .filter((item) => item.analyzer === 'acorn_ast' && item.line > lineOffset && item.line <= lineOffset + bodyLineCount)
      .map((item) => ({ ...item, line: item.line - lineOffset }));
    if (scopedFindings.length === 0) return full;

    const scopedA1: A1Output = {
      ...a1Output,
      findings: scopedFindings,
    };
    const jsFix = fixJsTsCode(body, scopedA1, a2Output, [], 'JavaScript');
    if (jsFix.changes.length === 0 || jsFix.fixedCode === body) return full;

    jsFix.changes.forEach((c) => {
      const mappedLine = Number(c.lineRange) + lineOffset;
      changes.push({
        ...c,
        lineRange: Number.isFinite(mappedLine) ? String(mappedLine) : c.lineRange,
      });
    });
    return `${openTag}${jsFix.fixedCode}${closeTag}`;
  });

  return { fixedCode: workingHtml, changes };
}

export function runLocalA3Fix(params: {
  code: string;
  a1Output: A1Output;
  a2Output: A2Output;
  attempt?: number;
  feedback?: string[];
}): A3Output {
  const { code, a1Output, a2Output, attempt = 1, feedback = [] } = params;
  const lang = a1Output.metrics.detectedLanguage;

  if (a2Output.findings.length === 0) {
    return {
      fixedCode: code,
      minimalStrategySummary: 'Düzeltilecek doğrulanmış bulgu bulunmadığı için orijinal kod korundu.',
      changes: [],
      preservedIntentNotes: 'Kod üzerinde hiçbir değişiklik yapılmadı.',
    };
  }

  // Sözdizimi hatası varsa güvenli otomatik yama yapmadan orijinali koru (tahminle kod bozma!)
  if (a1Output.metrics.hasSyntaxError) {
    return {
      fixedCode: code,
      minimalStrategySummary:
        'Kodda ayrıştırıcı sözdizimi hatası (SyntaxError) tespit edildiği için kör otomatik yama uygulanmadı; önce sözdizimi hatası elle düzeltilmelidir.',
      changes: [],
      preservedIntentNotes: 'Orijinal kod bozulma riskine karşı değiştirilmeden bırakıldı.',
    };
  }

  let fixedCode = code;
  let changes: PatchChange[] = [];

  if (lang === 'JavaScript' || lang === 'TypeScript') {
    const res = fixJsTsCode(code, a1Output, a2Output, attempt > 1 ? feedback : [], lang);
    fixedCode = res.fixedCode;
    changes = res.changes;
  } else if (lang === 'Python') {
    const res = fixPythonCode(code, a1Output, a2Output);
    fixedCode = res.fixedCode;
    changes = res.changes;
  } else if (lang === 'SQL') {
    const res = fixSqlCode(code, a1Output, a2Output);
    fixedCode = res.fixedCode;
    changes = res.changes;
  } else if (lang === 'HTML') {
    const res = fixHtmlCode(code, a1Output, a2Output);
    fixedCode = res.fixedCode;
    changes = res.changes;
  }

  const unchanged = fixedCode === code;
  const strategy = unchanged
    ? `Yerel A3 motoru ${a2Output.findings.length} bulgunun hiçbiri için güvenli deterministik otomatik yama eşleştirmedi (kural dışı veya manuel karar gerektiren bulgular).`
    : attempt > 1
    ? `Denetçi geri bildirimiyle konservatif yeniden düzeltme (${attempt}. deneme): ${changes.length} minimal yama uygulandı.`
    : `Yerel deterministik yama motoru ${changes.length} minimal ve hedefli düzeltme uyguladı.`;

  return {
    fixedCode,
    minimalStrategySummary: strategy,
    changes,
    preservedIntentNotes:
      'Fonksiyon imzaları, veri yapıları ve genel kontrol akışı korunarak yalnızca hatalı satırlara minimal değişiklik yapıldı.',
  };
}
