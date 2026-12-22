/**
 * Yerel A3 — Deterministik Minimal Kod Düzeltme Ajanı (API Gerekmez)
 *
 * A1 AST/tip/SQL bulguları ve A2 kök nedenleriyle en küçük, güvenli ve
 * orijinal amacı koruyan yamaları uygular.
 *
 * Yeniden deneme (attempt > 1) sırasında A6 Denetçisinin veya A5 testlerinin
 * reddettiği dönüşümlere karşı konservatif geri alma (rollback) stratejisi uygular.
 */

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

function fixJsTsCode(
  code: string,
  a1Output: A1Output,
  a2Output: A2Output,
  feedback: string[]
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
  for (const f of a1Output.findings) {
    if (skipSet.has(f.ruleId)) continue;
    const idx = f.line - 1;
    if (idx < 0 || idx >= trackedLines.length) continue;
    const orig = trackedLines[idx];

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
      default:
        break;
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
    const res = fixJsTsCode(code, a1Output, a2Output, attempt > 1 ? feedback : []);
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
