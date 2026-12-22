/**
 * A1 — Sunucu Tarafı Derin AST, Sözdizimi, Tip ve SQL Analiz Ajanı
 *
 * Sıfır harici API bağımlılığıyla çalışır:
 * - JavaScript / JSX: esbuild JSX dönüşümü + Acorn gerçek AST yürüyüşü (20+ derin kural)
 * - TypeScript / TSX: Gerçek `tsc --noEmit` tip denetimi + esbuild + Acorn AST
 * - Python: Gerçek `python3 -I` `ast.parse()` ve kapsamlı AST kuralları
 * - SQL: Yapısal cümle (SELECT / FROM / WHERE / GROUP BY / ORDER BY) ayrıştırıcısı
 * - JSON: Gerçek `JSON.parse()` doğrulaması
 * - Diğer diller (Java, Go, Rust, C/C++, PHP, HTML): Hedefli güvenlik kuralları + dürüst kapsam notu
 */

import * as acorn from 'acorn';
import * as walk from 'acorn-walk';
import { transform as esbuildTransform } from 'esbuild';
import { execFile } from 'node:child_process';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { promisify } from 'node:util';
import type { A1Output, StaticEvidenceItem } from '../shared/contracts.ts';

const execFileAsync = promisify(execFile);

const VALID_TYPEOF_VALUES = new Set([
  'undefined',
  'object',
  'boolean',
  'number',
  'bigint',
  'string',
  'symbol',
  'function',
]);

function getLineSnippet(lines: string[], lineNo: number): string {
  const idx = Math.max(0, Math.min(lines.length - 1, lineNo - 1));
  return (lines[idx] ?? '').trim().slice(0, 180);
}

export interface FunctionSignature {
  name: string;
  params: string[];
  isAsync: boolean;
  line: number;
}

export function extractFunctionSignatures(code: string, language: string): FunctionSignature[] {
  const out: FunctionSignature[] = [];

  if (language === 'Python') {
    const pyRe = /^\s*(async\s+)?def\s+([a-zA-Z_]\w*)\s*\(([^)]*)\)\s*:/gm;
    let m: RegExpExecArray | null;
    while ((m = pyRe.exec(code)) !== null) {
      const line = code.slice(0, m.index).split('\n').length;
      const params = m[3]
        .split(',')
        .map((p) => p.trim().split('=')[0].split(':')[0].trim())
        .filter((p) => Boolean(p) && p !== 'self' && p !== 'cls');
      out.push({ name: m[2], params, isAsync: Boolean(m[1]), line });
    }
    return out;
  }

  if (language === 'JavaScript' || language === 'TypeScript') {
    const fnRe = /(?:^|\n)\s*(?:export\s+)?(async\s+)?function\s+([a-zA-Z_$][\w$]*)\s*\(([^)]*)\)/g;
    let m: RegExpExecArray | null;
    while ((m = fnRe.exec(code)) !== null) {
      const line = code.slice(0, m.index).split('\n').length;
      const params = m[3]
        .split(',')
        .map((p) => p.trim().split('=')[0].split(':')[0].trim())
        .filter(Boolean);
      out.push({ name: m[2], params, isAsync: Boolean(m[1]), line });
    }

    const arrowRe = /(?:^|\n)\s*(?:export\s+)?(?:const|let)\s+([a-zA-Z_$][\w$]*)\s*=\s*(async\s*)?\(([^)]*)\)\s*(?::[^=]+)?=>/g;
    while ((m = arrowRe.exec(code)) !== null) {
      const line = code.slice(0, m.index).split('\n').length;
      const params = m[3]
        .split(',')
        .map((p) => p.trim().split('=')[0].split(':')[0].trim())
        .filter(Boolean);
      out.push({ name: m[1], params, isAsync: Boolean(m[2]), line });
    }
  }

  return out;
}

export function detectLanguageServer(code: string, hint: string = 'auto'): string {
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
      if (/"[^"]+"\s*:/.test(trimmed) && !/\b(const|let|var|function|def)\b/.test(trimmed)) {
        return 'JSON';
      }
    }
  }

  if (
    (/\bSELECT\b[\s\S]+\bFROM\b/i.test(code) ||
      /\bINSERT\s+INTO\b/i.test(code) ||
      /\bUPDATE\s+\w+\s+SET\b/i.test(code) ||
      /\bDELETE\s+FROM\b/i.test(code) ||
      /\bCREATE\s+TABLE\b/i.test(code)) &&
    !/\b(const|let|var|def|function)\b/.test(code)
  ) {
    return 'SQL';
  }
  if (/<\?php\b/i.test(code)) return 'PHP';
  if (
    /\bdef\s+\w+\s*\([^)]*\)\s*:|\bclass\s+\w+\s*:/.test(code) &&
    !/;\s*$/m.test(code)
  ) {
    return 'Python';
  }
  if (/\bpackage\s+main\b|\bfunc\s+\w+\s*\(/.test(code) && /\bfmt\./.test(code)) return 'Go';
  if (/\bfn\s+\w+\s*\(|\blet\s+mut\s+\w+/.test(code)) return 'Rust';
  if (/\bpublic\s+class\s+\w+|\bSystem\.out\.println/.test(code)) return 'Java';
  if (/#include\s*<[\w.]+>|\bint\s+main\s*\(/.test(code)) return 'C/C++';
  if (
    /\binterface\s+\w+\s*\{|\btype\s+\w+\s*=|:\s*(string|number|boolean|any|unknown|void|Promise<)/.test(
      code
    )
  ) {
    return 'TypeScript';
  }
  if (/\b(const|let|var|function|async|await|export|import|class)\b|=>/.test(code)) {
    return 'JavaScript';
  }
  if (/<\/?(html|div|script|body|section|button)\b/i.test(code)) return 'HTML';

  return 'JavaScript';
}

function hasLikelyJsx(code: string): boolean {
  return /<[A-Za-z][A-Za-z0-9]*(\s+[^<>]*)?>/.test(code) && /\b(return|=>)\s*\(?[\s\n]*</.test(code);
}

interface GenericAstNode {
  type: string;
  loc?: { start: { line: number; column: number }; end: { line: number; column: number } };
  [key: string]: unknown;
}

function containsSqlKeyword(text: string): boolean {
  return /\b(SELECT|INSERT|UPDATE|DELETE)\b/i.test(text) && /\b(FROM|INTO|SET|WHERE)\b/i.test(text);
}

function nodeHasStringLiteralWithSql(node: GenericAstNode | null | undefined): boolean {
  if (!node) return false;
  if (node.type === 'Literal' && typeof node.value === 'string') {
    return containsSqlKeyword(node.value);
  }
  if (node.type === 'TemplateLiteral' && Array.isArray(node.quasis)) {
    const joined = node.quasis
      .map((q) => (q as { value?: { raw?: string } })?.value?.raw ?? '')
      .join(' ');
    return (
      containsSqlKeyword(joined) &&
      Array.isArray(node.expressions) &&
      node.expressions.length > 0
    );
  }
  if (node.type === 'BinaryExpression' && node.operator === '+') {
    return (
      nodeHasStringLiteralWithSql(node.left as GenericAstNode) ||
      nodeHasStringLiteralWithSql(node.right as GenericAstNode)
    );
  }
  return false;
}

function isInsideTryStatement(ancestors: GenericAstNode[]): boolean {
  return ancestors.some((a) => a.type === 'TryStatement');
}

function hasExitStatement(body: GenericAstNode | undefined): boolean {
  if (!body) return false;
  let found = false;
  try {
    walk.simple(body as unknown as acorn.Node, {
      BreakStatement() {
        found = true;
      },
      ReturnStatement() {
        found = true;
      },
      ThrowStatement() {
        found = true;
      },
    });
  } catch {
    return false;
  }
  return found;
}

function analyzeJsAst(
  codeForAst: string,
  originalLines: string[],
  findings: StaticEvidenceItem[]
): { functions: number; branches: number; maxDepth: number; parsedOk: boolean } {
  let ast: acorn.Node;
  try {
    ast = acorn.parse(codeForAst, {
      ecmaVersion: 'latest',
      sourceType: 'module',
      locations: true,
      allowReturnOutsideFunction: true,
      allowAwaitOutsideFunction: true,
    });
  } catch (moduleErr) {
    try {
      ast = acorn.parse(codeForAst, {
        ecmaVersion: 'latest',
        sourceType: 'script',
        locations: true,
        allowReturnOutsideFunction: true,
      });
    } catch {
      const e = moduleErr as { message?: string; loc?: { line: number; column: number } };
      const line = e.loc?.line ?? 1;
      const column = (e.loc?.column ?? 0) + 1;
      findings.push({
        id: `a1-ast-syntax-${line}`,
        ruleId: 'js-syntax-error',
        analyzer: 'acorn_ast',
        title: 'JavaScript sözdizimi hatası',
        severity: 'critical',
        category: 'syntax',
        line,
        column,
        snippet: getLineSnippet(originalLines, line),
        evidence: e.message || 'Acorn AST ayrıştırma hatası.',
        confidence: 'high',
        isDeterministic: true,
      });
      return { functions: 0, branches: 0, maxDepth: 0, parsedOk: false };
    }
  }

  let functions = 0;
  let branches = 0;
  let maxDepth = 0;
  const seen = new Set<string>();
  const declaredVars: Array<{ name: string; line: number; kind: string }> = [];
  const referencedNames = new Set<string>();
  const assignedVars = new Set<string>();

  const pushUnique = (item: StaticEvidenceItem) => {
    const key = `${item.ruleId}:${item.line}`;
    if (seen.has(key)) return;
    seen.add(key);
    findings.push(item);
  };

  walk.ancestor(ast, {
    FunctionDeclaration() {
      functions += 1;
    },
    FunctionExpression() {
      functions += 1;
    },
    ArrowFunctionExpression() {
      functions += 1;
    },
    Identifier(node, _state, ancestors) {
      const n = node as unknown as GenericAstNode & { name?: string };
      if (!n.name) return;
      const parent = ancestors[ancestors.length - 2] as unknown as GenericAstNode | undefined;
      if (parent?.type === 'VariableDeclarator' && parent.id === n) return;
      if (parent?.type === 'FunctionDeclaration' && parent.id === n) return;
      if (parent?.type === 'MemberExpression' && parent.property === n && !parent.computed) return;
      if (parent?.type === 'Property' && parent.key === n && !parent.computed) return;
      referencedNames.add(n.name);
    },
    BlockStatement(node, _state, ancestors) {
      const n = node as unknown as GenericAstNode;
      const depth = ancestors.filter((a) => a.type === 'BlockStatement').length;
      if (depth > maxDepth) maxDepth = depth;

      // Ulaşılamayan kod (return / throw / break / continue sonrası aynı bloktaki satırlar)
      if (Array.isArray(n.body)) {
        let terminatedAtLine: number | null = null;
        for (const stmt of n.body as GenericAstNode[]) {
          if (terminatedAtLine !== null) {
            if (stmt.type !== 'FunctionDeclaration') {
              const line = stmt.loc?.start.line ?? terminatedAtLine + 1;
              pushUnique({
                id: `a1-unreachable-${line}`,
                ruleId: 'unreachable-code',
                analyzer: 'acorn_ast',
                title: 'Ulaşılamayan (ölü) kod bloğu',
                severity: 'medium',
                category: 'logic',
                line,
                snippet: getLineSnippet(originalLines, line),
                evidence: `${terminatedAtLine}. satırdaki akış sonlandırıcıdan (return/throw/break/continue) sonra bu satır asla çalışmaz.`,
                confidence: 'high',
                isDeterministic: true,
              });
              break;
            }
          }
          if (
            stmt.type === 'ReturnStatement' ||
            stmt.type === 'ThrowStatement' ||
            stmt.type === 'BreakStatement' ||
            stmt.type === 'ContinueStatement'
          ) {
            terminatedAtLine = stmt.loc?.start.line ?? 1;
          }
        }
      }
    },
    ObjectExpression(node) {
      const n = node as unknown as GenericAstNode;
      if (!Array.isArray(n.properties)) return;
      const keys = new Map<string, number>();
      for (const prop of n.properties as GenericAstNode[]) {
        if (prop.type !== 'Property' || prop.computed) continue;
        const keyNode = prop.key as GenericAstNode | undefined;
        const keyName =
          keyNode?.type === 'Identifier'
            ? String(keyNode.name)
            : keyNode?.type === 'Literal'
            ? String(keyNode.value)
            : null;
        if (!keyName) continue;
        const line = prop.loc?.start.line ?? 1;
        if (keys.has(keyName)) {
          pushUnique({
            id: `a1-dup-key-${line}`,
            ruleId: 'duplicate-object-key',
            analyzer: 'acorn_ast',
            title: `Nesnede tekrarlanan anahtar (\`${keyName}\`)`,
            severity: 'high',
            category: 'bug',
            line,
            snippet: getLineSnippet(originalLines, line),
            evidence: `\`${keyName}\` anahtarı ${keys.get(keyName)}. satırda zaten tanımlanmıştı; sonraki tanım öncekini ezer.`,
            confidence: 'high',
            isDeterministic: true,
          });
        } else {
          keys.set(keyName, line);
        }
      }
    },
    DebuggerStatement(node) {
      const n = node as unknown as GenericAstNode;
      const line = n.loc?.start.line ?? 1;
      pushUnique({
        id: `a1-debugger-${line}`,
        ruleId: 'debugger-statement',
        analyzer: 'acorn_ast',
        title: 'Üretim kodunda bırakılmış `debugger;` ifadesi',
        severity: 'low',
        category: 'maintainability',
        line,
        snippet: getLineSnippet(originalLines, line),
        evidence: '`debugger;` tarayıcı geliştirici araçları açıkken yürütmeyi durdurur.',
        confidence: 'high',
        isDeterministic: true,
      });
    },
    IfStatement(node) {
      branches += 1;
      const n = node as unknown as GenericAstNode;
      const test = n.test as GenericAstNode | undefined;
      if (test?.type === 'AssignmentExpression') {
        const line = test.loc?.start.line ?? n.loc?.start.line ?? 1;
        pushUnique({
          id: `a1-assign-cond-${line}`,
          ruleId: 'assignment-in-condition',
          analyzer: 'acorn_ast',
          title: 'Koşul içinde karşılaştırma yerine atama (`=`)',
          severity: 'high',
          category: 'logic',
          line,
          column: (test.loc?.start.column ?? 0) + 1,
          snippet: getLineSnippet(originalLines, line),
          evidence: 'AST üzerinde `if (...)` test düğümü doğrudan `AssignmentExpression` olarak bulundu.',
          confidence: 'high',
          isDeterministic: true,
        });
      }
      const cons = n.consequent as GenericAstNode | undefined;
      if (cons?.type === 'BlockStatement' && Array.isArray(cons.body) && cons.body.length === 0) {
        const line = n.loc?.start.line ?? 1;
        pushUnique({
          id: `a1-empty-if-${line}`,
          ruleId: 'empty-if-block',
          analyzer: 'acorn_ast',
          title: 'Boş `if` bloğu',
          severity: 'low',
          category: 'maintainability',
          line,
          snippet: getLineSnippet(originalLines, line),
          evidence: '`if` gövdesi boş olduğu için koşul hiçbir işlem yapmıyor.',
          confidence: 'high',
          isDeterministic: true,
        });
      }
    },
    SwitchCase() {
      branches += 1;
    },
    ConditionalExpression() {
      branches += 1;
    },
    ForStatement(node) {
      branches += 1;
      const n = node as unknown as GenericAstNode;
      const test = n.test as GenericAstNode | undefined;
      if (test?.type === 'BinaryExpression' && test.operator === '<=') {
        const right = test.right as GenericAstNode | undefined;
        if (
          right?.type === 'MemberExpression' &&
          (right.property as GenericAstNode | undefined)?.name === 'length'
        ) {
          const line = test.loc?.start.line ?? n.loc?.start.line ?? 1;
          pushUnique({
            id: `a1-off-by-one-${line}`,
            ruleId: 'off-by-one-length',
            analyzer: 'acorn_ast',
            title: 'Döngüde sınır taşması (`<= .length`)',
            severity: 'high',
            category: 'logic',
            line,
            column: (test.loc?.start.column ?? 0) + 1,
            snippet: getLineSnippet(originalLines, line),
            evidence: 'AST üzerinde `for` koşulunun `<= *.length` kullandığı doğrulandı; son adımda `undefined` erişilir.',
            confidence: 'high',
            isDeterministic: true,
          });
        }
      }
    },
    WhileStatement(node) {
      branches += 1;
      const n = node as unknown as GenericAstNode;
      const test = n.test as GenericAstNode | undefined;
      if (
        test?.type === 'Literal' &&
        (test.value === true || test.value === 1) &&
        !hasExitStatement(n.body as GenericAstNode | undefined)
      ) {
        const line = n.loc?.start.line ?? 1;
        pushUnique({
          id: `a1-infinite-while-${line}`,
          ruleId: 'infinite-while',
          analyzer: 'acorn_ast',
          title: 'Çıkışsız sonsuz `while` döngüsü',
          severity: 'high',
          category: 'logic',
          line,
          snippet: getLineSnippet(originalLines, line),
          evidence: 'Sabit doğru koşullu döngü gövdesinde `break`, `return` veya `throw` bulunamadı.',
          confidence: 'high',
          isDeterministic: true,
        });
      }
    },
    CatchClause(node) {
      branches += 1;
      const n = node as unknown as GenericAstNode;
      const body = n.body as GenericAstNode | undefined;
      if (body?.type === 'BlockStatement' && Array.isArray(body.body) && body.body.length === 0) {
        const line = n.loc?.start.line ?? 1;
        pushUnique({
          id: `a1-empty-catch-${line}`,
          ruleId: 'empty-catch',
          analyzer: 'acorn_ast',
          title: 'Boş catch bloğu (hata yutma)',
          severity: 'medium',
          category: 'maintainability',
          line,
          snippet: getLineSnippet(originalLines, line),
          evidence: 'AST üzerinde `CatchClause` gövdesi boş (`body.length === 0`).',
          confidence: 'high',
          isDeterministic: true,
        });
      }
    },
    BinaryExpression(node) {
      const n = node as unknown as GenericAstNode;
      const left = n.left as GenericAstNode | undefined;
      const right = n.right as GenericAstNode | undefined;
      const line = n.loc?.start.line ?? 1;

      // NaN karşılaştırması (her zaman false!)
      if (
        (n.operator === '===' || n.operator === '==' || n.operator === '!==' || n.operator === '!=') &&
        ((left?.type === 'Identifier' && left.name === 'NaN') ||
          (right?.type === 'Identifier' && right.name === 'NaN'))
      ) {
        pushUnique({
          id: `a1-nan-cmp-${line}`,
          ruleId: 'nan-equality-check',
          analyzer: 'acorn_ast',
          title: 'Geçersiz `NaN` karşılaştırması',
          severity: 'high',
          category: 'bug',
          line,
          snippet: getLineSnippet(originalLines, line),
          evidence: 'JavaScript’te `x === NaN` her zaman `false` döner; `Number.isNaN(x)` kullanılmalıdır.',
          confidence: 'high',
          isDeterministic: true,
        });
      } else if (n.operator === '==' || n.operator === '!=') {
        const isNullCheck =
          (left?.type === 'Literal' && left.value === null) ||
          (right?.type === 'Literal' && right.value === null);
        // `== null` bilinçli null+undefined kontrolüdür; yanlış pozitif üretme!
        if (!isNullCheck) {
          pushUnique({
            id: `a1-loose-eq-${line}`,
            ruleId: 'loose-equality',
            analyzer: 'acorn_ast',
            title: `Tip dönüşümlü gevşek karşılaştırma (\`${n.operator}\`)`,
            severity: 'medium',
            category: 'bug',
            line,
            snippet: getLineSnippet(originalLines, line),
            evidence: `AST üzerinde \`BinaryExpression\` operatörü \`${n.operator}\`; \`${n.operator}=\` önerilir.`,
            confidence: 'medium',
            isDeterministic: true,
          });
        }
      }

      // typeof yazım hatası kontrolü
      if (n.operator === '===' || n.operator === '==' || n.operator === '!==' || n.operator === '!=') {
        const checkTypeofSide = (a?: GenericAstNode, b?: GenericAstNode) => {
          if (
            a?.type === 'UnaryExpression' &&
            a.operator === 'typeof' &&
            b?.type === 'Literal' &&
            typeof b.value === 'string' &&
            !VALID_TYPEOF_VALUES.has(b.value)
          ) {
            pushUnique({
              id: `a1-typeof-typo-${line}`,
              ruleId: 'typeof-typo',
              analyzer: 'acorn_ast',
              title: `Hatalı \`typeof\` karşılaştırma değeri ("${b.value}")`,
              severity: 'high',
              category: 'bug',
              line,
              snippet: getLineSnippet(originalLines, line),
              evidence: `\`typeof\` yalnızca string, number, boolean, undefined, object, function, symbol veya bigint döndürür.`,
              confidence: 'high',
              isDeterministic: true,
            });
          }
        };
        checkTypeofSide(left, right);
        checkTypeofSide(right, left);
      }

      if (n.operator === '/' && right?.type === 'Literal' && right.value === 0) {
        pushUnique({
          id: `a1-div-zero-${line}`,
          ruleId: 'division-by-zero',
          analyzer: 'acorn_ast',
          title: 'Sabit sıfıra bölme',
          severity: 'high',
          category: 'bug',
          line,
          snippet: getLineSnippet(originalLines, line),
          evidence: 'Bölme işleminin sağ operandı doğrudan `0` literal değeri.',
          confidence: 'high',
          isDeterministic: true,
        });
      }

      if (n.operator === '+' && nodeHasStringLiteralWithSql(n)) {
        pushUnique({
          id: `a1-sql-concat-${line}`,
          ruleId: 'sql-injection-concat',
          analyzer: 'acorn_ast',
          title: 'Metin birleştirmeyle SQL sorgusu (SQL enjeksiyon riski)',
          severity: 'critical',
          category: 'security',
          line,
          snippet: getLineSnippet(originalLines, line),
          evidence: 'SQL anahtar kelimeleri içeren dizge `+` ile dinamik ifadelerle birleştiriliyor.',
          confidence: 'high',
          isDeterministic: true,
        });
      }
    },
    TemplateLiteral(node) {
      const n = node as unknown as GenericAstNode;
      if (nodeHasStringLiteralWithSql(n)) {
        const line = n.loc?.start.line ?? 1;
        pushUnique({
          id: `a1-sql-template-${line}`,
          ruleId: 'sql-injection-template',
          analyzer: 'acorn_ast',
          title: 'Template literal ile SQL sorgusu (SQL enjeksiyon riski)',
          severity: 'critical',
          category: 'security',
          line,
          snippet: getLineSnippet(originalLines, line),
          evidence: 'SQL sorgusu `${...}` ifadesiyle doğrudan şablon metnine gömülüyor.',
          confidence: 'high',
          isDeterministic: true,
        });
      }
    },
    AssignmentExpression(node) {
      const n = node as unknown as GenericAstNode;
      const left = n.left as GenericAstNode | undefined;
      const right = n.right as GenericAstNode | undefined;
      const line = n.loc?.start.line ?? 1;

      if (left?.type === 'Identifier' && typeof left.name === 'string') {
        assignedVars.add(left.name);
        if (n.operator === '=' && right?.type === 'Identifier' && right.name === left.name) {
          pushUnique({
            id: `a1-self-assign-${line}`,
            ruleId: 'self-assignment',
            analyzer: 'acorn_ast',
            title: `Anlamsız kendi kendine atama (\`${left.name} = ${left.name}\`)`,
            severity: 'medium',
            category: 'logic',
            line,
            snippet: getLineSnippet(originalLines, line),
            evidence: 'Değişken kendisine atanıyor; büyük olasılıkla isim hatası var.',
            confidence: 'high',
            isDeterministic: true,
          });
        }
      }

      if (left?.type === 'MemberExpression') {
        const propName = (left.property as GenericAstNode | undefined)?.name;
        if (propName === 'innerHTML' || propName === 'outerHTML') {
          pushUnique({
            id: `a1-xss-dom-${line}`,
            ruleId: 'xss-innerhtml',
            analyzer: 'acorn_ast',
            title: `Doğrudan \`${propName}\` ataması (XSS riski)`,
            severity: 'critical',
            category: 'security',
            line,
            snippet: getLineSnippet(originalLines, line),
            evidence: `AST üzerinde DOM \`${propName}\` özelliğine doğrudan yazma tespit edildi.`,
            confidence: 'high',
            isDeterministic: true,
          });
        }
      }
    },
    CallExpression(node, _state, ancestors) {
      const n = node as unknown as GenericAstNode;
      const callee = n.callee as GenericAstNode | undefined;
      const line = n.loc?.start.line ?? 1;

      if (callee?.type === 'Identifier' && callee.name === 'eval') {
        pushUnique({
          id: `a1-eval-${line}`,
          ruleId: 'unsafe-eval',
          analyzer: 'acorn_ast',
          title: 'Güvensiz `eval()` çağrısı',
          severity: 'critical',
          category: 'security',
          line,
          snippet: getLineSnippet(originalLines, line),
          evidence: 'Doğrudan `eval()` çağrısı AST üzerinde bulundu.',
          confidence: 'high',
          isDeterministic: true,
        });
      }

      if (callee?.type === 'MemberExpression') {
        const objName = (callee.object as GenericAstNode | undefined)?.name;
        const propName = (callee.property as GenericAstNode | undefined)?.name;

        if (propName === 'forEach' && Array.isArray(n.arguments) && n.arguments.length > 0) {
          const cb = n.arguments[0] as GenericAstNode;
          if (
            (cb.type === 'ArrowFunctionExpression' || cb.type === 'FunctionExpression') &&
            cb.async === true
          ) {
            pushUnique({
              id: `a1-async-foreach-${line}`,
              ruleId: 'async-foreach',
              analyzer: 'acorn_ast',
              title: '`forEach` içinde `async` fonksiyon (beklenmeyen yarış durumu)',
              severity: 'high',
              category: 'logic',
              line,
              snippet: getLineSnippet(originalLines, line),
              evidence: '`Array.prototype.forEach` dönen Promise’leri beklemez; hatalar yakalanmaz ve sıra korunmaz.',
              confidence: 'high',
              isDeterministic: true,
            });
          }
        }

        if (objName === 'document' && propName === 'write') {
          pushUnique({
            id: `a1-doc-write-${line}`,
            ruleId: 'xss-document-write',
            analyzer: 'acorn_ast',
            title: 'Güvensiz `document.write()` kullanımı',
            severity: 'high',
            category: 'security',
            line,
            snippet: getLineSnippet(originalLines, line),
            evidence: 'AST üzerinde `document.write` çağrısı bulundu.',
            confidence: 'high',
            isDeterministic: true,
          });
        }

        if (objName === 'JSON' && propName === 'parse') {
          if (!isInsideTryStatement(ancestors as unknown as GenericAstNode[])) {
            pushUnique({
              id: `a1-json-parse-${line}`,
              ruleId: 'unguarded-json-parse',
              analyzer: 'acorn_ast',
              title: 'Korunmasız `JSON.parse()` çağrısı',
              severity: 'medium',
              category: 'bug',
              line,
              snippet: getLineSnippet(originalLines, line),
              evidence: '`JSON.parse()` çağrısının ata düğümlerinde `TryStatement` bulunamadı.',
              confidence: 'medium',
              isDeterministic: true,
            });
          }
        }
      }
    },
    NewExpression(node) {
      const n = node as unknown as GenericAstNode;
      const callee = n.callee as GenericAstNode | undefined;
      if (callee?.type === 'Identifier' && callee.name === 'Function') {
        const line = n.loc?.start.line ?? 1;
        pushUnique({
          id: `a1-new-function-${line}`,
          ruleId: 'unsafe-new-function',
          analyzer: 'acorn_ast',
          title: 'Güvensiz `new Function()` kullanımı',
          severity: 'critical',
          category: 'security',
          line,
          snippet: getLineSnippet(originalLines, line),
          evidence: 'Dinamik kod derleme (`new Function`) AST üzerinde bulundu.',
          confidence: 'high',
          isDeterministic: true,
        });
      }
    },
    VariableDeclaration(node) {
      const n = node as unknown as GenericAstNode;
      if (n.kind === 'var') {
        const line = n.loc?.start.line ?? 1;
        pushUnique({
          id: `a1-var-${line}`,
          ruleId: 'legacy-var',
          analyzer: 'acorn_ast',
          title: 'Eski `var` değişken bildirimi',
          severity: 'low',
          category: 'maintainability',
          line,
          snippet: getLineSnippet(originalLines, line),
          evidence: 'Blok kapsamı olmayan `var` bildirimi bulundu (`const` / `let` önerilir).',
          confidence: 'medium',
          isDeterministic: true,
        });
      }
      if (Array.isArray(n.declarations)) {
        for (const decl of n.declarations as GenericAstNode[]) {
          const id = decl.id as GenericAstNode | undefined;
          if (id?.type === 'Identifier' && typeof id.name === 'string') {
            declaredVars.push({
              name: id.name,
              line: decl.loc?.start.line ?? 1,
              kind: String(n.kind ?? 'let'),
            });
          }
        }
      }
    },
    VariableDeclarator(node) {
      const n = node as unknown as GenericAstNode;
      const id = n.id as GenericAstNode | undefined;
      const init = n.init as GenericAstNode | undefined;
      if (
        id?.type === 'Identifier' &&
        typeof id.name === 'string' &&
        /(password|secret|api[_-]?key|token|private[_-]?key)/i.test(id.name) &&
        init?.type === 'Literal' &&
        typeof init.value === 'string' &&
        init.value.length >= 6
      ) {
        const line = n.loc?.start.line ?? 1;
        pushUnique({
          id: `a1-secret-${line}`,
          ruleId: 'hardcoded-secret',
          analyzer: 'acorn_ast',
          title: 'Kaynak kodda sabitlenmiş gizli bilgi',
          severity: 'high',
          category: 'security',
          line,
          snippet: `${id.name} = "[GİZLENDİ]"`,
          evidence: `\`${id.name}\` değişkenine doğrudan sabit bir metin atanmış.`,
          confidence: 'high',
          isDeterministic: true,
        });
      }
    },
  });

  // Kullanılmayan değişken kontrolü (tek başına örnek fonksiyonlar hariç alt çizgiyle başlayanları atla)
  for (const v of declaredVars) {
    if (v.name.startsWith('_')) continue;
    if (!referencedNames.has(v.name) && !assignedVars.has(v.name)) {
      pushUnique({
        id: `a1-unused-var-${v.line}`,
        ruleId: 'unused-variable',
        analyzer: 'acorn_ast',
        title: `Tanımlanıp kullanılmayan değişken (\`${v.name}\`)`,
        severity: 'low',
        category: 'maintainability',
        line: v.line,
        snippet: getLineSnippet(originalLines, v.line),
        evidence: `\`${v.name}\` değişkeni bildirildi ancak AST üzerinde hiçbir yerde okunmadı.`,
        confidence: 'medium',
        isDeterministic: true,
      });
    }
  }

  if (maxDepth >= 5) {
    findings.push({
      id: 'a1-deep-nesting',
      ruleId: 'deep-nesting',
      analyzer: 'acorn_ast',
      title: `Yüksek blok iç içe derinliği (${maxDepth})`,
      severity: 'low',
      category: 'maintainability',
      line: 1,
      snippet: getLineSnippet(originalLines, 1),
      evidence: `AST blok derinliği ${maxDepth} seviyesine ulaşıyor.`,
      confidence: 'high',
      isDeterministic: true,
    });
  }

  return { functions, branches, maxDepth, parsedOk: true };
}

async function runTypeScriptTypeCheck(
  code: string,
  originalLines: string[],
  isTsx: boolean,
  findings: StaticEvidenceItem[]
): Promise<{ hasTypeError: boolean; ran: boolean }> {
  const tempDir = await fs.mkdtemp(path.join(os.tmpdir(), 'ajan-tsc-'));
  const filePath = path.join(tempDir, isTsx ? 'input.tsx' : 'input.ts');
  const tscBin = path.resolve(process.cwd(), 'node_modules', '.bin', 'tsc');

  try {
    await fs.writeFile(filePath, code, 'utf8');
    const args = [
      filePath,
      '--ignoreConfig',
      '--noEmit',
      '--strict',
      '--skipLibCheck',
      '--target',
      'ES2022',
      '--module',
      'ESNext',
      '--moduleResolution',
      'bundler',
      ...(isTsx ? ['--jsx', 'react-jsx'] : []),
    ];

    try {
      await execFileAsync(tscBin, args, {
        timeout: 8000,
        maxBuffer: 256 * 1024,
        env: { PATH: process.env.PATH ?? '' },
        cwd: tempDir,
      });
      return { hasTypeError: false, ran: true };
    } catch (err) {
      const e = err as { stdout?: string; stderr?: string };
      const output = `${e.stdout ?? ''}\n${e.stderr ?? ''}`.trim();
      const diagRegex = /input\.tsx?(?:\((\d+),(\d+)\)|:(\d+):(\d+))[:\s-]+error\s+(TS\d+):\s*(.+)/g;
      let match: RegExpExecArray | null;
      let count = 0;

      while ((match = diagRegex.exec(output)) !== null && count < 15) {
        const line = Number(match[1] || match[3]);
        const column = Number(match[2] || match[4]);
        const codeId = match[5];
        const msg = match[6].trim();
        findings.push({
          id: `a1-tsc-${codeId}-${line}-${count}`,
          ruleId: codeId,
          analyzer: 'tsc_typecheck',
          title: `TypeScript tip hatası (${codeId})`,
          severity: 'high',
          category: 'type',
          line,
          column,
          snippet: getLineSnippet(originalLines, line),
          evidence: msg,
          confidence: 'high',
          isDeterministic: true,
        });
        count += 1;
      }

      return { hasTypeError: count > 0, ran: true };
    }
  } catch {
    return { hasTypeError: false, ran: false };
  } finally {
    await fs.rm(tempDir, { recursive: true, force: true }).catch(() => undefined);
  }
}

async function runPythonAstAnalysis(
  code: string,
  originalLines: string[],
  findings: StaticEvidenceItem[]
): Promise<{ functions: number; branches: number; maxDepth: number; hasSyntaxError: boolean; ran: boolean }> {
  const pyScript = `
import ast, json, sys, re

source = sys.stdin.read()
result = {"ok": True, "functions": 0, "branches": 0, "maxDepth": 0, "issues": []}

try:
    tree = ast.parse(source)
except SyntaxError as e:
    result["ok"] = False
    result["issues"].append({
        "ruleId": "py-syntax-error",
        "title": "Python sözdizimi hatası",
        "severity": "critical",
        "category": "syntax",
        "line": int(e.lineno or 1),
        "column": int(e.offset or 1),
        "evidence": f"{e.msg}",
        "confidence": "high"
    })
    print(json.dumps(result))
    sys.exit(0)

def check_depth(node, d=0):
    if isinstance(node, (ast.If, ast.For, ast.While, ast.With, ast.Try)):
        d += 1
        if d > result["maxDepth"]:
            result["maxDepth"] = d
    for child in ast.iter_child_nodes(node):
        check_depth(child, d)

check_depth(tree, 0)

imported = {}
used_names = set()
for node in ast.walk(tree):
    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
        used_names.add(node.id)
    if isinstance(node, ast.Import):
        for alias in node.names:
            imported[alias.asname or alias.name.split(".")[0]] = int(node.lineno)
    elif isinstance(node, ast.ImportFrom):
        for alias in node.names:
            if alias.name != "*":
                imported[alias.asname or alias.name] = int(node.lineno)

for name, lineno in imported.items():
    if name not in used_names:
        result["issues"].append({
            "ruleId": "py-unused-import",
            "title": f"Kullanılmayan import ({name})",
            "severity": "low",
            "category": "maintainability",
            "line": lineno,
            "evidence": f"'{name}' içe aktarıldı ancak kodda hiç kullanılmadı.",
            "confidence": "medium"
        })

for node in ast.walk(tree):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        result["functions"] += 1
        for default in node.args.defaults + [x for x in node.args.kw_defaults if x is not None]:
            is_mut = isinstance(default, (ast.List, ast.Dict, ast.Set)) or (
                isinstance(default, ast.Call) and isinstance(default.func, ast.Name) and default.func.id in ("list", "dict", "set")
            )
            if is_mut:
                result["issues"].append({
                    "ruleId": "py-mutable-default",
                    "title": "Değişken (mutable) varsayılan argüman",
                    "severity": "high",
                    "category": "bug",
                    "line": int(node.lineno),
                    "evidence": f"{node.name}() fonksiyonunda varsayılan argüman mutable (list/dict/set); çağrılar arasında veri sızdırır.",
                    "confidence": "high"
                })
                break
    elif isinstance(node, (ast.If, ast.For, ast.While, ast.ExceptHandler, ast.IfExp)):
        result["branches"] += 1

    # İç içe döngüde liste araması (O(n^2) performans)
    if isinstance(node, ast.For):
        for child in node.body:
            if isinstance(child, ast.For):
                for sub in ast.walk(child):
                    if isinstance(sub, ast.Compare) and any(isinstance(op, (ast.In, ast.NotIn)) for op in sub.ops):
                        result["issues"].append({
                            "ruleId": "py-nested-loop-perf",
                            "title": "İç içe döngüde O(n²) tekrar/üyelik kontrolü",
                            "severity": "medium",
                            "category": "performance",
                            "line": int(sub.lineno),
                            "evidence": "İç içe for döngüsü içinde 'in'/'not in' araması büyük listelerde çok yavaşlar (set kullanılması önerilir).",
                            "confidence": "medium"
                        })
                        break

    if isinstance(node, ast.ExceptHandler) and node.type is None:
        result["issues"].append({
            "ruleId": "py-bare-except",
            "title": "Çıplak except: bloğu",
            "severity": "medium",
            "category": "bug",
            "line": int(node.lineno),
            "evidence": "Tür belirtilmeden kullanılan except:, KeyboardInterrupt dahil tüm sistem istisnalarını yutar.",
            "confidence": "high"
        })

    if isinstance(node, ast.ExceptHandler) and len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
        result["issues"].append({
            "ruleId": "py-swallow-except",
            "title": "Hata yutan pass bloğu",
            "severity": "medium",
            "category": "maintainability",
            "line": int(node.lineno),
            "evidence": "except bloğunda yalnızca pass var; hata sessizce yutuluyor.",
            "confidence": "high"
        })

    if isinstance(node, ast.Compare):
        for op, comp in zip(node.ops, node.comparators):
            if isinstance(op, (ast.Is, ast.IsNot)) and isinstance(comp, ast.Constant) and isinstance(comp.value, (str, int, float)) and not isinstance(comp.value, bool):
                result["issues"].append({
                    "ruleId": "py-is-literal",
                    "title": "Literal değerle 'is' karşılaştırması",
                    "severity": "high",
                    "category": "bug",
                    "line": int(node.lineno),
                    "evidence": "Metin/sayı karşılaştırmasında 'is' kimlik kontrolü yapar; değer eşitliği için '==' kullanılmalıdır.",
                    "confidence": "high"
                })

    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id in ("eval", "exec"):
            result["issues"].append({
                "ruleId": "py-unsafe-exec",
                "title": f"Güvensiz {node.func.id}() çağrısı",
                "severity": "critical",
                "category": "security",
                "line": int(node.lineno),
                "evidence": f"AST üzerinde doğrudan {node.func.id}() çağrısı tespit edildi.",
                "confidence": "high"
            })
        if isinstance(node.func, ast.Attribute) and node.func.attr == "system" and isinstance(node.func.value, ast.Name) and node.func.value.id == "os":
            result["issues"].append({
                "ruleId": "py-command-injection",
                "title": "Komut enjeksiyon riski (os.system)",
                "severity": "critical",
                "category": "security",
                "line": int(node.lineno),
                "evidence": "os.system() kabuk üzerinden çalışır; subprocess.run([...], shell=False) kullanılmalıdır.",
                "confidence": "high"
            })
        if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == "subprocess":
            for kw in node.keywords:
                if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    result["issues"].append({
                        "ruleId": "py-command-injection",
                        "title": "Güvensiz subprocess(..., shell=True)",
                        "severity": "critical",
                        "category": "security",
                        "line": int(node.lineno),
                        "evidence": "shell=True kullanıcı girdisiyle birleşirse komut enjeksiyonuna yol açar.",
                        "confidence": "high"
                    })
        if isinstance(node.func, ast.Name) and node.func.id == "range" and len(node.args) == 1:
            arg = node.args[0]
            if isinstance(arg, ast.BinOp) and isinstance(arg.op, ast.Add) and isinstance(arg.right, ast.Constant) and arg.right.value == 1:
                if isinstance(arg.left, ast.Call) and isinstance(arg.left.func, ast.Name) and arg.left.func.id == "len":
                    result["issues"].append({
                        "ruleId": "py-range-len-off-by-one",
                        "title": "range(len(...) + 1) sınır taşması",
                        "severity": "high",
                        "category": "logic",
                        "line": int(node.lineno),
                        "evidence": "Dizi indeksleri len - 1'e kadardır; '+ 1' son turda IndexError üretir.",
                        "confidence": "high"
                    })

    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
        if isinstance(node.right, ast.Constant) and node.right.value == 0:
            result["issues"].append({
                "ruleId": "py-div-zero",
                "title": "Doğrudan sıfıra bölme",
                "severity": "high",
                "category": "bug",
                "line": int(node.lineno),
                "evidence": "Bölme işleminin sağ tarafı sabit 0.",
                "confidence": "high"
            })

    if isinstance(node, ast.JoinedStr):
        joined = "".join(v.value for v in node.values if isinstance(v, ast.Constant) and isinstance(v.value, str))
        if re.search(r"\\b(SELECT|INSERT|UPDATE|DELETE)\\b", joined, re.I) and re.search(r"\\b(FROM|INTO|SET|WHERE)\\b", joined, re.I):
            result["issues"].append({
                "ruleId": "py-sql-fstring",
                "title": "f-string ile SQL sorgusu (SQL enjeksiyon riski)",
                "severity": "critical",
                "category": "security",
                "line": int(node.lineno),
                "evidence": "SQL anahtar kelimeleri içeren f-string içine doğrudan değişken gömülüyor.",
                "confidence": "high"
            })

    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        if isinstance(node.left, ast.Constant) and isinstance(node.left.value, str):
            if re.search(r"\\b(SELECT|INSERT|UPDATE|DELETE)\\b", node.left.value, re.I) and re.search(r"\\b(FROM|INTO|SET|WHERE)\\b", node.left.value, re.I):
                result["issues"].append({
                    "ruleId": "py-sql-concat",
                    "title": "Metin birleştirme ile SQL sorgusu (SQL enjeksiyon riski)",
                    "severity": "critical",
                    "category": "security",
                    "line": int(node.lineno),
                    "evidence": "SQL sorgusu '+' ile değişkenlerle birleştiriliyor; parametreli sorgu kullanılmalıdır.",
                    "confidence": "high"
                })

    if isinstance(node, ast.Assign):
        for target in node.targets:
            if isinstance(target, ast.Name) and re.search(r"(password|secret|api_?key|token)", target.id, re.I):
                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str) and len(node.value.value) >= 6:
                    result["issues"].append({
                        "ruleId": "py-hardcoded-secret",
                        "title": "Kaynak kodda sabitlenmiş gizli bilgi",
                        "severity": "high",
                        "category": "security",
                        "line": int(node.lineno),
                        "evidence": f"{target.id} değişkenine sabit metin atanmış.",
                        "confidence": "high"
                    })

print(json.dumps(result))
`;

  try {
    const child = execFileAsync('python3', ['-I', '-c', pyScript], {
      timeout: 5000,
      maxBuffer: 256 * 1024,
      env: {},
    });
    const proc = (child as unknown as { child?: { stdin?: NodeJS.WritableStream } }).child;
    if (proc?.stdin) {
      proc.stdin.write(code);
      proc.stdin.end();
    }
    const { stdout } = await child;
    const parsed = JSON.parse(stdout) as {
      ok: boolean;
      functions: number;
      branches: number;
      maxDepth: number;
      issues: Array<{
        ruleId: string;
        title: string;
        severity: StaticEvidenceItem['severity'];
        category: StaticEvidenceItem['category'];
        line: number;
        column?: number;
        evidence: string;
        confidence: StaticEvidenceItem['confidence'];
      }>;
    };

    parsed.issues.forEach((item, idx) => {
      findings.push({
        id: `a1-py-${item.ruleId}-${item.line}-${idx}`,
        ruleId: item.ruleId,
        analyzer: 'python_ast',
        title: item.title,
        severity: item.severity,
        category: item.category,
        line: Math.max(1, item.line),
        column: item.column,
        snippet:
          item.ruleId === 'py-hardcoded-secret'
            ? '[GİZLENDİ]'
            : getLineSnippet(originalLines, item.line),
        evidence: item.evidence,
        confidence: item.confidence,
        isDeterministic: true,
      });
    });

    return {
      functions: parsed.functions,
      branches: parsed.branches,
      maxDepth: parsed.maxDepth,
      hasSyntaxError: !parsed.ok,
      ran: true,
    };
  } catch {
    return {
      functions: 0,
      branches: 0,
      maxDepth: 0,
      hasSyntaxError: false,
      ran: false,
    };
  }
}

/**
 * Gerçek SQL Cümle Ayrıştırıcısı (SELECT / GROUP BY / ORDER BY / WHERE / NULL).
 */
function analyzeSqlCode(
  code: string,
  lines: string[],
  findings: StaticEvidenceItem[]
): { branches: number } {
  let branches = 0;
  const cleanCode = code
    .replace(/\/\*[\s\S]*?\*\//g, (m) => m.replace(/[^\n]/g, ' '))
    .replace(/--[^\n]*/g, (m) => ' '.repeat(m.length));
  const lineOf = (needle: string): number => {
    const idx = cleanCode.toUpperCase().indexOf(needle.toUpperCase());
    return idx >= 0 ? cleanCode.slice(0, idx).split('\n').length : 1;
  };

  if (/\bWHERE\b/i.test(cleanCode)) branches += 1;
  if (/\bHAVING\b/i.test(cleanCode)) branches += 1;
  if (/\bJOIN\b/i.test(cleanCode)) branches += 1;

  // 1) SELECT * uyarısı
  if (/\bSELECT\s+\*/i.test(cleanCode)) {
    const line = lineOf('SELECT');
    findings.push({
      id: `a1-sql-star-${line}`,
      ruleId: 'sql-select-star',
      analyzer: 'heuristic_rule',
      title: '`SELECT *` kullanımı',
      severity: 'low',
      category: 'performance',
      line,
      snippet: getLineSnippet(lines, line),
      evidence: 'Tüm sütunları çekmek ağ/bellek maliyetini artırır ve şema değişikliklerinde kırılma riski taşır.',
      confidence: 'high',
      isDeterministic: true,
    });
  }

  // 2) WHERE / HAVING içinde = NULL / != NULL
  const nullEqMatch = cleanCode.match(/(!=|<>|=)\s*NULL\b/i);
  if (nullEqMatch) {
    const line = lineOf(nullEqMatch[0]);
    findings.push({
      id: `a1-sql-null-eq-${line}`,
      ruleId: 'sql-null-equality',
      analyzer: 'heuristic_rule',
      title: 'SQL içinde `= NULL` veya `!= NULL` karşılaştırması',
      severity: 'high',
      category: 'logic',
      line,
      snippet: getLineSnippet(lines, line),
      evidence: 'SQL üç değerli mantığında NULL ile `=` / `!=` her zaman UNKNOWN döner; `IS NULL` / `IS NOT NULL` kullanılmalıdır.',
      confidence: 'high',
      isDeterministic: true,
    });
  }

  // 3) WHERE içermeyen DELETE / UPDATE
  if (/\bDELETE\s+FROM\s+\w+/i.test(cleanCode) && !/\bWHERE\b/i.test(cleanCode)) {
    const line = lineOf('DELETE');
    findings.push({
      id: `a1-sql-delete-nowhere-${line}`,
      ruleId: 'sql-delete-without-where',
      analyzer: 'heuristic_rule',
      title: '`WHERE` koşulu olmayan `DELETE` sorgusu',
      severity: 'critical',
      category: 'security',
      line,
      snippet: getLineSnippet(lines, line),
      evidence: 'Koşulsuz `DELETE` tablodaki TÜM satırları kalıcı olarak siler.',
      confidence: 'high',
      isDeterministic: true,
    });
  }

  if (/\bUPDATE\s+\w+\s+SET\b/i.test(cleanCode) && !/\bWHERE\b/i.test(cleanCode)) {
    const line = lineOf('UPDATE');
    findings.push({
      id: `a1-sql-update-nowhere-${line}`,
      ruleId: 'sql-update-without-where',
      analyzer: 'heuristic_rule',
      title: '`WHERE` koşulu olmayan `UPDATE` sorgusu',
      severity: 'critical',
      category: 'logic',
      line,
      snippet: getLineSnippet(lines, line),
      evidence: 'Koşulsuz `UPDATE` tablodaki TÜM satırları değiştirir.',
      confidence: 'high',
      isDeterministic: true,
    });
  }

  // 4) GROUP BY eksik sütun kontrolü (SELECT ve ORDER BY)
  const selectMatch = cleanCode.match(/\bSELECT\s+([\s\S]+?)\bFROM\b/i);
  const groupMatch = cleanCode.match(/\bGROUP\s+BY\s+([\s\S]+?)(?:\bHAVING\b|\bORDER\s+BY\b|\bLIMIT\b|;|$)/i);

  if (selectMatch && groupMatch) {
    const aggRe = /\b(SUM|COUNT|AVG|MIN|MAX|GROUP_CONCAT|STRING_AGG|ARRAY_AGG)\s*\(/i;
    const groupedCols = groupMatch[1]
      .split(',')
      .map((c) => c.trim().toLowerCase())
      .filter(Boolean);

    const selectItems = selectMatch[1].split(',').map((s) => s.trim()).filter(Boolean);
    for (const item of selectItems) {
      if (aggRe.test(item)) continue;
      const colExpr = item.replace(/\s+AS\s+\w+$/i, '').trim().toLowerCase();
      if (/^[a-z_][\w.]*$/i.test(colExpr) && !groupedCols.includes(colExpr)) {
        const line = lineOf(item);
        findings.push({
          id: `a1-sql-groupby-miss-${colExpr}`,
          ruleId: 'sql-groupby-missing-column',
          analyzer: 'heuristic_rule',
          title: `\`GROUP BY\` eksik sütun: \`${colExpr}\``,
          severity: 'high',
          category: 'logic',
          line,
          snippet: getLineSnippet(lines, line),
          evidence: `\`${colExpr}\` sütunu SELECT listesinde aggregate olmadan yer alıyor ancak GROUP BY (${groupedCols.join(', ')}) içinde yok.`,
          confidence: 'high',
          isDeterministic: true,
        });
      }
    }

    const orderMatch = cleanCode.match(/\bORDER\s+BY\s+([\s\S]+?)(?:\bLIMIT\b|;|$)/i);
    if (orderMatch) {
      const orderItems = orderMatch[1].split(',').map((s) => s.trim()).filter(Boolean);
      const aliases = new Set(
        selectItems
          .map((s) => s.match(/\bAS\s+(\w+)$/i)?.[1]?.toLowerCase())
          .filter((x): x is string => Boolean(x))
      );

      for (const ord of orderItems) {
        if (aggRe.test(ord)) continue;
        const cleanOrd = ord.replace(/\s+(ASC|DESC)\b/i, '').trim().toLowerCase();
        if (
          /^[a-z_][\w.]*$/i.test(cleanOrd) &&
          !groupedCols.includes(cleanOrd) &&
          !aliases.has(cleanOrd)
        ) {
          const line = lineOf('ORDER BY');
          findings.push({
            id: `a1-sql-orderby-nongrouped-${cleanOrd}`,
            ruleId: 'sql-orderby-non-grouped',
            analyzer: 'heuristic_rule',
            title: `\`ORDER BY\` gruplanmamış sütun: \`${cleanOrd}\``,
            severity: 'high',
            category: 'logic',
            line,
            snippet: getLineSnippet(lines, line),
            evidence: `GROUP BY kullanıldığında \`ORDER BY ${cleanOrd}\` çoğu SQL motorunda (PostgreSQL / MySQL ONLY_FULL_GROUP_BY) hata verir.`,
            confidence: 'high',
            isDeterministic: true,
          });
        }
      }
    }
  }

  // 5) Metin birleştirme (SQLi) kalıbı
  if (/(\+\s*\w+|\$\{[^}]+\})/.test(cleanCode)) {
    const line = lineOf('SELECT');
    findings.push({
      id: `a1-sql-concat-${line}`,
      ruleId: 'sql-injection-concat',
      analyzer: 'heuristic_rule',
      title: 'SQL sorgusunda dinamik metin birleştirme',
      severity: 'critical',
      category: 'security',
      line,
      snippet: getLineSnippet(lines, line),
      evidence: 'Sorgu içinde `+` veya `${...}` birleştirmesi tespit edildi; parametreli sorgu kullanılmalıdır.',
      confidence: 'medium',
      isDeterministic: false,
    });
  }

  return { branches };
}

function runHeuristicFallback(
  code: string,
  lines: string[],
  findings: StaticEvidenceItem[]
): void {
  const rules: Array<{
    ruleId: string;
    pattern: RegExp;
    title: string;
    severity: StaticEvidenceItem['severity'];
    category: StaticEvidenceItem['category'];
    evidence: string;
  }> = [
    {
      ruleId: 'heur-c-buffer',
      pattern: /\b(gets|strcpy|strcat|sprintf)\s*\(/,
      title: 'Güvensiz bellek kopyalama fonksiyonu (buffer overflow riski)',
      severity: 'critical',
      category: 'security',
      evidence: 'Boyut sınırı olmayan C fonksiyonu arabellek taşmasına yol açabilir (`fgets`/`snprintf`/`strncpy` önerilir).',
    },
    {
      ruleId: 'heur-php-sqli',
      pattern: /\$_(GET|POST|REQUEST)\b.*(SELECT|INSERT|UPDATE|DELETE)|(SELECT|INSERT|UPDATE|DELETE).*\$_(GET|POST|REQUEST)\b/i,
      title: 'PHP doğrulanmamış girdiyle SQL sorgusu (SQL enjeksiyon riski)',
      severity: 'critical',
      category: 'security',
      evidence: 'Kullanıcı isteği doğrudan SQL sorgusuna bağlanıyor; PDO prepared statement kullanın.',
    },
    {
      ruleId: 'heur-sql-concat',
      pattern: /(SELECT|INSERT|UPDATE|DELETE)[^;\n]*(\+\s*\w+|\$\{[^}]+\})/i,
      title: 'Olası SQL enjeksiyonu',
      severity: 'high',
      category: 'security',
      evidence: 'SQL sorgu kalıbı dinamik metin birleştirmeyle yan yana bulundu.',
    },
    {
      ruleId: 'heur-xss-html',
      pattern: /\b(innerHTML|outerHTML|document\.write)\b|dangerouslySetInnerHTML/,
      title: 'Olası XSS yüzeyi',
      severity: 'medium',
      category: 'security',
      evidence: 'Ham HTML yazma API’si metin taramasında görüldü.',
    },
    {
      ruleId: 'heur-hardcoded-secret',
      pattern: /(password|secret|api[_-]?key|token)\s*[:=]\s*["'][^"']{6,}["']/i,
      title: 'Olası sabitlenmiş gizli bilgi',
      severity: 'medium',
      category: 'security',
      evidence: 'Hassas isim taşıyan değişkene sabit dizge atanmış görünüyor.',
    },
  ];

  lines.forEach((lineText, idx) => {
    const trimmed = lineText.trim();
    if (!trimmed || /^(\/\/|#|\/\*|\*|--)/.test(trimmed)) return;
    for (const rule of rules) {
      if (rule.pattern.test(lineText)) {
        findings.push({
          id: `a1-heur-${rule.ruleId}-${idx + 1}`,
          ruleId: rule.ruleId,
          analyzer: 'heuristic_rule',
          title: rule.title,
          severity: rule.severity,
          category: rule.category,
          line: idx + 1,
          snippet:
            rule.ruleId === 'heur-hardcoded-secret'
              ? '[GİZLENDİ]'
              : getLineSnippet(lines, idx + 1),
          evidence: rule.evidence,
          confidence: 'medium',
          isDeterministic: false,
        });
      }
    }
  });
}

/**
 * A1 ana giriş noktası.
 */
export async function runA1StaticDiscovery(
  code: string,
  languageHint: string = 'auto'
): Promise<A1Output> {
  const detectedLanguage = detectLanguageServer(code, languageHint);
  const lines = code.split('\n');
  const nonEmptyLines = lines.filter((l) => l.trim().length > 0).length;
  const commentLines = lines.filter((l) => /^\s*(\/\/|#|\/\*|\*|--)/.test(l)).length;
  const findings: StaticEvidenceItem[] = [];
  const parsersUsed: string[] = [];
  const limitations: string[] = [];

  let estimatedFunctions = 0;
  let estimatedBranches = 0;
  let maxNestingDepth = 0;
  let hasSyntaxError = false;
  let hasTypeError = false;
  let supportLevel: A1Output['metrics']['supportLevel'] = 'heuristic_and_ai';
  let supportNote = '';

  if (detectedLanguage === 'JavaScript') {
    supportLevel = 'full_ast_and_exec';
    supportNote = 'Gerçek Acorn AST ayrıştırıcısı (20+ kural) ve izole Node.js test ortamı destekleniyor.';
    let codeForAst = code;

    if (hasLikelyJsx(code)) {
      try {
        const transformed = await esbuildTransform(code, { loader: 'jsx', target: 'es2022' });
        codeForAst = transformed.code;
        parsersUsed.push('esbuild_jsx');
      } catch (err) {
        hasSyntaxError = true;
        findings.push({
          id: 'a1-esbuild-jsx-err',
          ruleId: 'jsx-syntax-error',
          analyzer: 'esbuild_parse',
          title: 'JSX sözdizimi hatası',
          severity: 'critical',
          category: 'syntax',
          line: 1,
          snippet: getLineSnippet(lines, 1),
          evidence: err instanceof Error ? err.message.slice(0, 260) : String(err),
          confidence: 'high',
          isDeterministic: true,
        });
      }
    }

    if (!hasSyntaxError) {
      parsersUsed.push('acorn_ast');
      const res = analyzeJsAst(codeForAst, lines, findings);
      estimatedFunctions = res.functions;
      estimatedBranches = res.branches;
      maxNestingDepth = res.maxDepth;
      hasSyntaxError = !res.parsedOk;
    }
  } else if (detectedLanguage === 'TypeScript') {
    supportLevel = 'full_ast_and_exec';
    supportNote = 'Gerçek TypeScript (tsc --noEmit) tip denetimi, Acorn AST ve izole Node.js çalıştırma destekleniyor.';
    const isTsx = hasLikelyJsx(code);

    const tscRes = await runTypeScriptTypeCheck(code, lines, isTsx, findings);
    if (tscRes.ran) parsersUsed.push('tsc_typecheck');
    else limitations.push('tsc çalıştırıcısına ulaşılamadı; tip kontrolü atlandı.');
    hasTypeError = tscRes.hasTypeError;

    try {
      const transformed = await esbuildTransform(code, {
        loader: isTsx ? 'tsx' : 'ts',
        target: 'es2022',
      });
      parsersUsed.push('esbuild_ts', 'acorn_ast');
      const astRes = analyzeJsAst(transformed.code, lines, findings);
      estimatedFunctions = astRes.functions;
      estimatedBranches = astRes.branches;
      maxNestingDepth = astRes.maxDepth;
      hasSyntaxError = !astRes.parsedOk;
    } catch (err) {
      hasSyntaxError = true;
      const e = err as { errors?: Array<{ text: string; location?: { line: number; column: number } }>; message?: string };
      const firstErr = e.errors?.[0];
      const line = firstErr?.location?.line ?? 1;
      findings.push({
        id: `a1-esbuild-ts-${line}`,
        ruleId: 'ts-syntax-error',
        analyzer: 'esbuild_parse',
        title: 'TypeScript sözdizimi hatası',
        severity: 'critical',
        category: 'syntax',
        line,
        column: (firstErr?.location?.column ?? 0) + 1,
        snippet: getLineSnippet(lines, line),
        evidence: firstErr?.text || e.message?.slice(0, 260) || 'TypeScript ayrıştırılamadı.',
        confidence: 'high',
        isDeterministic: true,
      });
    }
  } else if (detectedLanguage === 'Python') {
    supportLevel = 'ast_and_exec';
    supportNote = 'Gerçek Python 3 ast.parse() AST analizi (13 kural) ve izole Python test ortamı destekleniyor.';
    const pyRes = await runPythonAstAnalysis(code, lines, findings);
    if (pyRes.ran) {
      parsersUsed.push('python_ast');
      estimatedFunctions = pyRes.functions;
      estimatedBranches = pyRes.branches;
      maxNestingDepth = pyRes.maxDepth;
      hasSyntaxError = pyRes.hasSyntaxError;
    } else {
      supportLevel = 'heuristic_and_ai';
      supportNote = 'python3 AST ayrıştırıcısı çalıştırılamadı; sınırlı sezgisel kurallar uygulandı.';
      limitations.push('python3 ast.parse çalıştırılamadı.');
      runHeuristicFallback(code, lines, findings);
      parsersUsed.push('heuristic_rule');
    }
  } else if (detectedLanguage === 'SQL') {
    supportLevel = 'heuristic_and_ai';
    supportNote = 'Yapısal SQL cümle analizi (GROUP BY, ORDER BY, NULL, WHERE ve SQLi) çalışıyor; tam veritabanı motoru yürütmesi yapılmaz.';
    limitations.push('SQL için yerel derleyici/AST aracı bulunmuyor; yapısal cümle kuralları uygulandı.');
    limitations.push('SQL için izole veritabanı çalıştırma ortamı bulunmadığından A5 aşaması "çalıştırılamadı" olarak işaretlenecektir.');
    parsersUsed.push('sql_clause_checker');
    const sqlRes = analyzeSqlCode(code, lines, findings);
    estimatedBranches = sqlRes.branches;
  } else if (detectedLanguage === 'JSON') {
    supportLevel = 'syntax_only';
    supportNote = 'Gerçek JSON.parse() sözdizimi doğrulaması yapılıyor; çalıştırılabilir kod değildir.';
    parsersUsed.push('json_parse');
    try {
      JSON.parse(code);
    } catch (err) {
      hasSyntaxError = true;
      const msg = err instanceof Error ? err.message : String(err);
      const posMatch = msg.match(/position\s+(\d+)/i);
      const line = posMatch ? code.slice(0, Number(posMatch[1])).split('\n').length : 1;
      findings.push({
        id: 'a1-json-syntax',
        ruleId: 'json-syntax-error',
        analyzer: 'json_parse',
        title: 'Geçersiz JSON sözdizimi',
        severity: 'critical',
        category: 'syntax',
        line,
        snippet: getLineSnippet(lines, line),
        evidence: msg,
        confidence: 'high',
        isDeterministic: true,
      });
    }
    limitations.push('JSON veri formatıdır; A5 güvenli çalıştırma aşaması uygulanmaz.');
  } else {
    supportLevel = 'heuristic_and_ai';
    supportNote = `${detectedLanguage} için bu sunucuda yerel AST ayrıştırıcı veya çalıştırıcı kurulu değildir. Sınırlı hedefli güvenlik ve sözdizimi kuralları uygulandı.`;
    limitations.push(`${detectedLanguage} için yerel derleyici/AST aracı bulunmuyor; tam statik doğrulama yapılmadı.`);
    limitations.push(`${detectedLanguage} için güvenli test çalıştırma desteklenmediğinden A5 aşaması "çalıştırılamadı" olarak işaretlenecektir.`);
    runHeuristicFallback(code, lines, findings);
    parsersUsed.push('heuristic_rule');
  }

  return {
    metrics: {
      totalLines: lines.length,
      nonEmptyLines,
      commentLines,
      estimatedFunctions,
      estimatedBranches,
      maxNestingDepth,
      detectedLanguage,
      supportLevel,
      supportNote,
      parsersUsed,
      hasSyntaxError,
      hasTypeError,
    },
    findings,
    astSummary: `${detectedLanguage} · Araçlar: ${parsersUsed.join(', ') || 'yok'} · ${findings.length} bulgu.`,
    limitations,
  };
}
