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
import ts from 'typescript';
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

function isInsideLoopStatement(ancestors: GenericAstNode[]): boolean {
  for (let i = ancestors.length - 2; i >= 0; i--) {
    const t = ancestors[i].type;
    if (
      t === 'ForStatement' ||
      t === 'ForInStatement' ||
      t === 'ForOfStatement' ||
      t === 'WhileStatement' ||
      t === 'DoWhileStatement'
    ) {
      return true;
    }
    if (
      t === 'FunctionDeclaration' ||
      t === 'FunctionExpression' ||
      t === 'ArrowFunctionExpression'
    ) {
      // Yalnızca doğrudan döngü içinde değil, dizi iterasyon callback'i içindeyse de yakalamak yerine
      // fonksiyon sınırında dur (yanlış pozitifleri azaltır)
      return false;
    }
  }
  return false;
}

function nodeReferencesReqInput(node: GenericAstNode | null | undefined): boolean {
  if (!node) return false;
  let found = false;
  try {
    walk.simple(node as unknown as acorn.Node, {
      MemberExpression(mNode) {
        const m = mNode as unknown as GenericAstNode;
        const obj = m.object as GenericAstNode | undefined;
        const prop = m.property as GenericAstNode | undefined;
        if (
          obj?.type === 'Identifier' &&
          obj.name === 'req' &&
          prop?.type === 'Identifier' &&
          ['query', 'body', 'params', 'headers'].includes(String(prop.name))
        ) {
          found = true;
        }
      },
    });
  } catch {
    return false;
  }
  return found;
}

function getSecurityContextName(ancestors: GenericAstNode[]): string | null {
  const secRe = /(token|secret|password|passwd|otp|api_?key|private_?key|session|nonce|salt|auth)/i;
  for (let i = ancestors.length - 2; i >= 0; i--) {
    const anc = ancestors[i];
    if (anc.type === 'VariableDeclarator') {
      const id = anc.id as GenericAstNode | undefined;
      if (id?.type === 'Identifier' && typeof id.name === 'string' && secRe.test(id.name)) {
        return id.name;
      }
    }
    if (anc.type === 'Property') {
      const key = anc.key as GenericAstNode | undefined;
      if (key?.type === 'Identifier' && typeof key.name === 'string' && secRe.test(key.name)) {
        return key.name;
      }
    }
    if (anc.type === 'AssignmentExpression') {
      const left = anc.left as GenericAstNode | undefined;
      if (left?.type === 'Identifier' && typeof left.name === 'string' && secRe.test(left.name)) {
        return left.name;
      }
    }
    if (anc.type === 'FunctionDeclaration' || anc.type === 'FunctionExpression') {
      const id = anc.id as GenericAstNode | undefined;
      if (id?.type === 'Identifier' && typeof id.name === 'string' && secRe.test(id.name)) {
        return id.name;
      }
    }
  }
  return null;
}

function isRiskyReDosPattern(pattern: string): boolean {
  // İç içe niceleyiciler: (a+)+, (.*)*, (\w+)+, ([a-z]+)+, (a|aa)+
  if (/\([^()]*[+*][^()]*\)\s*[+*{]/.test(pattern)) return true;
  if (/\([^()]*\|[^()]*\)\s*[+*{]/.test(pattern) && /\.\*/.test(pattern)) return true;
  if (/(\.\*|\.\+){2,}/.test(pattern)) return true;
  return false;
}

function hasCaseExit(consequent: GenericAstNode[]): boolean {
  for (const stmt of consequent) {
    if (
      stmt.type === 'BreakStatement' ||
      stmt.type === 'ReturnStatement' ||
      stmt.type === 'ThrowStatement' ||
      stmt.type === 'ContinueStatement'
    ) {
      return true;
    }
    if (stmt.type === 'BlockStatement' && Array.isArray(stmt.body)) {
      if (hasCaseExit(stmt.body as GenericAstNode[])) return true;
    }
  }
  return false;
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
  const asyncFnNames = new Set<string>();

  try {
    walk.simple(ast, {
      FunctionDeclaration(node) {
        const n = node as unknown as GenericAstNode;
        const id = n.id as GenericAstNode | undefined;
        if (n.async === true && id?.type === 'Identifier' && typeof id.name === 'string') {
          asyncFnNames.add(id.name);
        }
      },
      VariableDeclarator(node) {
        const n = node as unknown as GenericAstNode;
        const id = n.id as GenericAstNode | undefined;
        const init = n.init as GenericAstNode | undefined;
        if (
          id?.type === 'Identifier' &&
          typeof id.name === 'string' &&
          (init?.type === 'ArrowFunctionExpression' || init?.type === 'FunctionExpression') &&
          init.async === true
        ) {
          asyncFnNames.add(id.name);
        }
      },
    });
  } catch {
    // Ön tarama atlanırsa devam et
  }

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
        if (keyName === 'dangerouslySetInnerHTML') {
          pushUnique({
            id: `a1-jsx-danger-html-${line}`,
            ruleId: 'jsx-dangerously-set-innerhtml',
            analyzer: 'acorn_ast',
            title: 'JSX içinde güvensiz `dangerouslySetInnerHTML` kullanımı',
            severity: 'high',
            category: 'security',
            line,
            snippet: getLineSnippet(originalLines, line),
            evidence: '`dangerouslySetInnerHTML` doğrudan DOM’a ham HTML yazar; doğrulanmamış veride XSS açığı oluşturur.',
            confidence: 'high',
            isDeterministic: true,
          });
        }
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
      if (
        test?.type === 'BinaryExpression' &&
        (test.operator === '&' || test.operator === '|') &&
        (test.left as GenericAstNode | undefined)?.type !== 'Literal' &&
        (test.right as GenericAstNode | undefined)?.type !== 'Literal'
      ) {
        const line = test.loc?.start.line ?? n.loc?.start.line ?? 1;
        const suggested = test.operator === '&' ? '&&' : '||';
        pushUnique({
          id: `a1-bitwise-cond-${line}`,
          ruleId: 'bitwise-in-condition',
          analyzer: 'acorn_ast',
          title: `Koşul içinde mantıksal yerine bitsel operatör (\`${test.operator}\`)`,
          severity: 'high',
          category: 'logic',
          line,
          column: (test.loc?.start.column ?? 0) + 1,
          snippet: getLineSnippet(originalLines, line),
          evidence: `\`if (...)\` testinde \`${suggested}\` yerine bitsel \`${test.operator}\` kullanılmış; kısa devre (short-circuit) çalışmaz.`,
          confidence: 'high',
          isDeterministic: true,
        });
      }
      if (test?.type === 'Literal' && typeof test.value === 'boolean') {
        const line = test.loc?.start.line ?? n.loc?.start.line ?? 1;
        pushUnique({
          id: `a1-const-cond-${line}`,
          ruleId: 'constant-condition',
          analyzer: 'acorn_ast',
          title: `Sabit boolean koşul (\`if (${String(test.value)})\`)`,
          severity: 'medium',
          category: 'logic',
          line,
          snippet: getLineSnippet(originalLines, line),
          evidence: `Koşul her zaman \`${String(test.value)}\` değerini alır; diğer dal ölü koda dönüşür.`,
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
    SwitchStatement(node) {
      const n = node as unknown as GenericAstNode;
      const cases = Array.isArray(n.cases) ? (n.cases as GenericAstNode[]) : [];
      const seenValues = new Map<string, number>();

      for (let i = 0; i < cases.length; i++) {
        const sc = cases[i];
        const test = sc.test as GenericAstNode | null | undefined;
        const line = sc.loc?.start.line ?? 1;

        if (test && test.type === 'Literal') {
          const key = `${typeof test.value}:${String(test.value)}`;
          if (seenValues.has(key)) {
            pushUnique({
              id: `a1-dup-case-${line}`,
              ruleId: 'duplicate-switch-case',
              analyzer: 'acorn_ast',
              title: `\`switch\` içinde tekrarlanan \`case ${JSON.stringify(test.value)}\``,
              severity: 'high',
              category: 'bug',
              line,
              snippet: getLineSnippet(originalLines, line),
              evidence: `Aynı değer ${seenValues.get(key)}. satırda zaten ele alındı; bu dal hiçbir zaman çalışmaz.`,
              confidence: 'high',
              isDeterministic: true,
            });
          } else {
            seenValues.set(key, line);
          }
        }

        const consequent = Array.isArray(sc.consequent) ? (sc.consequent as GenericAstNode[]) : [];
        const isLastCase = i === cases.length - 1;
        if (!isLastCase && consequent.length > 0 && !hasCaseExit(consequent)) {
          pushUnique({
            id: `a1-missing-break-${line}`,
            ruleId: 'missing-break-switch',
            analyzer: 'acorn_ast',
            title: '`switch` dalında eksik `break` (fall-through riski)',
            severity: 'medium',
            category: 'bug',
            line,
            snippet: getLineSnippet(originalLines, line),
            evidence: 'Dolu `case` bloğunda `break`/`return`/`throw` bulunamadı; yürütme bir sonraki dala sızar.',
            confidence: 'high',
            isDeterministic: true,
          });
        }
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
        const propNode = left.property as GenericAstNode | undefined;
        const propName = propNode?.name;
        const propLiteral = propNode?.type === 'Literal' ? String(propNode.value) : null;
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

        const objNode = left.object as GenericAstNode | undefined;
        const objPropNode =
          objNode?.type === 'MemberExpression'
            ? (objNode.property as GenericAstNode | undefined)
            : undefined;
        const objPropName = String(objPropNode?.name ?? '');
        const objPropLiteral = objPropNode?.type === 'Literal' ? String(objPropNode.value) : null;
        const objParentProp =
          objNode?.type === 'MemberExpression' &&
          (objNode.object as GenericAstNode | undefined)?.type === 'MemberExpression'
            ? String(
                (
                  ((objNode.object as GenericAstNode).property as GenericAstNode | undefined)?.name ??
                  ''
                )
              )
            : '';
        const isProtoAccess =
          propName === '__proto__' ||
          propLiteral === '__proto__' ||
          objPropName === '__proto__' ||
          objPropLiteral === '__proto__' ||
          (objPropName === 'prototype' && objParentProp === 'constructor') ||
          (propName === 'prototype' && objPropName === 'constructor');
        if (isProtoAccess) {
          pushUnique({
            id: `a1-proto-pollution-${line}`,
            ruleId: 'prototype-pollution',
            analyzer: 'acorn_ast',
            title: 'Prototip kirliliği (Prototype Pollution) riski',
            severity: 'critical',
            category: 'security',
            line,
            snippet: getLineSnippet(originalLines, line),
            evidence: '`__proto__` veya `constructor.prototype` üzerinde doğrudan değişiklik tüm nesneleri etkiler.',
            confidence: 'high',
            isDeterministic: true,
          });
        }
      }
    },
    MemberExpression(node) {
      const n = node as unknown as GenericAstNode;
      if (n.computed) {
        const prop = n.property as GenericAstNode | undefined;
        const obj = n.object as GenericAstNode | undefined;
        if (
          prop?.type === 'UnaryExpression' &&
          prop.operator === '-' &&
          (prop.argument as GenericAstNode | undefined)?.type === 'Literal' &&
          typeof (prop.argument as GenericAstNode).value === 'number' &&
          Number((prop.argument as GenericAstNode).value) > 0
        ) {
          const line = n.loc?.start.line ?? 1;
          const idxVal = Number((prop.argument as GenericAstNode).value);
          pushUnique({
            id: `a1-neg-index-${line}`,
            ruleId: 'negative-array-index',
            analyzer: 'acorn_ast',
            title: `Negatif dizi indeksi (\`[-${idxVal}]\`)`,
            severity: 'medium',
            category: 'bug',
            line,
            snippet: getLineSnippet(originalLines, line),
            evidence: `JavaScript'te \`arr[-${idxVal}]\` sondan eleman getirmez, her zaman \`undefined\` döner; \`arr.at(-${idxVal})\` kullanılmalıdır.`,
            confidence: 'high',
            isDeterministic: true,
          });
        }

        if (
          obj?.type === 'Identifier' &&
          typeof obj.name === 'string' &&
          prop?.type === 'MemberExpression' &&
          (prop.object as GenericAstNode | undefined)?.type === 'Identifier' &&
          (prop.object as GenericAstNode).name === obj.name &&
          (prop.property as GenericAstNode | undefined)?.name === 'length'
        ) {
          const line = n.loc?.start.line ?? 1;
          pushUnique({
            id: `a1-arr-len-idx-${line}`,
            ruleId: 'off-by-one-array-index',
            analyzer: 'acorn_ast',
            title: `Dizi uzunluğuyla doğrudan indeksleme (\`${obj.name}[${obj.name}.length]\`)`,
            severity: 'high',
            category: 'bug',
            line,
            snippet: getLineSnippet(originalLines, line),
            evidence: `Diziler 0 tabanlı olduğu için \`${obj.name}[${obj.name}.length]\` her zaman \`undefined\` döner; \`${obj.name}[${obj.name}.length - 1]\` veya \`.at(-1)\` kullanılmalıdır.`,
            confidence: 'high',
            isDeterministic: true,
          });
        }
      }
    },
    Literal(node) {
      const n = node as unknown as GenericAstNode & { regex?: { pattern: string; flags: string } };
      if (n.regex?.pattern && isRiskyReDosPattern(n.regex.pattern)) {
        const line = n.loc?.start.line ?? 1;
        pushUnique({
          id: `a1-redos-${line}`,
          ruleId: 'redos-risk',
          analyzer: 'acorn_ast',
          title: 'ReDoS riski taşıyan düzenli ifade (iç içe niceleyici)',
          severity: 'medium',
          category: 'security',
          line,
          snippet: getLineSnippet(originalLines, line),
          evidence: `/${n.regex.pattern}/${n.regex.flags} ifadesindeki iç içe niceleyiciler kötü niyetli girdide üstel geri izlemeye yol açabilir.`,
          confidence: 'medium',
          isDeterministic: true,
        });
      }
    },
    CallExpression(node, _state, ancestors) {
      const n = node as unknown as GenericAstNode;
      const callee = n.callee as GenericAstNode | undefined;
      const args = Array.isArray(n.arguments) ? (n.arguments as GenericAstNode[]) : [];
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

      if (callee?.type === 'Identifier' && callee.name === 'parseInt' && args.length === 1) {
        pushUnique({
          id: `a1-parseint-radix-${line}`,
          ruleId: 'parseint-missing-radix',
          analyzer: 'acorn_ast',
          title: '`parseInt()` çağrısında taban (radix) belirtilmemiş',
          severity: 'low',
          category: 'bug',
          line,
          snippet: getLineSnippet(originalLines, line),
          evidence: 'Onluk taban varsayımı için `parseInt(deger, 10)` kullanımı önerilir.',
          confidence: 'medium',
          isDeterministic: true,
        });
      }

      // Komut enjeksiyonu: exec("ls " + userInput) / child_process.execSync(`ping ${host}`)
      const directExecName = callee?.type === 'Identifier' ? String(callee.name) : null;
      const memberExecName =
        callee?.type === 'MemberExpression'
          ? String((callee.property as GenericAstNode | undefined)?.name ?? '')
          : null;
      const memberExecObj =
        callee?.type === 'MemberExpression'
          ? String((callee.object as GenericAstNode | undefined)?.name ?? '')
          : '';
      const isDirectExec = directExecName === 'exec' || directExecName === 'execSync';
      const isChildProcExec =
        (memberExecName === 'exec' || memberExecName === 'execSync') &&
        ['child_process', 'cp', 'childProcess'].includes(memberExecObj);
      if (
        (isDirectExec || isChildProcExec) &&
        args.length > 0 &&
        !(args[0].type === 'Literal' && typeof args[0].value === 'string')
      ) {
        pushUnique({
          id: `a1-cmd-exec-${line}`,
          ruleId: 'command-injection-exec',
          analyzer: 'acorn_ast',
          title: `Dinamik kabuk komutu (${directExecName || memberExecName}) — Komut enjeksiyon riski`,
          severity: 'critical',
          category: 'security',
          line,
          snippet: getLineSnippet(originalLines, line),
          evidence: 'Dinamik argümanla kabuk komutu çalıştırılıyor; `execFile`/`spawn` argüman dizisi kullanılmalıdır.',
          confidence: 'high',
          isDeterministic: true,
        });
      }

      // Eksik await kontrolü: aynı dosyada tanımlı async fonksiyon async bağlamda await/return/.then olmadan çağrılmışsa
      if (callee?.type === 'Identifier' && asyncFnNames.has(String(callee.name))) {
        const parent = ancestors[ancestors.length - 2] as unknown as GenericAstNode | undefined;
        const isAwaited = parent?.type === 'AwaitExpression';
        const isReturned = parent?.type === 'ReturnStatement' || parent?.type === 'ArrowFunctionExpression';
        const isChained =
          parent?.type === 'MemberExpression' &&
          ['then', 'catch', 'finally'].includes(String((parent.property as GenericAstNode | undefined)?.name ?? ''));
        const isInPromiseCombinator = ancestors.some((a) => {
          const aNode = a as unknown as GenericAstNode;
          const aCallee = aNode.callee as GenericAstNode | undefined;
          return (
            aNode.type === 'CallExpression' &&
            aCallee?.type === 'MemberExpression' &&
            (aCallee.object as GenericAstNode | undefined)?.name === 'Promise'
          );
        });
        let enclosingAsync = false;
        for (let idx = ancestors.length - 2; idx >= 0; idx--) {
          const anc = ancestors[idx] as unknown as GenericAstNode;
          if (
            anc.type === 'FunctionDeclaration' ||
            anc.type === 'FunctionExpression' ||
            anc.type === 'ArrowFunctionExpression'
          ) {
            enclosingAsync = anc.async === true;
            break;
          }
        }
        if (enclosingAsync && !isAwaited && !isReturned && !isChained && !isInPromiseCombinator) {
          pushUnique({
            id: `a1-missing-await-${line}`,
            ruleId: 'missing-await',
            analyzer: 'acorn_ast',
            title: `Asenkron \`${callee.name}()\` çağrısında eksik \`await\``,
            severity: 'high',
            category: 'logic',
            line,
            snippet: getLineSnippet(originalLines, line),
            evidence: `\`${callee.name}\` bu dosyada \`async\` tanımlanmış ancak sonuç beklenmeden devam ediliyor (Promise nesnesi/yarış durumu).`,
            confidence: 'high',
            isDeterministic: true,
          });
        }
      }

      // SSRF: fetch(req.query.url) / fetch(req.body.url)
      if (callee?.type === 'Identifier' && callee.name === 'fetch' && args.length > 0 && nodeReferencesReqInput(args[0])) {
        pushUnique({
          id: `a1-ssrf-fetch-${line}`,
          ruleId: 'ssrf-unvalidated-fetch',
          analyzer: 'acorn_ast',
          title: 'Doğrulanmamış URL ile sunucu isteği (SSRF riski)',
          severity: 'high',
          category: 'security',
          line,
          snippet: getLineSnippet(originalLines, line),
          evidence: 'Kullanıcı isteğinden (`req.*`) gelen URL doğrudan `fetch()` çağrısına iletilmiş (iç ağ/metadata erişim riski).',
          confidence: 'high',
          isDeterministic: true,
        });
      }

      if (callee?.type === 'Identifier' && callee.name === 'createHash' && args.length > 0) {
        const algo = args[0].type === 'Literal' ? String(args[0].value).toLowerCase() : '';
        if (algo === 'md5' || algo === 'sha1') {
          pushUnique({
            id: `a1-weak-hash-${line}`,
            ruleId: 'weak-crypto-hash',
            analyzer: 'acorn_ast',
            title: `Zayıf kriptografik özet algoritması (\`${algo}\`)`,
            severity: 'medium',
            category: 'security',
            line,
            snippet: getLineSnippet(originalLines, line),
            evidence: `\`${algo}\` çakışma (collision) saldırılarına karşı kırıktır; \`sha256\` veya parola için \`scrypt\` kullanılmalıdır.`,
            confidence: 'high',
            isDeterministic: true,
          });
        }
      }

      if (callee?.type === 'MemberExpression') {
        const objName = (callee.object as GenericAstNode | undefined)?.name;
        const propName = (callee.property as GenericAstNode | undefined)?.name;

        if (propName === 'createHash' && args.length > 0) {
          const algo = args[0].type === 'Literal' ? String(args[0].value).toLowerCase() : '';
          if (algo === 'md5' || algo === 'sha1') {
            pushUnique({
              id: `a1-weak-hash-${line}`,
              ruleId: 'weak-crypto-hash',
              analyzer: 'acorn_ast',
              title: `Zayıf kriptografik özet algoritması (\`${algo}\`)`,
              severity: 'medium',
              category: 'security',
              line,
              snippet: getLineSnippet(originalLines, line),
              evidence: `\`${algo}\` çakışma saldırılarına karşı güvenli değildir; \`sha256\` veya parola için \`scrypt\`/\`argon2\` tercih edilmelidir.`,
              confidence: 'high',
              isDeterministic: true,
            });
          }
        }

        if (objName === 'Math' && propName === 'random') {
          const secCtx = getSecurityContextName(ancestors as unknown as GenericAstNode[]);
          if (secCtx) {
            pushUnique({
              id: `a1-math-random-sec-${line}`,
              ruleId: 'math-random-security',
              analyzer: 'acorn_ast',
              title: `Güvenlik bağlamında (\`${secCtx}\`) \`Math.random()\` kullanımı`,
              severity: 'high',
              category: 'security',
              line,
              snippet: getLineSnippet(originalLines, line),
              evidence: '`Math.random()` kriptografik olarak tahmin edilebilirdir; `crypto.randomBytes` / `crypto.randomUUID` kullanılmalıdır.',
              confidence: 'high',
              isDeterministic: true,
            });
          }
        }

        if (
          objName === 'fs' &&
          typeof propName === 'string' &&
          ['readFile', 'readFileSync', 'writeFile', 'writeFileSync', 'unlink', 'unlinkSync', 'createReadStream'].includes(propName) &&
          args.length > 0 &&
          nodeReferencesReqInput(args[0])
        ) {
          pushUnique({
            id: `a1-path-traversal-${line}`,
            ruleId: 'path-traversal',
            analyzer: 'acorn_ast',
            title: `Dosya yolunda doğrulanmamış istek girdisi (\`fs.${propName}\`)`,
            severity: 'high',
            category: 'security',
            line,
            snippet: getLineSnippet(originalLines, line),
            evidence: 'Kullanıcı kontrollü `req.*` değeri doğrudan dosya sistemi yoluna veriliyor (`../` dizin aşımı riski).',
            confidence: 'high',
            isDeterministic: true,
          });
        }

        if (
          objName === 'res' &&
          propName === 'redirect' &&
          args.length > 0 &&
          (nodeReferencesReqInput(args[0]) || (args[1] && nodeReferencesReqInput(args[1])))
        ) {
          pushUnique({
            id: `a1-open-redirect-${line}`,
            ruleId: 'open-redirect',
            analyzer: 'acorn_ast',
            title: 'Doğrulanmamış yönlendirme hedefi (Open Redirect riski)',
            severity: 'high',
            category: 'security',
            line,
            snippet: getLineSnippet(originalLines, line),
            evidence: '`res.redirect()` hedefi doğrudan `req.*` girdisinden alınıyor; izin listesiyle doğrulanmalıdır.',
            confidence: 'high',
            isDeterministic: true,
          });
        }

        if (propName === 'sort' && args.length === 0) {
          pushUnique({
            id: `a1-sort-lex-${line}`,
            ruleId: 'array-sort-lexicographic',
            analyzer: 'acorn_ast',
            title: 'Karşılaştırıcısız `.sort()` çağrısı (sözlüksel sıralama)',
            severity: 'medium',
            category: 'bug',
            line,
            snippet: getLineSnippet(originalLines, line),
            evidence: '`.sort()` argümansız çağrıldığında elemanları metin gibi sıralar (`[10, 2]` -> `[10, 2]`).',
            confidence: 'medium',
            isDeterministic: true,
          });
        }

        if (
          (propName === 'includes' || propName === 'indexOf' || propName === 'find') &&
          isInsideLoopStatement(ancestors as unknown as GenericAstNode[])
        ) {
          pushUnique({
            id: `a1-nested-lookup-${line}`,
            ruleId: 'nested-array-lookup-perf',
            analyzer: 'acorn_ast',
            title: `Döngü içinde \`.${propName}()\` araması (O(n²) performans riski)`,
            severity: 'medium',
            category: 'performance',
            line,
            snippet: getLineSnippet(originalLines, line),
            evidence: `Döngü içinde her turda doğrusal \`.${propName}()\` taraması yapılıyor; \`Set\` veya \`Map\` ile O(1) arama önerilir.`,
            confidence: 'medium',
            isDeterministic: true,
          });
        }

        if (propName === 'forEach' && args.length > 0) {
          const cb = args[0];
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

        if (
          objName === 'console' &&
          typeof propName === 'string' &&
          ['log', 'info', 'debug', 'warn', 'error'].includes(propName)
        ) {
          const secretArg = args.find(
            (a) =>
              a.type === 'Identifier' &&
              typeof a.name === 'string' &&
              /(password|passwd|secret|api_?key|private_?key|token)/i.test(a.name) &&
              !/(count|len|length|size|index|idx|valid|ok|exists|prefix)$/i.test(a.name)
          );
          if (secretArg) {
            pushUnique({
              id: `a1-console-secret-${line}`,
              ruleId: 'console-log-secret',
              analyzer: 'acorn_ast',
              title: `Günlüğe hassas veri (\`${String(secretArg.name)}\`) yazdırılması`,
              severity: 'medium',
              category: 'security',
              line,
              snippet: getLineSnippet(originalLines, line),
              evidence: `\`console.${propName}()\` çağrısına doğrudan hassas değişken (\`${String(secretArg.name)}\`) verilmiş; log dosyalarına sızabilir.`,
              confidence: 'high',
              isDeterministic: true,
            });
          }
        }

        if (propName === 'then') {
          const parent = ancestors[ancestors.length - 2] as unknown as GenericAstNode | undefined;
          const grandParent = ancestors[ancestors.length - 3] as unknown as GenericAstNode | undefined;
          const hasCatchChain =
            parent?.type === 'MemberExpression' &&
            ['catch', 'finally'].includes(String((parent.property as GenericAstNode | undefined)?.name ?? ''));
          const isStandaloneStmt = parent?.type === 'ExpressionStatement';
          const isInTryOrReturned =
            isInsideTryStatement(ancestors as unknown as GenericAstNode[]) ||
            parent?.type === 'ReturnStatement' ||
            parent?.type === 'AwaitExpression' ||
            grandParent?.type === 'AwaitExpression';
          if (isStandaloneStmt && !hasCatchChain && !isInTryOrReturned) {
            pushUnique({
              id: `a1-unhandled-then-${line}`,
              ruleId: 'promise-unhandled-then',
              analyzer: 'acorn_ast',
              title: '`.catch()` içermeyen bağımsız `.then()` Promise zinciri',
              severity: 'medium',
              category: 'logic',
              line,
              snippet: getLineSnippet(originalLines, line),
              evidence: 'Promise zinciri `.catch(...)` veya `try/await` ile korunmuyor; reddedilen hatalar yakalanmaz.',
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
      const args = Array.isArray(n.arguments) ? (n.arguments as GenericAstNode[]) : [];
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
      if (
        callee?.type === 'Identifier' &&
        callee.name === 'Promise' &&
        args.length > 0 &&
        (args[0].type === 'ArrowFunctionExpression' || args[0].type === 'FunctionExpression') &&
        args[0].async === true
      ) {
        const line = n.loc?.start.line ?? 1;
        pushUnique({
          id: `a1-async-promise-exec-${line}`,
          ruleId: 'async-promise-executor',
          analyzer: 'acorn_ast',
          title: '`new Promise(async ...)` yürütücü hatası',
          severity: 'high',
          category: 'bug',
          line,
          snippet: getLineSnippet(originalLines, line),
          evidence: '`Promise` yapıcısına `async` yürütücü verilmiş; içindeki fırlatılan hatalar Promise tarafından yakalanmaz ve anti-pattern oluşturur.',
          confidence: 'high',
          isDeterministic: true,
        });
      }
    },
    UnaryExpression(node) {
      const n = node as unknown as GenericAstNode;
      const arg = n.argument as GenericAstNode | undefined;
      if (n.operator === 'delete' && arg?.type === 'MemberExpression' && arg.computed === true) {
        const prop = arg.property as GenericAstNode | undefined;
        const isNumericIdx =
          (prop?.type === 'Literal' && typeof prop.value === 'number') ||
          (prop?.type === 'Identifier' && /^(i|j|k|idx|index|indeks|pos|sira|konum)$/i.test(String(prop.name ?? '')));
        if (isNumericIdx) {
          const line = n.loc?.start.line ?? 1;
          pushUnique({
            id: `a1-array-delete-${line}`,
            ruleId: 'array-delete-operator',
            analyzer: 'acorn_ast',
            title: 'Dizi elemanı üzerinde `delete` operatörü kullanımı',
            severity: 'medium',
            category: 'bug',
            line,
            snippet: getLineSnippet(originalLines, line),
            evidence: '`delete dizi[i]` dizi uzunluğunu küçültmez, geride `undefined` boşluğu bırakır; `.splice()` veya `.filter()` kullanılmalıdır.',
            confidence: 'high',
            isDeterministic: true,
          });
        }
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

function runProgrammaticTypeCheck(
  code: string,
  fileName: string,
  originalLines: string[],
  isTsx: boolean,
  findings: StaticEvidenceItem[]
): { hasTypeError: boolean; ran: boolean } {
  const compilerOptions: ts.CompilerOptions = {
    strict: true,
    noEmit: true,
    skipLibCheck: true,
    target: ts.ScriptTarget.ES2022,
    module: ts.ModuleKind.ESNext,
    moduleResolution: ts.ModuleResolutionKind.Bundler,
    jsx: isTsx ? ts.JsxEmit.ReactJSX : ts.JsxEmit.None,
    types: [],
  };

  const host = ts.createCompilerHost(compilerOptions, true);
  const origGetSourceFile = host.getSourceFile.bind(host);
  const origFileExists = host.fileExists.bind(host);
  const normalizedTarget = path.resolve(fileName);

  host.fileExists = (f) => path.resolve(f) === normalizedTarget || origFileExists(f);
  host.getSourceFile = (f, languageVersion, onError, shouldCreateNew) => {
    if (path.resolve(f) === normalizedTarget) {
      return ts.createSourceFile(f, code, languageVersion, true);
    }
    return origGetSourceFile(f, languageVersion, onError, shouldCreateNew);
  };

  const program = ts.createProgram([fileName], compilerOptions, host);
  const hasLib = program.getSourceFiles().some((sf) => /lib(\.[^/\\]+)?\.d\.ts$/i.test(sf.fileName));
  const diagnostics = ts.getPreEmitDiagnostics(program);

  let count = 0;
  for (const diag of diagnostics) {
    if (!diag.file || path.resolve(diag.file.fileName) !== normalizedTarget) continue;
    // Serverless paketlemede lib.*.d.ts yoksa global tip yokluğu (TS2318/TS2584/TS2580) yalancı pozitiflerini atla
    if (!hasLib && (diag.code === 2318 || diag.code === 2584 || diag.code === 2580)) continue;
    if (diag.start === undefined) continue;
    const pos = diag.file.getLineAndCharacterOfPosition(diag.start);
    const line = pos.line + 1;
    const column = pos.character + 1;
    const codeId = `TS${diag.code}`;
    const msg = ts.flattenDiagnosticMessageText(diag.messageText, ' ');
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
    if (count >= 15) break;
  }

  return { hasTypeError: count > 0, ran: true };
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
    let hasTscBin = false;
    try {
      await fs.access(tscBin);
      hasTscBin = true;
    } catch {
      hasTscBin = false;
    }

    if (!hasTscBin) {
      return runProgrammaticTypeCheck(code, filePath, originalLines, isTsx, findings);
    }

    await fs.writeFile(filePath, code, 'utf8');
    const args = [
      filePath,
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
      const e = err as { code?: string | number; stdout?: string; stderr?: string };
      const output = `${e.stdout ?? ''}\n${e.stderr ?? ''}`.trim();
      if (e.code === 'ENOENT' || !output || /error TS5023:/i.test(output)) {
        return runProgrammaticTypeCheck(code, filePath, originalLines, isTsx, findings);
      }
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

      if (count === 0) {
        return runProgrammaticTypeCheck(code, filePath, originalLines, isTsx, findings);
      }

      return { hasTypeError: count > 0, ran: true };
    }
  } catch {
    try {
      return runProgrammaticTypeCheck(code, filePath, originalLines, isTsx, findings);
    } catch {
      return { hasTypeError: false, ran: false };
    }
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

    if isinstance(node, ast.Assert):
        test_src = ast.unparse(node.test) if hasattr(ast, "unparse") else ""
        if re.search(r"(password|auth|token|admin|role|permission)", test_src, re.I):
            result["issues"].append({
                "ruleId": "py-assert-security",
                "title": "Güvenlik/yetki kontrolünde assert kullanımı",
                "severity": "low",
                "category": "security",
                "line": int(node.lineno),
                "evidence": "Python '-O' optimizasyon modunda assert ifadeleri tamamen devre dışı bırakılır.",
                "confidence": "medium"
            })

    if isinstance(node, ast.Call):
        # hashlib.md5 / hashlib.sha1
        if isinstance(node.func, ast.Attribute) and node.func.attr in ("md5", "sha1") and isinstance(node.func.value, ast.Name) and node.func.value.id == "hashlib":
            result["issues"].append({
                "ruleId": "py-weak-hash",
                "title": f"Zayıf özet algoritması (hashlib.{node.func.attr})",
                "severity": "medium",
                "category": "security",
                "line": int(node.lineno),
                "evidence": f"hashlib.{node.func.attr} çakışma saldırılarına açıktır; sha256 veya pbkdf2_hmac kullanılmalıdır.",
                "confidence": "high"
            })
        # pickle.load / pickle.loads
        if isinstance(node.func, ast.Attribute) and node.func.attr in ("load", "loads") and isinstance(node.func.value, ast.Name) and node.func.value.id == "pickle":
            result["issues"].append({
                "ruleId": "py-pickle-unsafe",
                "title": f"Güvensiz deserializasyon (pickle.{node.func.attr})",
                "severity": "critical",
                "category": "security",
                "line": int(node.lineno),
                "evidence": "Güvenilmeyen pickle verisi yüklenirken rastgele kod çalıştırabilir (RCE); JSON kullanılmalıdır.",
                "confidence": "high"
            })
        # yaml.load without SafeLoader
        if isinstance(node.func, ast.Attribute) and node.func.attr == "load" and isinstance(node.func.value, ast.Name) and node.func.value.id == "yaml":
            has_safe_loader = any(
                kw.arg == "Loader" and "SafeLoader" in (ast.unparse(kw.value) if hasattr(ast, "unparse") else "")
                for kw in node.keywords
            )
            if not has_safe_loader:
                result["issues"].append({
                    "ruleId": "py-pickle-unsafe",
                    "title": "Güvensiz yaml.load() (SafeLoader eksik)",
                    "severity": "critical",
                    "category": "security",
                    "line": int(node.lineno),
                    "evidence": "Loader=SafeLoader olmadan yaml.load() rastgele Python nesnesi oluşturabilir; yaml.safe_load() kullanılmalıdır.",
                    "confidence": "high"
                })
        # requests.get/post without timeout or verify=False
        if isinstance(node.func, ast.Attribute) and node.func.attr in ("get", "post", "put", "delete", "patch", "head", "request") and isinstance(node.func.value, ast.Name) and node.func.value.id == "requests":
            has_timeout = any(kw.arg == "timeout" for kw in node.keywords)
            if not has_timeout:
                result["issues"].append({
                    "ruleId": "py-requests-no-timeout",
                    "title": f"Zaman aşımı olmayan HTTP isteği (requests.{node.func.attr})",
                    "severity": "medium",
                    "category": "bug",
                    "line": int(node.lineno),
                    "evidence": "timeout=... verilmediğinde yanıt vermeyen sunucular iş parçacığını süresiz kilitleyebilir.",
                    "confidence": "high"
                })
            for kw in node.keywords:
                if kw.arg == "verify" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                    result["issues"].append({
                        "ruleId": "py-requests-verify-false",
                        "title": "TLS sertifika doğrulaması kapatılmış (verify=False)",
                        "severity": "high",
                        "category": "security",
                        "line": int(node.lineno),
                        "evidence": "verify=False SSL/TLS sertifika kontrolünü devre dışı bırakarak ortadaki adam (MITM) saldırısına kapı açar.",
                        "confidence": "high"
                    })
        # tempfile.mktemp
        if isinstance(node.func, ast.Attribute) and node.func.attr == "mktemp" and isinstance(node.func.value, ast.Name) and node.func.value.id == "tempfile":
            result["issues"].append({
                "ruleId": "py-tempfile-mktemp",
                "title": "Güvensiz geçici dosya (tempfile.mktemp)",
                "severity": "high",
                "category": "security",
                "line": int(node.lineno),
                "evidence": "tempfile.mktemp() yarış durumu (TOCTOU) oluşturur; tempfile.NamedTemporaryFile veya mkdtemp kullanılmalıdır.",
                "confidence": "high"
            })

# 'with' bağlamında olmayan open() çağrıları
with_open_ids = set()
for node in ast.walk(tree):
    if isinstance(node, (ast.With, ast.AsyncWith)):
        for item in node.items:
            if isinstance(item.context_expr, ast.Call) and isinstance(item.context_expr.func, ast.Name) and item.context_expr.func.id == "open":
                with_open_ids.add(id(item.context_expr))

for node in ast.walk(tree):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "open" and id(node) not in with_open_ids:
        result["issues"].append({
            "ruleId": "py-open-without-with",
            "title": "'with' bloğu olmadan open() kullanımı",
            "severity": "medium",
            "category": "bug",
            "line": int(node.lineno),
            "evidence": "Hata oluşursa dosya tanıtıcısı (file descriptor) açık kalabilir; 'with open(...) as f:' kullanılmalıdır.",
            "confidence": "medium"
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
  } else if (detectedLanguage === 'HTML') {
    supportLevel = 'full_ast_and_exec';
    supportNote = 'HTML içindeki <script> blokları Acorn AST ile ayrıştırılır ve satır içi XSS/güvenlik denetimi uygulanır (DOM çalıştırması Canlı Önizlemede yapılır).';
    parsersUsed.push('html_script_ast', 'acorn_ast');
    const scriptRegex = /<script\b([^>]*)>([\s\S]*?)<\/script>/gi;
    let match: RegExpExecArray | null;
    while ((match = scriptRegex.exec(code)) !== null) {
      const attrs = match[1] || '';
      const body = match[2] || '';
      if (/type\s*=\s*["']application\/json["']/i.test(attrs) || !body.trim()) continue;
      const startOffset = match.index + match[0].indexOf(body);
      const lineOffset = code.slice(0, startOffset).split('\n').length - 1;
      const scriptFindings: StaticEvidenceItem[] = [];
      const scriptRes = analyzeJsAst(body, body.split('\n'), scriptFindings);
      estimatedFunctions += scriptRes.functions;
      estimatedBranches += scriptRes.branches;
      maxNestingDepth = Math.max(maxNestingDepth, scriptRes.maxDepth);
      if (!scriptRes.parsedOk) hasSyntaxError = true;
      for (const sf of scriptFindings) {
        const realLine = sf.line + lineOffset;
        findings.push({
          ...sf,
          id: `${sf.id}-html-${realLine}`,
          line: realLine,
          snippet: getLineSnippet(lines, realLine),
        });
      }
    }
    lines.forEach((lineText, idx) => {
      if (/<[a-zA-Z][^>]*\son[a-z]+\s*=/i.test(lineText)) {
        findings.push({
          id: `a1-html-inline-handler-${idx + 1}`,
          ruleId: 'xss-innerhtml',
          analyzer: 'heuristic_rule',
          title: 'HTML etiketinde satır içi olay işleyici (`on*=`)',
          severity: 'medium',
          category: 'security',
          line: idx + 1,
          snippet: getLineSnippet(lines, idx + 1),
          evidence: 'Satır içi olay nitelikleri CSP ile uyumsuzdur; `addEventListener` tercih edilmelidir.',
          confidence: 'medium',
          isDeterministic: true,
        });
      }
      if (/<a\b[^>]*\btarget\s*=\s*["']_blank["'][^>]*>/i.test(lineText) && !/\brel\s*=\s*["'][^"']*\bnoopener\b/i.test(lineText)) {
        findings.push({
          id: `a1-html-noopener-${idx + 1}`,
          ruleId: 'html-noopener-missing',
          analyzer: 'heuristic_rule',
          title: 'Dış bağlantıda `rel="noopener noreferrer"` eksik (`target="_blank"`)',
          severity: 'medium',
          category: 'security',
          line: idx + 1,
          snippet: getLineSnippet(lines, idx + 1),
          evidence: '`target="_blank"` açılan sayfa `window.opener` üzerinden ana sekmeyi yönlendirebilir (Reverse Tabnabbing).',
          confidence: 'high',
          isDeterministic: true,
        });
      }
      if (/<script\b[^>]*\bsrc\s*=\s*["']http:\/\//i.test(lineText)) {
        findings.push({
          id: `a1-html-http-script-${idx + 1}`,
          ruleId: 'html-insecure-script-src',
          analyzer: 'heuristic_rule',
          title: 'Şifresiz HTTP üzerinden harici `<script>` yüklemesi',
          severity: 'high',
          category: 'security',
          line: idx + 1,
          snippet: getLineSnippet(lines, idx + 1),
          evidence: 'HTTPS yerine `http://` ile betik yüklemek ağ dinleme ve kod enjeksiyonuna açıktır.',
          confidence: 'high',
          isDeterministic: true,
        });
      }
    });
    limitations.push('HTML/DOM betikleri sunucu Node sandbox yerine izole iframe Canlı Önizlemede çalıştırılır.');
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
