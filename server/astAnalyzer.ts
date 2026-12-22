/**
 * A1 — Sunucu Tarafı Gerçek AST, Sözdizimi ve Tip Analiz Ajanı
 *
 * - JavaScript / JSX: esbuild sözdizimi/JSX dönüşümü + Acorn gerçek AST yürüyüşü
 * - TypeScript / TSX: Gerçek `tsc --noEmit` tip denetimi + Acorn AST taraması
 * - Python: Gerçek `python3 -I` `ast.parse()` ve AST düğüm analizi
 * - JSON: Gerçek `JSON.parse()` doğrulaması
 * - Diğer diller (SQL, Java, Go, Rust, C/C++, PHP, HTML):
 *   Yerel AST ayrıştırıcı bulunmadığını dürüstçe raporlar (`heuristic_and_ai`).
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

function getLineSnippet(lines: string[], lineNo: number): string {
  const idx = Math.max(0, Math.min(lines.length - 1, lineNo - 1));
  return (lines[idx] ?? '').trim().slice(0, 180);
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
      .map((q) => ((q as { value?: { raw?: string } })?.value?.raw ?? ''))
      .join(' ');
    return containsSqlKeyword(joined) && Array.isArray(node.expressions) && node.expressions.length > 0;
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
    BlockStatement(_node, _state, ancestors) {
      const depth = ancestors.filter((a) => a.type === 'BlockStatement').length;
      if (depth > maxDepth) maxDepth = depth;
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
      const line = n.loc?.start.line ?? 1;
      if (n.operator === '==' || n.operator === '!=') {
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
      if (n.operator === '/') {
        const right = n.right as GenericAstNode | undefined;
        if (right?.type === 'Literal' && right.value === 0) {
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
      if (left?.type === 'MemberExpression') {
        const propName = (left.property as GenericAstNode | undefined)?.name;
        if (propName === 'innerHTML' || propName === 'outerHTML') {
          const line = n.loc?.start.line ?? 1;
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

for node in ast.walk(tree):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        result["functions"] += 1
        for default in node.args.defaults + [x for x in node.args.kw_defaults if x is not None]:
            if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                result["issues"].append({
                    "ruleId": "py-mutable-default",
                    "title": "Değişken (mutable) varsayılan argüman",
                    "severity": "high",
                    "category": "bug",
                    "line": int(node.lineno),
                    "evidence": f"{node.name}() fonksiyonunda varsayılan argüman list/dict/set olarak tanımlanmış; çağrılar arasında paylaşılır.",
                    "confidence": "high"
                })
                break
    elif isinstance(node, (ast.If, ast.For, ast.While, ast.ExceptHandler, ast.IfExp)):
        result["branches"] += 1

    if isinstance(node, ast.ExceptHandler) and node.type is None:
        result["issues"].append({
            "ruleId": "py-bare-except",
            "title": "Çıplak except: bloğu",
            "severity": "medium",
            "category": "bug",
            "line": int(node.lineno),
            "evidence": "Tür belirtilmeden kullanılan except:, KeyboardInterrupt dahil tüm istisnaları yutar.",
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

    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("eval", "exec"):
        result["issues"].append({
            "ruleId": "py-unsafe-exec",
            "title": f"Güvensiz {node.func.id}() çağrısı",
            "severity": "critical",
            "category": "security",
            "line": int(node.lineno),
            "evidence": f"AST üzerinde doğrudan {node.func.id}() çağrısı tespit edildi.",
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
      ruleId: 'heur-sql-concat',
      pattern: /(SELECT|INSERT|UPDATE|DELETE)[^;\n]*(\+\s*\w+|\$\{[^}]+\})/i,
      title: 'Olası SQL enjeksiyonu (sezgisel kontrol)',
      severity: 'high',
      category: 'security',
      evidence: 'SQL sorgu kalıbı dinamik metin birleştirmeyle yan yana bulundu.',
    },
    {
      ruleId: 'heur-xss-html',
      pattern: /\b(innerHTML|outerHTML|document\.write)\b|dangerouslySetInnerHTML/,
      title: 'Olası XSS yüzeyi (sezgisel kontrol)',
      severity: 'medium',
      category: 'security',
      evidence: 'Ham HTML yazma API’si metin taramasında görüldü.',
    },
    {
      ruleId: 'heur-hardcoded-secret',
      pattern: /(password|secret|api[_-]?key|token)\s*[:=]\s*["'][^"']{6,}["']/i,
      title: 'Olası sabitlenmiş gizli bilgi (sezgisel kontrol)',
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
          evidence: `${rule.evidence} (Bu dilde yerel AST ayrıştırıcı olmadığı için kesinlik düşük/orta kabul edilir.)`,
          confidence: 'low',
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
    supportNote = 'Gerçek Acorn AST ayrıştırıcısı ve izole Node.js test ortamı destekleniyor.';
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
    supportNote = 'Gerçek Python 3 ast.parse() AST analizi ve izole Python test ortamı destekleniyor.';
    const pyRes = await runPythonAstAnalysis(code, lines, findings);
    if (pyRes.ran) {
      parsersUsed.push('python_ast');
      estimatedFunctions = pyRes.functions;
      estimatedBranches = pyRes.branches;
      maxNestingDepth = pyRes.maxDepth;
      hasSyntaxError = pyRes.hasSyntaxError;
    } else {
      supportLevel = 'heuristic_and_ai';
      supportNote = 'Bu ortamda python3 AST ayrıştırıcısı çalıştırılamadı; yalnızca derin inceleme ve sezgisel tarama yapıldı.';
      limitations.push('python3 ast.parse çalıştırılamadı.');
      runHeuristicFallback(code, lines, findings);
      parsersUsed.push('heuristic_rule');
    }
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
    supportNote = `${detectedLanguage} için bu sunucuda yerel AST ayrıştırıcı veya çalıştırıcı kurulu değildir. Sonuçlar sınırlı sezgisel kurallar ve A2 derin incelemesine dayanır.`;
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
    astSummary: `${detectedLanguage} · Araçlar: ${parsersUsed.join(', ') || 'yok'} · ${findings.length} deterministik/sezgisel bulgu.`,
    limitations,
  };
}
