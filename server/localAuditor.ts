/**
 * Yerel A6 — Bağımsız Denetçi Ajanı (API Gerekmez)
 *
 * A3'ün ürettiği düzeltmeyi körü körüne onaylamaz:
 * 1. `fixedCode` üzerinde A1 statik/AST/tsc/Python/SQL analizini SIFIRDAN çalıştırır.
 * 2. A2'deki her bulgunun düzeltilmiş kodda gerçekten kaybolup kaybolmadığını kontrol eder.
 * 3. Düzeltmenin YENİ sözdizimi, tip veya AST hatası doğurup doğurmadığını tespit eder.
 * 4. A5 izole test sonuçlarını değerlendirir; başarısız test varsa reddeder ve somut
 *    `feedbackForFixer` üretir.
 * 5. A5 çalışmadıysa (`not_run`) güven düzeyini dürüstçe en fazla `'medium'` olarak sınırlar.
 */

import type {
  A1Output,
  A2Output,
  A6Output,
  ConfidenceLevel,
  SandboxExecutionSummary,
} from '../shared/contracts.ts';
import { runA1StaticDiscovery } from './astAnalyzer.ts';

function normalizeRuleKey(ruleId: string): string {
  return ruleId.toLowerCase();
}

export async function runLocalA6Audit(params: {
  originalCode: string;
  fixedCode: string;
  languageHint: string;
  a1Original: A1Output;
  a2Output: A2Output;
  a5Output: SandboxExecutionSummary;
}): Promise<A6Output> {
  const { originalCode, fixedCode, languageHint, a1Original, a2Output, a5Output } = params;
  const codeChanged = fixedCode !== originalCode;

  // Düzeltilmiş kodu GERÇEK parser/AST/tsc/Python/SQL ile sıfırdan yeniden denetle!
  const a1After = await runA1StaticDiscovery(fixedCode, languageHint);

  const beforeRuleCounts = new Map<string, number>();
  for (const f of a1Original.findings) {
    const k = normalizeRuleKey(f.ruleId);
    beforeRuleCounts.set(k, (beforeRuleCounts.get(k) ?? 0) + 1);
  }

  const afterRuleCounts = new Map<string, number>();
  for (const f of a1After.findings) {
    const k = normalizeRuleKey(f.ruleId);
    afterRuleCounts.set(k, (afterRuleCounts.get(k) ?? 0) + 1);
  }

  // Yeni ortaya çıkan AST / sözdizimi / tip sorunlarını bul
  const newIssuesIntroduced: string[] = [];
  for (const f of a1After.findings) {
    const k = normalizeRuleKey(f.ruleId);
    const before = beforeRuleCounts.get(k) ?? 0;
    const after = afterRuleCounts.get(k) ?? 0;
    if (after > before && codeChanged) {
      newIssuesIntroduced.push(`Satır ${f.line}: ${f.title} (${f.ruleId}) — düzeltme sonrası yeni ortaya çıktı.`);
    }
  }

  if (!a1Original.metrics.hasSyntaxError && a1After.metrics.hasSyntaxError) {
    newIssuesIntroduced.push('Düzeltilmiş kodda sözdizimi hatası (SyntaxError) oluştu.');
  }

  // A2'deki her bulgunun giderilip giderilmediğini bağımsız doğrula
  const checkedFindings: A6Output['checkedFindings'] = [];
  const feedbackForFixer: string[] = [];

  for (const f of a2Output.findings) {
    const linkedStatics = a1Original.findings.filter((s) => f.sourceStaticIds.includes(s.id));
    if (linkedStatics.length === 0) {
      checkedFindings.push({
        findingId: f.id,
        resolved: false,
        evidence: 'Bu bulgu için doğrulanabilir bir A1 kural kimliği eşleşmedi.',
      });
      continue;
    }

    const remaining = linkedStatics.filter((s) => {
      const k = normalizeRuleKey(s.ruleId);
      const countAfter = afterRuleCounts.get(k) ?? 0;
      const countBefore = beforeRuleCounts.get(k) ?? 0;
      // Kural tamamen kaybolduysa veya sayısı azaldıysa çözülmüş say
      if (countAfter === 0) return false;
      if (!codeChanged) return true;
      return countAfter >= countBefore;
    });

    if (remaining.length === 0) {
      checkedFindings.push({
        findingId: f.id,
        resolved: true,
        evidence: `Yeniden çalıştırılan A1 analizinde (${a1After.metrics.parsersUsed.join(', ')}) artık tespit edilmedi.`,
      });
    } else {
      const ruleNames = remaining.map((r) => r.ruleId).join(', ');
      checkedFindings.push({
        findingId: f.id,
        resolved: false,
        evidence: `Düzeltilmiş kodda hâlâ mevcut (${ruleNames}).`,
      });
      if (f.severity === 'critical' || f.severity === 'high') {
        feedbackForFixer.push(`${f.id} (${ruleNames}) henüz giderilmedi; manuel veya alternatif yama gerekiyor.`);
      }
    }
  }

  // A5 test sonuçlarını değerlendir
  const testsFailed = a5Output.executed && a5Output.fixedFailed > 0;
  if (testsFailed) {
    for (const r of a5Output.results) {
      if (r.fixedStatus === 'failed' || r.fixedStatus === 'timeout') {
        feedbackForFixer.push(`Test başarısız (${r.name}): ${r.fixedOutput.slice(0, 220)}`);
      }
    }
  }

  const unresolvedHighOrCritical = a2Output.findings.some((f) => {
    const c = checkedFindings.find((x) => x.findingId === f.id);
    return !c?.resolved && (f.severity === 'critical' || f.severity === 'high');
  });

  const approved =
    newIssuesIntroduced.length === 0 &&
    !testsFailed &&
    !unresolvedHighOrCritical &&
    !a1After.metrics.hasSyntaxError;

  let confidence: ConfidenceLevel;
  if (!a5Output.executed) {
    confidence = approved ? 'medium' : 'low';
  } else if (approved && a5Output.fixedPassed === a5Output.totalTests && a5Output.totalTests > 0) {
    confidence = 'high';
  } else {
    confidence = 'medium';
  }

  const resolvedCount = checkedFindings.filter((c) => c.resolved).length;
  let verdictSummary: string;
  if (a2Output.findings.length === 0 && !testsFailed && newIssuesIntroduced.length === 0) {
    verdictSummary = 'Yeni hata bulunmadı; düzeltme gerektiren bulgu yok.';
  } else if (approved) {
    verdictSummary = a5Output.executed
      ? `Onaylandı: ${resolvedCount}/${checkedFindings.length} bulgu giderildi, yeni hata yok, A5 testleri geçti (${a5Output.fixedPassed}/${a5Output.totalTests}).`
      : `Kısmi onay: ${resolvedCount}/${checkedFindings.length} bulgu statik yeniden denetimden geçti ancak izole test çalıştırılmadı.`;
  } else {
    const reasons: string[] = [];
    if (newIssuesIntroduced.length > 0) reasons.push(`${newIssuesIntroduced.length} yeni sorun`);
    if (testsFailed) reasons.push(`${a5Output.fixedFailed} başarısız test`);
    if (unresolvedHighOrCritical) reasons.push('çözülmemiş kritik/yüksek bulgu');
    verdictSummary = `Reddedildi (${reasons.join(', ')}) — ${resolvedCount}/${checkedFindings.length} bulgu giderildi.`;
  }

  return {
    approved,
    verdictSummary,
    checkedFindings,
    newIssuesIntroduced,
    feedbackForFixer: [...new Set(feedbackForFixer)].slice(0, 8),
    confidence,
  };
}
