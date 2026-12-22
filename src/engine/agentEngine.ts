/**
 * Çoklu Ajan Çalıştırma Motoru
 *
 * Her senaryodaki ajanları sırasıyla çalıştırır:
 * - Her geçişte gerçek UTF-8 → 1-0 (binary) paket üretir.
 * - Varsa kullanıcının enjekte ettiği bit bozulmalarını (bit flip) uygular.
 * - Denetçi ajan tüm kuralları ve checksum bütünlüğünü denetler.
 * - Kod senaryosunda terminale yazılan JavaScript kodunu gerçekten çalıştırır.
 */

import type {
  AgentNodeDef,
  AppleScenarioConfig,
  BinaryPacket,
  BitFaultInjection,
  CodeScenarioConfig,
  ExecutionLogEntry,
  PipelineRunResult,
  TerminalLine,
} from '../types';
import { createBinaryPacket } from './binaryCodec';
import { executeJavaScriptInSandbox } from './sandboxRuntime';

function nowTime(): string {
  return new Date().toLocaleTimeString('tr-TR', { hour12: false });
}

function normalizeTr(value: string): string {
  return value.toLocaleLowerCase('tr-TR');
}

function faultsForPacket(
  faults: BitFaultInjection[],
  packetId: string
): Array<{ byteIndex: number; bitIndex: number }> {
  return faults
    .filter((f) => f.packetId === packetId)
    .map((f) => ({ byteIndex: f.byteIndex, bitIndex: f.bitIndex }));
}

/**
 * SENARYO 1: Elma Bilgi Zinciri
 * Ajan A (Soran) -> Ajan B (Elma Bilgisi) -> Ajan C (Denetçi)
 */
export function runApplePipeline(
  config: AppleScenarioConfig,
  faults: BitFaultInjection[] = []
): PipelineRunResult {
  const logs: ExecutionLogEntry[] = [];
  const packets: BinaryPacket[] = [];
  const terminalLines: TerminalLine[] = [];

  let errorCount = 0;
  let warningCount = 0;

  // --- AJAN A: SORAN AJAN ---
  const t0 = performance.now();
  const questionText = config.questionPrompt.trim();
  const questionPacket = createBinaryPacket({
    id: 'pkt-apple-q',
    fromAgentId: 'agent-asker',
    toAgentId: 'agent-apple',
    label: 'Soru Paketi (A → B)',
    text: questionText || '(boş soru)',
    faults: faultsForPacket(faults, 'pkt-apple-q'),
  });
  packets.push(questionPacket);

  const askerMatchesRule = normalizeTr(questionText).includes(
    normalizeTr(config.expectedQuestionTerm || '')
  );
  const askerDuration = Math.max(1, Math.round((performance.now() - t0) * 100) / 100);

  const askerNode: AgentNodeDef = {
    id: 'agent-asker',
    code: 'A1',
    name: 'Soran Ajan',
    role: 'Soru üretir ve 1-0 paketine çevirir',
    summary: `Hedef terim: "${config.expectedQuestionTerm}"`,
    status: !questionText ? 'error' : askerMatchesRule ? 'ok' : 'warning',
    lastOutput: questionText || 'Boş soru gönderildi',
    durationMs: askerDuration,
  };

  logs.push({
    id: 'log-apple-1',
    stepIndex: 1,
    agentId: askerNode.id,
    agentName: askerNode.name,
    status: askerNode.status === 'ok' ? 'ok' : askerNode.status === 'error' ? 'error' : 'warning',
    message: `Soru hazırlandı ve ${questionPacket.transmittedBytes.length} byte (1-0) olarak gönderildi.`,
    detail: `Gönderilen metin: "${questionPacket.originalText}" · Checksum: ${questionPacket.originalChecksum}`,
    timestamp: nowTime(),
  });

  terminalLines.push({
    id: 'term-a-1',
    kind: 'cmd',
    text: `ajan-a --gonder "${questionText}"`,
    timestamp: nowTime(),
  });
  terminalLines.push({
    id: 'term-a-2',
    kind: 'system',
    text: `1-0 paket boyutu: ${questionPacket.transmittedBytes.length} byte · Checksum: 0x${questionPacket.originalChecksum}`,
    timestamp: nowTime(),
  });

  // --- AJAN B: ELMA BİLGİ AJANI ---
  const t1 = performance.now();
  const decodedQuestion = questionPacket.decodedText;
  const understandsApple = normalizeTr(decodedQuestion).includes('elma');

  const activeFacts = config.facts.filter((f) => f.enabled && f.value.trim().length > 0);
  let answerText = '';

  if (understandsApple && activeFacts.length > 0) {
    answerText = activeFacts.map((f) => f.value.trim()).join(' ');
  } else if (!understandsApple) {
    answerText = `Bu soru bana öğretilen "elma" konusuyla eşleşmiyor. Gelen metin: "${decodedQuestion}"`;
  } else {
    answerText = 'Elma hakkında aktif bir bilgi kaydı bulunmuyor.';
  }

  const answerPacket = createBinaryPacket({
    id: 'pkt-apple-a',
    fromAgentId: 'agent-apple',
    toAgentId: 'agent-auditor',
    label: 'Cevap Paketi (B → C)',
    text: answerText,
    faults: faultsForPacket(faults, 'pkt-apple-a'),
  });
  packets.push(answerPacket);

  const knowledgeStatus =
    !understandsApple || activeFacts.length === 0
      ? 'warning'
      : questionPacket.isIntegrityValid
      ? 'ok'
      : 'warning';

  const knowledgeDuration = Math.max(1, Math.round((performance.now() - t1) * 100) / 100);

  const appleNode: AgentNodeDef = {
    id: 'agent-apple',
    code: 'A2',
    name: 'Elma Bilgi Ajanı',
    role: 'Öğretilen bilgi tabanından cevap üretir',
    summary: `${activeFacts.length} / ${config.facts.length} bilgi aktif`,
    status: knowledgeStatus,
    lastOutput: answerText,
    durationMs: knowledgeDuration,
  };

  logs.push({
    id: 'log-apple-2',
    stepIndex: 2,
    agentId: appleNode.id,
    agentName: appleNode.name,
    status: knowledgeStatus,
    message: understandsApple
      ? `${activeFacts.length} adet bilgi birleştirildi ve cevap paketi gönderildi.`
      : 'Gelen soru beklenen konuyla eşleşmediği için standart ret mesajı üretildi.',
    detail: `Çözülen soru: "${decodedQuestion}"`,
    timestamp: nowTime(),
  });

  terminalLines.push({
    id: 'term-a-3',
    kind: 'stdout',
    text: `ajan-b yanıtı: ${answerText}`,
    timestamp: nowTime(),
  });

  // --- AJAN C: DENETÇİ / HATA BİLDİRİCİ AJAN ---
  const t2 = performance.now();
  const auditFindings: Array<{ severity: 'error' | 'warning'; text: string }> = [];

  if (config.requireChecksumMatch) {
    for (const pkt of packets) {
      if (!pkt.isIntegrityValid) {
        auditFindings.push({
          severity: 'error',
          text: `${pkt.label} içinde bit bozulması tespit edildi (beklenen 0x${pkt.originalChecksum}, gelen 0x${pkt.transmittedChecksum}).`,
        });
      }
    }
  }

  for (const rule of config.auditRules) {
    if (!rule.enabled || !rule.expectedTerm.trim()) continue;
    const term = normalizeTr(rule.expectedTerm.trim());
    const sourceText =
      rule.target === 'question'
        ? normalizeTr(questionPacket.decodedText)
        : normalizeTr(answerPacket.decodedText);

    if (!sourceText.includes(term)) {
      auditFindings.push({
        severity: rule.severity,
        text: `Kural ihlali — ${rule.label} ("${rule.expectedTerm}" bulunamadı).`,
      });
    }
  }

  for (const finding of auditFindings) {
    if (finding.severity === 'error') errorCount += 1;
    else warningCount += 1;
  }

  const auditorStatus = errorCount > 0 ? 'error' : warningCount > 0 ? 'warning' : 'ok';
  const auditorSummary =
    auditFindings.length === 0
      ? 'Tüm kural ve 1-0 bütünlük kontrolleri geçti.'
      : `${errorCount} hata, ${warningCount} uyarı raporlandı.`;

  const auditorDuration = Math.max(1, Math.round((performance.now() - t2) * 100) / 100);

  const auditorNode: AgentNodeDef = {
    id: 'agent-auditor',
    code: 'A3',
    name: 'Denetçi Ajan',
    role: 'Cevabı ve 1-0 bütünlüğünü kontrol eder',
    summary: `${config.auditRules.filter((r) => r.enabled).length} kural etkin`,
    status: auditorStatus,
    lastOutput:
      auditFindings.length === 0
        ? auditorSummary
        : auditFindings.map((f) => f.text).join('\n'),
    durationMs: auditorDuration,
  };

  logs.push({
    id: 'log-apple-3',
    stepIndex: 3,
    agentId: auditorNode.id,
    agentName: auditorNode.name,
    status: auditorStatus,
    message: auditorSummary,
    detail:
      auditFindings.length > 0
        ? auditFindings.map((f) => f.text).join(' · ')
        : 'Hiçbir ihlal yok.',
    timestamp: nowTime(),
  });

  if (auditFindings.length === 0) {
    terminalLines.push({
      id: 'term-a-4',
      kind: 'audit',
      text: 'denetçi: Tüm kurallar doğrulandı. Hata yok.',
      timestamp: nowTime(),
    });
  } else {
    auditFindings.forEach((f, idx) => {
      terminalLines.push({
        id: `term-a-err-${idx}`,
        kind: f.severity === 'error' ? 'stderr' : 'audit',
        text: `denetçi [${f.severity === 'error' ? 'HATA' : 'UYARI'}]: ${f.text}`,
        timestamp: nowTime(),
      });
    });
  }

  return {
    scenarioId: 'apple',
    nodes: [askerNode, appleNode, auditorNode],
    packets,
    logs,
    terminalLines,
    overallStatus: auditorStatus,
    errorCount,
    warningCount,
    runAt: nowTime(),
  };
}

/**
 * SENARYO 2: Kod Üretici → Terminal Yazıcı → Çalıştırıcı Terminal → Denetçi
 */
export function runCodePipeline(
  config: CodeScenarioConfig,
  faults: BitFaultInjection[] = []
): PipelineRunResult {
  const logs: ExecutionLogEntry[] = [];
  const packets: BinaryPacket[] = [];
  const terminalLines: TerminalLine[] = [];

  let errorCount = 0;
  let warningCount = 0;

  // --- AJAN A: KOD YAZAN AJAN ---
  const t0 = performance.now();
  const sourceCode = config.customCode;
  const codePacket = createBinaryPacket({
    id: 'pkt-code-src',
    fromAgentId: 'agent-coder',
    toAgentId: 'agent-writer',
    label: 'Kod Paketi (A → B)',
    text: sourceCode,
    faults: faultsForPacket(faults, 'pkt-code-src'),
  });
  packets.push(codePacket);

  const coderNode: AgentNodeDef = {
    id: 'agent-coder',
    code: 'K1',
    name: 'Kod Yazan Ajan',
    role: 'Görevi çalıştırılabilir JS koduna çevirir',
    summary: `${sourceCode.split('\n').length} satır · ${codePacket.transmittedBytes.length} byte`,
    status: sourceCode.trim().length > 0 ? 'ok' : 'error',
    lastOutput: sourceCode.trim() || 'Kod üretilmedi',
    durationMs: Math.max(1, Math.round((performance.now() - t0) * 100) / 100),
  };

  logs.push({
    id: 'log-code-1',
    stepIndex: 1,
    agentId: coderNode.id,
    agentName: coderNode.name,
    status: coderNode.status === 'ok' ? 'ok' : 'error',
    message: `${sourceCode.split('\n').length} satırlık kod paketi oluşturuldu ve 1-0 olarak iletildi.`,
    detail: `Checksum: 0x${codePacket.originalChecksum}`,
    timestamp: nowTime(),
  });

  // --- AJAN B: TERMİNAL YAZICI AJAN ---
  const t1 = performance.now();
  const deliveredCode = codePacket.decodedText;
  const writerStatus = !codePacket.isIntegrityValid ? 'warning' : 'ok';

  const writerNode: AgentNodeDef = {
    id: 'agent-writer',
    code: 'K2',
    name: 'Terminal Yazıcı',
    role: 'Kodu alır ve sanal terminale aktarır',
    summary: config.autoExecuteInTerminal ? 'Otomatik çalıştırma açık' : 'Yalnızca yazma modu',
    status: writerStatus,
    lastOutput: codePacket.isIntegrityValid
      ? 'Kod bütünlüğü korundu ve terminale yazıldı.'
      : 'Paket bit bozulması ile ulaştı; yine de terminale yazıldı.',
    durationMs: Math.max(1, Math.round((performance.now() - t1) * 100) / 100),
  };

  terminalLines.push({
    id: 'term-c-cmd',
    kind: 'cmd',
    text: 'ajan-yazici --hedef terminal --otomatik-calistir',
    timestamp: nowTime(),
  });
  deliveredCode.split('\n').forEach((line, idx) => {
    terminalLines.push({
      id: `term-c-src-${idx}`,
      kind: 'code',
      text: `${String(idx + 1).padStart(2, '0')} | ${line}`,
      timestamp: nowTime(),
    });
  });

  logs.push({
    id: 'log-code-2',
    stepIndex: 2,
    agentId: writerNode.id,
    agentName: writerNode.name,
    status: writerStatus,
    message: codePacket.isIntegrityValid
      ? 'Kod eksiksiz olarak terminale yazıldı.'
      : 'İletim sırasında bit bozulması tespit edildi.',
    timestamp: nowTime(),
  });

  // --- AJAN C: ÇALIŞTIRICI TERMİNAL AJANI ---
  const t2 = performance.now();
  let stdoutJoined = '';
  let execOk = true;
  let execSummary = '';

  if (config.autoExecuteInTerminal) {
    const result = executeJavaScriptInSandbox(deliveredCode, {
      blockUnsafePatterns: config.blockUnsafePatterns,
    });
    execOk = result.ok;
    stdoutJoined = result.stdout.join('\n');

    if (result.stdout.length > 0) {
      result.stdout.forEach((line, idx) => {
        terminalLines.push({
          id: `term-c-out-${idx}`,
          kind: 'stdout',
          text: line,
          timestamp: nowTime(),
        });
      });
    }
    if (result.stderr.length > 0) {
      result.stderr.forEach((line, idx) => {
        terminalLines.push({
          id: `term-c-err-${idx}`,
          kind: 'stderr',
          text: line,
          timestamp: nowTime(),
        });
      });
    }
    if (result.returnValue !== null) {
      terminalLines.push({
        id: 'term-c-ret',
        kind: 'system',
        text: `dönen değer => ${result.returnValue}`,
        timestamp: nowTime(),
      });
    }
    terminalLines.push({
      id: 'term-c-time',
      kind: 'system',
      text: `çalışma süresi: ${result.durationMs} ms · durum: ${result.ok ? 'başarılı' : 'hata'}`,
      timestamp: nowTime(),
    });

    execSummary = result.ok
      ? result.stdout.length > 0
        ? stdoutJoined
        : result.returnValue ?? 'Çalıştı (çıktı yok)'
      : result.stderr.join('\n');
  } else {
    execSummary = 'Otomatik çalıştırma kapalı. Kod terminalde bekliyor.';
    terminalLines.push({
      id: 'term-c-paused',
      kind: 'system',
      text: 'Otomatik çalıştırma kapalı; kodu Terminal sekmesinden manuel çalıştırabilirsiniz.',
      timestamp: nowTime(),
    });
  }

  const outPacket = createBinaryPacket({
    id: 'pkt-code-out',
    fromAgentId: 'agent-terminal',
    toAgentId: 'agent-code-auditor',
    label: 'Çıktı Paketi (C → D)',
    text: execSummary,
    faults: faultsForPacket(faults, 'pkt-code-out'),
  });
  packets.push(outPacket);

  const terminalNode: AgentNodeDef = {
    id: 'agent-terminal',
    code: 'K3',
    name: 'Terminal Ajanı',
    role: 'Gelen kodu anında çalıştırır',
    summary: config.blockUnsafePatterns ? 'Güvenlik filtresi açık' : 'Güvenlik filtresi kapalı',
    status: !config.autoExecuteInTerminal ? 'warning' : execOk ? 'ok' : 'error',
    lastOutput: execSummary,
    durationMs: Math.max(1, Math.round((performance.now() - t2) * 100) / 100),
  };

  logs.push({
    id: 'log-code-3',
    stepIndex: 3,
    agentId: terminalNode.id,
    agentName: terminalNode.name,
    status: terminalNode.status === 'ok' ? 'ok' : terminalNode.status === 'error' ? 'error' : 'warning',
    message: execOk
      ? 'Kod terminalde çalıştırıldı ve çıktı yakalandı.'
      : 'Çalıştırma sırasında hata oluştu veya kural gereği engellendi.',
    detail: execSummary.slice(0, 140),
    timestamp: nowTime(),
  });

  // --- AJAN D: DOĞRULAYICI / HATA BİLDİRİCİ AJAN ---
  const t3 = performance.now();
  const findings: Array<{ severity: 'error' | 'warning'; text: string }> = [];

  if (config.requireChecksumMatch) {
    for (const pkt of packets) {
      if (!pkt.isIntegrityValid) {
        findings.push({
          severity: 'error',
          text: `${pkt.label} bütünlüğü bozuk (beklenen 0x${pkt.originalChecksum}, gelen 0x${pkt.transmittedChecksum}).`,
        });
      }
    }
  }

  if (!execOk && config.autoExecuteInTerminal) {
    findings.push({
      severity: 'error',
      text: 'Terminal çalıştırması başarısız oldu.',
    });
  }

  for (const rule of config.auditRules) {
    if (!rule.enabled || !rule.expectedTerm.trim()) continue;
    const expected = normalizeTr(rule.expectedTerm.trim());
    if (!normalizeTr(outPacket.decodedText).includes(expected)) {
      findings.push({
        severity: rule.severity,
        text: `Kural ihlali — ${rule.label} ("${rule.expectedTerm}" bulunamadı).`,
      });
    }
  }

  for (const f of findings) {
    if (f.severity === 'error') errorCount += 1;
    else warningCount += 1;
  }

  const auditorStatus = errorCount > 0 ? 'error' : warningCount > 0 ? 'warning' : 'ok';
  const auditorMessage =
    findings.length === 0
      ? 'Kod çıktısı ve 1-0 paket bütünlüğü doğrulandı.'
      : `${errorCount} hata, ${warningCount} uyarı bulundu.`;

  const codeAuditorNode: AgentNodeDef = {
    id: 'agent-code-auditor',
    code: 'K4',
    name: 'Denetçi Ajan',
    role: 'Çıktıyı beklenen sonuçla karşılaştırır',
    summary: `Beklenen: "${config.expectedOutputTerm || '—'}"`,
    status: auditorStatus,
    lastOutput: findings.length === 0 ? auditorMessage : findings.map((f) => f.text).join('\n'),
    durationMs: Math.max(1, Math.round((performance.now() - t3) * 100) / 100),
  };

  logs.push({
    id: 'log-code-4',
    stepIndex: 4,
    agentId: codeAuditorNode.id,
    agentName: codeAuditorNode.name,
    status: auditorStatus,
    message: auditorMessage,
    detail: findings.map((f) => f.text).join(' · ') || 'Sorun tespit edilmedi.',
    timestamp: nowTime(),
  });

  if (findings.length === 0) {
    terminalLines.push({
      id: 'term-c-ok',
      kind: 'audit',
      text: 'denetçi: Kod çıktısı kurallara uygun.',
      timestamp: nowTime(),
    });
  } else {
    findings.forEach((f, idx) => {
      terminalLines.push({
        id: `term-c-aud-${idx}`,
        kind: f.severity === 'error' ? 'stderr' : 'audit',
        text: `denetçi [${f.severity === 'error' ? 'HATA' : 'UYARI'}]: ${f.text}`,
        timestamp: nowTime(),
      });
    });
  }

  return {
    scenarioId: 'code_terminal',
    nodes: [coderNode, writerNode, terminalNode, codeAuditorNode],
    packets,
    logs,
    terminalLines,
    overallStatus: auditorStatus,
    errorCount,
    warningCount,
    runAt: nowTime(),
  };
}
