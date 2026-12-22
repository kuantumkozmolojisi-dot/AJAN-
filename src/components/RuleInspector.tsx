import { useState } from 'react';
import { Plus, Trash2 } from 'lucide-react';
import type {
  AgentNodeDef,
  AppleScenarioConfig,
  AuditRule,
  CodeScenarioConfig,
  ScenarioId,
} from '../types';
import { CODE_TASK_TEMPLATES } from '../engine/presets';

interface RuleInspectorProps {
  scenarioId: ScenarioId;
  selectedAgent: AgentNodeDef | undefined;
  appleConfig: AppleScenarioConfig;
  onUpdateAppleConfig: (next: AppleScenarioConfig) => void;
  codeConfig: CodeScenarioConfig;
  onUpdateCodeConfig: (next: CodeScenarioConfig) => void;
  onRunNow: () => void;
}

export function RuleInspector({
  scenarioId,
  selectedAgent,
  appleConfig,
  onUpdateAppleConfig,
  codeConfig,
  onUpdateCodeConfig,
  onRunNow,
}: RuleInspectorProps) {
  const [newFactLabel, setNewFactLabel] = useState('');
  const [newFactValue, setNewFactValue] = useState('');
  const [newRuleLabel, setNewRuleLabel] = useState('');
  const [newRuleTerm, setNewRuleTerm] = useState('');

  if (!selectedAgent) return null;

  const handleAddFact = () => {
    if (!newFactLabel.trim() || !newFactValue.trim()) return;
    onUpdateAppleConfig({
      ...appleConfig,
      facts: [
        ...appleConfig.facts,
        {
          id: `fact-${Date.now()}`,
          key: newFactLabel.trim().toLocaleLowerCase('tr-TR').replace(/\s+/g, '_'),
          label: newFactLabel.trim(),
          value: newFactValue.trim(),
          enabled: true,
        },
      ],
    });
    setNewFactLabel('');
    setNewFactValue('');
  };

  const handleAddAppleRule = () => {
    if (!newRuleLabel.trim() || !newRuleTerm.trim()) return;
    const rule: AuditRule = {
      id: `rule-${Date.now()}`,
      label: newRuleLabel.trim(),
      expectedTerm: newRuleTerm.trim(),
      target: 'answer',
      severity: 'error',
      enabled: true,
    };
    onUpdateAppleConfig({
      ...appleConfig,
      auditRules: [...appleConfig.auditRules, rule],
    });
    setNewRuleLabel('');
    setNewRuleTerm('');
  };

  const handleSelectTask = (taskId: string) => {
    const task = CODE_TASK_TEMPLATES.find((t) => t.id === taskId);
    if (!task) return;
    onUpdateCodeConfig({
      ...codeConfig,
      selectedTaskId: task.id,
      customCode: task.code,
      expectedOutputTerm: task.expectedOutputIncludes,
      auditRules: [
        {
          id: 'rule-code-output',
          label: 'Terminal çıktısı beklenen ifadeyi içermeli',
          expectedTerm: task.expectedOutputIncludes,
          target: 'stdout',
          severity: 'error',
          enabled: true,
        },
      ],
    });
  };

  return (
    <aside className="flex flex-col rounded-xl border border-[#E2E5EA] bg-white min-w-0">
      <div className="border-b border-[#E2E5EA] px-5 py-4">
        <div className="text-xs font-medium text-[#64748B]">
          Seçili Ajan · <span className="font-mono">{selectedAgent.code}</span>
        </div>
        <h2 className="mt-1 font-display text-lg font-semibold text-[#111827]">
          {selectedAgent.name}
        </h2>
        <p className="mt-1 text-xs leading-relaxed text-[#4B5563]">
          {selectedAgent.role}
        </p>
      </div>

      <div className="flex flex-col gap-5 p-5">
        {/* --- ELMA SENARYOSU: SORAN AJAN --- */}
        {scenarioId === 'apple' && selectedAgent.id === 'agent-asker' && (
          <>
            <div>
              <label
                htmlFor="apple-question"
                className="block text-xs font-semibold text-[#374151]"
              >
                Gönderilecek Soru
              </label>
              <input
                id="apple-question"
                type="text"
                value={appleConfig.questionPrompt}
                onChange={(e) =>
                  onUpdateAppleConfig({
                    ...appleConfig,
                    questionPrompt: e.target.value,
                  })
                }
                placeholder="elma nedir?"
                className="mt-1.5 w-full rounded-lg border border-[#CBD5E1] bg-white px-3 py-2 text-sm text-[#111827] focus:border-[#1D4ED8] focus:outline-none"
              />
              <p className="mt-1.5 text-xs text-[#64748B]">
                Soruyu &quot;armut nedir?&quot; olarak değiştirip çalıştırırsanız Denetçi Ajan
                hatayı anında bildirir.
              </p>
            </div>

            <div>
              <label
                htmlFor="apple-expected-q"
                className="block text-xs font-semibold text-[#374151]"
              >
                Ajanın Sorması Gereken Anahtar Kelime
              </label>
              <input
                id="apple-expected-q"
                type="text"
                value={appleConfig.expectedQuestionTerm}
                onChange={(e) =>
                  onUpdateAppleConfig({
                    ...appleConfig,
                    expectedQuestionTerm: e.target.value,
                  })
                }
                className="mt-1.5 w-full rounded-lg border border-[#CBD5E1] bg-white px-3 py-2 text-sm text-[#111827] focus:border-[#1D4ED8] focus:outline-none"
              />
            </div>
          </>
        )}

        {/* --- ELMA SENARYOSU: ELMA BİLGİ AJANI --- */}
        {scenarioId === 'apple' && selectedAgent.id === 'agent-apple' && (
          <>
            <div>
              <div className="mb-2 text-xs font-semibold text-[#374151]">
                Öğretilen Elma Bilgileri
              </div>
              <p className="mb-3 text-xs text-[#64748B]">
                Bir bilginin işaretini kaldırdığınızda Ajan B o detayı unutur; Denetçi Ajan
                eksik cevabı yakalar.
              </p>

              <ul className="divide-y divide-[#F1F5F9] border-y border-[#E2E5EA]">
                {appleConfig.facts.map((fact) => (
                  <li key={fact.id} className="flex items-start gap-2.5 py-2.5">
                    <input
                      type="checkbox"
                      checked={fact.enabled}
                      onChange={() =>
                        onUpdateAppleConfig({
                          ...appleConfig,
                          facts: appleConfig.facts.map((f) =>
                            f.id === fact.id ? { ...f, enabled: !f.enabled } : f
                          ),
                        })
                      }
                      aria-label={`${fact.label} bilgisini etkinleştir`}
                      className="mt-1 h-4 w-4 rounded border-[#CBD5E1] accent-[#1D4ED8]"
                    />
                    <div className="min-w-0 flex-1">
                      <div className="text-xs font-semibold text-[#111827]">{fact.label}</div>
                      <div
                        className={`mt-0.5 text-xs leading-relaxed ${
                          fact.enabled ? 'text-[#4B5563]' : 'text-[#94A3B8] line-through'
                        }`}
                      >
                        {fact.value}
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() =>
                        onUpdateAppleConfig({
                          ...appleConfig,
                          facts: appleConfig.facts.filter((f) => f.id !== fact.id),
                        })
                      }
                      aria-label={`${fact.label} kaydını sil`}
                      className="p-1 text-[#94A3B8] hover:text-[#B91C1C]"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </li>
                ))}
              </ul>
            </div>

            <div className="flex flex-col gap-2">
              <div className="text-xs font-semibold text-[#374151]">Yeni Bilgi Ekle</div>
              <input
                type="text"
                placeholder="Başlık (ör. Vitamin)"
                value={newFactLabel}
                onChange={(e) => setNewFactLabel(e.target.value)}
                className="w-full rounded-lg border border-[#CBD5E1] px-3 py-1.5 text-xs focus:border-[#1D4ED8] focus:outline-none"
              />
              <textarea
                rows={2}
                placeholder="Öğretilecek cümle (ör. C vitamini ve lif içerir.)"
                value={newFactValue}
                onChange={(e) => setNewFactValue(e.target.value)}
                className="w-full rounded-lg border border-[#CBD5E1] px-3 py-1.5 text-xs focus:border-[#1D4ED8] focus:outline-none"
              />
              <button
                type="button"
                onClick={handleAddFact}
                className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-[#CBD5E1] bg-white px-3 py-2 text-xs font-medium text-[#111827] hover:bg-[#F8FAFC]"
              >
                <Plus className="h-3.5 w-3.5" />
                <span>Bilgi Tabanına Ekle</span>
              </button>
            </div>
          </>
        )}

        {/* --- ELMA SENARYOSU: DENETÇİ AJAN --- */}
        {scenarioId === 'apple' && selectedAgent.id === 'agent-auditor' && (
          <>
            <label className="flex items-start gap-2.5 text-xs text-[#374151]">
              <input
                type="checkbox"
                checked={appleConfig.requireChecksumMatch}
                onChange={(e) =>
                  onUpdateAppleConfig({
                    ...appleConfig,
                    requireChecksumMatch: e.target.checked,
                  })
                }
                className="mt-0.5 h-4 w-4 accent-[#1D4ED8]"
              />
              <span>
                <strong className="block font-semibold text-[#111827]">
                  1-0 Bütünlük Kontrolü (Checksum)
                </strong>
                Tek bir bit bile değişirse hata bildir.
              </span>
            </label>

            <ul className="divide-y divide-[#F1F5F9] border-y border-[#E2E5EA]">
              {appleConfig.auditRules.map((rule) => (
                <li key={rule.id} className="flex items-start gap-2.5 py-2.5">
                  <input
                    type="checkbox"
                    checked={rule.enabled}
                    onChange={() =>
                      onUpdateAppleConfig({
                        ...appleConfig,
                        auditRules: appleConfig.auditRules.map((r) =>
                          r.id === rule.id ? { ...r, enabled: !r.enabled } : r
                        ),
                      })
                    }
                    className="mt-1 h-4 w-4 accent-[#1D4ED8]"
                  />
                  <div className="min-w-0 flex-1">
                    <div className="text-xs font-medium text-[#111827]">{rule.label}</div>
                    <div className="mt-0.5 text-[11px] text-[#64748B]">
                      Hedef: {rule.target === 'question' ? 'Soru' : 'Cevap'} · Kelime:{' '}
                      <span className="font-mono text-[#334155]">{rule.expectedTerm}</span> ·{' '}
                      {rule.severity === 'error' ? 'Hata' : 'Uyarı'}
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() =>
                      onUpdateAppleConfig({
                        ...appleConfig,
                        auditRules: appleConfig.auditRules.filter((r) => r.id !== rule.id),
                      })
                    }
                    aria-label={`${rule.label} kuralını sil`}
                    className="p-1 text-[#94A3B8] hover:text-[#B91C1C]"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </li>
              ))}
            </ul>

            <div className="flex flex-col gap-2">
              <div className="text-xs font-semibold text-[#374151]">Yeni Denetim Kuralı</div>
              <input
                type="text"
                placeholder="Açıklama (ör. Vitamin kelimesi geçmeli)"
                value={newRuleLabel}
                onChange={(e) => setNewRuleLabel(e.target.value)}
                className="w-full rounded-lg border border-[#CBD5E1] px-3 py-1.5 text-xs focus:border-[#1D4ED8] focus:outline-none"
              />
              <input
                type="text"
                placeholder="Aranan kelime (ör. vitamin)"
                value={newRuleTerm}
                onChange={(e) => setNewRuleTerm(e.target.value)}
                className="w-full rounded-lg border border-[#CBD5E1] px-3 py-1.5 text-xs focus:border-[#1D4ED8] focus:outline-none"
              />
              <button
                type="button"
                onClick={handleAddAppleRule}
                className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-[#CBD5E1] bg-white px-3 py-2 text-xs font-medium text-[#111827] hover:bg-[#F8FAFC]"
              >
                <Plus className="h-3.5 w-3.5" />
                <span>Kural Ekle</span>
              </button>
            </div>
          </>
        )}

        {/* --- KOD SENARYOSU: KOD YAZAN AJAN --- */}
        {scenarioId === 'code_terminal' && selectedAgent.id === 'agent-coder' && (
          <>
            <div>
              <label
                htmlFor="code-task-select"
                className="block text-xs font-semibold text-[#374151]"
              >
                Hazır Görev Şablonu
              </label>
              <select
                id="code-task-select"
                value={codeConfig.selectedTaskId}
                onChange={(e) => handleSelectTask(e.target.value)}
                className="mt-1.5 w-full rounded-lg border border-[#CBD5E1] bg-white px-3 py-2 text-sm text-[#111827] focus:border-[#1D4ED8] focus:outline-none"
              >
                {CODE_TASK_TEMPLATES.map((task) => (
                  <option key={task.id} value={task.id}>
                    {task.title}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label
                htmlFor="agent-source-code"
                className="block text-xs font-semibold text-[#374151]"
              >
                Ajanın Ürettiği JavaScript Kodu
              </label>
              <textarea
                id="agent-source-code"
                rows={10}
                spellCheck={false}
                value={codeConfig.customCode}
                onChange={(e) =>
                  onUpdateCodeConfig({
                    ...codeConfig,
                    customCode: e.target.value,
                  })
                }
                className="mt-1.5 w-full rounded-lg border border-[#CBD5E1] bg-[#0F172A] p-3 font-mono text-xs leading-relaxed text-[#E2E8F0] focus:border-[#1D4ED8] focus:outline-none"
              />
            </div>
          </>
        )}

        {/* --- KOD SENARYOSU: YAZICI / TERMİNAL / DENETÇİ --- */}
        {scenarioId === 'code_terminal' &&
          (selectedAgent.id === 'agent-writer' ||
            selectedAgent.id === 'agent-terminal' ||
            selectedAgent.id === 'agent-code-auditor') && (
            <>
              <label className="flex items-start gap-2.5 text-xs text-[#374151]">
                <input
                  type="checkbox"
                  checked={codeConfig.autoExecuteInTerminal}
                  onChange={(e) =>
                    onUpdateCodeConfig({
                      ...codeConfig,
                      autoExecuteInTerminal: e.target.checked,
                    })
                  }
                  className="mt-0.5 h-4 w-4 accent-[#1D4ED8]"
                />
                <span>
                  <strong className="block font-semibold text-[#111827]">
                    Terminale Gelince Otomatik Çalıştır
                  </strong>
                  Kapalıysa kod terminale yazılır ama çalıştırılmayı bekler.
                </span>
              </label>

              <label className="flex items-start gap-2.5 text-xs text-[#374151]">
                <input
                  type="checkbox"
                  checked={codeConfig.blockUnsafePatterns}
                  onChange={(e) =>
                    onUpdateCodeConfig({
                      ...codeConfig,
                      blockUnsafePatterns: e.target.checked,
                    })
                  }
                  className="mt-0.5 h-4 w-4 accent-[#1D4ED8]"
                />
                <span>
                  <strong className="block font-semibold text-[#111827]">
                    Güvenlik Filtresi (fetch, eval, DOM engeli)
                  </strong>
                  Yasaklı çağrıları çalıştırmadan önce durdurur ve hata bildirir.
                </span>
              </label>

              <label className="flex items-start gap-2.5 text-xs text-[#374151]">
                <input
                  type="checkbox"
                  checked={codeConfig.requireChecksumMatch}
                  onChange={(e) =>
                    onUpdateCodeConfig({
                      ...codeConfig,
                      requireChecksumMatch: e.target.checked,
                    })
                  }
                  className="mt-0.5 h-4 w-4 accent-[#1D4ED8]"
                />
                <span>
                  <strong className="block font-semibold text-[#111827]">
                    1-0 Bütünlük Kontrolü (Checksum)
                  </strong>
                  Kod paketi yolda bozulursa Denetçi Ajan alarm verir.
                </span>
              </label>

              <div>
                <label
                  htmlFor="code-expected-term"
                  className="block text-xs font-semibold text-[#374151]"
                >
                  Beklenen Çıktı İfadesi
                </label>
                <input
                  id="code-expected-term"
                  type="text"
                  value={codeConfig.expectedOutputTerm}
                  onChange={(e) => {
                    const value = e.target.value;
                    onUpdateCodeConfig({
                      ...codeConfig,
                      expectedOutputTerm: value,
                      auditRules: codeConfig.auditRules.map((r, i) =>
                        i === 0 ? { ...r, expectedTerm: value } : r
                      ),
                    });
                  }}
                  className="mt-1.5 w-full rounded-lg border border-[#CBD5E1] bg-white px-3 py-2 text-sm text-[#111827] focus:border-[#1D4ED8] focus:outline-none"
                />
              </div>
            </>
          )}

        {/* Seçili Ajanın Son Çıktısı */}
        <div className="border-t border-[#E2E5EA] pt-4">
          <div className="text-xs font-semibold text-[#374151]">Son Çıktı</div>
          <pre className="mt-1.5 max-h-40 overflow-auto rounded-lg bg-[#F8FAFC] p-3 font-mono text-xs leading-relaxed text-[#1F2937] whitespace-pre-wrap break-words lab-scroll">
            {selectedAgent.lastOutput}
          </pre>
        </div>

        <button
          type="button"
          onClick={onRunNow}
          className="w-full rounded-lg bg-[#1D4ED8] px-4 py-2.5 text-sm font-medium text-white transition-colors hover:bg-[#1E40AF]"
        >
          Değişikliklerle Yeniden Çalıştır
        </button>
      </div>
    </aside>
  );
}
