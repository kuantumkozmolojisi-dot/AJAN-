/**
 * Hazır Senaryolar ve Ajan Başlangıç Verileri
 *
 * 1) Elma Bilgi Zinciri: Kullanıcının verdiği "elma nedir?" örneğinin
 *    gerçek, kural tabanlı ve düzenlenebilir hali.
 * 2) Kod → Terminal Zinciri: Bir ajanın ürettiği kodu diğer ajanın
 *    terminale yazıp anında çalıştırdığı görevler.
 */

import type {
  AppleScenarioConfig,
  CodeScenarioConfig,
  CodeTaskTemplate,
} from '../types';

export const DEFAULT_APPLE_CONFIG: AppleScenarioConfig = {
  questionPrompt: 'elma nedir?',
  expectedQuestionTerm: 'elma',
  requireChecksumMatch: true,
  facts: [
    {
      id: 'fact-tur',
      key: 'tur',
      label: 'Tür',
      value: 'Elma, gülgiller familyasından yenilebilir bir meyve türüdür.',
      enabled: true,
    },
    {
      id: 'fact-renk',
      key: 'renk',
      label: 'Renk',
      value: 'Olgunlaşma ve çeşide göre kırmızı, yeşil veya sarı olabilir.',
      enabled: true,
    },
    {
      id: 'fact-tat',
      key: 'tat',
      label: 'Tat ve Doku',
      value: 'Tatlı veya mayhoş tattadır; kabuğu ince, içi sulu ve gevrek yapıdadır.',
      enabled: true,
    },
    {
      id: 'fact-cekirdek',
      key: 'cekirdek',
      label: 'Çekirdek',
      value: 'Orta kısmında koyu kahverengi küçük çekirdekler bulunur.',
      enabled: true,
    },
    {
      id: 'fact-agac',
      key: 'agac',
      label: 'Yetişme',
      value: 'Ilıman iklimlerde ağaçta yetişir ve genellikle sonbaharda toplanır.',
      enabled: true,
    },
  ],
  auditRules: [
    {
      id: 'rule-q-apple',
      label: 'Soru elma hakkında olmalı',
      expectedTerm: 'elma',
      target: 'question',
      severity: 'error',
      enabled: true,
    },
    {
      id: 'rule-a-meyve',
      label: 'Cevapta meyve bilgisi geçmeli',
      expectedTerm: 'meyve',
      target: 'answer',
      severity: 'error',
      enabled: true,
    },
    {
      id: 'rule-a-renk',
      label: 'Cevapta renk bilgisi (kırmızı/yeşil/sarı) geçmeli',
      expectedTerm: 'kırmızı',
      target: 'answer',
      severity: 'error',
      enabled: true,
    },
    {
      id: 'rule-a-cekirdek',
      label: 'Cevapta çekirdek bilgisi geçmeli',
      expectedTerm: 'çekirdek',
      target: 'answer',
      severity: 'warning',
      enabled: true,
    },
  ],
};

export const CODE_TASK_TEMPLATES: CodeTaskTemplate[] = [
  {
    id: 'task-elma-hesap',
    title: 'Elma Kasası Hesabı',
    prompt: 'Bir kasadaki elmaların toplam ağırlığını ve tutarını hesapla.',
    expectedOutputIncludes: 'Toplam tutar',
    code: `const elmalar = [
  { tur: "Amasya", kg: 4, fiyat: 35 },
  { tur: "Granny Smith", kg: 2.5, fiyat: 42 },
  { tur: "Starking", kg: 3, fiyat: 38 }
];

const toplamKg = elmalar.reduce((s, e) => s + e.kg, 0);
const toplamTutar = elmalar.reduce((s, e) => s + e.kg * e.fiyat, 0);

console.log("Toplam ağırlık:", toplamKg, "kg");
console.log("Toplam tutar:", toplamTutar, "TL");
return { toplamKg, toplamTutar };`,
  },
  {
    id: 'task-asal-sayilar',
    title: 'Asal Sayı Bulucu',
    prompt: '1 ile 40 arasındaki tüm asal sayıları bul ve yazdır.',
    expectedOutputIncludes: 'Asal adet',
    code: `function asalMi(n) {
  if (n < 2) return false;
  for (let i = 2; i * i <= n; i++) {
    if (n % i === 0) return false;
  }
  return true;
}

const asallar = [];
for (let n = 1; n <= 40; n++) {
  if (asalMi(n)) asallar.push(n);
}

console.log("Asal sayılar:", asallar.join(", "));
console.log("Asal adet:", asallar.length);`,
  },
  {
    id: 'task-binary-elma',
    title: 'Elma Kelimesini 1-0 Koduna Çevir',
    prompt: '"elma" kelimesinin her harfini 8-bit ikili koda dönüştür.',
    expectedOutputIncludes: '01100101',
    code: `const kelime = "elma";
for (const harf of kelime) {
  const kod = harf.charCodeAt(0);
  const ikili = kod.toString(2).padStart(8, "0");
  console.log(harf, "->", kod, "->", ikili);
}`,
  },
  {
    id: 'task-guvenlik-test',
    title: 'Hata ve Güvenlik Testi',
    prompt: 'Terminal güvenlik filtresinin yasaklı bir çağrıyı nasıl yakaladığını test et.',
    expectedOutputIncludes: 'Tamamlandı',
    code: `// Güvenlik filtresi açıkken fetch() engellenir ve denetçi hata verir.
fetch("https://ornek.local/veri");
console.log("Tamamlandı");`,
  },
];

export const DEFAULT_CODE_CONFIG: CodeScenarioConfig = {
  selectedTaskId: CODE_TASK_TEMPLATES[0].id,
  customCode: CODE_TASK_TEMPLATES[0].code,
  autoExecuteInTerminal: true,
  blockUnsafePatterns: true,
  expectedOutputTerm: CODE_TASK_TEMPLATES[0].expectedOutputIncludes,
  requireChecksumMatch: true,
  auditRules: [
    {
      id: 'rule-code-output',
      label: 'Terminal çıktısı beklenen ifadeyi içermeli',
      expectedTerm: 'Toplam tutar',
      target: 'stdout',
      severity: 'error',
      enabled: true,
    },
  ],
};
