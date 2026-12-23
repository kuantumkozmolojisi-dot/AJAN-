/**
 * Yerel İnşa Motoru — Gelişmiş Doğal Dil → Kod Sentezleyicisi (API Gerekmez)
 *
 * Türkçe ve İngilizce sözlü/yazılı komutları analiz eder:
 * - Hedef dili (HTML/Web, JavaScript, TypeScript, Python, SQL) akıllıca seçer.
 * - Alan adlarını (entities), sayısal kuralları (KDV, indirim, dakika, kargo eşiği, min uzunluk)
 *   ve özellikleri (arama, silme, filtreleme, koyu tema, CSV, localStorage, doğrulama) çıkarır.
 * - Temiz, güvenli ve A1–A7 doğrulamasından geçecek çalışan kod üretir.
 * - İteratif takip komutlarını ("buna arama kutusu ekle", "koyu tema yap", "KDV'yi %20 yap",
 *   "CSV ekle", "hata kontrolü ekle") mevcut kod üzerinde uygular.
 */

import type { BuildPlan, BuilderTargetLanguage } from '../shared/contracts.ts';
import {
  buildAudioSynthAppHtml,
  buildBudgetAppHtml,
  buildCalculatorAppHtml,
  buildCanvasDrawAppHtml,
  buildChartStudioHtml,
  buildColorStudioHtml,
  buildConverterAppHtml,
  buildCustomCrudAppHtml,
  buildEncodingStudioHtml,
  buildFormAppHtml,
  buildGameAppHtml,
  buildGeneratorStudioHtml,
  buildKanbanAppHtml,
  buildLandingAppHtml,
  buildMarkdownStudioHtml,
  buildMemoryGameHtml,
  buildNotesAppHtml,
  buildPathfinderLabHtml,
  buildPhysics3dSimHtml,
  buildPortfolioLabHtml,
  buildQuizAppHtml,
  buildRegexLabHtml,
  buildStorefrontAppHtml,
  buildTimerAppHtml,
  buildTodoAppHtml,
  buildUniversalInteractiveHtml,
  buildWaveSignalLabHtml,
} from './localBuilderHtml.ts';

type BuiltLanguage = 'HTML' | 'JavaScript' | 'TypeScript' | 'Python' | 'SQL';

interface ParsedIntent {
  language: BuiltLanguage;
  archetype: string;
  title: string;
  entities: string[];
  features: Set<string>;
  darkTheme: boolean;
  vatRate: number;
  discountRate: number;
  freeShippingThreshold: number | null;
  shippingFee: number;
  minPasswordLength: number;
  timerMinutes: number;
  extractedNumbers: string[];
  isModification: boolean;
  rawPrompt: string;
  thresholdValue: number | null;
}

interface DomainTemplate {
  pattern: RegExp;
  title: string;
  fields: string[];
}

const DOMAIN_TEMPLATES: DomainTemplate[] = [
  { pattern: /kitap|kütüphane|kutuphane|okuma|yazar|roman/i, title: 'Kitaplık Takip Paneli', fields: ['Kitap Adı', 'Yazar', 'Sayfa', 'Durum'] },
  { pattern: /stok|envanter|depo|ürün|urun|barkod/i, title: 'Stok ve Envanter Paneli', fields: ['Ürün Adı', 'Kategori', 'Stok', 'Fiyat'] },
  { pattern: /hasta|klinik|randevu|muayene|doktor|poliklinik/i, title: 'Hasta ve Randevu Takibi', fields: ['Hasta Adı', 'Bölüm', 'Tarih', 'Durum'] },
  { pattern: /öğrenci|ogrenci|okul|ders|sınav|sinav|not\s*takip/i, title: 'Öğrenci Not ve Takip Paneli', fields: ['Öğrenci Adı', 'Ders', 'Puan', 'Tarih'] },
  { pattern: /personel|çalışan|calisan|\bik\b|insan kaynak|ekip|maaş|maas/i, title: 'Personel Yönetimi Paneli', fields: ['Ad Soyad', 'Departman', 'E-posta', 'Maaş'] },
  { pattern: /(?:araç|arac)\s+(?:filo|bakım|bakim|servis|kiralama|takip)|filo|plaka|otomobil|araba|taşıt|tasit/i, title: 'Araç ve Filo Bakım Paneli', fields: ['Plaka', 'Model', 'Km', 'Durum'] },
  { pattern: /restoran|sipariş|siparis|menü|menu|kafe|masa/i, title: 'Restoran Sipariş Paneli', fields: ['Sipariş', 'Masa', 'Tutar', 'Durum'] },
  { pattern: /fatura|ödeme|odeme|alacak|tahsilat|veresiye/i, title: 'Fatura ve Ödeme Takip Paneli', fields: ['Firma', 'Tutar', 'Tarih', 'Durum'] },
  { pattern: /müşteri|musteri|\bcrm\b|satış|satis|teklif|bayi/i, title: 'Müşteri ve CRM Paneli', fields: ['Müşteri Adı', 'E-posta', 'Şehir', 'Durum'] },
  { pattern: /spor|egzersiz|antrenman|fitness|\bgym\b|koşu|kosu/i, title: 'Antrenman Takip Paneli', fields: ['Egzersiz', 'Süre (dk)', 'Kalori', 'Tarih'] },
  { pattern: /etkinlik|bilet|konser|seminer|konferans|organizasyon/i, title: 'Etkinlik ve Bilet Paneli', fields: ['Etkinlik', 'Tarih', 'Kapasite', 'Durum'] },
  { pattern: /emlak|kiralık|kiralik|daire|konut|ilan/i, title: 'Emlak Portföy Paneli', fields: ['Başlık', 'İlçe', 'Fiyat', 'Durum'] },
  { pattern: /kargo|teslimat|lojistik|gönderi|gonderi|kurye/i, title: 'Kargo ve Teslimat Takibi', fields: ['Takip No', 'Alıcı', 'Şehir', 'Durum'] },
  { pattern: /destek|ticket|arıza|ariza|talep|şikayet|sikayet/i, title: 'Destek ve Talep Paneli', fields: ['Başlık', 'Kategori', 'Öncelik', 'Durum'] },
  { pattern: /tarım|tarim|sera|sensör|sensor|cihaz|\biot\b|sıcaklık|sicaklik/i, title: 'Sensör ve Cihaz İzleme Paneli', fields: ['Cihaz Adı', 'Konum', 'Ölçüm Değeri', 'Durum'] },
  { pattern: /diyet|beslenme|kalori|öğün|ogun|yemek/i, title: 'Beslenme ve Kalori Günlüğü', fields: ['Öğün', 'Miktar', 'Kalori', 'Tarih'] },
  { pattern: /abonelik|üyelik|uyelik|paket|lisans/i, title: 'Abonelik Takip Paneli', fields: ['Hizmet', 'Ücret', 'Vade', 'Durum'] },
  { pattern: /demirbaş|demirbas|zimmet|ekipman|donanım|donanim/i, title: 'Demirbaş ve Zimmet Takibi', fields: ['Ekipman', 'Personel', 'Tarih', 'Durum'] },
];

function capitalizeTr(text: string): string {
  const clean = text.trim();
  if (!clean) return 'Uygulama';
  return clean.charAt(0).toLocaleUpperCase('tr-TR') + clean.slice(1);
}

function toSafeIdentifier(raw: string, fallback = 'alan'): string {
  const map: Record<string, string> = {
    ç: 'c', ğ: 'g', ı: 'i', ö: 'o', ş: 's', ü: 'u',
    Ç: 'c', Ğ: 'g', İ: 'i', Ö: 'o', Ş: 's', Ü: 'u',
  };
  const ascii = raw
    .split('')
    .map((ch) => map[ch] ?? ch)
    .join('')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '_')
    .replace(/^_+|_+$/g, '');
  if (!ascii || /^[0-9]/.test(ascii)) return fallback;
  return ascii;
}

function toCamel(raw: string): string {
  const parts = toSafeIdentifier(raw).split('_').filter(Boolean);
  return parts
    .map((p, i) => (i === 0 ? p : p.charAt(0).toUpperCase() + p.slice(1)))
    .join('');
}

function detectIsModification(prompt: string, existingCode?: string): boolean {
  if (!existingCode || existingCode.trim().length < 20) return false;
  const q = prompt.toLocaleLowerCase('tr-TR');
  const modPattern = /(?:^|[\s.,;:!?'’])(buna|bunu|mevcut|üzerine|uzerine|ekle|ekleyelim|değiştir|degistir|güncelle|guncelle|yapalım|yapalim|çevir|cevir|dönüştür|donustur|kaldır|kaldir|daha|olsun)(?=$|[\s.,;:!?'’])/;
  const paramTunePattern = /(?:oran[ıi]n[ıi]|kdv|indirimi|şifre|parola|karakter|tema|limit|eşik|hız|timeout|süre).*?\byap\b/i;
  const resetPattern = /^(yeni|sıfırdan|sifirdan|baştan|bastan)(?=$|\s)/;
  return (modPattern.test(q) || paramTunePattern.test(q)) && !resetPattern.test(q.trim());
}

function inferDomainTemplate(prompt: string): DomainTemplate | null {
  for (const tpl of DOMAIN_TEMPLATES) {
    if (tpl.pattern.test(prompt)) return tpl;
  }
  return null;
}

function extractEntities(prompt: string): string[] {
  const results: string[] = [];

  // Kalıp 1: "alanları: ad, soyad, e-posta" / "sütunlar: id, isim, fiyat"
  const explicitMatch = prompt.match(/(?:alanlar[ıi]?|sütunlar[ıi]?|sutunlar[ıi]?|bilgiler[ıi]?|field(?:s)?)\s*[:=-]\s*([^.;\n]+)/i);
  if (explicitMatch) {
    const items = explicitMatch[1]
      .split(/,|;|\bve\b|\band\b/i)
      .map((s) => s.trim().replace(/^["']|["']$/g, ''))
      .filter((s) => s.length >= 2 && s.length <= 28);
    items.forEach((it) => results.push(capitalizeTr(it)));
  }

  // Kalıp 2: "ad, fiyat ve stok tutan/içeren/olan"
  if (results.length === 0) {
    const holdMatch = prompt.match(/([a-zA-ZçğıöşüÇĞİÖŞÜ\s,\-]+?)\s+(?:tutan|içeren|iceren|alan|kaydeden|giren)/i);
    if (holdMatch && /,|ve/i.test(holdMatch[1])) {
      const cleaned = holdMatch[1]
        .replace(/^.*?(?:bir|olan|için|icin|ile|yap|oluştur)\s+/i, '')
        .split(/,|\bve\b/i)
        .map((s) => s.trim())
        .filter((s) => s.length >= 2 && s.length <= 24 && !/^(uygulama|panel|form|tablo|sistem|ekran|sayfa)$/i.test(s));
      cleaned.forEach((it) => results.push(capitalizeTr(it)));
    }
  }

  // Kalıp 3: Alan adı belirtilmemişse etki alanı sözlüğünden otomatik çıkar
  if (results.length === 0) {
    const inferred = inferDomainTemplate(prompt);
    if (inferred) {
      return inferred.fields.slice();
    }
  }

  // Kalıp 4: Tamamen yeni / bilinmeyen konularda anlamlı kelimelerden akıllı alan çıkarımı
  if (results.length === 0) {
    const STOP_WORDS = new Set([
      'bana', 'bir', 'tane', 'lütfen', 'lutfen', 'ile', 'için', 'icin', 'olan', 'yapan', 'olsun',
      'yap', 'yaz', 'oluştur', 'olustur', 'geliştir', 'gelistir', 'tasarla', 'uygulama', 'uygulaması',
      'uygulamasi', 'panel', 'paneli', 'araç', 'arac', 'aracı', 'araci', 'sistem', 'sistemi', 'modül',
      'modul', 'modülü', 'kod', 'kodu', 'web', 'html', 'javascript', 'typescript', 'python', 'sql',
      'modern', 'koyu', 'açık', 'acik', 'tema', 'temalı', 'temali', 'basit', 'gelişmiş', 'gelismis',
      'özel', 'ozel', 'etkileşimli', 'etkilesimli', 'interaktif', 'hesaplama', 'hesaplayan', 'simülatör',
      'simulator', 'simülatörü', 'çalışan', 'calisan', 'canlı', 'canli', 'günlük', 'gunluk', 'veya',
    ]);
    const keywords = prompt
      .replace(/[^a-zA-ZçğıöşüÇĞİÖŞÜ0-9\s]/g, ' ')
      .split(/\s+/)
      .map((w) => w.trim())
      .filter((w) => w.length >= 3 && !/^\d+$/.test(w) && !STOP_WORDS.has(w.toLocaleLowerCase('tr-TR')));
    for (const kw of keywords) {
      const cap = capitalizeTr(kw);
      if (!results.includes(cap)) results.push(cap);
      if (results.length >= 3) break;
    }
    if (results.length > 0 && !results.some((r) => /Oran|Katsayı|Hedef|Sınır|Miktar|Değer/i.test(r))) {
      results.push('Katsayı');
      results.push('Hedef Sınır');
    }
  }

  return [...new Set(results)].slice(0, 6);
}

function extractTitle(prompt: string, archetype: string): string {
  const q = prompt.toLocaleLowerCase('tr-TR');
  const defaults: Record<string, string> = {
    'todo-app': 'Görev Takip Uygulaması',
    'budget-tracker': 'Gelir-Gider Takipçisi',
    'timer-app': 'Zamanlayıcı / Pomodoro',
    'calculator-app': 'Hesap Makinesi',
    'notes-app': 'Hızlı Not Defteri',
    'kanban-app': 'Kanban Görev Panosu',
    'quiz-app': 'İnteraktif Bilgi Testi',
    'converter-app': 'Birim ve Kur Dönüştürücü',
    'form-app': 'Doğrulamalı Başvuru Formu',
    'regex-lab': 'Regex Desen Test Laboratuvarı',
    'encoding-studio': 'JSON / Base64 / URL Stüdyosu',
    'generator-app': 'Güvenli Parola ve UUID Üreteci',
    'markdown-studio': 'Güvenli Markdown Önizleyici',
    'color-studio': 'Renk Paleti ve WCAG Kontrast Stüdyosu',
    'chart-studio': 'İnteraktif Veri ve Grafik Stüdyosu',
    'game-app': 'İnteraktif XOX Strateji Oyunu',
    'memory-game-app': 'Hafıza Kart Eşleştirme Oyunu',
    'physics-3d-sim': '3B Fizik Simülasyon Laboratuvarı',
    'pathfinder-lab': 'A* / Dijkstra / BFS Yol Bulma Laboratuvarı',
    'portfolio-lab': 'Yatırım Portföyü ve Risk Analiz Paneli',
    'wave-signal-lab': 'Fourier Dalga ve Spektrum Laboratuvarı',
    'canvas-draw-app': 'Etkileşimli Çizim Tahtası',
    'audio-synth-app': 'Web Audio Piyano ve Metronom',
    'storefront-app': 'Etkileşimli Mağaza ve Sepet Vitrini',
    'landing-app': 'Modern Web Tanıtım Sayfası',
    'universal-web-tool': 'Özel Etkileşimli Web Aracı',
    'custom-crud-app': 'Kayıt ve Takip Paneli',
    'cart-pricing': 'Sepet ve Fiyat Hesaplayıcı',
    'validator': 'Girdi Doğrulama Modülü',
    'stats-utils': 'İstatistik ve Veri Analizi',
    'text-utils': 'Metin İşleme Araçları',
    'async-utils': 'Asenkron Yardımcı Modül',
    'data-pipeline': 'Veri Gruplama ve Pipeline Modülü',
    'date-utils': 'Tarih ve İş Günü Yardımcıları',
    'auth-utils': 'Güvenli Parola ve Oturum Modülü',
    'csv-json': 'CSV ve JSON Dönüştürücü',
    'express-api': 'REST API Sunucu Modülü',
    'algorithms': 'Algoritma ve Arama Modülü',
    'data-structures': 'Veri Yapıları (LRU Cache / Heap)',
    'http-client': 'Güvenli HTTP İstemcisi (SSRF Korumalı)',
    'state-machine': 'Durum Makinesi (İş Akışı Motoru)',
    'finance-calc': 'Finans ve Kredi Hesaplayıcı',
    'regex-utils': 'Regex ve Örüntü Ayrıştırma Modülü',
    'matrix-math': 'Matris ve Vektör Hesaplama Modülü',
    'graph-utils': 'Graf ve Bağımlılık Çözümleyici',
    'scheduler-utils': 'Görev Zamanlayıcı ve Çakışma Analizörü',
    'universal-module': 'Özel Amaçlı Çözüm Modülü',
    'custom-function': 'Özel Amaçlı İşlem Modülü',
    'crud-manager': 'Kayıt Yönetimi Sınıfı',
    'sql-schema': 'Veritabanı Şema ve Sorguları',
  };

  // Kullanıcının özel konu adını yakala (ör. "kitap takip uygulaması", "müşteri kayıt paneli")
  const topicMatch = prompt.match(/([a-zA-ZçğıöşüÇĞİÖŞÜ0-9\s]{3,36}?)\s+(?:uygulamas[ıi]|paneli|ekran[ıi]|sayfas[ıi]|formu|listesi|sistemi|takip[çc]isi|y[öo]neticisi|arac[ıi]|st[üu]dyosu|oyunu|sim[üu]lat[öo]r[üu])/i);
  if (topicMatch) {
    const raw = topicMatch[1]
      .replace(/^(?:bana|bir|tane|yeni|modern|koyu|açık|temalı|temali|basit|gelişmiş|gelismis|süper|super|güzel|guzel|hızlı|hizli|interaktif|etkileşimli)\s+/gi, '')
      .trim();
    if (raw.length >= 3 && !/^(bunu|şunu|sunu|kendi)$/i.test(raw)) {
      return `${capitalizeTr(raw)} ${/oyun/i.test(prompt) ? 'Oyunu' : 'Paneli'}`;
    }
  }

  const domain = inferDomainTemplate(prompt);
  if (domain && archetype === 'custom-crud-app') return domain.title;

  if (/pomodoro/i.test(q)) return 'Pomodoro Zamanlayıcı';
  if (/kronometre/i.test(q)) return 'Kronometre';
  return defaults[archetype] ?? 'Özel Kod Modülü';
}

export function parsePromptIntent(
  prompt: string,
  targetLanguage: BuilderTargetLanguage = 'auto',
  existingCode?: string,
  existingLanguage?: string
): ParsedIntent {
  const q = prompt.toLocaleLowerCase('tr-TR');
  const isModification = detectIsModification(prompt, existingCode);
  const features = new Set<string>();
  const extractedNumbers: string[] = [];

  // Özellik tespiti
  if (/(?:^|[^a-zA-ZçğıöşüÇĞİÖŞÜ])(ara|arama|arayan|search|filtre\w*|bul\w*)(?=$|[^a-zA-ZçğıöşüÇĞİÖŞÜ])/i.test(q)) features.add('search');
  if (/sil|silme|delete|kaldır|kaldir/i.test(q)) features.add('delete');
  if (/düzenle|duzenle|güncelle|guncelle|edit/i.test(q)) features.add('edit');
  if (/csv|excel|dışa aktar|disa aktar|indir|export/i.test(q)) features.add('exportCsv');
  if (/json\s*(indir|ekle|dışa aktar|export)/i.test(q)) features.add('exportJson');
  if (/kaydet|sakla|kalıcı|kalici|localstorage|hafıza|hafiza/i.test(q)) features.add('storage');
  if (/doğrula|dogrula|kontrol|validasyon|validation|şifre|sifre|e-posta|email/i.test(q)) features.add('validation');
  if (/istatistik|özet|ozet|ortalama|toplam|grafik|stats/i.test(q)) features.add('stats');
  if (/hız|hiz|rate|limit|retry|tekrar dene|timeout|cache|debounce/i.test(q)) features.add('resilience');
  if (/sırala|sirala|sort/i.test(q)) features.add('sort');
  if (/ilişki|iliski|foreign|join|iki tablo|2 tablo|müşteri.*sipariş|musteri.*siparis|ürün.*kategori|urun.*kategori|yazar.*kitap/i.test(q)) features.add('relational');

  const darkTheme = /koyu tema|dark mode|dark tema|karanlık|karanlik|gece modu/i.test(q);
  if (darkTheme) features.add('darkTheme');

  // Sayısal parametreler
  let vatRate = 20;
  const vatMatch = q.match(/(?:kdv|vergi)[^%\d]{0,16}%?\s*(\d{1,2})\b|%\s*(\d{1,2})\s*(?:kdv|vergi)/i);
  if (vatMatch) {
    vatRate = Number(vatMatch[1] || vatMatch[2]);
    extractedNumbers.push(`KDV: %${vatRate}`);
  } else if (/kdv|vergi/i.test(q)) {
    extractedNumbers.push(`KDV: %${vatRate} (varsayılan)`);
  }

  let discountRate = 10;
  const discMatch = q.match(/(?:indirim)[^%\d]{0,16}%?\s*(\d{1,2})\b|%\s*(\d{1,2})\s*(?:indirim)/i);
  if (discMatch) {
    discountRate = Number(discMatch[1] || discMatch[2]);
    extractedNumbers.push(`İndirim: %${discountRate}`);
  }

  let freeShippingThreshold: number | null = null;
  let shippingFee = 49.9;
  const shipMatch = q.match(/(\d{2,6})\s*(?:tl|₺|lira)?\s*(?:üzeri|uzeri|üstü|ustu)\s*(?:ücretsiz|ucretsiz|bedava)\s*kargo/i);
  if (shipMatch) {
    freeShippingThreshold = Number(shipMatch[1]);
    extractedNumbers.push(`Ücretsiz kargo eşiği: ${freeShippingThreshold} TL`);
  }

  let minPasswordLength = 8;
  const pwLenMatch = q.match(/(?:en az|min(?:imum)?)\s*(\d{1,2})\s*(?:karakter|hane)/i);
  if (pwLenMatch) {
    minPasswordLength = Math.max(4, Math.min(64, Number(pwLenMatch[1])));
    extractedNumbers.push(`Min uzunluk: ${minPasswordLength}`);
  }

  let timerMinutes = 25;
  const minMatch = q.match(/(\d{1,3})\s*(?:dakika|dk|min)/i);
  if (minMatch) {
    timerMinutes = Math.max(1, Math.min(180, Number(minMatch[1])));
    extractedNumbers.push(`Süre: ${timerMinutes} dk`);
  }

  let thresholdValue: number | null = null;
  const thresholdMatch = q.match(/(?:eşik|esik|limit|sınır|sinir|altında|altinda|üzerinde|uzerinde)\s*[:=]?\s*(-?\d+(?:[.,]\d+)?)/i);
  if (thresholdMatch) {
    thresholdValue = Number(thresholdMatch[1].replace(',', '.'));
    extractedNumbers.push(`Eşik değeri: ${thresholdValue}`);
  }

  // Dil tespiti
  let language: BuiltLanguage;
  if (targetLanguage !== 'auto') {
    language = targetLanguage;
  } else if (isModification && /\btypescript['’]?[ey]\s*(çevir|cevir|dönüştür|donustur|yap)/i.test(q)) {
    language = 'TypeScript';
  } else if (isModification && /\bpython['’]?[ae]\s*(çevir|cevir|dönüştür|donustur|yap)/i.test(q)) {
    language = 'Python';
  } else if (isModification && /\bjavascript['’]?[ey]\s*(çevir|cevir|dönüştür|donustur|yap)/i.test(q)) {
    language = 'JavaScript';
  } else if (isModification && existingLanguage && ['HTML', 'JavaScript', 'TypeScript', 'Python', 'SQL'].includes(existingLanguage)) {
    language = existingLanguage as BuiltLanguage;
  } else if (/\bsql\b|postgres|mysql|sqlite|veritabanı|veritabani|tablo oluştur|tablo olustur|join\b|select\b/i.test(q)) {
    language = 'SQL';
  } else if (/\bpython\b|\.py\b|pandas|flask|fastapi|def\s+/i.test(q)) {
    language = 'Python';
  } else if (/\btypescript\b|\bts\b|interface\b|tip güvenli|tip guvenli/i.test(q)) {
    language = 'TypeScript';
  } else if (/\b(javascript|node\.js|nodejs|js)\b/i.test(q) && !/\b(html|web sayfası|web sayfasi)\b/i.test(q)) {
    language = 'JavaScript';
  } else if (
    /\b(api|express|endpoint|sunucu|backend|sınıf|sinif|algoritma|fonksiyon|modül|modul|csv.*json|json.*csv|hash|scrypt|pbkdf2|lru|heap|state\s*machine|durum makinesi|binary\s*search|matris|vektör|graf|bfs|dfs|cli)\b/i.test(q) &&
    !/\b(html|web|site|sayfa|arayüz|arayuz|uygulama|panel|görselleştir|gorsellestir|interaktif|etkileşim|etkilesim|ızgara|izgara|osiloskop|spektrum|dalga|fourier|portföy|portfoy|simülatör|simulator|simülasyon|simulasyon)\b/i.test(q)
  ) {
    language = 'JavaScript';
  } else {
    language = 'HTML';
  }

  const domainTemplate = inferDomainTemplate(prompt);
  const explicitCrudSignal =
    Boolean(domainTemplate) ||
    /(?:alanlar[ıi]?|sütunlar[ıi]?|sutunlar[ıi]?)\s*[:=-]/i.test(prompt) ||
    /\b(takip|kayıt|kayit|liste|envanter|tablo|yönetim|yonetim|defter|stok|crud)\b/i.test(q);

  // Arketip seçimi
  let archetype = 'custom-crud-app';
  if (language === 'SQL') {
    archetype = 'sql-schema';
  } else if (language === 'HTML') {
    if (/regex|düzenli ifade|duzenli ifade|desen eşle|pattern test/i.test(q)) archetype = 'regex-lab';
    else if (/base64|url\s*encode|url\s*decode|json\s*(biçimlendir|bicimlendir|formatla|doğrula|dogrula)/i.test(q)) archetype = 'encoding-studio';
    else if (/şifre\s*üret|sifre\s*uret|parola\s*üret|uuid\s*üret|rastgele\s*(şifre|parola|kod)/i.test(q)) archetype = 'generator-app';
    else if (/markdown|md\s*önizle|md\s*editör/i.test(q)) archetype = 'markdown-studio';
    else if (/renk\s*palet|kontrast|wcag|hex.*rgb/i.test(q)) archetype = 'color-studio';
    else if (/a\*|dijkstra|yol\s*bul|pathfind|labirent|algoritma\s*görsel|algoritma\s*gorsel/i.test(q)) archetype = 'pathfinder-lab';
    else if (/portföy\s*(analiz|takip|panel|yönetim|yonetim|yatırım|yatirim)|portfoy\s*(analiz|takip|panel|yönetim|yonetim|yatırım|yatirim)|yatırım|yatirim|hisse|fon\s*analiz|risk\s*skor|bileşik\s*getiri|bilesik\s*getiri|finans\s*panel/i.test(q)) archetype = 'portfolio-lab';
    else if (/fourier|sinüs|sinus|osiloskop|spektrum|harmonik|dalga\s*(girişim|girisim|lab|sim|analiz|sinyal)|sinyal\s*(lab|analiz|işleme|isleme)/i.test(q)) archetype = 'wave-signal-lab';
    else if (/grafik|chart|çubuk grafik|veri görselleştir|svg\s*grafik/i.test(q)) archetype = 'chart-studio';
    else if (/\b3d\b|\b3b\b|üç boyut|uc boyut|fizik\s*sim|yerçekimi|yercekimi|çarpışma|carpisma|yörünge\s*(sim|mod|motor)|yorunge\s*(sim|mod|motor)|parçacık\s*sim|parcacik\s*sim|sarkaç|sarkac|newton/i.test(q)) archetype = 'physics-3d-sim';
    else if (/çizim|cizim|tuval|boyama|eskiz|whiteboard|tahta|kroki|fırça|firca|sketch/i.test(q)) archetype = 'canvas-draw-app';
    else if (/piyano|müzik|muzik|synth|nota\s*çal|metronom|ritim/i.test(q)) archetype = 'audio-synth-app';
    else if (/hafıza|hafiza|kart\s*eşleştir|memory\s*game/i.test(q)) archetype = 'memory-game-app';
    else if (/oyun|xox|tic.?tac.?toe|bulmaca/i.test(q)) archetype = 'game-app';
    else if (/e-ticaret|eticaret|mağaza|magaza|dükkan|dukkan|vitrin|katalog|online\s*(satış|satis|sipariş|siparis)|sepetli/i.test(q)) archetype = 'storefront-app';
    else if (/landing|tanıtım|tanitim|portföy\s*(sitesi|sayfası|tanıtım|tasarım)|portfoy\s*(sitesi|sayfası|tanıtım|tasarım)|ajans|kurumsal\s*site|web\s*sitesi|rezervasyon\s*sitesi/i.test(q)) archetype = 'landing-app';
    else if (/kanban|pano|sütun|sutun/i.test(q)) archetype = 'kanban-app';
    else if (/quiz|sınav|sinav|bilgi test|çoktan seçmeli|soru cevap/i.test(q)) archetype = 'quiz-app';
    else if (/dönüştürücü|donusturucu|çevirici|cevirici|birim|sıcaklık|sicaklik|kur hesapla/i.test(q)) archetype = 'converter-app';
    else if (/kayıt form|kayit form|başvuru form|basvuru form|iletişim form|iletisim form|doğrulamalı form|dogrulamali form/i.test(q)) archetype = 'form-app';
    else if (/todo|görev|gorev|yapılacak|yapilacak/i.test(q)) archetype = 'todo-app';
    else if (/bütçe|butce|gelir|gider|harcama|masraf/i.test(q)) archetype = 'budget-tracker';
    else if (/pomodoro|zamanlayıcı|zamanlayici|kronometre|sayaç|sayac|geri sayım/i.test(q)) archetype = 'timer-app';
    else if (/hesap makinesi|calculator/i.test(q)) archetype = 'calculator-app';
    else if (/not defteri|notlar|not uygulama/i.test(q)) archetype = 'notes-app';
    else if (explicitCrudSignal) archetype = 'custom-crud-app';
    else archetype = 'universal-web-tool';
  } else {
    if (/parola\s*hash|şifre\s*hash|auth|scrypt|pbkdf2|kimlik doğrulama|token üret|token uret/i.test(q)) archetype = 'auth-utils';
    else if (/\bcsv\b.*\bjson\b|\bjson\b.*\bcsv\b|\bcsv\b\s*(dönüştür|donustur|ayrıştır|ayristir|parse)/i.test(q)) archetype = 'csv-json';
    else if (/lru\s*cache|öncelik kuyruğu|oncelik kuyrugu|min\s*heap|yığın|yigin|stack|kuyruk|queue|veri yapısı|veri yapisi|event\s*emitter/i.test(q)) archetype = 'data-structures';
    else if (/algoritma|ikili arama|binary\s*search|merge\s*sort|quick\s*sort|sıralama algorit|asal\s*sayı|asal\s*sayi|fibonacci/i.test(q)) archetype = 'algorithms';
    else if (/matris|vektör|vektor|matrix|dot\s*product|transpoz|determinant|çarpım tablo/i.test(q)) archetype = 'matrix-math';
    else if (/\bgraf\b|\bgraph\b|bfs|dfs|en kısa yol|en kisa yol|topolojik|bağımlılık çöz/i.test(q)) archetype = 'graph-utils';
    else if (/zamanlayıcı|zamanlayici|zamanlama|takvim|çakışma|cakisma|randevu slot|interval|cron|scheduler/i.test(q)) archetype = 'scheduler-utils';
    else if (/regex|düzenli ifade|duzenli ifade|örün(tü|tu) çıkar|desen eşle/i.test(q)) archetype = 'regex-utils';
    else if (/durum makinesi|state\s*machine|iş akışı|is akisi|workflow|geçiş kural|gecis kural|onay akış/i.test(q)) archetype = 'state-machine';
    else if (/http\s*istemci|http\s*client|fetch\s*retry|api\s*istemci|ssrf|backoff/i.test(q)) archetype = 'http-client';
    else if (/kredi|taksit|bileşik faiz|bilesik faiz|faiz hesap|kar.?zarar|net.?brüt|net.?brut|amortisman/i.test(q)) archetype = 'finance-calc';
    else if (/pipeline|grupla|group\s*by|tekilleştir|tekillestir|sayfala|pagination|unique/i.test(q)) archetype = 'data-pipeline';
    else if (/tarih|iş günü|is gunu|yaş hesapla|yas hesapla|gün fark|gun fark|hafta sonu|date/i.test(q)) archetype = 'date-utils';
    else if (/sepet|kdv|fiyat|indirim|kargo|fatura/i.test(q)) archetype = 'cart-pricing';
    else if (/doğrula|dogrula|validat|e-posta|email|şifre|sifre|parola|tc\s*kimlik|iban|telefon/i.test(q)) archetype = 'validator';
    else if (/istatistik|ortalama|medyan|standart sapma/i.test(q)) archetype = 'stats-utils';
    else if (/metin|kelime|slug|palindrom|ters|maskele|string/i.test(q)) archetype = 'text-utils';
    else if (/retry|timeout|debounce|throttle|rate.?limit|cache|asenkron|async/i.test(q)) archetype = 'async-utils';
    else if (/express|rest\s*api|endpoint|sunucu|route|backend/i.test(q) && language !== 'Python') archetype = 'express-api';
    else if (/(?:yönetici|yonetici|crud|sınıf|sinif|ekle.*sil|kayıt tut|kayit tut)/i.test(q) || Boolean(domainTemplate)) archetype = 'crud-manager';
    else if (/eşik|esik|limit|özet|ozet/i.test(q)) archetype = 'custom-function';
    else archetype = 'universal-module';
  }

  const entities = extractEntities(prompt);
  const title = extractTitle(prompt, archetype);

  return {
    language,
    archetype,
    title,
    entities,
    features,
    darkTheme,
    vatRate,
    discountRate,
    freeShippingThreshold,
    shippingFee,
    minPasswordLength,
    timerMinutes,
    extractedNumbers,
    isModification,
    rawPrompt: prompt,
    thresholdValue,
  };
}

function buildJsTsCode(intent: ParsedIntent): { code: string; usageHint: string } {
  const isTs = intent.language === 'TypeScript';

  if (intent.archetype === 'cart-pricing') {
    const threshold = intent.freeShippingThreshold ?? 500;
    const code = isTs
      ? `export interface SepetUrunu {
  ad: string;
  fiyat: number;
  adet: number;
}

export interface FiyatOzeti {
  araToplam: number;
  indirimTutari: number;
  kdvTutari: number;
  kargoUcreti: number;
  genelToplam: number;
}

export function sepetOzetiHesapla(
  urunler: SepetUrunu[],
  indirimKodu?: string,
  kdvOrani: number = ${intent.vatRate},
  ucretsizKargoEsigi: number = ${threshold}
): FiyatOzeti {
  if (!Array.isArray(urunler)) {
    throw new TypeError("Ürün listesi bir dizi olmalıdır.");
  }

  let araToplam = 0;
  for (let i = 0; i < urunler.length; i++) {
    const u = urunler[i];
    if (!u || !Number.isFinite(u.fiyat) || !Number.isFinite(u.adet)) continue;
    if (u.fiyat < 0 || u.adet <= 0) continue;
    araToplam += u.fiyat * u.adet;
  }

  const kod = (indirimKodu ?? "").trim().toUpperCase();
  const indirimOrani = kod === "INDIRIM" || kod === "YAZ${intent.discountRate}" ? ${intent.discountRate} / 100 : 0;
  const indirimTutari = Number((araToplam * indirimOrani).toFixed(2));
  const indirimliAra = Math.max(0, araToplam - indirimTutari);
  const kdvTutari = Number(((indirimliAra * kdvOrani) / 100).toFixed(2));
  const kargoUcreti = indirimliAra === 0 || indirimliAra >= ucretsizKargoEsigi ? 0 : ${intent.shippingFee};
  const genelToplam = Number((indirimliAra + kdvTutari + kargoUcreti).toFixed(2));

  return {
    araToplam: Number(araToplam.toFixed(2)),
    indirimTutari,
    kdvTutari,
    kargoUcreti,
    genelToplam,
  };
}

const ornekSepet: SepetUrunu[] = [
  { ad: "Klavye", fiyat: 1200, adet: 1 },
  { ad: "Mouse", fiyat: 450, adet: 2 },
];
console.log(sepetOzetiHesapla(ornekSepet, "YAZ${intent.discountRate}"));`
      : `function sepetOzetiHesapla(
  urunler,
  indirimKodu = "",
  kdvOrani = ${intent.vatRate},
  ucretsizKargoEsigi = ${threshold}
) {
  if (!Array.isArray(urunler)) {
    throw new TypeError("Ürün listesi bir dizi olmalıdır.");
  }

  let araToplam = 0;
  for (let i = 0; i < urunler.length; i++) {
    const u = urunler[i];
    if (!u || !Number.isFinite(u.fiyat) || !Number.isFinite(u.adet)) continue;
    if (u.fiyat < 0 || u.adet <= 0) continue;
    araToplam += u.fiyat * u.adet;
  }

  const kod = String(indirimKodu ?? "").trim().toUpperCase();
  const indirimOrani = kod === "INDIRIM" || kod === "YAZ${intent.discountRate}" ? ${intent.discountRate} / 100 : 0;
  const indirimTutari = Number((araToplam * indirimOrani).toFixed(2));
  const indirimliAra = Math.max(0, araToplam - indirimTutari);
  const kdvTutari = Number(((indirimliAra * kdvOrani) / 100).toFixed(2));
  const kargoUcreti = indirimliAra === 0 || indirimliAra >= ucretsizKargoEsigi ? 0 : ${intent.shippingFee};
  const genelToplam = Number((indirimliAra + kdvTutari + kargoUcreti).toFixed(2));

  return {
    araToplam: Number(araToplam.toFixed(2)),
    indirimTutari,
    kdvTutari,
    kargoUcreti,
    genelToplam,
  };
}

const ornekSepet = [
  { ad: "Klavye", fiyat: 1200, adet: 1 },
  { ad: "Mouse", fiyat: 450, adet: 2 },
];
console.log(sepetOzetiHesapla(ornekSepet, "YAZ${intent.discountRate}"));`;

    return {
      code,
      usageHint: `Terminal sekmesinde çalıştırarak %${intent.vatRate} KDV, %${intent.discountRate} indirim ve ${threshold} TL ücretsiz kargo hesabını görebilirsiniz.`,
    };
  }

  if (intent.archetype === 'validator') {
    const minLen = intent.minPasswordLength;
    const code = isTs
      ? `export interface DogrulamaSonucu {
  gecerli: boolean;
  hatalar: string[];
}

export function epostaGecerliMi(eposta: string): boolean {
  const temiz = eposta.trim();
  return /^[^\\s@]+@[^\\s@]+\\.[^\\s@]{2,}$/.test(temiz);
}

export function sifreKontrol(sifre: string, minUzunluk: number = ${minLen}): DogrulamaSonucu {
  const hatalar: string[] = [];
  if (sifre.length < minUzunluk) hatalar.push(\`En az \${minUzunluk} karakter olmalıdır.\`);
  if (!/[A-ZÇĞİÖŞÜ]/.test(sifre)) hatalar.push("En az 1 büyük harf içermelidir.");
  if (!/[a-zçğıöşü]/.test(sifre)) hatalar.push("En az 1 küçük harf içermelidir.");
  if (!/\\d/.test(sifre)) hatalar.push("En az 1 rakam içermelidir.");
  return { gecerli: hatalar.length === 0, hatalar };
}

export function telefonGecerliMi(telefon: string): boolean {
  const rakamlar = telefon.replace(/\\D/g, "");
  return /^(?:90)?5\\d{9}$/.test(rakamlar);
}

console.log({
  eposta: epostaGecerliMi("ornek@alanadi.com"),
  sifre: sifreKontrol("Guclu123!"),
  telefon: telefonGecerliMi("0555 123 45 67"),
});`
      : `function epostaGecerliMi(eposta) {
  const temiz = String(eposta ?? "").trim();
  return /^[^\\s@]+@[^\\s@]+\\.[^\\s@]{2,}$/.test(temiz);
}

function sifreKontrol(sifre, minUzunluk = ${minLen}) {
  const deger = String(sifre ?? "");
  const hatalar = [];
  if (deger.length < minUzunluk) hatalar.push("En az " + minUzunluk + " karakter olmalıdır.");
  if (!/[A-ZÇĞİÖŞÜ]/.test(deger)) hatalar.push("En az 1 büyük harf içermelidir.");
  if (!/[a-zçğıöşü]/.test(deger)) hatalar.push("En az 1 küçük harf içermelidir.");
  if (!/\\d/.test(deger)) hatalar.push("En az 1 rakam içermelidir.");
  return { gecerli: hatalar.length === 0, hatalar };
}

function telefonGecerliMi(telefon) {
  const rakamlar = String(telefon ?? "").replace(/\\D/g, "");
  return /^(?:90)?5\\d{9}$/.test(rakamlar);
}

console.log({
  eposta: epostaGecerliMi("ornek@alanadi.com"),
  sifre: sifreKontrol("Guclu123!"),
  telefon: telefonGecerliMi("0555 123 45 67"),
});`;
    return {
      code,
      usageHint: `E-posta, en az ${minLen} karakterlik şifre gücü ve TR cep telefonu doğrulama kuralları hazır.`,
    };
  }

  if (intent.archetype === 'stats-utils') {
    const code = `${isTs ? 'export ' : ''}function istatistikHesapla(sayilar${isTs ? ': number[]' : ''}) {
  const gecerli = sayilar.filter((n) => typeof n === "number" && Number.isFinite(n));
  if (gecerli.length === 0) {
    return { adet: 0, toplam: 0, ortalama: 0, medyan: 0, min: 0, max: 0, stdSapma: 0 };
  }
  const sirali = [...gecerli].sort((a, b) => a - b);
  const toplam = gecerli.reduce((acc, n) => acc + n, 0);
  const ortalama = toplam / gecerli.length;
  const orta = Math.floor(sirali.length / 2);
  const medyan = sirali.length % 2 === 0 ? (sirali[orta - 1] + sirali[orta]) / 2 : sirali[orta];
  const varyans = gecerli.reduce((acc, n) => acc + (n - ortalama) ** 2, 0) / gecerli.length;
  return {
    adet: gecerli.length,
    toplam: Number(toplam.toFixed(4)),
    ortalama: Number(ortalama.toFixed(4)),
    medyan,
    min: sirali[0],
    max: sirali[sirali.length - 1],
    stdSapma: Number(Math.sqrt(varyans).toFixed(4)),
  };
}

console.log(istatistikHesapla([12, 18, 25, 25, 40, 100]));`;
    return {
      code,
      usageHint: 'Boş dizi ve geçersiz değerlere karşı korumalı istatistik fonksiyonu.',
    };
  }

  if (intent.archetype === 'text-utils') {
    const code = `${isTs ? 'export ' : ''}function slugOlustur(metin${isTs ? ': string' : ''})${isTs ? ': string' : ''} {
  const harita${isTs ? ': Record<string, string>' : ''} = { ç: "c", ğ: "g", ı: "i", ö: "o", ş: "s", ü: "u" };
  return String(metin)
    .toLocaleLowerCase("tr-TR")
    .split("")
    .map((ch) => harita[ch] ?? ch)
    .join("")
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
}

${isTs ? 'export ' : ''}function kelimeSikligi(metin${isTs ? ': string' : ''})${isTs ? ': Record<string, number>' : ''} {
  const sonuc${isTs ? ': Record<string, number>' : ''} = {};
  const kelimeler = String(metin).toLocaleLowerCase("tr-TR").match(/[a-zçğıöşü0-9]+/gi) ?? [];
  for (const k of kelimeler) {
    sonuc[k] = (sonuc[k] ?? 0) + 1;
  }
  return sonuc;
}

console.log(slugOlustur("Türkçe Gelişmiş Kod Analizi 2026!"));
console.log(kelimeSikligi("kod analiz ajan kod doğrulama ajan"));`;
    return { code, usageHint: 'Türkçe karakter uyumlu URL slug ve kelime sıklığı araçları.' };
  }

  if (intent.archetype === 'async-utils') {
    const code = `${isTs ? 'export ' : ''}async function yenidenDeneyerekCalistir${isTs ? '<T>' : ''}(
  islem${isTs ? ': () => Promise<T>' : ''},
  maksDeneme${isTs ? ': number' : ''} = 3,
  gecikmeMs${isTs ? ': number' : ''} = 150
)${isTs ? ': Promise<T>' : ''} {
  let sonHata${isTs ? ': unknown' : ''} = null;
  for (let deneme = 1; deneme <= maksDeneme; deneme++) {
    try {
      return await islem();
    } catch (err) {
      sonHata = err;
      if (deneme < maksDeneme) {
        await new Promise((resolve) => setTimeout(resolve, gecikmeMs * deneme));
      }
    }
  }
  throw sonHata;
}

${isTs ? 'export ' : ''}function hizSinirlayiciOlustur(limit${isTs ? ': number' : ''} = 10, pencereMs${isTs ? ': number' : ''} = 60000) {
  const kayitlar = new Map${isTs ? '<string, number[]>' : ''}();
  return function izinVer(anahtar${isTs ? ': string' : ''})${isTs ? ': boolean' : ''} {
    const simdi = Date.now();
    const liste = (kayitlar.get(anahtar) ?? []).filter((t) => simdi - t < pencereMs);
    if (liste.length >= limit) {
      kayitlar.set(anahtar, liste);
      return false;
    }
    liste.push(simdi);
    kayitlar.set(anahtar, liste);
    return true;
  };
}

const limiter = hizSinirlayiciOlustur(2, 1000);
console.log("İzinler:", limiter("u1"), limiter("u1"), limiter("u1"));`;
    return { code, usageHint: 'Retry/backoff ve bellek içi hız sınırlayıcı yardımcıları.' };
  }

  if (intent.archetype === 'express-api') {
    const fields = intent.entities.length > 0 ? intent.entities.map(toCamel) : ['ad', 'aciklama'];
    const code = `import express from "express";

const app = express();
app.use(express.json({ limit: "64kb" }));

const kayitlar = new Map();
let nextId = 1;

app.get("/api/kayitlar", (_req, res) => {
  res.json({ items: Array.from(kayitlar.values()) });
});

app.post("/api/kayitlar", (req, res) => {
  const body = req.body ?? {};
  const eksik = [${fields.map((f) => `"${f}"`).join(', ')}].filter((alan) => {
    const val = body[alan];
    return val === undefined || val === null || String(val).trim() === "";
  });
  if (eksik.length > 0) {
    res.status(400).json({ error: "Eksik alanlar: " + eksik.join(", ") });
    return;
  }
  const kayit = { id: nextId++, createdAt: new Date().toISOString() };
${fields.map((f) => `  kayit.${f} = String(body.${f}).trim();`).join('\n')}
  kayitlar.set(kayit.id, kayit);
  res.status(201).json(kayit);
});

app.delete("/api/kayitlar/:id", (req, res) => {
  const id = Number(req.params.id);
  if (!kayitlar.delete(id)) {
    res.status(404).json({ error: "Kayıt bulunamadı." });
    return;
  }
  res.json({ deleted: true, id });
});

export default app;`;
    return { code, usageHint: 'Girdi doğrulamalı REST API uç noktaları (GET, POST, DELETE).' };
  }

  if (intent.archetype === 'data-pipeline') {
    const code = `${isTs ? 'export ' : ''}function anahtaraGoreGrupla${isTs ? '<T extends Record<string, unknown>>' : ''}(
  liste${isTs ? ': T[]' : ''},
  anahtar${isTs ? ': keyof T' : ''}
)${isTs ? ': Record<string, T[]>' : ''} {
  const gruplar${isTs ? ': Record<string, T[]>' : ''} = {};
  for (const oge of liste) {
    const grupAdi = String(oge[anahtar] ?? "diger");
    if (!Object.prototype.hasOwnProperty.call(gruplar, grupAdi)) {
      gruplar[grupAdi] = [];
    }
    gruplar[grupAdi].push(oge);
  }
  return gruplar;
}

${isTs ? 'export ' : ''}function tekillestir${isTs ? '<T extends Record<string, unknown>>' : ''}(
  liste${isTs ? ': T[]' : ''},
  anahtar${isTs ? ': keyof T' : ''}
)${isTs ? ': T[]' : ''} {
  const gorulen = new Set${isTs ? '<string>' : ''}();
  const sonuc${isTs ? ': T[]' : ''} = [];
  for (const oge of liste) {
    const deger = String(oge[anahtar] ?? "");
    if (!gorulen.has(deger)) {
      gorulen.add(deger);
      sonuc.push(oge);
    }
  }
  return sonuc;
}

${isTs ? 'export ' : ''}function sayfala${isTs ? '<T>' : ''}(
  liste${isTs ? ': T[]' : ''},
  sayfa${isTs ? ': number' : ''} = 1,
  sayfaBoyutu${isTs ? ': number' : ''} = 10
) {
  const guvenliBoyut = Math.max(1, Math.floor(sayfaBoyutu));
  const toplamSayfa = Math.max(1, Math.ceil(liste.length / guvenliBoyut));
  const gecerliSayfa = Math.min(Math.max(1, Math.floor(sayfa)), toplamSayfa);
  const baslangic = (gecerliSayfa - 1) * guvenliBoyut;
  return {
    items: liste.slice(baslangic, baslangic + guvenliBoyut),
    sayfa: gecerliSayfa,
    sayfaBoyutu: guvenliBoyut,
    toplamKayit: liste.length,
    toplamSayfa,
  };
}

const ornekVeri = [
  { id: 1, kategori: "Kitap", tutar: 120 },
  { id: 2, kategori: "Elektronik", tutar: 950 },
  { id: 3, kategori: "Kitap", tutar: 85 },
];
console.log(anahtaraGoreGrupla(ornekVeri, "kategori"));
console.log(sayfala(tekillestir(ornekVeri, "kategori"), 1, 10));`;
    return {
      code,
      usageHint: 'O(n) Set tabanlı tekilleştirme, güvenli gruplama (prototype-pollution korumalı) ve sayfalama pipeline modülü.',
    };
  }

  if (intent.archetype === 'date-utils') {
    const code = `${isTs ? 'export ' : ''}function gunFarkiHesapla(baslangic${isTs ? ': string | Date' : ''}, bitis${isTs ? ': string | Date' : ''})${isTs ? ': number' : ''} {
  const d1 = new Date(baslangic);
  const d2 = new Date(bitis);
  if (Number.isNaN(d1.getTime()) || Number.isNaN(d2.getTime())) {
    throw new RangeError("Geçersiz tarih değeri.");
  }
  const utc1 = Date.UTC(d1.getUTCFullYear(), d1.getUTCMonth(), d1.getUTCDate());
  const utc2 = Date.UTC(d2.getUTCFullYear(), d2.getUTCMonth(), d2.getUTCDate());
  return Math.round((utc2 - utc1) / 86400000);
}

${isTs ? 'export ' : ''}function isGunuEkle(baslangic${isTs ? ': string | Date' : ''}, gunSayisi${isTs ? ': number' : ''})${isTs ? ': string' : ''} {
  const tarih = new Date(baslangic);
  if (Number.isNaN(tarih.getTime())) {
    throw new RangeError("Geçersiz tarih değeri.");
  }
  let kalan = Math.max(0, Math.floor(gunSayisi));
  while (kalan > 0) {
    tarih.setUTCDate(tarih.getUTCDate() + 1);
    const gun = tarih.getUTCDay();
    if (gun !== 0 && gun !== 6) {
      kalan -= 1;
    }
  }
  return tarih.toISOString().slice(0, 10);
}

${isTs ? 'export ' : ''}function yasHesapla(dogumTarihi${isTs ? ': string | Date' : ''}, referans${isTs ? ': Date' : ''} = new Date())${isTs ? ': number' : ''} {
  const dogum = new Date(dogumTarihi);
  if (Number.isNaN(dogum.getTime())) {
    throw new RangeError("Geçersiz doğum tarihi.");
  }
  let yas = referans.getUTCFullYear() - dogum.getUTCFullYear();
  const ayFarki = referans.getUTCMonth() - dogum.getUTCMonth();
  if (ayFarki < 0 || (ayFarki === 0 && referans.getUTCDate() < dogum.getUTCDate())) {
    yas -= 1;
  }
  return Math.max(0, yas);
}

console.log({
  gunFarki: gunFarkiHesapla("2026-01-01", "2026-01-15"),
  besIsGunuSonra: isGunuEkle("2026-01-02", 5),
  yas: yasHesapla("1995-05-10"),
});`;
    return {
      code,
      usageHint: 'UTC tabanlı yaz-saati (DST) hatalarından arındırılmış gün farkı, iş günü ekleme ve yaş hesaplama yardımcıları.',
    };
  }

  if (intent.archetype === 'auth-utils') {
    const code = `import { randomBytes, scryptSync, timingSafeEqual } from "node:crypto";

${isTs ? 'export ' : ''}function guvenliTokenUret(byteUzunluk${isTs ? ': number' : ''} = 32)${isTs ? ': string' : ''} {
  return randomBytes(byteUzunluk).toString("base64url");
}

${isTs ? 'export ' : ''}function parolaOzetle(parola${isTs ? ': string' : ''})${isTs ? ': string' : ''} {
  if (typeof parola !== "string" || parola.length < ${intent.minPasswordLength}) {
    throw new Error("Parola en az ${intent.minPasswordLength} karakter olmalıdır.");
  }
  const salt = randomBytes(16).toString("hex");
  const hash = scryptSync(parola, salt, 64).toString("hex");
  return salt + ":" + hash;
}

${isTs ? 'export ' : ''}function parolaDogrula(parola${isTs ? ': string' : ''}, kayitliOzet${isTs ? ': string' : ''})${isTs ? ': boolean' : ''} {
  const parcalar = String(kayitliOzet ?? "").split(":");
  if (parcalar.length !== 2) return false;
  const [salt, beklenenHex] = parcalar;
  if (!salt || !beklenenHex) return false;
  const hesaplanan = scryptSync(String(parola ?? ""), salt, 64);
  const beklenen = Buffer.from(beklenenHex, "hex");
  if (hesaplanan.length !== beklenen.length) return false;
  return timingSafeEqual(hesaplanan, beklenen);
}

const ornekOzet = parolaOzetle("GucluOrnek!2026");
console.log({
  dogrulamaBasarili: parolaDogrula("GucluOrnek!2026", ornekOzet),
  yanlisParola: parolaDogrula("YanlisParola1", ornekOzet),
  tokenUzunlugu: guvenliTokenUret().length,
});`;
    return {
      code,
      usageHint: 'Node.js crypto.scryptSync, rastgele salt ve timingSafeEqual ile zamanlama saldırısına dayanıklı parola/token modülü.',
    };
  }

  if (intent.archetype === 'csv-json') {
    const code = `${isTs ? 'export ' : ''}function csvSatirAyristir(satir${isTs ? ': string' : ''})${isTs ? ': string[]' : ''} {
  const alanlar${isTs ? ': string[]' : ''} = [];
  let mevcut = "";
  let tirnakIcinde = false;

  for (let i = 0; i < satir.length; i++) {
    const ch = satir[i];
    if (ch === '"') {
      if (tirnakIcinde && satir[i + 1] === '"') {
        mevcut += '"';
        i += 1;
      } else {
        tirnakIcinde = !tirnakIcinde;
      }
    } else if (ch === "," && !tirnakIcinde) {
      alanlar.push(mevcut);
      mevcut = "";
    } else {
      mevcut += ch;
    }
  }
  alanlar.push(mevcut);
  return alanlar;
}

${isTs ? 'export ' : ''}function csvToJson(csvMetni${isTs ? ': string' : ''})${isTs ? ': Record<string, string>[]' : ''} {
  const satirlar = String(csvMetni ?? "").split(/\\r?\\n/).filter((s) => s.trim().length > 0);
  if (satirlar.length < 2) return [];
  const basliklar = csvSatirAyristir(satirlar[0]);
  return satirlar.slice(1).map((satir) => {
    const degerler = csvSatirAyristir(satir);
    const kayit${isTs ? ': Record<string, string>' : ''} = {};
    for (let i = 0; i < basliklar.length; i++) {
      const anahtar = basliklar[i].trim();
      if (anahtar === "__proto__" || anahtar === "constructor" || anahtar === "prototype") continue;
      kayit[anahtar] = (degerler[i] ?? "").trim();
    }
    return kayit;
  });
}

${isTs ? 'export ' : ''}function guvenliCsvHucre(deger${isTs ? ': unknown' : ''})${isTs ? ': string' : ''} {
  const metin = String(deger ?? "");
  const korumali = /^[=+\\-@]/.test(metin) ? "'" + metin : metin;
  return '"' + korumali.replace(/"/g, '""') + '"';
}

${isTs ? 'export ' : ''}function jsonToCsv(kayitlar${isTs ? ': Record<string, unknown>[]' : ''})${isTs ? ': string' : ''} {
  if (!Array.isArray(kayitlar) || kayitlar.length === 0) return "";
  const basliklar = Object.keys(kayitlar[0]);
  const ust = basliklar.map((b) => guvenliCsvHucre(b)).join(",");
  const govde = kayitlar.map((k) => basliklar.map((b) => guvenliCsvHucre(k[b])).join(","));
  return [ust, ...govde].join("\\n");
}

const ornek = csvToJson('ad,sehir\\n"Ali, Veli",Istanbul\\nAyse,Ankara');
console.log(ornek);
console.log(jsonToCsv(ornek));`;
    return {
      code,
      usageHint: 'Tırnaklı alanları doğru çözen, prototype-pollution ve CSV formül enjeksiyonuna karşı korumalı CSV↔JSON dönüştürücü.',
    };
  }

  if (intent.archetype === 'algorithms') {
    const code = `${isTs ? 'export ' : ''}function ikiliAra(siraliDizi${isTs ? ': number[]' : ''}, hedef${isTs ? ': number' : ''})${isTs ? ': number' : ''} {
  let sol = 0;
  let sag = siraliDizi.length - 1;
  while (sol <= sag) {
    const orta = sol + Math.floor((sag - sol) / 2);
    if (siraliDizi[orta] === hedef) return orta;
    if (siraliDizi[orta] < hedef) sol = orta + 1;
    else sag = orta - 1;
  }
  return -1;
}

${isTs ? 'export ' : ''}function mergeSort(dizi${isTs ? ': number[]' : ''})${isTs ? ': number[]' : ''} {
  if (dizi.length <= 1) return [...dizi];
  const orta = Math.floor(dizi.length / 2);
  const sol = mergeSort(dizi.slice(0, orta));
  const sag = mergeSort(dizi.slice(orta));
  const sonuc${isTs ? ': number[]' : ''} = [];
  let i = 0;
  let j = 0;
  while (i < sol.length && j < sag.length) {
    if (sol[i] <= sag[j]) sonuc.push(sol[i++]);
    else sonuc.push(sag[j++]);
  }
  return sonuc.concat(sol.slice(i), sag.slice(j));
}

${isTs ? 'export ' : ''}function asalSayilar(ustSinir${isTs ? ': number' : ''})${isTs ? ': number[]' : ''} {
  const limit = Math.floor(ustSinir);
  if (limit < 2) return [];
  const asalMi = new Array${isTs ? '<boolean>' : ''}(limit + 1).fill(true);
  asalMi[0] = false;
  asalMi[1] = false;
  for (let p = 2; p * p <= limit; p++) {
    if (!asalMi[p]) continue;
    for (let k = p * p; k <= limit; k += p) {
      asalMi[k] = false;
    }
  }
  const sonuc${isTs ? ': number[]' : ''} = [];
  for (let i = 2; i <= limit; i++) {
    if (asalMi[i]) sonuc.push(i);
  }
  return sonuc;
}

const sirali = mergeSort([34, 7, 23, 32, 5, 62]);
console.log({
  sirali,
  hedefIndeks: ikiliAra(sirali, 23),
  asallar: asalSayilar(30),
});`;
    return {
      code,
      usageHint: 'O(n log n) Merge Sort, O(log n) Binary Search ve Eratosthenes Asal Eleği algoritmaları.',
    };
  }

  if (intent.archetype === 'data-structures') {
    const code = `${isTs ? 'export ' : ''}class LRUCache${isTs ? '<K, V>' : ''} {
  ${isTs ? 'private readonly capacity: number;\n  private readonly store = new Map<K, V>();' : ''}

  constructor(capacity${isTs ? ': number' : ''} = 100) {
    if (!Number.isInteger(capacity) || capacity <= 0) {
      throw new RangeError("Kapasite pozitif bir tam sayı olmalıdır.");
    }
    this.capacity = capacity;
    ${isTs ? '' : 'this.store = new Map();'}
  }

  get(key${isTs ? ': K' : ''})${isTs ? ': V | undefined' : ''} {
    if (!this.store.has(key)) return undefined;
    const value = this.store.get(key)${isTs ? ' as V' : ''};
    this.store.delete(key);
    this.store.set(key, value);
    return value;
  }

  put(key${isTs ? ': K' : ''}, value${isTs ? ': V' : ''})${isTs ? ': void' : ''} {
    if (this.store.has(key)) {
      this.store.delete(key);
    } else if (this.store.size >= this.capacity) {
      const oldestKey = this.store.keys().next().value;
      if (oldestKey !== undefined) {
        this.store.delete(oldestKey);
      }
    }
    this.store.set(key, value);
  }

  keys()${isTs ? ': K[]' : ''} {
    return Array.from(this.store.keys());
  }
}

const cache = new LRUCache${isTs ? '<string, number>' : ''}(2);
cache.put("a", 1);
cache.put("b", 2);
cache.get("a");
cache.put("c", 3);
console.log("LRU anahtarlar (b çıkarılmış olmalı):", cache.keys());`;
    return {
      code,
      usageHint: 'Map sıralama garantisiyle O(1) get/put çalışan bellek sınırlı LRU Cache veri yapısı.',
    };
  }

  if (intent.archetype === 'http-client') {
    const code = `${isTs ? 'export ' : ''}function guvenliUrlMi(rawUrl${isTs ? ': string' : ''})${isTs ? ': boolean' : ''} {
  try {
    const parsed = new URL(rawUrl);
    if (parsed.protocol !== "https:" && parsed.protocol !== "http:") return false;
    const host = parsed.hostname.toLowerCase();
    if (
      host === "localhost" ||
      host === "127.0.0.1" ||
      host === "0.0.0.0" ||
      host === "::1" ||
      host.startsWith("10.") ||
      host.startsWith("192.168.") ||
      host.startsWith("169.254.")
    ) {
      return false;
    }
    return true;
  } catch (err) {
    console.warn("Geçersiz URL:", err);
    return false;
  }
}

${isTs ? 'export ' : ''}async function guvenliFetch(
  url${isTs ? ': string' : ''},
  secenekler${isTs ? ': { timeoutMs?: number; maxRetries?: number }' : ''} = {}
)${isTs ? ': Promise<unknown>' : ''} {
  if (!guvenliUrlMi(url)) {
    throw new Error("SSRF koruması: yerel veya geçersiz URL engellendi.");
  }
  const timeoutMs = secenekler.timeoutMs ?? 4000;
  const maxRetries = Math.max(1, secenekler.maxRetries ?? 3);

  let sonHata${isTs ? ': unknown' : ''} = null;
  for (let deneme = 1; deneme <= maxRetries; deneme++) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const resp = await fetch(url, { signal: controller.signal });
      if (!resp.ok) {
        throw new Error("HTTP " + resp.status);
      }
      return await resp.json();
    } catch (err) {
      sonHata = err;
      if (deneme < maxRetries) {
        await new Promise((r) => setTimeout(r, 150 * deneme));
      }
    } finally {
      clearTimeout(timer);
    }
  }
  throw sonHata;
}

console.log({
  publicUrl: guvenliUrlMi("https://api.example.com/v1/items"),
  ssrfBlocked: guvenliUrlMi("http://127.0.0.1:8080/admin"),
});`;
    return {
      code,
      usageHint: 'SSRF adres engelleme, AbortController zaman aşımı ve üstel geri çekilmeli güvenli HTTP istemcisi.',
    };
  }

  if (intent.archetype === 'state-machine') {
    const code = `${isTs ? 'export type SiparisDurum = "taslak" | "onay_bekliyor" | "onaylandi" | "kargoda" | "teslim" | "iptal";\n\nexport ' : ''}const GECIS_KURALLARI${isTs ? ': Record<SiparisDurum, SiparisDurum[]>' : ''} = {
  taslak: ["onay_bekliyor", "iptal"],
  onay_bekliyor: ["onaylandi", "iptal"],
  onaylandi: ["kargoda", "iptal"],
  kargoda: ["teslim"],
  teslim: [],
  iptal: [],
};

${isTs ? 'export ' : ''}class DurumMakinesi {
  ${isTs ? 'private durum: SiparisDurum;\n  private gecmis: Array<{ onceki: SiparisDurum; yeni: SiparisDurum; neden: string }> = [];' : ''}

  constructor(baslangic${isTs ? ': SiparisDurum' : ''} = "taslak") {
    this.durum = baslangic;
    ${isTs ? '' : 'this.gecmis = [];'}
  }

  gecisYap(hedef${isTs ? ': SiparisDurum' : ''}, neden${isTs ? ': string' : ''} = "")${isTs ? ': SiparisDurum' : ''} {
    const izinli = GECIS_KURALLARI[this.durum] ?? [];
    if (!izinli.includes(hedef)) {
      throw new Error("Geçersiz durum geçişi: " + this.durum + " -> " + hedef);
    }
    this.gecmis.push({ onceki: this.durum, yeni: hedef, neden });
    this.durum = hedef;
    return this.durum;
  }

  ozet() {
    return { guncelDurum: this.durum, gecmis: [...this.gecmis] };
  }
}

const akis = new DurumMakinesi("taslak");
akis.gecisYap("onay_bekliyor", "Müşteri siparişi gönderdi");
akis.gecisYap("onaylandi", "Ödeme doğrulandı");
console.log(akis.ozet());`;
    return {
      code,
      usageHint: 'Geçiş matrisi doğrulamalı ve denetim geçmişi tutan deterministik durum makinesi.',
    };
  }

  if (intent.archetype === 'finance-calc') {
    const code = `${isTs ? 'export interface TaksitSatiri {\n  ay: number;\n  taksit: number;\n  anaPara: number;\n  faiz: number;\n  kalanBakiye: number;\n}\n\nexport ' : ''}function krediOdemePlani(
  anapara${isTs ? ': number' : ''},
  aylikFaizYuzde${isTs ? ': number' : ''},
  vadeAy${isTs ? ': number' : ''}
)${isTs ? ': { aylikTaksit: number; toplamOdeme: number; plan: TaksitSatiri[] }' : ''} {
  if (!Number.isFinite(anapara) || anapara <= 0 || !Number.isInteger(vadeAy) || vadeAy <= 0) {
    throw new RangeError("Anapara ve vade pozitif olmalıdır.");
  }
  const r = Math.max(0, aylikFaizYuzde) / 100;
  const aylikTaksit = r === 0
    ? anapara / vadeAy
    : (anapara * (r * (1 + r) ** vadeAy)) / ((1 + r) ** vadeAy - 1);

  let kalan = anapara;
  const plan${isTs ? ': TaksitSatiri[]' : ''} = [];
  for (let ay = 1; ay <= vadeAy; ay++) {
    const faiz = kalan * r;
    const anaParaOdeme = Math.min(kalan, aylikTaksit - faiz);
    kalan = Math.max(0, kalan - anaParaOdeme);
    plan.push({
      ay,
      taksit: Number(aylikTaksit.toFixed(2)),
      anaPara: Number(anaParaOdeme.toFixed(2)),
      faiz: Number(faiz.toFixed(2)),
      kalanBakiye: Number(kalan.toFixed(2)),
    });
  }

  return {
    aylikTaksit: Number(aylikTaksit.toFixed(2)),
    toplamOdeme: Number((aylikTaksit * vadeAy).toFixed(2)),
    plan,
  };
}

const sonuc = krediOdemePlani(100000, 3.2, 6);
console.log({ aylikTaksit: sonuc.aylikTaksit, toplamOdeme: sonuc.toplamOdeme, ilkAy: sonuc.plan[0] });`;
    return {
      code,
      usageHint: 'Sıfır faiz korumalı annüite formülü ile aylık taksit ve kalan bakiye tablosu üreten finans modülü.',
    };
  }

  if (intent.archetype === 'regex-utils') {
    const code = `${isTs ? 'export interface DesenSonucu {\n  epostalar: string[];\n  baglantilar: string[];\n  tarihler: string[];\n  telefonlar: string[];\n}\n\nexport ' : ''}function metindenDesenCikar(metin${isTs ? ': string' : ''})${isTs ? ': DesenSonucu' : ''} {
  const kaynak = String(metin ?? "");
  return {
    epostalar: kaynak.match(/\\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}\\b/g) ?? [],
    baglantilar: kaynak.match(/https?:\\/\\/[^\\s"'<>]+/gi) ?? [],
    tarihler: kaynak.match(/\\b\\d{2}[./-]\\d{2}[./-]\\d{4}\\b/g) ?? [],
    telefonlar: kaynak.match(/(?:\\+90|0)?\\s*5\\d{2}\\s*\\d{3}\\s*\\d{2}\\s*\\d{2}/g) ?? [],
  };
}

console.log(metindenDesenCikar("İletişim: ali@ornek.com — https://ornek.com/v1 — 22.12.2026 — 0555 111 22 33"));`;
    return { code, usageHint: 'E-posta, URL, tarih ve telefon desenlerini düzenli ifadeyle ayrıştıran modül.' };
  }

  if (intent.archetype === 'matrix-math') {
    const code = `${isTs ? 'export type Matris = number[][];\n\nexport ' : ''}function matrisCarp(a${isTs ? ': Matris' : ''}, b${isTs ? ': Matris' : ''})${isTs ? ': Matris' : ''} {
  if (!a.length || !b.length || a[0].length !== b.length) {
    throw new RangeError("Matris boyutları çarpım için uyumsuz.");
  }
  const sonuc${isTs ? ': Matris' : ''} = [];
  for (let i = 0; i < a.length; i++) {
    const satir${isTs ? ': number[]' : ''} = [];
    for (let j = 0; j < b[0].length; j++) {
      let toplam = 0;
      for (let k = 0; k < b.length; k++) {
        toplam += a[i][k] * b[k][j];
      }
      satir.push(toplam);
    }
    sonuc.push(satir);
  }
  return sonuc;
}

${isTs ? 'export ' : ''}function matrisTranspoz(m${isTs ? ': Matris' : ''})${isTs ? ': Matris' : ''} {
  if (!m.length) return [];
  return m[0].map((_v, colIdx) => m.map((row) => row[colIdx]));
}

const a = [[1, 2, 3], [4, 5, 6]];
const b = [[7, 8], [9, 10], [11, 12]];
console.log({ carpim: matrisCarp(a, b), transpoz: matrisTranspoz(a) });`;
    return { code, usageHint: 'Boyut doğrulamalı matris çarpımı ve transpoz modülü.' };
  }

  if (intent.archetype === 'graph-utils') {
    const code = `${isTs ? 'export type Graf = Record<string, string[]>;\n\nexport ' : ''}function bfsEnKisaYol(
  graf${isTs ? ': Graf' : ''},
  baslangic${isTs ? ': string' : ''},
  hedef${isTs ? ': string' : ''}
)${isTs ? ': string[] | null' : ''} {
  if (baslangic === hedef) return [baslangic];
  const kuyruk${isTs ? ': string[][]' : ''} = [[baslangic]];
  const ziyaret = new Set${isTs ? '<string>' : ''}([baslangic]);

  while (kuyruk.length > 0) {
    const yol = kuyruk.shift()${isTs ? '!' : ''};
    const son = yol[yol.length - 1];
    const komsular = graf[son] ?? [];
    for (const k of komsular) {
      if (ziyaret.has(k)) continue;
      const yeniYol = [...yol, k];
      if (k === hedef) return yeniYol;
      ziyaret.add(k);
      kuyruk.push(yeniYol);
    }
  }
  return null;
}

const ag = { A: ["B", "C"], B: ["D"], C: ["D", "E"], D: ["F"], E: ["F"], F: [] };
console.log({ enKisaYol: bfsEnKisaYol(ag, "A", "F") });`;
    return { code, usageHint: 'BFS tabanlı en kısa yol ve graf dolaşım modülü.' };
  }

  if (intent.archetype === 'scheduler-utils') {
    const code = `${isTs ? 'export interface ZamanAraligi {\n  ad: string;\n  baslangic: number;\n  bitis: number;\n}\n\nexport ' : ''}function cakismalariBul(araliklar${isTs ? ': ZamanAraligi[]' : ''})${isTs ? ': Array<[string, string]>' : ''} {
  const sirali = [...araliklar].sort((x, y) => x.baslangic - y.baslangic);
  const cakismalar${isTs ? ': Array<[string, string]>' : ''} = [];
  for (let i = 0; i < sirali.length - 1; i++) {
    const mevcut = sirali[i];
    const sonraki = sirali[i + 1];
    if (mevcut.bitis > sonraki.baslangic) {
      cakismalar.push([mevcut.ad, sonraki.ad]);
    }
  }
  return cakismalar;
}

console.log(cakismalariBul([
  { ad: "Tasarım", baslangic: 9, bitis: 11 },
  { ad: "Kod İnceleme", baslangic: 10, bitis: 12 },
  { ad: "Test", baslangic: 13, bitis: 15 },
]));`;
    return { code, usageHint: 'Zaman aralıklarında çakışma tespiti yapan planlama modülü.' };
  }

  if (intent.archetype === 'universal-module') {
    const words = intent.rawPrompt
      .replace(/^(?:bana|bir|tane|lütfen|javascript|typescript|js|ts)\s+(?:ile\s+)?/i, '')
      .replace(/[^a-zA-ZçğıöşüÇĞİÖŞÜ0-9\s]/g, ' ')
      .trim()
      .split(/\s+/)
      .filter((w) => w.length >= 2);
    const fnBase = toCamel(words.slice(0, 3).join('_') || 'ozelCozum') || 'ozelCozum';
    const className = `${fnBase.charAt(0).toUpperCase() + fnBase.slice(1)}Motoru`;
    const rawNums = (intent.rawPrompt.match(/\d+(?:[.,]\d+)?/g) ?? []).map((n) => Number(n.replace(',', '.'))).filter(Number.isFinite);
    const defaultFactor = rawNums.length > 0 ? rawNums[0] : 1.15;
    const defaultTarget = rawNums.length > 1 ? rawNums[1] : 100;
    const fields = intent.entities.length > 0 ? intent.entities.map(toCamel) : ['girdi', 'katsayi'];
    const primaryField = fields[0] || 'girdi';
    const factorField = fields[1] || 'katsayi';

    const code = `/**
 * İstek Odaklı Çok İşlevli Çözüm Motoru
 * Konu: ${intent.rawPrompt.replace(/\*\//g, '').slice(0, 140)}
 */
${isTs ? 'export interface OzelCozumCiktisi {\n  konu: string;\n  hamGirdi: Record<string, unknown>;\n  hesaplananDeger: number;\n  hedefEsik: number;\n  uygunluk: string;\n  adimlar: string[];\n}\n\nexport interface TopluAnalizOzeti {\n  toplamKayit: number;\n  ortalama: number;\n  enYuksek: number;\n  enDusuk: number;\n  uygunSayisi: number;\n  sonuclar: OzelCozumCiktisi[];\n}\n\nexport ' : ''}class ${className} {
  ${isTs ? 'private readonly varsayilanKatsayi: number;\n  private readonly hedefEsik: number;\n\n  ' : ''}constructor(varsayilanKatsayi${isTs ? ': number' : ''} = ${defaultFactor}, hedefEsik${isTs ? ': number' : ''} = ${defaultTarget}) {
    this.varsayilanKatsayi = Number.isFinite(varsayilanKatsayi) && varsayilanKatsayi > 0 ? varsayilanKatsayi : 1;
    this.hedefEsik = Number.isFinite(hedefEsik) ? hedefEsik : 100;
  }

  calistir(
    girdi${isTs ? ': Record<string, unknown>' : ''}
  )${isTs ? ': OzelCozumCiktisi' : ''} {
    if (!girdi || typeof girdi !== "object") {
      throw new TypeError("Geçerli bir girdi nesnesi bekleniyor.");
    }
    const sayisal = Number(girdi["${primaryField}"] ?? girdi.deger ?? girdi.miktar ?? 100);
    const oran = Number(girdi["${factorField}"] ?? girdi.katsayi ?? this.varsayilanKatsayi);
    const ana = Number.isFinite(sayisal) ? sayisal : 0;
    const carpan = Number.isFinite(oran) ? oran : 1;
    const sonuc = Number((ana * carpan).toFixed(4));
    const uygun = sonuc >= this.hedefEsik && sonuc >= 0;
    return {
      konu: "${intent.title.replace(/"/g, '\\"')}",
      hamGirdi: girdi,
      hesaplananDeger: sonuc,
      hedefEsik: this.hedefEsik,
      uygunluk: uygun ? "gecerli" : "hedef_alti",
      adimlar: [
        "Girdi doğrulandı (" + Object.keys(girdi).length + " alan)",
        "Çarpan (" + carpan + ") uygulandı -> " + sonuc + " (hedef: " + this.hedefEsik + ")",
      ],
    };
  }

  topluAnaliz(kayitlar${isTs ? ': Array<Record<string, unknown>>' : ''})${isTs ? ': TopluAnalizOzeti' : ''} {
    if (!Array.isArray(kayitlar) || kayitlar.length === 0) {
      return { toplamKayit: 0, ortalama: 0, enYuksek: 0, enDusuk: 0, uygunSayisi: 0, sonuclar: [] };
    }
    const sonuclar = kayitlar.map((k) => this.calistir(k));
    const degerler = sonuclar.map((s) => s.hesaplananDeger);
    const toplam = degerler.reduce((acc, v) => acc + v, 0);
    return {
      toplamKayit: sonuclar.length,
      ortalama: Number((toplam / sonuclar.length).toFixed(4)),
      enYuksek: Math.max(...degerler),
      enDusuk: Math.min(...degerler),
      uygunSayisi: sonuclar.filter((s) => s.uygunluk === "gecerli").length,
      sonuclar,
    };
  }
}

const motor = new ${className}(${defaultFactor}, ${defaultTarget});
console.log(motor.topluAnaliz([
  { ${primaryField}: 120, etiket: "Senaryo A" },
  { ${primaryField}: 85, etiket: "Senaryo B" },
]));`;
    return {
      code,
      usageHint: `"${intent.title}" isteğinize özel çoklu senaryo ve istatistik destekli ${intent.language} motoru oluşturuldu.`,
    };
  }

  if (intent.archetype === 'regex-utils') {
    const code = `${isTs ? 'export interface DesenSonucu {\n  epostalar: string[];\n  baglantilar: string[];\n  tarihler: string[];\n  telefonlar: string[];\n}\n\nexport ' : ''}function metindenDesenCikar(metin${isTs ? ': string' : ''})${isTs ? ': DesenSonucu' : ''} {
  const kaynak = String(metin ?? "");
  return {
    epostalar: kaynak.match(/\\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}\\b/g) ?? [],
    baglantilar: kaynak.match(/https?:\\/\\/[^\\s"'<>]+/gi) ?? [],
    tarihler: kaynak.match(/\\b\\d{2}[./-]\\d{2}[./-]\\d{4}\\b/g) ?? [],
    telefonlar: kaynak.match(/(?:\\+90|0)?\\s*5\\d{2}\\s*\\d{3}\\s*\\d{2}\\s*\\d{2}/g) ?? [],
  };
}

console.log(metindenDesenCikar("İletişim: ali@ornek.com — https://ornek.com/v1 — 22.12.2026 — 0555 111 22 33"));`;
    return { code, usageHint: 'E-posta, URL, tarih ve telefon desenlerini düzenli ifadeyle ayrıştıran modül.' };
  }

  if (intent.archetype === 'matrix-math') {
    const code = `${isTs ? 'export type Matris = number[][];\n\nexport ' : ''}function matrisCarp(a${isTs ? ': Matris' : ''}, b${isTs ? ': Matris' : ''})${isTs ? ': Matris' : ''} {
  if (!a.length || !b.length || a[0].length !== b.length) {
    throw new RangeError("Matris boyutları çarpım için uyumsuz.");
  }
  const sonuc${isTs ? ': Matris' : ''} = [];
  for (let i = 0; i < a.length; i++) {
    const satir${isTs ? ': number[]' : ''} = [];
    for (let j = 0; j < b[0].length; j++) {
      let toplam = 0;
      for (let k = 0; k < b.length; k++) {
        toplam += a[i][k] * b[k][j];
      }
      satir.push(toplam);
    }
    sonuc.push(satir);
  }
  return sonuc;
}

${isTs ? 'export ' : ''}function matrisTranspoz(m${isTs ? ': Matris' : ''})${isTs ? ': Matris' : ''} {
  if (!m.length) return [];
  return m[0].map((_v, colIdx) => m.map((row) => row[colIdx]));
}

const a = [[1, 2, 3], [4, 5, 6]];
const b = [[7, 8], [9, 10], [11, 12]];
console.log({ carpim: matrisCarp(a, b), transpoz: matrisTranspoz(a) });`;
    return { code, usageHint: 'Boyut doğrulamalı matris çarpımı ve transpoz modülü.' };
  }

  if (intent.archetype === 'graph-utils') {
    const code = `${isTs ? 'export type Graf = Record<string, string[]>;\n\nexport ' : ''}function bfsEnKisaYol(
  graf${isTs ? ': Graf' : ''},
  baslangic${isTs ? ': string' : ''},
  hedef${isTs ? ': string' : ''}
)${isTs ? ': string[] | null' : ''} {
  if (baslangic === hedef) return [baslangic];
  const kuyruk${isTs ? ': string[][]' : ''} = [[baslangic]];
  const ziyaret = new Set${isTs ? '<string>' : ''}([baslangic]);

  while (kuyruk.length > 0) {
    const yol = kuyruk.shift()${isTs ? '!' : ''};
    const son = yol[yol.length - 1];
    const komsular = graf[son] ?? [];
    for (const k of komsular) {
      if (ziyaret.has(k)) continue;
      const yeniYol = [...yol, k];
      if (k === hedef) return yeniYol;
      ziyaret.add(k);
      kuyruk.push(yeniYol);
    }
  }
  return null;
}

const ag = { A: ["B", "C"], B: ["D"], C: ["D", "E"], D: ["F"], E: ["F"], F: [] };
console.log({ enKisaYol: bfsEnKisaYol(ag, "A", "F") });`;
    return { code, usageHint: 'BFS tabanlı en kısa yol ve graf dolaşım modülü.' };
  }

  if (intent.archetype === 'scheduler-utils') {
    const code = `${isTs ? 'export interface ZamanAraligi {\n  ad: string;\n  baslangic: number;\n  bitis: number;\n}\n\nexport ' : ''}function cakismalariBul(araliklar${isTs ? ': ZamanAraligi[]' : ''})${isTs ? ': Array<[string, string]>' : ''} {
  const sirali = [...araliklar].sort((x, y) => x.baslangic - y.baslangic);
  const cakismalar${isTs ? ': Array<[string, string]>' : ''} = [];
  for (let i = 0; i < sirali.length - 1; i++) {
    const mevcut = sirali[i];
    const sonraki = sirali[i + 1];
    if (mevcut.bitis > sonraki.baslangic) {
      cakismalar.push([mevcut.ad, sonraki.ad]);
    }
  }
  return cakismalar;
}

console.log(cakismalariBul([
  { ad: "Tasarım", baslangic: 9, bitis: 11 },
  { ad: "Kod İnceleme", baslangic: 10, bitis: 12 },
  { ad: "Test", baslangic: 13, bitis: 15 },
]));`;
    return { code, usageHint: 'Zaman aralıklarında çakışma tespiti yapan planlama modülü.' };
  }

  if (intent.archetype === 'universal-module') {
    const words = intent.rawPrompt
      .replace(/^(?:bana|bir|tane|lütfen|javascript|typescript|js|ts)\s+(?:ile\s+)?/i, '')
      .replace(/[^a-zA-ZçğıöşüÇĞİÖŞÜ0-9\s]/g, ' ')
      .trim()
      .split(/\s+/)
      .filter((w) => w.length >= 2);
    const fnBase = toCamel(words.slice(0, 3).join('_') || 'ozelCozum') || 'ozelCozum';
    const rawNums = (intent.rawPrompt.match(/\d+(?:[.,]\d+)?/g) ?? []).map((n) => Number(n.replace(',', '.'))).filter(Number.isFinite);
    const defaultFactor = rawNums.length > 0 ? rawNums[0] : 1.15;
    const fields = intent.entities.length > 0 ? intent.entities.map(toCamel) : ['girdi', 'katsayi'];

    const code = `/**
 * İstek Odaklı Özel Çözüm Modülü
 * Konu: ${intent.rawPrompt.replace(/\*\//g, '').slice(0, 140)}
 */
${isTs ? 'export interface OzelCozumCiktisi {\n  konu: string;\n  hamGirdi: Record<string, unknown>;\n  hesaplananDeger: number;\n  uygunluk: string;\n  adimlar: string[];\n}\n\nexport ' : ''}class ${fnBase.charAt(0).toUpperCase() + fnBase.slice(1)}Motoru {
  ${isTs ? 'private readonly varsayilanKatsayi: number;\n\n  ' : ''}constructor(varsayilanKatsayi${isTs ? ': number' : ''} = ${defaultFactor}) {
    this.varsayilanKatsayi = Number.isFinite(varsayilanKatsayi) && varsayilanKatsayi > 0 ? varsayilanKatsayi : 1;
  }

  calistir(
    girdi${isTs ? ': Record<string, unknown>' : ''}
  )${isTs ? ': OzelCozumCiktisi' : ''} {
    if (!girdi || typeof girdi !== "object") {
      throw new TypeError("Geçerli bir girdi nesnesi bekleniyor.");
    }
    const sayisal = Number(girdi["${fields[0]}"] ?? girdi.deger ?? girdi.miktar ?? 100);
    const oran = Number(girdi["${fields[1] ?? 'katsayi'}"] ?? girdi.katsayi ?? this.varsayilanKatsayi);
    const ana = Number.isFinite(sayisal) ? sayisal : 0;
    const carpan = Number.isFinite(oran) ? oran : 1;
    const sonuc = Number((ana * carpan).toFixed(4));
    return {
      konu: "${intent.title.replace(/"/g, '\\"')}",
      hamGirdi: girdi,
      hesaplananDeger: sonuc,
      uygunluk: sonuc >= 0 ? "gecerli" : "sinir_disi",
      adimlar: [
        "Girdi doğrulandı (" + Object.keys(girdi).length + " alan)",
        "Çarpan (" + carpan + ") uygulandı -> " + sonuc,
      ],
    };
  }
}

const motor = new ${fnBase.charAt(0).toUpperCase() + fnBase.slice(1)}Motoru(${defaultFactor});
console.log(motor.calistir({ ${fields[0]}: 120, etiket: "Örnek Çalıştırma" }));`;
    return {
      code,
      usageHint: `"${intent.title}" isteğinize özel olarak oluşturulmuş çalışan ${intent.language} motoru; doğrudan sandbox'ta test edildi.`,
    };
  }

  if (intent.archetype === 'custom-function') {
    const esik = intent.thresholdValue ?? 50;
    const fnName = toCamel(
      intent.rawPrompt
        .replace(/^(?:javascript|typescript|python|js|ts)\s+ile\s+/i, '')
        .split(/\s+/)
        .slice(0, 3)
        .join('_')
    ) || 'islemHesapla';
    const fields = intent.entities.length > 0 ? intent.entities.map(toCamel) : ['deger'];
    const code = `/**
 * İstek özeti: ${intent.rawPrompt.replace(/\*\//g, '').slice(0, 140)}
 */
${isTs ? 'export interface DegerlendirmeSonucu {\n  toplam: number;\n  ortalama: number;\n  min: number;\n  max: number;\n  esikAsimiVar: boolean;\n  gecerliAdet: number;\n  uyarilar: string[];\n}\n\nexport ' : ''}function ${fnName}(
  veriler${isTs ? ': Array<number | Record<string, unknown>>' : ''},
  esikDegeri${isTs ? ': number' : ''} = ${esik}
)${isTs ? ': DegerlendirmeSonucu' : ''} {
  if (!Array.isArray(veriler)) {
    throw new TypeError("Veri girişi bir dizi olmalıdır.");
  }

  const sayilar${isTs ? ': number[]' : ''} = [];
  for (const oge of veriler) {
    if (typeof oge === "number" && Number.isFinite(oge)) {
      sayilar.push(oge);
    } else if (oge && typeof oge === "object") {
      const aday = Number((oge${isTs ? ' as Record<string, unknown>' : ''})["${fields[0]}"] ?? (oge${isTs ? ' as Record<string, unknown>' : ''})["deger"] ?? (oge${isTs ? ' as Record<string, unknown>' : ''})["tutar"]);
      if (Number.isFinite(aday)) sayilar.push(aday);
    }
  }

  if (sayilar.length === 0) {
    return { toplam: 0, ortalama: 0, min: 0, max: 0, esikAsimiVar: false, gecerliAdet: 0, uyarilar: ["Geçerli sayısal veri bulunamadı."] };
  }

  const toplam = sayilar.reduce((acc, n) => acc + n, 0);
  const ortalama = toplam / sayilar.length;
  const min = Math.min(...sayilar);
  const max = Math.max(...sayilar);
  const uyarilar${isTs ? ': string[]' : ''} = [];
  if (max > esikDegeri) {
    uyarilar.push("Maksimum değer (" + max + ") eşik değerini (" + esikDegeri + ") aştı.");
  }

  return {
    toplam: Number(toplam.toFixed(2)),
    ortalama: Number(ortalama.toFixed(2)),
    min,
    max,
    esikAsimiVar: uyarilar.length > 0,
    gecerliAdet: sayilar.length,
    uyarilar,
  };
}

console.log(${fnName}([24, 38, ${esik + 12}, 19], ${esik}));`;
    return {
      code,
      usageHint: `İsteğinizden çıkarılan eşik (${esik}) ve alanlarla güvenli sayısal/nesne değerlendirme fonksiyonu oluşturuldu.`,
    };
  }

  // Varsayılan: CRUD Yönetici Sınıfı
  const fields = intent.entities.length > 0 ? intent.entities : ['Ad', 'Kategori'];
  const keys = fields.map(toCamel);
  const sampleObj = keys.map((k, i) => `${k}: ${i === 0 ? '"Örnek 1"' : '"Genel"'}`).join(', ');
  const code = `${isTs ? `export interface Kayit {\n  id: number;\n${keys.map((k) => `  ${k}: string;`).join('\n')}\n}\n\nexport ` : ''}class KayitYoneticisi {
  ${isTs ? 'private items: Kayit[] = [];\n  private nextId = 1;' : 'constructor() {\n    this.items = [];\n    this.nextId = 1;\n  }'}

  ekle(veri${isTs ? ': Omit<Kayit, "id">' : ''})${isTs ? ': Kayit' : ''} {
    const kayit${isTs ? ': Kayit' : ''} = { id: this.nextId++, ...veri };
    this.items.push(kayit);
    return kayit;
  }

  listele()${isTs ? ': Kayit[]' : ''} {
    return [...this.items];
  }

  ara(sorgu${isTs ? ': string' : ''})${isTs ? ': Kayit[]' : ''} {
    const q = String(sorgu ?? "").trim().toLocaleLowerCase("tr-TR");
    if (!q) return this.listele();
    return this.items.filter((item) =>
      [${keys.map((k) => `item.${k}`).join(', ')}].some((v) =>
        String(v ?? "").toLocaleLowerCase("tr-TR").includes(q)
      )
    );
  }

  sil(id${isTs ? ': number' : ''})${isTs ? ': boolean' : ''} {
    const onceki = this.items.length;
    this.items = this.items.filter((item) => item.id !== id);
    return this.items.length < onceki;
  }
}

const yonetici = new KayitYoneticisi();
yonetici.ekle({ ${sampleObj} });
console.log(yonetici.listele());`;
  return { code, usageHint: 'Ekle, listele, ara ve sil metodlarına sahip kayıt yöneticisi sınıfı.' };
}

function buildPythonCode(intent: ParsedIntent): { code: string; usageHint: string } {
  if (intent.archetype === 'cart-pricing') {
    const threshold = intent.freeShippingThreshold ?? 500;
    return {
      code: `from typing import Dict, List


def sepet_ozeti_hesapla(
    urunler: List[Dict[str, float]],
    indirim_kodu: str = "",
    kdv_orani: float = ${intent.vatRate},
    ucretsiz_kargo_esigi: float = ${threshold},
) -> Dict[str, float]:
    ara_toplam = 0.0
    for urun in urunler:
        fiyat = float(urun.get("fiyat", 0))
        adet = float(urun.get("adet", 0))
        if fiyat >= 0 and adet > 0:
            ara_toplam += fiyat * adet

    kod = indirim_kodu.strip().upper()
    indirim_orani = ${intent.discountRate / 100} if kod in ("INDIRIM", "YAZ${intent.discountRate}") else 0.0
    indirim_tutari = round(ara_toplam * indirim_orani, 2)
    indirimli_ara = max(0.0, ara_toplam - indirim_tutari)
    kdv_tutari = round(indirimli_ara * kdv_orani / 100.0, 2)
    kargo = 0.0 if (indirimli_ara == 0 or indirimli_ara >= ucretsiz_kargo_esigi) else ${intent.shippingFee}
    genel_toplam = round(indirimli_ara + kdv_tutari + kargo, 2)

    return {
        "ara_toplam": round(ara_toplam, 2),
        "indirim_tutari": indirim_tutari,
        "kdv_tutari": kdv_tutari,
        "kargo": kargo,
        "genel_toplam": genel_toplam,
    }


if __name__ == "__main__":
    ornek = [{"ad": "Klavye", "fiyat": 1200, "adet": 1}, {"ad": "Mouse", "fiyat": 450, "adet": 2}]
    print(sepet_ozeti_hesapla(ornek, "YAZ${intent.discountRate}"))`,
      usageHint: 'Tip açıklamalı, temiz ve izole Python ortamında doğrudan çalıştırılabilir fiyat hesaplama modülü.',
    };
  }

  if (intent.archetype === 'stats-utils') {
    return {
      code: `import statistics
from typing import Dict, List


def istatistik_ozeti(sayilar: List[float]) -> Dict[str, float]:
    if not sayilar:
        return {"adet": 0, "toplam": 0.0, "ortalama": 0.0, "medyan": 0.0, "min": 0.0, "max": 0.0}
    return {
        "adet": len(sayilar),
        "toplam": round(sum(sayilar), 4),
        "ortalama": round(statistics.mean(sayilar), 4),
        "medyan": statistics.median(sayilar),
        "min": min(sayilar),
        "max": max(sayilar),
    }


if __name__ == "__main__":
    print(istatistik_ozeti([10, 20, 20, 35, 80]))`,
      usageHint: 'Standart statistics modülüyle sıfır bağımlılıklı Python özetleyici.',
    };
  }

  if (intent.archetype === 'validator') {
    return {
      code: `import re
from typing import Dict, List


def eposta_gecerli_mi(eposta: str) -> bool:
    return bool(re.match(r"^[^\\s@]+@[^\\s@]+\\.[^\\s@]{2,}$", eposta.strip()))


def sifre_kontrol(sifre: str, min_uzunluk: int = ${intent.minPasswordLength}) -> Dict[str, object]:
    hatalar: List[str] = []
    if len(sifre) < min_uzunluk:
        hatalar.append(f"En az {min_uzunluk} karakter olmalıdır.")
    if not re.search(r"[A-ZÇĞİÖŞÜ]", sifre):
        hatalar.append("En az 1 büyük harf içermelidir.")
    if not re.search(r"[a-zçğıöşü]", sifre):
        hatalar.append("En az 1 küçük harf içermelidir.")
    if not re.search(r"\\d", sifre):
        hatalar.append("En az 1 rakam içermelidir.")
    return {"gecerli": len(hatalar) == 0, "hatalar": hatalar}


if __name__ == "__main__":
    print(eposta_gecerli_mi("ornek@alanadi.com"))
    print(sifre_kontrol("Guclu123!"))`,
      usageHint: 'E-posta ve şifre politikası doğrulama modülü (Python).',
    };
  }

  if (intent.archetype === 'auth-utils') {
    return {
      code: `import hashlib
import hmac
import secrets


def guvenli_token_uret(byte_uzunluk: int = 32) -> str:
    return secrets.token_urlsafe(byte_uzunluk)


def parola_ozetle(parola: str) -> str:
    if len(parola) < ${intent.minPasswordLength}:
        raise ValueError("Parola en az ${intent.minPasswordLength} karakter olmalıdır.")
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", parola.encode("utf-8"), salt, 200_000)
    return f"{salt.hex()}:{digest.hex()}"


def parola_dogrula(parola: str, kayitli_ozet: str) -> bool:
    try:
        salt_hex, beklenen_hex = kayitli_ozet.split(":", 1)
        salt = bytes.fromhex(salt_hex)
        hesaplanan = hashlib.pbkdf2_hmac("sha256", parola.encode("utf-8"), salt, 200_000)
        return hmac.compare_digest(hesaplanan.hex(), beklenen_hex)
    except ValueError:
        return False


if __name__ == "__main__":
    ozet = parola_ozetle("GucluOrnek!2026")
    print({"dogru": parola_dogrula("GucluOrnek!2026", ozet), "yanlis": parola_dogrula("Hatali123", ozet)})`,
      usageHint: 'PBKDF2-HMAC-SHA256, secrets.token_bytes ve sabit zamanlı compare_digest ile güvenli Python parola/token modülü.',
    };
  }

  if (intent.archetype === 'data-pipeline') {
    return {
      code: `from collections import defaultdict
from typing import Dict, List, TypeVar

T = TypeVar("T")


def anahtara_gore_grupla(liste: List[Dict[str, object]], anahtar: str) -> Dict[str, List[Dict[str, object]]]:
    gruplar: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for oge in liste:
        gruplar[str(oge.get(anahtar, "diger"))].append(oge)
    return dict(gruplar)


def tekillestir(liste: List[Dict[str, object]], anahtar: str) -> List[Dict[str, object]]:
    gorulen = set()
    sonuc: List[Dict[str, object]] = []
    for oge in liste:
        deger = str(oge.get(anahtar, ""))
        if deger not in gorulen:
            gorulen.add(deger)
            sonuc.append(oge)
    return sonuc


def sayfala(liste: List[T], sayfa: int = 1, sayfa_boyutu: int = 10) -> Dict[str, object]:
    boyut = max(1, sayfa_boyutu)
    toplam_sayfa = max(1, (len(liste) + boyut - 1) // boyut)
    gecerli = min(max(1, sayfa), toplam_sayfa)
    bas = (gecerli - 1) * boyut
    return {
        "items": liste[bas : bas + boyut],
        "sayfa": gecerli,
        "toplam_kayit": len(liste),
        "toplam_sayfa": toplam_sayfa,
    }


if __name__ == "__main__":
    ornek = [
        {"id": 1, "kategori": "Kitap", "tutar": 120},
        {"id": 2, "kategori": "Elektronik", "tutar": 950},
        {"id": 3, "kategori": "Kitap", "tutar": 85},
    ]
    print(anahtara_gore_grupla(ornek, "kategori"))
    print(sayfala(tekillestir(ornek, "kategori"), 1, 10))`,
      usageHint: 'O(n) set tabanlı tekilleştirme, gruplama ve sayfalama yardımcı modülü (Python).',
    };
  }

  if (intent.archetype === 'date-utils') {
    return {
      code: `from datetime import date, timedelta


def gun_farki(baslangic_iso: str, bitis_iso: str) -> int:
    d1 = date.fromisoformat(baslangic_iso)
    d2 = date.fromisoformat(bitis_iso)
    return (d2 - d1).days


def is_gunu_ekle(baslangic_iso: str, gun_sayisi: int) -> str:
    tarih = date.fromisoformat(baslangic_iso)
    kalan = max(0, gun_sayisi)
    while kalan > 0:
        tarih += timedelta(days=1)
        if tarih.weekday() < 5:
            kalan -= 1
    return tarih.isoformat()


if __name__ == "__main__":
    print({"gun_farki": gun_farki("2026-01-01", "2026-01-15"), "is_gunu": is_gunu_ekle("2026-01-02", 5)})`,
      usageHint: 'ISO-8601 tarih farkı ve hafta sonunu atlayan iş günü hesaplama modülü (Python).',
    };
  }

  if (intent.archetype === 'csv-json') {
    return {
      code: `import csv
import io
import json
from typing import Dict, List


def csv_to_json(csv_metni: str) -> str:
    okuyucu = csv.DictReader(io.StringIO(csv_metni))
    return json.dumps(list(okuyucu), ensure_ascii=False, indent=2)


def guvenli_hucre(deger: object) -> str:
    metin = str(deger if deger is not None else "")
    if metin and metin[0] in ("=", "+", "-", "@"):
        return "'" + metin
    return metin


def json_to_csv(kayitlar: List[Dict[str, object]]) -> str:
    if not kayitlar:
        return ""
    alanlar = list(kayitlar[0].keys())
    tampon = io.StringIO()
    yazici = csv.DictWriter(tampon, fieldnames=alanlar)
    yazici.writeheader()
    for k in kayitlar:
        yazici.writerow({a: guvenli_hucre(k.get(a, "")) for a in alanlar})
    return tampon.getvalue()


if __name__ == "__main__":
    ornek_csv = "ad,sehir\\nAli,Istanbul\\nAyse,Ankara\\n"
    json_cikti = csv_to_json(ornek_csv)
    print(json_cikti)
    print(json_to_csv(json.loads(json_cikti)))`,
      usageHint: 'Standart csv ve json modülleriyle CSV formül enjeksiyonu korumalı dönüştürücü (Python).',
    };
  }

  if (intent.archetype === 'algorithms') {
    return {
      code: `from typing import List


def ikili_ara(sirali_dizi: List[int], hedef: int) -> int:
    sol, sag = 0, len(sirali_dizi) - 1
    while sol <= sag:
        orta = sol + (sag - sol) // 2
        if sirali_dizi[orta] == hedef:
            return orta
        if sirali_dizi[orta] < hedef:
            sol = orta + 1
        else:
            sag = orta - 1
    return -1


def merge_sort(dizi: List[int]) -> List[int]:
    if len(dizi) <= 1:
        return list(dizi)
    orta = len(dizi) // 2
    sol = merge_sort(dizi[:orta])
    sag = merge_sort(dizi[orta:])
    sonuc: List[int] = []
    i = j = 0
    while i < len(sol) and j < len(sag):
        if sol[i] <= sag[j]:
            sonuc.append(sol[i])
            i += 1
        else:
            sonuc.append(sag[j])
            j += 1
    sonuc.extend(sol[i:])
    sonuc.extend(sag[j:])
    return sonuc


def asal_sayilar(ust_sinir: int) -> List[int]:
    if ust_sinir < 2:
        return []
    asal_mi = [True] * (ust_sinir + 1)
    asal_mi[0] = asal_mi[1] = False
    p = 2
    while p * p <= ust_sinir:
        if asal_mi[p]:
            for k in range(p * p, ust_sinir + 1, p):
                asal_mi[k] = False
        p += 1
    return [i for i, ok in enumerate(asal_mi) if ok]


if __name__ == "__main__":
    sirali = merge_sort([34, 7, 23, 32, 5, 62])
    print({"sirali": sirali, "indeks": ikili_ara(sirali, 23), "asallar": asal_sayilar(30)})`,
      usageHint: 'Merge Sort, İkili Arama (Binary Search) ve Asal Eleği algoritmaları (Python).',
    };
  }

  if (intent.archetype === 'data-structures') {
    return {
      code: `from collections import OrderedDict
from typing import Generic, List, Optional, TypeVar

K = TypeVar("K")
V = TypeVar("V")


class LRUCache(Generic[K, V]):
    def __init__(self, capacity: int = 100) -> None:
        if capacity <= 0:
            raise ValueError("Kapasite pozitif bir tam sayı olmalıdır.")
        self._capacity = capacity
        self._store: OrderedDict[K, V] = OrderedDict()

    def get(self, key: K) -> Optional[V]:
        if key not in self._store:
            return None
        self._store.move_to_end(key)
        return self._store[key]

    def put(self, key: K, value: V) -> None:
        if key in self._store:
            self._store.move_to_end(key)
        self._store[key] = value
        if len(self._store) > self._capacity:
            self._store.popitem(last=False)

    def keys(self) -> List[K]:
        return list(self._store.keys())


if __name__ == "__main__":
    cache: LRUCache[str, int] = LRUCache(2)
    cache.put("a", 1)
    cache.put("b", 2)
    cache.get("a")
    cache.put("c", 3)
    print("LRU anahtarlar:", cache.keys())`,
      usageHint: 'OrderedDict ile O(1) çalışan LRU Cache veri yapısı (Python).',
    };
  }

  if (intent.archetype === 'state-machine') {
    return {
      code: `from typing import Dict, List


GECISLER: Dict[str, List[str]] = {
    "taslak": ["onay_bekliyor", "iptal"],
    "onay_bekliyor": ["onaylandi", "iptal"],
    "onaylandi": ["kargoda", "iptal"],
    "kargoda": ["teslim"],
    "teslim": [],
    "iptal": [],
}


class DurumMakinesi:
    def __init__(self, baslangic: str = "taslak") -> None:
        self.durum = baslangic
        self.gecmis: List[Dict[str, str]] = []

    def gecis_yap(self, hedef: str, neden: str = "") -> str:
        izinli = GECISLER.get(self.durum, [])
        if hedef not in izinli:
            raise ValueError(f"Geçersiz durum geçişi: {self.durum} -> {hedef}")
        self.gecmis.append({"onceki": self.durum, "yeni": hedef, "neden": neden})
        self.durum = hedef
        return self.durum


if __name__ == "__main__":
    makine = DurumMakinesi()
    makine.gecis_yap("onay_bekliyor", "Talep gönderildi")
    makine.gecis_yap("onaylandi", "Onaylandı")
    print({"durum": makine.durum, "gecmis": makine.gecmis})`,
      usageHint: 'Geçiş kurallı ve denetim geçmişli durum makinesi (Python).',
    };
  }

  if (intent.archetype === 'finance-calc') {
    return {
      code: `from typing import Dict, List


def kredi_odeme_plani(anapara: float, aylik_faiz_yuzde: float, vade_ay: int) -> Dict[str, object]:
    if anapara <= 0 or vade_ay <= 0:
        raise ValueError("Anapara ve vade pozitif olmalıdır.")
    r = max(0.0, aylik_faiz_yuzde) / 100.0
    taksit = anapara / vade_ay if r == 0 else (anapara * (r * (1 + r) ** vade_ay)) / ((1 + r) ** vade_ay - 1)
    kalan = anapara
    plan: List[Dict[str, float]] = []
    for ay in range(1, vade_ay + 1):
        faiz = kalan * r
        ana_odeme = min(kalan, taksit - faiz)
        kalan = max(0.0, kalan - ana_odeme)
        plan.append({
            "ay": ay,
            "taksit": round(taksit, 2),
            "ana_para": round(ana_odeme, 2),
            "faiz": round(faiz, 2),
            "kalan_bakiye": round(kalan, 2),
        })
    return {"aylik_taksit": round(taksit, 2), "toplam_odeme": round(taksit * vade_ay, 2), "plan": plan}


if __name__ == "__main__":
    sonuc = kredi_odeme_plani(100000, 3.2, 6)
    print({"aylik_taksit": sonuc["aylik_taksit"], "toplam_odeme": sonuc["toplam_odeme"]})`,
      usageHint: 'Kredi taksit ve amortisman planı hesaplayıcı (Python).',
    };
  }

  if (intent.archetype === 'matrix-math') {
    return {
      code: `from typing import List


def matris_carp(a: List[List[float]], b: List[List[float]]) -> List[List[float]]:
    if not a or not b or len(a[0]) != len(b):
        raise ValueError("Matris boyutları çarpım için uyumsuz.")
    return [
        [sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))]
        for i in range(len(a))
    ]


if __name__ == "__main__":
    print(matris_carp([[1, 2, 3], [4, 5, 6]], [[7, 8], [9, 10], [11, 12]]))`,
      usageHint: 'Boyut doğrulamalı matris çarpımı modülü (Python).',
    };
  }

  if (intent.archetype === 'regex-utils') {
    return {
      code: `import re
from typing import Dict, List


def metinden_desen_cikar(metin: str) -> Dict[str, List[str]]:
    return {
        "epostalar": re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}", metin),
        "tarihler": re.findall(r"\\b\\d{2}[./-]\\d{2}[./-]\\d{4}\\b", metin),
        "sayilar": re.findall(r"-?\\d+(?:\\.\\d+)?", metin),
    }


if __name__ == "__main__":
    print(metinden_desen_cikar("Test: dev@ornek.com — Tarih: 22.12.2026 — Skor: 98.5"))`,
      usageHint: 'Düzenli ifadelerle e-posta, tarih ve sayı ayıklayan Python modülü.',
    };
  }

  if (intent.archetype === 'universal-module') {
    const fnName = toSafeIdentifier(
      intent.rawPrompt.replace(/^(?:python|py)\s+ile\s+/i, '').split(/\s+/).slice(0, 3).join('_'),
      'ozel_cozum'
    );
    const rawNums = (intent.rawPrompt.match(/\d+(?:[.,]\d+)?/g) ?? []).map((n) => Number(n.replace(',', '.'))).filter(Number.isFinite);
    const factor = rawNums.length > 0 ? rawNums[0] : 1.15;
    const target = rawNums.length > 1 ? rawNums[1] : 100.0;
    return {
      code: `from typing import Dict, List


def ${fnName}(deger: float, katsayi: float = ${factor}, hedef: float = ${target}) -> Dict[str, object]:
    sonuc = round(float(deger) * float(katsayi), 4)
    return {
        "konu": "${intent.title.replace(/"/g, '\\"')}",
        "girdi": float(deger),
        "katsayi": float(katsayi),
        "hedef": float(hedef),
        "sonuc": sonuc,
        "durum": "gecerli" if sonuc >= float(hedef) and sonuc >= 0 else "hedef_alti",
    }


def toplu_${fnName}(degerler: List[float], katsayi: float = ${factor}, hedef: float = ${target}) -> Dict[str, object]:
    if not degerler:
        return {"toplam_kayit": 0, "ortalama": 0.0, "sonuclar": []}
    sonuclar = [${fnName}(v, katsayi, hedef) for v in degerler]
    sayilar = [float(s["sonuc"]) for s in sonuclar]
    return {
        "toplam_kayit": len(sonuclar),
        "ortalama": round(sum(sayilar) / len(sayilar), 4),
        "en_yuksek": max(sayilar),
        "en_dusuk": min(sayilar),
        "sonuclar": sonuclar,
    }


if __name__ == "__main__":
    print(toplu_${fnName}([120.0, 85.0, 145.0]))`,
      usageHint: `"${intent.title}" isteğinize özel çoklu senaryo ve istatistik destekli Python modülü.`,
    };
  }

  if (intent.archetype === 'custom-function') {
    const esik = intent.thresholdValue ?? 50;
    const fnName = toSafeIdentifier(
      intent.rawPrompt.replace(/^(?:python|py)\s+ile\s+/i, '').split(/\s+/).slice(0, 3).join('_'),
      'islem_hesapla'
    );
    return {
      code: `from typing import Dict, List


def ${fnName}(sayilar: List[float], esik_degeri: float = ${esik}) -> Dict[str, object]:
    gecerli = [float(x) for x in sayilar if isinstance(x, (int, float))]
    if not gecerli:
        return {"toplam": 0.0, "ortalama": 0.0, "esik_asimi": False, "uyarilar": ["Geçerli veri yok."]}
    toplam = sum(gecerli)
    ortalama = toplam / len(gecerli)
    maks = max(gecerli)
    uyarilar = [f"Maksimum değer ({maks}) eşik değerini ({esik_degeri}) aştı."] if maks > esik_degeri else []
    return {
        "toplam": round(toplam, 2),
        "ortalama": round(ortalama, 2),
        "min": min(gecerli),
        "max": maks,
        "esik_asimi": len(uyarilar) > 0,
        "uyarilar": uyarilar,
    }


if __name__ == "__main__":
    print(${fnName}([24, 38, ${esik + 12}, 19], ${esik}))`,
      usageHint: `İsteğinizden çıkarılan eşik (${esik}) ve kurallarla özel Python hesaplama modülü.`,
    };
  }

  const fields = intent.entities.length > 0 ? intent.entities.map((e) => toSafeIdentifier(e)) : ['ad', 'kategori'];
  const paramsSig = fields.map((f) => `${f}: str`).join(', ');
  const sampleCall = fields.map((f, i) => `${f}=${i === 0 ? '"Ornek 1"' : '"Genel"'}`).join(', ');
  return {
    code: `from typing import Dict, List, Optional


class KayitYoneticisi:
    def __init__(self, baslangic_kayitlari: Optional[List[Dict[str, object]]] = None) -> None:
        self._kayitlar: List[Dict[str, object]] = list(baslangic_kayitlari) if baslangic_kayitlari is not None else []
        self._next_id: int = 1

    def ekle(self, ${paramsSig}) -> Dict[str, object]:
        kayit: Dict[str, object] = {"id": self._next_id, ${fields.map((f) => `"${f}": ${f}`).join(', ')}}
        self._next_id += 1
        self._kayitlar.append(kayit)
        return kayit

    def listele(self) -> List[Dict[str, object]]:
        return list(self._kayitlar)

    def ara(self, sorgu: str) -> List[Dict[str, object]]:
        q = sorgu.strip().lower()
        if not q:
            return self.listele()
        return [
            item for item in self._kayitlar
            if any(q in str(item.get(alan, "")).lower() for alan in (${fields.map((f) => `"${f}"`).join(', ')},))
        ]

    def sil(self, kayit_id: int) -> bool:
        onceki = len(self._kayitlar)
        self._kayitlar = [k for k in self._kayitlar if k.get("id") != kayit_id]
        return len(self._kayitlar) < onceki


if __name__ == "__main__":
    yonetici = KayitYoneticisi()
    yonetici.ekle(${sampleCall})
    print(yonetici.listele())`,
    usageHint: 'Değişken varsayılan argüman (mutable default) hatasından arındırılmış Python CRUD sınıfı.',
  };
}

function buildSqlCode(intent: ParsedIntent): { code: string; usageHint: string } {
  const isRelational = intent.features.has('relational');
  if (isRelational) {
    const code = `-- İki tablolu ilişkisel (Foreign Key + JOIN + GROUP BY + HAVING) şema ve sorgular
CREATE TABLE musteriler (
  id BIGSERIAL PRIMARY KEY,
  ad VARCHAR(160) NOT NULL,
  email VARCHAR(180) NOT NULL UNIQUE,
  sehir VARCHAR(100) NOT NULL,
  olusturulma_tarihi TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE siparisler (
  id BIGSERIAL PRIMARY KEY,
  musteri_id BIGINT NOT NULL REFERENCES musteriler(id) ON DELETE RESTRICT,
  tutar NUMERIC(12, 2) NOT NULL CHECK (tutar >= 0),
  durum VARCHAR(30) NOT NULL DEFAULT 'hazirlaniyor',
  siparis_tarihi TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_siparisler_musteri_id ON siparisler (musteri_id);
CREATE INDEX idx_siparisler_durum ON siparisler (durum);

-- Müşteri bazında toplam harcama ve sipariş adedi (LEFT JOIN + COALESCE + GROUP BY + HAVING)
SELECT
  m.id,
  m.ad,
  m.sehir,
  COUNT(s.id) AS siparis_sayisi,
  COALESCE(SUM(s.tutar), 0) AS toplam_harcama,
  MAX(s.siparis_tarihi) AS son_siparis
FROM musteriler m
LEFT JOIN siparisler s ON s.musteri_id = m.id
GROUP BY m.id, m.ad, m.sehir
HAVING COALESCE(SUM(s.tutar), 0) >= 0
ORDER BY MAX(s.siparis_tarihi) DESC
LIMIT 50;`;

    return {
      code,
      usageHint: 'Foreign Key, INDEX, LEFT JOIN, COALESCE, GROUP BY ve HAVING kurallarına tam uyumlu ilişkisel SQL şeması.',
    };
  }

  const fields = intent.entities.length > 0 ? intent.entities : ['ad', 'email', 'tutar'];
  const tableName = toSafeIdentifier(intent.title.replace(/Paneli|Şema ve Sorguları|Uygulaması/gi, '').trim(), 'kayitlar');
  const colDefs = fields.map((f) => {
    const col = toSafeIdentifier(f);
    if (/mail|posta/.test(col)) return `  ${col} VARCHAR(180) NOT NULL UNIQUE`;
    if (/fiyat|tutar|ucret|bakiye|maas/.test(col)) return `  ${col} NUMERIC(12, 2) NOT NULL CHECK (${col} >= 0)`;
    if (/adet|stok|miktar|yas|puan/.test(col)) return `  ${col} INTEGER NOT NULL DEFAULT 0 CHECK (${col} >= 0)`;
    if (/tarih|date/.test(col)) return `  ${col} DATE NOT NULL`;
    return `  ${col} VARCHAR(200) NOT NULL`;
  });

  const firstCol = toSafeIdentifier(fields[0]);
  const code = `-- Otomatik oluşturulan ANSI / PostgreSQL uyumlu şema ve sorgular
CREATE TABLE ${tableName} (
  id BIGSERIAL PRIMARY KEY,
${colDefs.join(',\n')},
  aktif BOOLEAN NOT NULL DEFAULT TRUE,
  olusturulma_tarihi TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_${tableName}_${firstCol} ON ${tableName} (${firstCol});

-- Parametreli ekleme örneği ($1, $2, ...)
INSERT INTO ${tableName} (${fields.map((f) => toSafeIdentifier(f)).join(', ')})
VALUES (${fields.map((_f, i) => `$${i + 1}`).join(', ')});

-- GROUP BY ve ORDER BY kurallarına tam uyumlu özet sorgusu
SELECT ${firstCol}, COUNT(*) AS kayit_sayisi, MAX(olusturulma_tarihi) AS son_guncelleme
FROM ${tableName}
WHERE aktif = TRUE
GROUP BY ${firstCol}
ORDER BY MAX(olusturulma_tarihi) DESC
LIMIT 50;`;

  return {
    code,
    usageHint: 'SQL şeması ve GROUP BY / IS NULL / parametreli sorgu kurallarına tam uyumlu örnekler.',
  };
}

function modifyCodeLocally(
  existingCode: string,
  instruction: string,
  language: BuiltLanguage
): { code: string; changes: string[] } {
  let code = existingCode;
  const changes: string[] = [];
  const q = instruction.toLocaleLowerCase('tr-TR');

  // 1) Koyu / Açık tema değişimi (HTML)
  if (language === 'HTML' && /koyu|dark|karanlık|gece/i.test(q)) {
    const darkVars = `--bg: #0f172a; --card: #1e293b; --border: #334155; --text: #f8fafc; --muted: #94a3b8; --accent: #3b82f6; --accent-hover: #2563eb; --danger: #f87171; --ok: #4ade80; --input: #0b1220;`;
    code = code
      .replace(/:root\s*\{[^}]*\}/, `:root { ${darkVars} }`)
      .replace(/data-theme="light"/, 'data-theme="dark"');
    changes.push('Koyu tema (dark mode) renk değişkenleri uygulandı.');
  } else if (language === 'HTML' && /açık|acik|light|aydınlık/i.test(q)) {
    const lightVars = `--bg: #f5f6f8; --card: #ffffff; --border: #e2e5ea; --text: #111827; --muted: #64748b; --accent: #1d4ed8; --accent-hover: #1e40af; --danger: #b91c1c; --ok: #15803d; --input: #ffffff;`;
    code = code
      .replace(/:root\s*\{[^}]*\}/, `:root { ${lightVars} }`)
      .replace(/data-theme="dark"/, 'data-theme="light"');
    changes.push('Açık tema (light mode) renk değişkenleri uygulandı.');
  }

  // 2) KDV oranını güncelle
  const vatMatch = q.match(/(?:kdv|vergi)[^%\d]{0,16}%?\s*(\d{1,2})\b|%\s*(\d{1,2})\s*(?:kdv|vergi)/i);
  if (vatMatch) {
    const newVat = Number(vatMatch[1] || vatMatch[2]);
    const next = code
      .replace(/(kdvOrani(?::\s*number)?\s*=\s*)\d{1,2}/, `$1${newVat}`)
      .replace(/(kdv_orani(?::\s*float)?\s*=\s*)\d{1,2}/, `$1${newVat}`);
    if (next !== code) {
      code = next;
      changes.push(`KDV oranı %${newVat} olarak güncellendi.`);
    }
  }

  // 3) İndirim oranını güncelle
  const discMatch = q.match(/(?:indirim)[^%\d]{0,16}%?\s*(\d{1,2})\b|%\s*(\d{1,2})\s*(?:indirim)/i);
  if (discMatch) {
    const newDisc = Number(discMatch[1] || discMatch[2]);
    const next = code
      .replace(/YAZ\d{1,2}/g, `YAZ${newDisc}`)
      .replace(/(\?\s*)\d{1,2}(\s*\/\s*100)/, `$1${newDisc}$2`)
      .replace(/(indirim_orani\s*=\s*)0?\.\d+/, `$1${newDisc / 100}`);
    if (next !== code) {
      code = next;
      changes.push(`İndirim oranı %${newDisc} olarak güncellendi.`);
    }
  }

  // 4) Ücretsiz kargo eşiğini güncelle
  const shipMatch = q.match(/(\d{2,6})\s*(?:tl|₺|lira)?\s*(?:üzeri|uzeri|üstü|ustu)\s*(?:ücretsiz|ucretsiz|bedava)\s*kargo/i);
  if (shipMatch) {
    const next = code
      .replace(/(ucretsizKargoEsigi(?::\s*number)?\s*=\s*)\d+/, `$1${shipMatch[1]}`)
      .replace(/(ucretsiz_kargo_esigi(?::\s*float)?\s*=\s*)\d+/, `$1${shipMatch[1]}`);
    if (next !== code) {
      code = next;
      changes.push(`Ücretsiz kargo eşiği ${shipMatch[1]} TL olarak güncellendi.`);
    }
  }

  // 5) Zamanlayıcı dakikasını güncelle
  const minMatch = q.match(/(\d{1,3})\s*(?:dakika|dk|min)/i);
  if (language === 'HTML' && minMatch && /baseSeconds/.test(code)) {
    const newMin = Math.max(1, Math.min(180, Number(minMatch[1])));
    code = code
      .replace(/let baseSeconds = \d+;/, `let baseSeconds = ${newMin * 60};`)
      .replace(/data-min="\d+">Odak \(\d+ dk\)/, `data-min="${newMin}">Odak (${newMin} dk)`)
      .replace(/class="timer-display">\d{2}:00/, `class="timer-display">${String(newMin).padStart(2, '0')}:00`);
    changes.push(`Varsayılan odak süresi ${newMin} dakika yapıldı.`);
  }

  // 6) Başlık güncelleme
  const titleMatch = instruction.match(/başlığı\s+["']?([^"'\n]{3,40})["']?\s+yap|basligi\s+["']?([^"'\n]{3,40})["']?\s+yap/i);
  if (language === 'HTML' && titleMatch) {
    const newTitle = (titleMatch[1] || titleMatch[2]).trim();
    code = code
      .replace(/<h1>[^<]*<\/h1>/, `<h1>${newTitle}</h1>`)
      .replace(/<title>[^<]*<\/title>/, `<title>${newTitle}</title>`);
    changes.push(`Sayfa başlığı "${newTitle}" olarak güncellendi.`);
  }

  // 7) Şifre minimum uzunluğunu güncelle
  const pwLenMatch = q.match(/(?:şifre|sifre|parola)?[^0-9]{0,16}(?:min(?:imum)?|en az)\s*(\d{1,2})\s*(?:karakter|hane)?/i);
  if (pwLenMatch) {
    const newMin = Math.max(4, Math.min(64, Number(pwLenMatch[1])));
    const next = code
      .replace(/(minUzunluk(?::\s*number)?\s*=\s*)\d{1,2}/g, `$1${newMin}`)
      .replace(/(min_uzunluk(?::\s*int)?\s*=\s*)\d{1,2}/g, `$1${newMin}`)
      .replace(/if \(pw\.length >= \d{1,2}\)/g, `if (pw.length >= ${newMin})`)
      .replace(/\(min \d{1,2} karakter\)/g, `(min ${newMin} karakter)`)
      .replace(/en az \d{1,2} karakter/gi, `en az ${newMin} karakter`);
    if (next !== code) {
      code = next;
      changes.push(`Minimum şifre uzunluğu ${newMin} karakter olarak güncellendi.`);
    }
  }

  // 8) Sayfa boyutu güncelleme (data-pipeline)
  const pageMatch = q.match(/sayfa\s*boyutu\s*(\d{1,3})|sayfalama\s*(\d{1,3})/i);
  if (pageMatch) {
    const newSize = Math.max(1, Math.min(500, Number(pageMatch[1] || pageMatch[2])));
    const next = code
      .replace(/(sayfaBoyutu(?::\s*number)?\s*=\s*)\d{1,3}/, `$1${newSize}`)
      .replace(/(sayfa_boyutu(?::\s*int)?\s*=\s*)\d{1,3}/, `$1${newSize}`);
    if (next !== code) {
      code = next;
      changes.push(`Sayfa boyutu ${newSize} olarak güncellendi.`);
    }
  }

  return { code, changes };
}

export interface LocalBrainHint {
  predictedArchetype: string;
  predictedLanguage: BuiltLanguage;
  confidence: number;
  learnedTheme?: 'dark' | 'light';
  learnedFeatures?: string[];
  hasTaughtCorrection?: boolean;
}

const KNOWN_HTML_ARCHETYPES = new Set([
  'regex-lab', 'encoding-studio', 'generator-app', 'markdown-studio', 'color-studio',
  'pathfinder-lab', 'portfolio-lab', 'wave-signal-lab', 'chart-studio', 'physics-3d-sim',
  'canvas-draw-app', 'audio-synth-app', 'memory-game-app', 'game-app', 'storefront-app',
  'landing-app', 'kanban-app', 'quiz-app', 'converter-app', 'form-app', 'todo-app',
  'budget-tracker', 'timer-app', 'calculator-app', 'notes-app', 'custom-crud-app',
  'universal-web-tool',
]);

export function buildCodeLocally(params: {
  prompt: string;
  targetLanguage?: BuilderTargetLanguage;
  existingCode?: string;
  existingLanguage?: string;
  brainHint?: LocalBrainHint;
}): {
  code: string;
  language: BuiltLanguage;
  filename: string;
  plan: BuildPlan;
  usageHint: string;
  limitations: string[];
  usedBrainOverride: boolean;
  appliedPreferences: string[];
} {
  const intent = parsePromptIntent(
    params.prompt,
    params.targetLanguage ?? 'auto',
    params.existingCode,
    params.existingLanguage
  );

  let usedBrainOverride = false;
  const appliedPreferences: string[] = [];

  if (params.brainHint && !intent.isModification) {
    const hint = params.brainHint;
    const isGenericFallback =
      intent.archetype === 'universal-web-tool' ||
      intent.archetype === 'universal-module' ||
      intent.archetype === 'custom-function';
    const strongNeuralSignal =
      hint.confidence >= (hint.hasTaughtCorrection ? 0.52 : 0.68) &&
      hint.predictedArchetype !== intent.archetype;

    if (
      (isGenericFallback && hint.confidence >= 0.42) ||
      (strongNeuralSignal && hint.hasTaughtCorrection)
    ) {
      if (params.targetLanguage === 'auto' || !params.targetLanguage) {
        intent.language = hint.predictedLanguage;
      }
      if (
        (intent.language === 'HTML' && KNOWN_HTML_ARCHETYPES.has(hint.predictedArchetype)) ||
        intent.language !== 'HTML'
      ) {
        intent.archetype = hint.predictedArchetype;
        intent.title = extractTitle(params.prompt, intent.archetype);
        usedBrainOverride = true;
      }
    }

    const qLower = params.prompt.toLocaleLowerCase('tr-TR');
    if (
      hint.learnedTheme === 'dark' &&
      !intent.darkTheme &&
      !/açık\s*tema|acik\s*tema|beyaz\s*tema|light\s*mode/i.test(qLower)
    ) {
      intent.darkTheme = true;
      intent.features.add('darkTheme');
      appliedPreferences.push('koyu tema');
    }
    if (Array.isArray(hint.learnedFeatures)) {
      for (const feat of hint.learnedFeatures) {
        if (!intent.features.has(feat) && ['search', 'exportCsv', 'storage'].includes(feat)) {
          intent.features.add(feat);
          appliedPreferences.push(feat);
        }
      }
    }
  }

  // Mevcut kodu düzenleme (takip komutu)
  if (intent.isModification && params.existingCode) {
    const mod = modifyCodeLocally(params.existingCode, params.prompt, intent.language);
    if (mod.changes.length > 0) {
      const extMap: Record<BuiltLanguage, string> = {
        HTML: 'html',
        JavaScript: 'js',
        TypeScript: 'ts',
        Python: 'py',
        SQL: 'sql',
      };
      return {
        code: mod.code,
        language: intent.language,
        filename: `uygulama.${extMap[intent.language]}`,
        plan: {
          archetype: intent.archetype,
          title: 'Mevcut Kod Güncellemesi',
          detectedLanguage: intent.language,
          isModification: true,
          extractedFeatures: [...intent.features],
          extractedEntities: intent.entities,
          extractedNumbers: intent.extractedNumbers,
          steps: mod.changes,
          summary: `Mevcut ${intent.language} kodu üzerinde ${mod.changes.length} değişiklik uygulandı.`,
        },
        usageHint: 'Yapılan değişiklikler korunan yapıyla birlikte canlı önizleme veya terminalde denenebilir.',
        limitations: [
          'Yerel inşa motoru deterministik kalıp ve dönüşümler kullanır. Çok karmaşık/özgün iş mantığı değişiklikleri için Hibrit (Gemini) modunu seçebilirsiniz.',
        ],
        usedBrainOverride,
        appliedPreferences,
      };
    }

    // HTML üzerinde ek özellik (arama, CSV, JSON) istendiyse yeniden inşa edip yeni özelliği dahil et!
    if (
      intent.language === 'HTML' &&
      (intent.features.has('search') || intent.features.has('exportCsv') || intent.features.has('exportJson'))
    ) {
      intent.darkTheme = intent.darkTheme || /data-theme="dark"/.test(params.existingCode);
      const titleFromPrev = params.existingCode.match(/<h1>([^<]+)<\/h1>/)?.[1];
      if (titleFromPrev) intent.title = titleFromPrev;
      if (/kanbanForm/.test(params.existingCode)) intent.archetype = 'kanban-app';
      else if (/quizBody/.test(params.existingCode)) intent.archetype = 'quiz-app';
      else if (/convertTemp/.test(params.existingCode)) intent.archetype = 'converter-app';
      else if (/valForm/.test(params.existingCode)) intent.archetype = 'form-app';
      else if (/todoList/.test(params.existingCode)) intent.archetype = 'todo-app';
      else if (/budgetForm/.test(params.existingCode)) intent.archetype = 'budget-tracker';
      else if (/noteForm/.test(params.existingCode)) intent.archetype = 'notes-app';
      else if (/crudForm/.test(params.existingCode)) intent.archetype = 'custom-crud-app';
      intent.isModification = true;
    }

    // Dil dönüştürme isteği: mevcut koddan arketipi koruyup yeni dilde üret
    if (
      params.existingLanguage &&
      params.existingLanguage !== intent.language &&
      ['JavaScript', 'TypeScript', 'Python'].includes(intent.language)
    ) {
      if (/sepetOzetiHesapla|sepet_ozeti_hesapla/.test(params.existingCode)) intent.archetype = 'cart-pricing';
      else if (/parolaOzetle|parola_ozetle/.test(params.existingCode)) intent.archetype = 'auth-utils';
      else if (/anahtaraGoreGrupla|anahtara_gore_grupla/.test(params.existingCode)) intent.archetype = 'data-pipeline';
      else if (/csvToJson|csv_to_json/.test(params.existingCode)) intent.archetype = 'csv-json';
      else if (/gunFarkiHesapla|gun_farki/.test(params.existingCode)) intent.archetype = 'date-utils';
      else if (/epostaGecerliMi|eposta_gecerli_mi/.test(params.existingCode)) intent.archetype = 'validator';
      else if (/istatistikHesapla|istatistik_ozeti/.test(params.existingCode)) intent.archetype = 'stats-utils';
      intent.isModification = true;
    }
  }

  let code = '';
  let usageHint = '';

  if (intent.language === 'HTML') {
    const htmlOpts = {
      title: intent.title,
      entities: intent.entities,
      features: intent.features,
      darkTheme: intent.darkTheme,
      timerMinutes: intent.timerMinutes,
      vatRate: intent.vatRate,
      discountRate: intent.discountRate,
    };
    switch (intent.archetype) {
      case 'regex-lab':
        code = buildRegexLabHtml(htmlOpts);
        usageHint = 'Düzenli ifadeleri canlı test edip yakalama gruplarını inceleyebilirsiniz.';
        break;
      case 'encoding-studio':
        code = buildEncodingStudioHtml(htmlOpts);
        usageHint = 'JSON biçimlendirme, Base64/URL kodlama ve FNV-1a özet alma aracını deneyin.';
        break;
      case 'generator-app':
        code = buildGeneratorStudioHtml(htmlOpts);
        usageHint = 'Kriptografik güvenli parola ve UUID v4 üretecini Canlı Önizleme sekmesinde kullanın.';
        break;
      case 'markdown-studio':
        code = buildMarkdownStudioHtml(htmlOpts);
        usageHint = 'XSS riski olmadan Markdown metinlerinizi canlı önizleyin.';
        break;
      case 'color-studio':
        code = buildColorStudioHtml(htmlOpts);
        usageHint = 'Renk seçip WCAG AA / AAA kontrast oranını anlık test edebilirsiniz.';
        break;
      case 'chart-studio':
        code = buildChartStudioHtml(htmlOpts);
        usageHint = 'Dinamik veri noktaları ekleyip SVG çubuk grafik üretebilirsiniz.';
        break;
      case 'game-app':
        code = buildGameAppHtml(htmlOpts);
        usageHint = 'Bilgisayara karşı veya iki oyunculu XOX oyununu hemen oynayabilirsiniz.';
        break;
      case 'memory-game-app':
        code = buildMemoryGameHtml(htmlOpts);
        usageHint = 'Canlı Önizlemede kartları çevirip tüm eşleşmeleri en az hamlede bulun.';
        break;
      case 'physics-3d-sim':
        code = buildPhysics3dSimHtml({ ...htmlOpts, rawPrompt: params.prompt });
        usageHint = '3B sahneyi sürükleyerek döndürün, tekerlekle yakınlaşın ve yerçekimi/esneklik/yörünge modlarını canlı değiştirin.';
        break;
      case 'pathfinder-lab':
        code = buildPathfinderLabHtml({ ...htmlOpts, rawPrompt: params.prompt });
        usageHint = 'Izgara üzerinde engel çizin, A* (Manhattan), Dijkstra veya BFS seçip animasyon hızıyla canlı karşılaştırın.';
        break;
      case 'portfolio-lab':
        code = buildPortfolioLabHtml({ ...htmlOpts, rawPrompt: params.prompt });
        usageHint = 'Varlık ekleyip silin; kategori dağılım grafiğini, bileşik getiri eğrisini, çeşitlendirme/risk skorunu ve CSV dışa aktarımını kullanın.';
        break;
      case 'wave-signal-lab':
        code = buildWaveSignalLabHtml({ ...htmlOpts, rawPrompt: params.prompt });
        usageHint = 'Harmonik frekans ve genlik sürgülerini değiştirerek zaman alanı osiloskobunu ve canlı DFT spektrumunu inceleyin.';
        break;
      case 'canvas-draw-app':
        code = buildCanvasDrawAppHtml(htmlOpts);
        usageHint = 'Tuval üzerinde fırça, şekil ve renklerle çizip PNG olarak indirebilirsiniz.';
        break;
      case 'audio-synth-app':
        code = buildAudioSynthAppHtml(htmlOpts);
        usageHint = 'Ekrandaki tuşlarla veya klavyedeki A–K tuşlarıyla canlı ses sentezi yapabilirsiniz.';
        break;
      case 'storefront-app':
        code = buildStorefrontAppHtml({ ...htmlOpts, rawPrompt: params.prompt });
        usageHint = 'Ürünleri filtreleyip sepete ekleyin ve KDV/indirim hesaplamasını canlı test edin.';
        break;
      case 'landing-app':
        code = buildLandingAppHtml({ ...htmlOpts, rawPrompt: params.prompt });
        usageHint = 'Tema değiştirme, teklif hesaplama ve doğrulamalı iletişim formunu önizlemede deneyebilirsiniz.';
        break;
      case 'universal-web-tool':
        code = buildUniversalInteractiveHtml({ ...htmlOpts, rawPrompt: params.prompt });
        usageHint = `"${intent.title}" isteğiniz için dinamik parametreli etkileşimli web aracı oluşturuldu.`;
        break;
      case 'kanban-app':
        code = buildKanbanAppHtml(htmlOpts);
        usageHint = '3 sütunlu Kanban panosunda kart ekleyip sütunlar arası taşıyabilir, arayabilir ve JSON indirebilirsiniz.';
        break;
      case 'quiz-app':
        code = buildQuizAppHtml(htmlOpts);
        usageHint = 'İlerleme çubuklu ve açıklamalı test uygulamasını Canlı Önizleme sekmesinde hemen çözebilirsiniz.';
        break;
      case 'converter-app':
        code = buildConverterAppHtml(htmlOpts);
        usageHint = 'Sıcaklık, uzunluk, ağırlık ve örnek kur dönüştürmelerini anlık yapabilirsiniz.';
        break;
      case 'form-app':
        code = buildFormAppHtml(htmlOpts);
        usageHint = 'Anlık e-posta, telefon ve şifre gücü göstergeli doğrulama formu hazır.';
        break;
      case 'todo-app':
        code = buildTodoAppHtml(htmlOpts);
        usageHint = 'Canlı Önizleme sekmesinde görev ekleyip tamamlayabilir, filtreleyebilir ve indirebilirsiniz.';
        break;
      case 'budget-tracker':
        code = buildBudgetAppHtml(htmlOpts);
        usageHint = 'Canlı Önizleme sekmesinde gelir/gider ekleyip anlık net bakiyeyi görebilirsiniz.';
        break;
      case 'timer-app':
        code = buildTimerAppHtml(htmlOpts);
        usageHint = `${intent.timerMinutes} dakikalık zamanlayıcıyı Canlı Önizleme sekmesinde hemen başlatabilirsiniz.`;
        break;
      case 'calculator-app':
        code = buildCalculatorAppHtml(htmlOpts);
        usageHint = 'eval() kullanmayan güvenli hesap makinesi Canlı Önizleme sekmesinde hazır.';
        break;
      case 'notes-app':
        code = buildNotesAppHtml(htmlOpts);
        usageHint = 'Notlarınız arama ve silme desteğiyle tarayıcı içinde çalışır.';
        break;
      default:
        code = buildCustomCrudAppHtml(htmlOpts);
        usageHint = `Tarif ettiğiniz alanlarla (${(intent.entities.length ? intent.entities : ['Ad', 'Kategori', 'Not']).join(', ')}) düzenleme, sıralama ve dışa aktarım destekli takip paneli oluşturuldu.`;
        break;
    }
  } else if (intent.language === 'JavaScript' || intent.language === 'TypeScript') {
    const built = buildJsTsCode(intent);
    code = built.code;
    usageHint = built.usageHint;
  } else if (intent.language === 'Python') {
    const built = buildPythonCode(intent);
    code = built.code;
    usageHint = built.usageHint;
  } else {
    const built = buildSqlCode(intent);
    code = built.code;
    usageHint = built.usageHint;
  }

  const extMap: Record<BuiltLanguage, string> = {
    HTML: 'html',
    JavaScript: 'js',
    TypeScript: 'ts',
    Python: 'py',
    SQL: 'sql',
  };
  const baseName = toSafeIdentifier(intent.title, 'uygulama').slice(0, 28);

  const archPlan = buildLocalArchitecturePlan(intent);

  const steps = [
    `[Baş Mimar] Hedef dil ve arketip seçildi: ${intent.language} / ${intent.archetype}`,
    intent.entities.length > 0
      ? `[Veri Modeli] Komuttan ${intent.entities.length} alan çıkarıldı: ${intent.entities.join(', ')}`
      : '[Veri Modeli] Alana özgü varsayılan durum yapısı tanımlandı.',
    intent.extractedNumbers.length > 0
      ? `[İş Kuralları] Sayısal parametreler koda işlendi: ${intent.extractedNumbers.join(' · ')}`
      : '[İş Kuralları] Güvenli sınır değerleri ve varsayılan eşikler atandı.',
    intent.features.size > 0
      ? `[Mühendis] İstenen özellikler sentezlendi: ${[...intent.features].join(', ')}`
      : '[Mühendis] Etkileşimli temel işlem akışı ve güvenlik katmanı kuruldu.',
  ];

  return {
    code,
    language: intent.language,
    filename: `${baseName}.${extMap[intent.language]}`,
    plan: {
      archetype: intent.archetype,
      title: intent.title,
      detectedLanguage: intent.language,
      isModification: intent.isModification,
      extractedFeatures: [...intent.features],
      extractedEntities: intent.entities,
      extractedNumbers: intent.extractedNumbers,
      steps,
      summary: `${intent.title} (${intent.language}) harici API kullanmadan yerel çoklu ajan mimarisiyle oluşturuldu.`,
      architecture: archPlan.architecture,
      edgeCases: archPlan.edgeCases,
      verificationChecklist: archPlan.verificationChecklist,
    },
    usageHint,
    limitations: [
      'API’siz Yerel Öz-Evrimleşen Çoklu Ajan Motoru: sıfırdan öğrenen sinir ağı, epizodik hafıza, deterministik Baş Mimar planlaması ve A1–A7 doğrulama/onarım hattıyla çalışır.',
    ],
    usedBrainOverride,
    appliedPreferences,
  };
}

function buildLocalArchitecturePlan(intent: ParsedIntent): {
  architecture: string;
  edgeCases: string[];
  verificationChecklist: string[];
} {
  const byArchetype: Record<
    string,
    { architecture: string; edgeCases: string[]; verificationChecklist: string[] }
  > = {
    'pathfinder-lab': {
      architecture:
        '40×20 hücreli ızgara modeli tek durum dizisinde tutulur; A* (Manhattan sezgisi), Dijkstra ve BFS çözücüleri öncelik sıralı kuyrukla ayrık fonksiyonlar olarak çalışır ve HTML5 Canvas üzerinde adım adım animasyonlanır.',
      edgeCases: [
        'Başlangıç ve bitiş düğümlerinin üstüne duvar çizilmesi engellenir.',
        'Ulaşılamaz hedef durumunda sonsuz döngü oluşmadan "Yol Bulunamadı" durumu bildirilir.',
        'Tüm metrik güncellemeleri textContent ile yapılır; innerHTML kullanılmaz.',
      ],
      verificationChecklist: [
        'A*, Dijkstra ve BFS aynı ızgarada doğru sonuç üretmeli.',
        'Engel çizme/silme ve deterministik rastgele labirent çalışmalı.',
        'A1–A7 statik analizinden sıfır bulguyla geçmeli.',
      ],
    },
    'portfolio-lab': {
      architecture:
        'Varlık portföyü try/catch korumalı localStorage içinde saklanır; kategori ağırlıkları ve bileşik getiri eğrisi saf SVG bileşenleriyle yeniden çizilir. Herfindahl yoğunlaşma endeksiyle 0–100 çeşitlendirme ve risk skoru anlık hesaplanır.',
      edgeCases: [
        'CSV dışa aktarımda formül enjeksiyonunu önlemek için hücreler güvenli kaçışla yazılır.',
        'Boş portföy ve sıfır/negatif tutar girdilerinde güvenli sınır kontrolleri devreye girer.',
        'Birim fiyat ve getiri hesaplamalarında NaN/Infinity koruması uygulanır.',
      ],
      verificationChecklist: [
        'Varlık ekleme, silme ve kategori SVG dağılımı anlık güncellenmeli.',
        'Bileşik getiri projeksiyonu ve risk skoru doğru değişmeli.',
        'A1–A7 güvenlik/kalite denetiminden sıfır bulguyla geçmeli.',
      ],
    },
    'wave-signal-lab': {
      architecture:
        'Üç bağımsız harmonik sinüs bileşeni tek zaman-örneği dizisinde toplanır; zaman alanı osiloskobu ve ayrık Fourier dönüşümü (DFT) frekans spektrumu çift HTML5 Canvas üzerinde gerçek zamanlı olarak çizilir.',
      edgeCases: [
        'Aşırı genlik veya frekans değerleri sürgü sınırlarıyla dengelenir ve tepe kırpması izlenir.',
        'Duraklatma/oynatma ve hazır dalga biçimleri (kare, testere, vuruş) güvenli durum geçişi kullanır.',
        'Döngü derinlikleri düşük tutulur ve harici kütüphane kullanılmaz.',
      ],
      verificationChecklist: [
        'Harmonik sürgüler hem dalga formunu hem DFT spektrumunu anlık değiştirmeli.',
        'RMS, tepe genlik ve baskın frekans göstergeleri tutarlı hesaplanmalı.',
        'A1–A7 statik analizinden sıfır bulguyla geçmeli.',
      ],
    },
    'physics-3d-sim': {
      architecture:
        '3B parçacık durumu vektörel konum/hız dizilerinde yönetilir; perspektif izdüşümü, kamera döndürme/yakınlaştırma ve çarpışma çözümü yardımcı fonksiyonlara bölünerek HTML5 Canvas üzerinde requestAnimationFrame ile akıtılır.',
      edgeCases: [
        'Sıfır mesafeli çarpışmada bölme hatasını önlemek için minimum mesafe eşiği korunur.',
        'Kare süresi (dt) üst sınırı ile sekme değişiminde fizik patlaması engellenir.',
        'Sürükle/tekerlek olayları sınırlı kamera açı aralığı kullanır.',
      ],
      verificationChecklist: [
        'Yerçekimi, esneklik ve yörünge modları sahneyi canlı etkilemeli.',
        'Çarpışma çözümü ve enerji dengesi kararlı çalışmalı.',
        'A1–A7 statik analizinden sıfır bulguyla geçmeli.',
      ],
    },
    'universal-web-tool': {
      architecture:
        'Kullanıcı isteğindeki parametreler ve alanlar etkileşimli giriş denetimlerine dönüştürülür; hesaplama/modelleme motoru ile SVG grafik çıktısı tek yönlü durum akışıyla ayrıştırılır.',
      edgeCases: [
        'Sayısal girişler parse/sınır kontrolünden geçirilir ve geçersiz girdide güvenli mesaj verilir.',
        'DOM güncellemeleri yalnızca güvenli textContent ve SVG/DOM API çağrılarıyla yapılır.',
        'Mobil ve masaüstü ekranlarda okunabilir esnek grid düzeni kullanılır.',
      ],
      verificationChecklist: [
        'Parametre değişimleri sonuç kartlarını ve SVG grafiği anlık güncellemeli.',
        'Sıfırlama/dışa aktarma kontrolleri çalışmalı.',
        'A1–A7 statik analizinden sıfır bulguyla geçmeli.',
      ],
    },
  };

  if (byArchetype[intent.archetype]) {
    return byArchetype[intent.archetype];
  }

  if (intent.language === 'SQL') {
    return {
      architecture:
        'İlişkisel şema PRIMARY KEY, FOREIGN KEY, NOT NULL ve CHECK kısıtlarıyla normalize edilir; sık sorgulanan sütunlara indeksler, örnek INSERT satırları ve parametreli sorgular eklenir.',
      edgeCases: [
        'String birleştirme yerine parametreli sorgu yer tutucuları ($1, $2) kullanılır.',
        'GROUP BY kurallarına tam uyum ve sıfıra bölme koruması sağlanır.',
        'Negatif tutar/miktar gibi mantıksız kayıtlar CHECK kısıtıyla engellenir.',
      ],
      verificationChecklist: [
        'DDL ifadeleri eksiksiz ve sözdizimi hatasız olmalı.',
        'Yabancı anahtar ilişkileri ve indeksler doğru tanımlanmalı.',
        'A1–A7 SQL denetiminden temiz geçmeli.',
      ],
    };
  }

  if (intent.language !== 'HTML') {
    const entityNote = intent.entities.length > 0 ? ` (${intent.entities.join(', ')})` : '';
    return {
      architecture: `${intent.language} modülü "${intent.archetype}" mimarisinde saf ve test edilebilir fonksiyonlara bölünür${entityNote}; dosya sonunda izole sandbox çalıştırmasında anlık çıktı üreten örnek çağrılar yer alır.`,
      edgeCases: [
        'Boş/geçersiz girdiler erken çıkış (guard clause) ve açık hata mesajlarıyla korunur.',
        'eval/exec/os.system/md5/sha1 ve boş catch blokları kesinlikle kullanılmaz.',
        'Derin iç içe döngüler yerine Map/Set veya yardımcı fonksiyonlar tercih edilir.',
      ],
      verificationChecklist: [
        `${intent.language} sözdizimi ve tip kontrolünden hatasız geçmeli.`,
        'İzole sandbox çalıştırmasında beklenen örnek çıktıyı üretmeli.',
        'A1–A7 güvenlik/kalite denetiminden sıfır kritik bulguyla geçmeli.',
      ],
    };
  }

  const featureSummary =
    intent.features.size > 0
      ? ` Etkin özellikler: ${[...intent.features].slice(0, 6).join(', ')}.`
      : '';
  return {
    architecture: `Tek dosyalık çevrimdışı HTML5/CSS/JS uygulaması "${intent.archetype}" düzeninde kurulur; durum yönetimi, doğrulama mantığı ve DOM çizimi ayrı fonksiyonlarda tutulur.${featureSummary}`,
    edgeCases: [
      'XSS riskini önlemek için innerHTML/outerHTML/document.write kullanılmaz.',
      'Boş kayıt, geçersiz sayı ve hatalı formatlar kullanıcı dostu uyarılarla yakalanır.',
      'localStorage erişimi try/catch ile korunur; harici CDN veya ağ çağrısı yapılmaz.',
    ],
    verificationChecklist: [
      'Tüm düğmeler, filtreler ve giriş kontrolleri canlı önizlemede çalışmalı.',
      'Masaüstü ve dar ekran düzeninde taşma olmamalı.',
      'A1–A7 doğrulama hattından sıfır kritik bulguyla geçmeli.',
    ],
  };
}

