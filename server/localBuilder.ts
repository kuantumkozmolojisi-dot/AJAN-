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
  buildBudgetAppHtml,
  buildCalculatorAppHtml,
  buildCustomCrudAppHtml,
  buildNotesAppHtml,
  buildTimerAppHtml,
  buildTodoAppHtml,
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
}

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
  return /\b(buna|mevcut|üzerine|ekle|ekleyelim|değiştir|degistir|güncelle|guncelle|yapalım|çevir|cevir|kaldır|kaldir|daha|olsun)\b/.test(q) &&
    !/^(yeni|sıfırdan|sifirdan|baştan|bastan)\b/.test(q.trim());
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
    'custom-crud-app': 'Kayıt ve Takip Paneli',
    'cart-pricing': 'Sepet ve Fiyat Hesaplayıcı',
    'validator': 'Girdi Doğrulama Modülü',
    'stats-utils': 'İstatistik ve Veri Analizi',
    'text-utils': 'Metin İşleme Araçları',
    'async-utils': 'Asenkron Yardımcı Modül',
    'express-api': 'REST API Sunucu Modülü',
    'crud-manager': 'Kayıt Yönetimi Sınıfı',
    'sql-schema': 'Veritabanı Şema ve Sorguları',
  };

  // Kullanıcının özel konu adını yakala (ör. "kitap takip uygulaması", "müşteri kayıt paneli")
  const topicMatch = prompt.match(/([a-zA-ZçğıöşüÇĞİÖŞÜ0-9\s]{3,36}?)\s+(?:uygulamas[ıi]|paneli|ekran[ıi]|sayfas[ıi]|formu|listesi|sistemi|takip[çc]isi|y[öo]neticisi)/i);
  if (topicMatch) {
    const raw = topicMatch[1]
      .replace(/^(?:bana|bir|tane|yeni|modern|koyu|açık|temalı|temali|basit|gelişmiş|gelismis|süper|super|güzel|guzel|hızlı|hizli)\s+/gi, '')
      .trim();
    if (raw.length >= 3 && !/^(bunu|şunu|sunu|kendi)$/i.test(raw)) {
      return `${capitalizeTr(raw)} Paneli`;
    }
  }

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
  if (/ara|arama|search|filtre|bul/i.test(q)) features.add('search');
  if (/sil|silme|delete|kaldır|kaldir/i.test(q)) features.add('delete');
  if (/düzenle|duzenle|güncelle|guncelle|edit/i.test(q)) features.add('edit');
  if (/csv|excel|dışa aktar|disa aktar|indir|export/i.test(q)) features.add('exportCsv');
  if (/kaydet|sakla|kalıcı|kalici|localstorage|hafıza|hafiza/i.test(q)) features.add('storage');
  if (/doğrula|dogrula|kontrol|validasyon|validation|şifre|sifre|e-posta|email/i.test(q)) features.add('validation');
  if (/istatistik|özet|ozet|ortalama|toplam|grafik|stats/i.test(q)) features.add('stats');
  if (/hız|hiz|rate|limit|retry|tekrar dene|timeout|cache|debounce/i.test(q)) features.add('resilience');
  if (/sırala|sirala|sort/i.test(q)) features.add('sort');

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

  // Dil tespiti
  let language: BuiltLanguage;
  if (targetLanguage !== 'auto') {
    language = targetLanguage;
  } else if (isModification && existingLanguage && ['HTML', 'JavaScript', 'TypeScript', 'Python', 'SQL'].includes(existingLanguage)) {
    language = existingLanguage as BuiltLanguage;
  } else if (/\bsql\b|postgres|mysql|sqlite|veritabanı|veritabani|tablo oluştur|tablo olustur|join\b|select\b/i.test(q)) {
    language = 'SQL';
  } else if (/\bpython\b|\.py\b|pandas|flask|fastapi|def\s+/i.test(q)) {
    language = 'Python';
  } else if (/\btypescript\b|\bts\b|interface\b|tip güvenli|tip guvenli/i.test(q)) {
    language = 'TypeScript';
  } else if (
    /\bhtml\b|\bweb\b|arayüz|arayuz|ekran|sayfa|uygulama|panel|buton|form|hesap makinesi|pomodoro|zamanlayıcı|zamanlayici|kronometre|bütçe|butce|gelir|gider|not defteri|yapılacak|yapilacak|todo|görev|gorev/i.test(q) &&
    !/\b(api|express|endpoint|sunucu|backend|sınıf|sinif|algoritma|fonksiyon)\b/i.test(q)
  ) {
    language = 'HTML';
  } else {
    language = 'JavaScript';
  }

  // Arketip seçimi
  let archetype = 'custom-crud-app';
  if (language === 'SQL') {
    archetype = 'sql-schema';
  } else if (language === 'HTML') {
    if (/todo|görev|gorev|yapılacak|yapilacak/i.test(q)) archetype = 'todo-app';
    else if (/bütçe|butce|gelir|gider|harcama|masraf/i.test(q)) archetype = 'budget-tracker';
    else if (/pomodoro|zamanlayıcı|zamanlayici|kronometre|sayaç|sayac|geri sayım/i.test(q)) archetype = 'timer-app';
    else if (/hesap makinesi|calculator/i.test(q)) archetype = 'calculator-app';
    else if (/not defteri|notlar|not uygulama/i.test(q)) archetype = 'notes-app';
    else archetype = 'custom-crud-app';
  } else {
    if (/sepet|kdv|fiyat|indirim|kargo|fatura|faiz/i.test(q)) archetype = 'cart-pricing';
    else if (/doğrula|dogrula|validat|e-posta|email|şifre|sifre|parola|tc\s*kimlik|iban|telefon/i.test(q)) archetype = 'validator';
    else if (/istatistik|ortalama|medyan|standart sapma|grupla|özet|ozet/i.test(q)) archetype = 'stats-utils';
    else if (/metin|kelime|slug|palindrom|ters|maskele|string/i.test(q)) archetype = 'text-utils';
    else if (/retry|timeout|debounce|throttle|rate.?limit|cache|lru|asenkron|async/i.test(q)) archetype = 'async-utils';
    else if (/express|rest\s*api|endpoint|sunucu|route|backend/i.test(q) && language !== 'Python') archetype = 'express-api';
    else archetype = 'crud-manager';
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

  return { code, changes };
}

export function buildCodeLocally(params: {
  prompt: string;
  targetLanguage?: BuilderTargetLanguage;
  existingCode?: string;
  existingLanguage?: string;
}): {
  code: string;
  language: BuiltLanguage;
  filename: string;
  plan: BuildPlan;
  usageHint: string;
  limitations: string[];
} {
  const intent = parsePromptIntent(
    params.prompt,
    params.targetLanguage ?? 'auto',
    params.existingCode,
    params.existingLanguage
  );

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
      };
    }

    // HTML üzerinde ek özellik (arama, CSV) istendiyse yeniden inşa edip yeni özelliği dahil et!
    if (intent.language === 'HTML' && (intent.features.has('search') || intent.features.has('exportCsv'))) {
      intent.darkTheme = intent.darkTheme || /data-theme="dark"/.test(params.existingCode);
      const titleFromPrev = params.existingCode.match(/<h1>([^<]+)<\/h1>/)?.[1];
      if (titleFromPrev) intent.title = titleFromPrev;
      if (/todoList/.test(params.existingCode)) intent.archetype = 'todo-app';
      else if (/budgetForm/.test(params.existingCode)) intent.archetype = 'budget-tracker';
      else if (/noteForm/.test(params.existingCode)) intent.archetype = 'notes-app';
      else if (/crudForm/.test(params.existingCode)) intent.archetype = 'custom-crud-app';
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
        usageHint = `Tarif ettiğiniz alanlarla (${(intent.entities.length ? intent.entities : ['Ad', 'Kategori', 'Not']).join(', ')}) özel kayıt paneli oluşturuldu.`;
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

  const steps = [
    `Hedef dil belirlendi: ${intent.language}`,
    `Mimari şablon seçildi: ${intent.archetype}`,
    intent.entities.length > 0
      ? `Sözlü komuttan ${intent.entities.length} alan çıkarıldı: ${intent.entities.join(', ')}`
      : 'Uygun varsayılan veri modeli tanımlandı.',
    intent.extractedNumbers.length > 0
      ? `Sayısal kurallar koda işlendi: ${intent.extractedNumbers.join(' · ')}`
      : 'Güvenli varsayılan sınır değerleri uygulandı.',
    intent.features.size > 0
      ? `Özellikler eklendi: ${[...intent.features].join(', ')}`
      : 'Temel CRUD / işlem akışı kuruldu.',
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
      summary: `${intent.title} (${intent.language}) harici API kullanmadan yerel inşa motoruyla oluşturuldu.`,
    },
    usageHint,
    limitations: [
      'Yerel İnşa Motoru (sıfır API): deterministik Türkçe doğal dil çözümleme ve güvenli şablon birleştirme kullanır; tamamen özgün/çok dosyalı büyük mimariler için isteğe bağlı Hibrit (Gemini) modu seçilebilir.',
    ],
  };
}
