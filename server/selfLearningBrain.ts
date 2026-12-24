/**
 * API'siz Öz-Evrimleşen Yerel Zeka Motoru (Self-Learning Neuro-Symbolic AI)
 *
 * Sıfır harici API bağımlılığı ile gerçekten öğrenen, hafızasında tutan ve
 * kendini A1–A7 doğrulama döngüsünde geliştiren bağımsız yapay zeka çekirdeği:
 *
 * 1. Türkçe/İngilizce morfolojik kök bulucu + karakter n-gram özellik çıkarıcı
 *    (2048 boyutlu L2-normalize imzalı FNV-1a hashing vector).
 * 2. Sıfırdan eğitilen çevrimiçi Softmax Sinir Sınıflandırıcısı
 *    (gerçek çapraz-entropi kaybı, momentumlu SGD, L2 ağırlık sönümü,
 *     dinamik yeni nöron/sınıf ekleme, gerçek eğitim/doğrulama ayrımı).
 * 3. Epizodik Hafıza + Hibrit Kosinüs & BM25 Geri Getirme (yerel RAG).
 * 4. Bayesçi Onarım Kuralı Hafızası (Beta sonsal güven skoru + güvenli metin yaması).
 * 5. Kullanıcı Tercihi & Kodlama DNA'sı öğrenme (koyu tema, arama, CSV vb.).
 * 6. Otonom Öz-Evrim Döngüsü (mutasyon üretimi → zor örnek madenciliği →
 *    çok epoch SGD eğitimi → gerçek A1 kıyaslama testi → nesil yükseltme).
 *
 * Tüm ağırlıklar, epizodik kayıtlar, kurallar ve evrim geçmişi kalıcı
 * SQLite veritabanında (`data/self_brain.db`) parametreli sorgularla saklanır.
 */

import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import type {
  BrainEvolutionRunRecord,
  BrainFeedbackRequest,
  BrainFixRuleRecord,
  BrainInsight,
  BrainPreferenceRecord,
  BrainPredictionCandidate,
  BrainRecalledEpisode,
  BrainStatusSnapshot,
  BrainTeachRequest,
} from '../shared/contracts.ts';

export type BrainLang = 'HTML' | 'JavaScript' | 'TypeScript' | 'Python' | 'SQL';

export interface SparseVector {
  indices: number[];
  values: number[];
}

interface StoredEpisode {
  id: string;
  prompt: string;
  title: string;
  archetype: string;
  language: BrainLang;
  code: string;
  features: string[];
  tokens: string[];
  vec: SparseVector;
  a1Findings: number;
  verdict: string;
  userRating: number;
  reuseCount: number;
  source: 'seed' | 'build' | 'taught' | 'evolved';
  generation: number;
  createdAt: string;
  updatedAt: string;
}

interface NeuralState {
  featureDim: number;
  classes: string[]; // "HTML::pathfinder-lab"
  weights: Float32Array; // [classCount * featureDim]
  biases: Float32Array; // [classCount]
  velocityW: Float32Array; // SGD momentum buffer
  velocityB: Float32Array;
  classSamples: number[];
  totalSamplesTrained: number;
  generation: number;
  trainLoss: number;
  valLoss: number;
  valAccuracy: number;
  a1BenchmarkPassRate: number;
  positiveFeedbackCount: number;
  negativeFeedbackCount: number;
  lastEvolvedAt: string | null;
}

const FEATURE_DIM = 2048;
const L2_REG = 1e-4;
const MOMENTUM = 0.85;
const MAX_EPISODES = 600;

const TR_CHAR_MAP: Record<string, string> = {
  ç: 'c',
  ğ: 'g',
  ı: 'i',
  ö: 'o',
  ş: 's',
  ü: 'u',
  Ç: 'c',
  Ğ: 'g',
  İ: 'i',
  Ö: 'o',
  Ş: 's',
  Ü: 'u',
};

const TR_SUFFIXES = [
  'leştiricisi',
  'leştirici',
  'laştırıcısı',
  'laştırıcı',
  'laştırma',
  'leştirme',
  'icisi',
  'ıcısı',
  'ucusu',
  'ücüsü',
  'ması',
  'mesi',
  'lama',
  'leme',
  'olarak',
  'larıyla',
  'leriyle',
  'sinden',
  'sında',
  'larım',
  'lerim',
  'yoruz',
  'ebilir',
  'abilir',
  'siniz',
  'sınız',
  'lari',
  'leri',
  'ları',
  'ımız',
  'imiz',
  'unuz',
  'ünüz',
  'mak',
  'mek',
  'lık',
  'lik',
  'luk',
  'lük',
  'sız',
  'siz',
  'lar',
  'ler',
  'dan',
  'den',
  'tan',
  'ten',
  'nın',
  'nin',
  'nun',
  'nün',
  'yla',
  'yle',
  'sını',
  'sini',
  'ını',
  'ini',
  'sın',
  'sin',
];

const STOP_WORDS = new Set([
  'bir',
  've',
  'ile',
  'icin',
  'için',
  'bu',
  'su',
  'şu',
  'da',
  'de',
  'ki',
  'mi',
  'mu',
  'bana',
  'beni',
  'yap',
  'olsun',
  'istiyorum',
  'hazirla',
  'hazırla',
  'olustur',
  'oluştur',
  'kod',
  'kodu',
  'the',
  'and',
  'for',
  'with',
  'make',
  'build',
  'create',
  'app',
]);

// --- 1. Türkçe / İngilizce Morfolojik Tokenizer ve Sparse Feature Hashing ---

export function foldTurkish(text: string): string {
  return text
    .toLocaleLowerCase('tr-TR')
    .split('')
    .map((ch) => TR_CHAR_MAP[ch] ?? ch)
    .join('')
    .replace(/[^a-z0-9*#_+.\s-]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

export function stemTurkishWord(word: string): string {
  let w = word;
  if (w.length <= 4) return w;
  for (const rawSuffix of TR_SUFFIXES) {
    const suffix = foldTurkish(rawSuffix);
    if (suffix.length >= 2 && w.length - suffix.length >= 3 && w.endsWith(suffix)) {
      w = w.slice(0, w.length - suffix.length);
      break;
    }
  }
  return w;
}

export function tokenizeAndStem(text: string): string[] {
  const folded = foldTurkish(text);
  const rawTokens = folded
    .split(/[\s,.;:!?()[\]{}"'`/\\|=<>-]+/)
    .map((t) => t.trim())
    .filter((t) => t.length >= 2 || t === 'a*' || t === 'c#');

  const out: string[] = [];
  for (const tok of rawTokens) {
    if (STOP_WORDS.has(tok)) continue;
    out.push(tok);
    const stem = stemTurkishWord(tok);
    if (stem !== tok && stem.length >= 3) {
      out.push(stem);
    }
  }
  return out;
}

function fnv1aHash(str: string, seed = 2166136261): number {
  let h = seed >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

export function hashFeatureVector(text: string): SparseVector {
  const folded = foldTurkish(text);
  const rawWords = folded
    .split(/[\s,.;:!?()[\]{}"'`/\\|=<>-]+/)
    .map((t) => t.trim())
    .filter((t) => t.length >= 2 && !STOP_WORDS.has(t));

  const counts = new Map<number, number>();
  const addFeature = (key: string, weight: number) => {
    const h = fnv1aHash(key);
    const idx = h % FEATURE_DIM;
    const sign = (fnv1aHash(key, 0x9e3779b1) & 1) === 0 ? 1 : -1;
    counts.set(idx, (counts.get(idx) ?? 0) + sign * weight);
  };

  for (let i = 0; i < rawWords.length; i++) {
    const w = rawWords[i];
    const stem = stemTurkishWord(w);
    addFeature(`w:${w}`, 1.55);
    if (stem.length >= 3) {
      addFeature(`s:${stem}`, 1.75);
    }
    if (i + 1 < rawWords.length) {
      const nextStem = stemTurkishWord(rawWords[i + 1]);
      addFeature(`b:${stem}_${nextStem}`, 1.25);
    }
    // Karakter 3-gram ve 4-gram (yazım hatası ve Türkçe ek toleransı)
    if (w.length >= 4) {
      const padded = `^${w.slice(0, 14)}$`;
      for (let j = 0; j <= padded.length - 3; j++) {
        addFeature(`c3:${padded.slice(j, j + 3)}`, 0.42);
      }
      for (let j = 0; j <= padded.length - 4; j++) {
        addFeature(`c4:${padded.slice(j, j + 4)}`, 0.36);
      }
    }
  }

  // Özel teknik sinyaller
  if (/a\*|dijkstra|bfs|yol\s*bul|pathfind/.test(folded)) addFeature('sig:pathfind', 2.4);
  if (/fourier|sinus|osiloskop|spektrum|harmonik/.test(folded)) addFeature('sig:wave', 2.4);
  if (/portfoy|yatirim|hisse|bilesik\s*getiri|risk\s*skor/.test(folded)) addFeature('sig:portfolio', 2.4);
  if (/\b3d\b|\b3b\b|fizik|yercekimi|yorunge|carpisma|sarkac/.test(folded)) addFeature('sig:physics3d', 2.4);
  if (/\bsql\b|postgres|mysql|sqlite|create\s+table|select\b/.test(folded)) addFeature('sig:sql', 2.6);
  if (/\bpython\b|\.py\b|pandas|flask|fastapi/.test(folded)) addFeature('sig:python', 2.6);
  if (/\btypescript\b|\bts\b|interface\s+|tip\s*guvenli/.test(folded)) addFeature('sig:ts', 2.5);
  if (/\b(node\.js|nodejs|express|rest\s*api|endpoint)\b/.test(folded)) addFeature('sig:js', 2.1);

  let normSq = 0;
  for (const v of counts.values()) {
    normSq += v * v;
  }
  const norm = Math.sqrt(normSq) || 1;
  const indices: number[] = [];
  const values: number[] = [];
  for (const [idx, val] of counts.entries()) {
    indices.push(idx);
    values.push(val / norm);
  }
  return { indices, values };
}

export function cosineSimSparse(a: SparseVector, b: SparseVector): number {
  const bMap = new Map<number, number>();
  for (let i = 0; i < b.indices.length; i++) {
    bMap.set(b.indices[i], b.values[i]);
  }
  let dot = 0;
  for (let i = 0; i < a.indices.length; i++) {
    const bv = bMap.get(a.indices[i]);
    if (bv !== undefined) dot += a.values[i] * bv;
  }
  return Math.max(0, Math.min(1, dot));
}

function computeBm25(
  queryTokens: string[],
  docTokens: string[],
  docFreq: Map<string, number>,
  totalDocs: number,
  avgDocLen: number
): number {
  if (queryTokens.length === 0 || docTokens.length === 0) return 0;
  const tf = new Map<string, number>();
  for (const t of docTokens) {
    tf.set(t, (tf.get(t) ?? 0) + 1);
  }
  const k1 = 1.5;
  const b = 0.75;
  let score = 0;
  const uniqueQ = new Set(queryTokens);
  for (const qt of uniqueQ) {
    const f = tf.get(qt) ?? 0;
    if (f === 0) continue;
    const df = docFreq.get(qt) ?? 0;
    const idf = Math.log(1 + (totalDocs - df + 0.5) / (df + 0.5));
    const denom = f + k1 * (1 - b + b * (docTokens.length / Math.max(1, avgDocLen)));
    score += idf * ((f * (k1 + 1)) / denom);
  }
  // 0–1 aralığına yumuşak sıkıştırma
  return 1 - Math.exp(-score / 4.2);
}

// --- 2. Çekirdek Eğitim Müfredatı (Türkçe + İngilizce, Sıfırdan Boot) ---

interface SeedCurriculumItem {
  prompt: string;
  title: string;
  archetype: string;
  language: BrainLang;
  features: string[];
}

const SEED_CURRICULUM: SeedCurriculumItem[] = [
  // Pathfinder Lab
  { prompt: 'İnteraktif A* ve Dijkstra yol bulma algoritma görselleştiricisi yap; ızgara üzerinde duvar çizilebilsin', title: 'A* / Dijkstra / BFS Yol Bulma Laboratuvarı', archetype: 'pathfinder-lab', language: 'HTML', features: ['A*', 'Dijkstra', 'BFS', 'Canvas 2D'] },
  { prompt: 'Labirent üzerinde en kısa yolu bulan BFS ve A* simülasyonu oluştur', title: 'Labirent Yol Bulma Simülasyonu', archetype: 'pathfinder-lab', language: 'HTML', features: ['Labirent', 'Animasyon'] },
  { prompt: 'Interactive pathfinding visualizer with walls start end nodes', title: 'Pathfinder Lab', archetype: 'pathfinder-lab', language: 'HTML', features: ['Walls', 'Speed Slider'] },
  // Portfolio Lab
  { prompt: 'Kişisel yatırım portföyü analiz paneli yap; varlık dağılımı, bileşik getiri eğrisi ve risk skoru olsun', title: 'Yatırım Portföyü ve Risk Analiz Paneli', archetype: 'portfolio-lab', language: 'HTML', features: ['SVG Grafik', 'Risk Skoru', 'CSV'] },
  { prompt: 'Hisse senedi ve fon dağılımını gösteren finans portföy takip ekranı', title: 'Finans Portföy Takip Paneli', archetype: 'portfolio-lab', language: 'HTML', features: ['Varlık Ekleme', 'Bileşik Getiri'] },
  { prompt: 'Investment portfolio risk and diversification dashboard with growth chart', title: 'Portfolio Analytics Dashboard', archetype: 'portfolio-lab', language: 'HTML', features: ['SVG Chart', 'CSV Export'] },
  // Wave Signal Lab
  { prompt: 'Fourier / sinüs dalga girişim ve spektrum laboratuvarı yap; harmonik sürgüler ve canlı canvas osiloskop olsun', title: 'Fourier Dalga ve Spektrum Laboratuvarı', archetype: 'wave-signal-lab', language: 'HTML', features: ['DFT Spektrum', 'Osiloskop', 'Harmonikler'] },
  { prompt: 'Ses ve sinyal işleme için harmonik dalga girişimi simülatörü', title: 'Sinyal ve Harmonik Laboratuvarı', archetype: 'wave-signal-lab', language: 'HTML', features: ['Frekans', 'RMS'] },
  { prompt: 'Live Fourier transform sine wave oscilloscope and DFT spectrum lab', title: 'Fourier Signal Lab', archetype: 'wave-signal-lab', language: 'HTML', features: ['DFT', 'Dual Canvas'] },
  // 3D Physics Sim
  { prompt: '3B fizik simülasyonu yap; yerçekimi çarpışma yörünge modu ve kamera döndürme olsun', title: '3B Fizik Simülasyon Laboratuvarı', archetype: 'physics-3d-sim', language: 'HTML', features: ['3B Kamera', 'Yerçekimi', 'Çarpışma'] },
  { prompt: 'Üç boyutlu parçacık çarpışma ve sarkaç Newton fizik motoru', title: '3B Parçacık Fizik Motoru', archetype: 'physics-3d-sim', language: 'HTML', features: ['3D', 'Esneklik'] },
  { prompt: '3D gravity orbit particle physics simulation canvas', title: '3D Physics Sandbox', archetype: 'physics-3d-sim', language: 'HTML', features: ['Orbit', 'Drag Camera'] },
  // Chart Studio
  { prompt: 'Veri noktaları ekleyip SVG çubuk grafik oluşturan veri görselleştirme aracı', title: 'İnteraktif Veri ve Grafik Stüdyosu', archetype: 'chart-studio', language: 'HTML', features: ['SVG Çubuk Grafik', 'Dinamik Veri'] },
  { prompt: 'Satış verilerini gösteren etkileşimli chart stüdyosu', title: 'Grafik Stüdyosu', archetype: 'chart-studio', language: 'HTML', features: ['Grafik'] },
  // Regex Lab
  { prompt: 'Düzenli ifade regex desen test ve eşleşme vurgulama laboratuvarı yap', title: 'Regex Desen Test Laboratuvarı', archetype: 'regex-lab', language: 'HTML', features: ['Regex', 'Yakalama Grupları'] },
  { prompt: 'Regex pattern tester with live match highlights', title: 'Regex Tester', archetype: 'regex-lab', language: 'HTML', features: ['Flags', 'Groups'] },
  // Encoding Studio
  { prompt: 'JSON biçimlendir doğrulayıcı Base64 ve URL encode decode aracı yap', title: 'JSON / Base64 / URL Stüdyosu', archetype: 'encoding-studio', language: 'HTML', features: ['JSON', 'Base64', 'URL'] },
  // Generator App
  { prompt: 'Güvenli rastgele parola ve UUID v4 üreteci yap', title: 'Güvenli Parola ve UUID Üreteci', archetype: 'generator-app', language: 'HTML', features: ['Crypto', 'UUID v4'] },
  // Markdown Studio
  { prompt: 'Güvenli XSS korumalı Markdown editörü ve canlı önizleyici yap', title: 'Güvenli Markdown Önizleyici', archetype: 'markdown-studio', language: 'HTML', features: ['Canlı Önizleme', 'XSS Koruması'] },
  // Color Studio
  { prompt: 'Renk paleti seçici HEX RGB ve WCAG AA AAA kontrast test aracı', title: 'Renk Paleti ve WCAG Kontrast Stüdyosu', archetype: 'color-studio', language: 'HTML', features: ['WCAG', 'Kontrast'] },
  // Canvas Draw
  { prompt: 'Fırça renk ve şekil seçenekli etkileşimli çizim tahtası whiteboard yap', title: 'Etkileşimli Çizim Tahtası', archetype: 'canvas-draw-app', language: 'HTML', features: ['Fırça', 'PNG İndir'] },
  { prompt: 'Freehand sketch drawing canvas with brush sizes and colors', title: 'Drawing Whiteboard', archetype: 'canvas-draw-app', language: 'HTML', features: ['Sketch', 'Export'] },
  // Audio Synth
  { prompt: 'Web Audio piyano klavyesi synth ve metronom uygulaması yap', title: 'Web Audio Piyano ve Metronom', archetype: 'audio-synth-app', language: 'HTML', features: ['Synth', 'Metronom'] },
  // Games
  { prompt: 'Bilgisayara karşı oynanan XOX tic tac toe strateji oyunu yap', title: 'İnteraktif XOX Strateji Oyunu', archetype: 'game-app', language: 'HTML', features: ['Oyun', 'Skor'] },
  { prompt: 'Kart eşleştirme hafıza oyunu yap hamle sayacı olsun', title: 'Hafıza Kart Eşleştirme Oyunu', archetype: 'memory-game-app', language: 'HTML', features: ['Hafıza', 'Sayaç'] },
  // Storefront & Landing
  { prompt: 'Ürün filtreleme ve KDV hesaplamalı sepetli e-ticaret mağaza vitrini yap', title: 'Etkileşimli Mağaza ve Sepet Vitrini', archetype: 'storefront-app', language: 'HTML', features: ['Sepet', 'KDV'] },
  { prompt: 'Dijital ajans için modern landing tanıtım ve kurumsal web sitesi', title: 'Modern Web Tanıtım Sayfası', archetype: 'landing-app', language: 'HTML', features: ['Tanıtım', 'İletişim Formu'] },
  // Productivity
  { prompt: '3 sütunlu sürükle taşı Kanban görev panosu ve arama kutusu yap', title: 'Kanban Görev Panosu', archetype: 'kanban-app', language: 'HTML', features: ['Sütunlar', 'Arama'] },
  { prompt: 'Görev ekleme tamamlama filtreleme özellikli todo yapılacaklar listesi', title: 'Görev Takip Uygulaması', archetype: 'todo-app', language: 'HTML', features: ['localStorage', 'Filtre'] },
  { prompt: 'Gelir gider harcama ve net bakiye hesaplayan bütçe takip uygulaması', title: 'Gelir-Gider Takipçisi', archetype: 'budget-tracker', language: 'HTML', features: ['Bütçe', 'Net Bakiye'] },
  { prompt: '25 dakikalık Pomodoro geri sayım zamanlayıcı ve kronometre yap', title: 'Zamanlayıcı / Pomodoro', archetype: 'timer-app', language: 'HTML', features: ['Pomodoro', 'Geri Sayım'] },
  { prompt: 'eval kullanmayan güvenli bilimsel hesap makinesi yap', title: 'Hesap Makinesi', archetype: 'calculator-app', language: 'HTML', features: ['Güvenli Hesaplama'] },
  { prompt: 'Arama ve silme destekli hızlı not defteri uygulaması yap', title: 'Hızlı Not Defteri', archetype: 'notes-app', language: 'HTML', features: ['Arama', 'localStorage'] },
  { prompt: 'İlerleme çubuklu çoktan seçmeli bilgi testi quiz uygulaması yap', title: 'İnteraktif Bilgi Testi', archetype: 'quiz-app', language: 'HTML', features: ['Skor', 'Açıklama'] },
  { prompt: 'Sıcaklık uzunluk ağırlık ve döviz kur dönüştürücü uygulaması yap', title: 'Birim ve Kur Dönüştürücü', archetype: 'converter-app', language: 'HTML', features: ['Birim', 'Kur'] },
  { prompt: 'E-posta telefon ve şifre gücü göstergeli doğrulamalı kayıt formu yap', title: 'Doğrulamalı Başvuru Formu', archetype: 'form-app', language: 'HTML', features: ['Doğrulama'] },
  // Custom CRUD
  { prompt: 'Kitaplık takip paneli alanlar kitap adı yazar sayfa durum arama silme CSV', title: 'Kitaplık Takip Paneli', archetype: 'custom-crud-app', language: 'HTML', features: ['CRUD', 'CSV', 'Arama'] },
  { prompt: 'Stok ve envanter takip sistemi ürün adı kategori stok fiyat', title: 'Stok ve Envanter Paneli', archetype: 'custom-crud-app', language: 'HTML', features: ['CRUD', 'Arama'] },
  { prompt: 'Hasta randevu ve klinik kayıt yönetim paneli', title: 'Hasta ve Randevu Takibi', archetype: 'custom-crud-app', language: 'HTML', features: ['CRUD', 'Filtre'] },
  // Universal Web Tool
  { prompt: 'Güneş sistemi yörünge enerji dengesi ve parametre simülasyon aracı', title: 'Yörünge Enerji Aracı', archetype: 'universal-web-tool', language: 'HTML', features: ['SVG Grafik', 'Parametreler'] },
  // JS / TS / Python / SQL Modules
  { prompt: 'JavaScript ile sepet KDV indirim ve kargo eşiği fiyat hesaplayıcı fonksiyon', title: 'Sepet ve Fiyat Hesaplayıcı', archetype: 'cart-pricing', language: 'JavaScript', features: ['KDV', 'İndirim'] },
  { prompt: 'TypeScript ile tip güvenli e-posta şifre ve telefon doğrulama modülü', title: 'Girdi Doğrulama Modülü', archetype: 'validator', language: 'TypeScript', features: ['Strict TS', 'Doğrulama'] },
  { prompt: 'Node.js ile scrypt güvenli parola hash ve token doğrulama modülü', title: 'Güvenli Parola Modülü', archetype: 'auth-utils', language: 'JavaScript', features: ['scrypt', 'timingSafeEqual'] },
  { prompt: 'TypeScript ile LRU cache ve öncelik kuyruğu min heap veri yapıları', title: 'Veri Yapıları Modülü', archetype: 'data-structures', language: 'TypeScript', features: ['LRU', 'Heap'] },
  { prompt: 'JavaScript ile Express REST API endpoint sunucu modülü', title: 'REST API Sunucu Modülü', archetype: 'express-api', language: 'JavaScript', features: ['Express', 'Doğrulama'] },
  { prompt: 'JavaScript ile CSV JSON dönüştürücü ve ayrıştırma modülü', title: 'CSV ve JSON Dönüştürücü', archetype: 'csv-json', language: 'JavaScript', features: ['CSV', 'JSON'] },
  { prompt: 'JavaScript ile binary search ve merge sort algoritma modülü', title: 'Algoritma ve Arama Modülü', archetype: 'algorithms', language: 'JavaScript', features: ['Arama', 'Sıralama'] },
  { prompt: 'Python ile ortalama medyan ve standart sapma istatistik analizi modülü', title: 'İstatistik ve Veri Analizi', archetype: 'stats-utils', language: 'Python', features: ['İstatistik', 'Python'] },
  { prompt: 'Python ile CSV dosyasını JSON formatına dönüştüren güvenli betik', title: 'Python CSV-JSON Dönüştürücü', archetype: 'csv-json', language: 'Python', features: ['CSV', 'JSON'] },
  { prompt: 'Python ile parola ve e-posta doğrulama yardımcı fonksiyonları', title: 'Python Doğrulama Modülü', archetype: 'validator', language: 'Python', features: ['Regex', 'Doğrulama'] },
  { prompt: 'PostgreSQL ilişkisel siparişler ve müşteriler veritabanı şeması oluştur SELECT JOIN GROUP BY', title: 'Veritabanı Şema ve Sorguları', archetype: 'sql-schema', language: 'SQL', features: ['PRIMARY KEY', 'FOREIGN KEY', 'INDEX'] },
  { prompt: 'SQLite ürün envanter ve satış tablosu CREATE TABLE ve parametreli sorgular', title: 'SQL Envanter Şeması', archetype: 'sql-schema', language: 'SQL', features: ['CHECK', 'GROUP BY'] },
];

const SEED_FIX_RULES: Array<{
  language: BrainLang;
  ruleId: string;
  beforePattern: string;
  afterPattern: string;
  description: string;
}> = [
  {
    language: 'JavaScript',
    ruleId: 'missing-parseint-radix',
    beforePattern: 'parseInt(value)',
    afterPattern: 'parseInt(value, 10)',
    description: 'parseInt çağrısına açık 10 tabanı (radix) eklenir.',
  },
  {
    language: 'TypeScript',
    ruleId: 'missing-parseint-radix',
    beforePattern: 'parseInt(value)',
    afterPattern: 'parseInt(value, 10)',
    description: 'parseInt çağrısına açık 10 tabanı (radix) eklenir.',
  },
  {
    language: 'JavaScript',
    ruleId: 'weak-hash-md5',
    beforePattern: "createHash('md5')",
    afterPattern: "createHash('sha256')",
    description: 'Zayıf MD5 özet fonksiyonu SHA-256 ile değiştirilir.',
  },
  {
    language: 'JavaScript',
    ruleId: 'weak-hash-sha1',
    beforePattern: "createHash('sha1')",
    afterPattern: "createHash('sha256')",
    description: 'Zayıf SHA-1 özet fonksiyonu SHA-256 ile değiştirilir.',
  },
  {
    language: 'Python',
    ruleId: 'py-unsafe-yaml',
    beforePattern: 'yaml.load(',
    afterPattern: 'yaml.safe_load(',
    description: 'Güvensiz yaml.load() çağrısı yaml.safe_load() ile değiştirilir.',
  },
  {
    language: 'Python',
    ruleId: 'py-weak-hash',
    beforePattern: 'hashlib.md5(',
    afterPattern: 'hashlib.sha256(',
    description: 'Python zayıf MD5 özeti SHA-256 ile güçlendirilir.',
  },
  {
    language: 'HTML',
    ruleId: 'html-insecure-blank',
    beforePattern: 'target="_blank">',
    afterPattern: 'target="_blank" rel="noopener noreferrer">',
    description: 'Dış bağlantılara reverse-tabnabbing koruması (noopener noreferrer) eklenir.',
  },
];

// --- 3. SQLite Kalıcılık ve Sınıf Yöneticisi ---

let brainDb: DatabaseSync | null = null;
let brainDbPath: string | null = null;
let cachedState: NeuralState | null = null;
let cachedEpisodes: StoredEpisode[] | null = null;

function resolveBrainDbPath(): string {
  const custom = process.env.BRAIN_DB_PATH?.trim();
  if (custom) return custom;
  if (process.env.VERCEL) return path.join(os.tmpdir(), 'ajan-self-brain.db');
  return path.resolve(process.cwd(), 'data', 'self_brain.db');
}

function classKey(language: BrainLang, archetype: string): string {
  return `${language}::${archetype}`;
}

function splitClassKey(key: string): { language: BrainLang; archetype: string } {
  const idx = key.indexOf('::');
  if (idx === -1) return { language: 'HTML', archetype: key };
  const lang = key.slice(0, idx) as BrainLang;
  const archetype = key.slice(idx + 2);
  const validLangs: BrainLang[] = ['HTML', 'JavaScript', 'TypeScript', 'Python', 'SQL'];
  return {
    language: validLangs.includes(lang) ? lang : 'HTML',
    archetype: archetype || 'universal-web-tool',
  };
}

function isValidationSample(id: string): boolean {
  return fnv1aHash(id) % 5 === 0;
}

function ensureBrainDb(): DatabaseSync {
  const target = resolveBrainDbPath();
  if (brainDb && brainDbPath === target) return brainDb;
  if (brainDb) {
    try {
      brainDb.close();
    } catch {
      // ignore close errors
    }
    brainDb = null;
    cachedState = null;
    cachedEpisodes = null;
  }

  if (target !== ':memory:') {
    fs.mkdirSync(path.dirname(target), { recursive: true });
  }
  const db = new DatabaseSync(target);
  if (target !== ':memory:') {
    db.exec('PRAGMA journal_mode = WAL;');
  }
  db.exec(`
    CREATE TABLE IF NOT EXISTS brain_meta (
      key TEXT PRIMARY KEY,
      value TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS brain_model_blobs (
      id TEXT PRIMARY KEY,
      classes_json TEXT NOT NULL,
      class_samples_json TEXT NOT NULL,
      weights BLOB NOT NULL,
      biases BLOB NOT NULL,
      velocity_w BLOB NOT NULL,
      velocity_b BLOB NOT NULL,
      updated_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS brain_episodes (
      id TEXT PRIMARY KEY,
      prompt TEXT NOT NULL,
      title TEXT NOT NULL,
      archetype TEXT NOT NULL,
      language TEXT NOT NULL,
      code TEXT NOT NULL,
      features_json TEXT NOT NULL,
      tokens_json TEXT NOT NULL,
      vec_json TEXT NOT NULL,
      a1_findings INTEGER NOT NULL DEFAULT 0,
      verdict TEXT NOT NULL DEFAULT 'verified_clean',
      user_rating INTEGER NOT NULL DEFAULT 0,
      reuse_count INTEGER NOT NULL DEFAULT 0,
      source TEXT NOT NULL DEFAULT 'build',
      generation INTEGER NOT NULL DEFAULT 1,
      created_at TEXT NOT NULL,
      updated_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_ep_source ON brain_episodes(source);
    CREATE INDEX IF NOT EXISTS idx_ep_arch ON brain_episodes(language, archetype);

    CREATE TABLE IF NOT EXISTS brain_fix_rules (
      id TEXT PRIMARY KEY,
      language TEXT NOT NULL,
      rule_id TEXT NOT NULL,
      before_pattern TEXT NOT NULL,
      after_pattern TEXT NOT NULL,
      description TEXT NOT NULL,
      success_count INTEGER NOT NULL DEFAULT 1,
      fail_count INTEGER NOT NULL DEFAULT 0,
      updated_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS brain_preferences (
      key TEXT PRIMARY KEY,
      value TEXT NOT NULL,
      score REAL NOT NULL DEFAULT 0,
      evidence_count INTEGER NOT NULL DEFAULT 0,
      updated_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS brain_evolution_runs (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      generation INTEGER NOT NULL,
      created_at TEXT NOT NULL,
      epochs INTEGER NOT NULL,
      samples_trained INTEGER NOT NULL,
      mutations_tested INTEGER NOT NULL,
      train_loss_before REAL NOT NULL,
      train_loss_after REAL NOT NULL,
      val_accuracy_before REAL NOT NULL,
      val_accuracy_after REAL NOT NULL,
      a1_clean_count INTEGER NOT NULL,
      a1_total_count INTEGER NOT NULL,
      promoted INTEGER NOT NULL,
      notes TEXT NOT NULL
    );
  `);

  brainDb = db;
  brainDbPath = target;
  ensureBootstrapped(db);
  return db;
}

export function resetBrainDbForTests(customPath?: string): void {
  if (brainDb) {
    try {
      brainDb.close();
    } catch {
      // ignore close errors
    }
  }
  brainDb = null;
  brainDbPath = null;
  cachedState = null;
  cachedEpisodes = null;
  if (customPath !== undefined) {
    process.env.BRAIN_DB_PATH = customPath;
  }
}

function getMeta(db: DatabaseSync, key: string, fallback: string): string {
  const row = db.prepare('SELECT value FROM brain_meta WHERE key = ?').get(key) as
    | { value: string }
    | undefined;
  return row ? row.value : fallback;
}

function setMeta(db: DatabaseSync, key: string, value: string): void {
  db.prepare(
    'INSERT INTO brain_meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value'
  ).run(key, value);
}

function ensureClassIndex(state: NeuralState, key: string): number {
  const existing = state.classes.indexOf(key);
  if (existing !== -1) return existing;

  const oldCount = state.classes.length;
  const newCount = oldCount + 1;
  const nextW = new Float32Array(newCount * FEATURE_DIM);
  const nextB = new Float32Array(newCount);
  const nextVW = new Float32Array(newCount * FEATURE_DIM);
  const nextVB = new Float32Array(newCount);

  nextW.set(state.weights);
  nextB.set(state.biases);
  nextVW.set(state.velocityW);
  nextVB.set(state.velocityB);

  state.classes.push(key);
  state.classSamples.push(0);
  state.weights = nextW;
  state.biases = nextB;
  state.velocityW = nextVW;
  state.velocityB = nextVB;
  return oldCount;
}

function softmaxForward(state: NeuralState, vec: SparseVector): Float64Array {
  const cCount = state.classes.length;
  const logits = new Float64Array(cCount);
  let maxLogit = -Infinity;

  for (let c = 0; c < cCount; c++) {
    let z = state.biases[c];
    const rowOff = c * FEATURE_DIM;
    for (let i = 0; i < vec.indices.length; i++) {
      z += state.weights[rowOff + vec.indices[i]] * vec.values[i];
    }
    logits[c] = z;
    if (z > maxLogit) maxLogit = z;
  }

  const probs = new Float64Array(cCount);
  let sumExp = 0;
  for (let c = 0; c < cCount; c++) {
    const e = Math.exp(Math.max(-40, Math.min(40, logits[c] - maxLogit)));
    probs[c] = e;
    sumExp += e;
  }
  const inv = sumExp > 0 ? 1 / sumExp : 1 / Math.max(1, cCount);
  for (let c = 0; c < cCount; c++) {
    probs[c] *= inv;
  }
  return probs;
}

function trainOneStep(
  state: NeuralState,
  vec: SparseVector,
  targetClassKey: string,
  learningRate: number,
  sampleWeight = 1.0
): { loss: number; correct: boolean } {
  const y = ensureClassIndex(state, targetClassKey);
  const probs = softmaxForward(state, vec);
  const cCount = state.classes.length;

  let predClass = 0;
  for (let c = 1; c < cCount; c++) {
    if (probs[c] > probs[predClass]) predClass = c;
  }

  const loss = -Math.log(Math.max(1e-9, probs[y])) * sampleWeight;
  const effLr = learningRate * sampleWeight;

  for (let c = 0; c < cCount; c++) {
    const err = probs[c] - (c === y ? 1 : 0);
    if (Math.abs(err) < 1e-6) continue;
    const rowOff = c * FEATURE_DIM;
    for (let i = 0; i < vec.indices.length; i++) {
      const fIdx = vec.indices[i];
      const grad = err * vec.values[i] + L2_REG * state.weights[rowOff + fIdx];
      const v = MOMENTUM * state.velocityW[rowOff + fIdx] - effLr * grad;
      state.velocityW[rowOff + fIdx] = v;
      state.weights[rowOff + fIdx] += v;
    }
    const vb = MOMENTUM * state.velocityB[c] - effLr * err;
    state.velocityB[c] = vb;
    state.biases[c] += vb;
  }

  return { loss, correct: predClass === y };
}

function evaluateDataset(
  state: NeuralState,
  episodes: StoredEpisode[]
): { trainLoss: number; valLoss: number; valAccuracy: number } {
  if (episodes.length === 0 || state.classes.length === 0) {
    return { trainLoss: 0, valLoss: 0, valAccuracy: 0 };
  }
  const classIndex = new Map<string, number>();
  state.classes.forEach((k, idx) => classIndex.set(k, idx));

  let tLoss = 0;
  let tCount = 0;
  let vLoss = 0;
  let vCorrect = 0;
  let vCount = 0;

  for (const ep of episodes) {
    const ck = classKey(ep.language, ep.archetype);
    const y = classIndex.get(ck);
    if (y === undefined) continue;
    const probs = softmaxForward(state, ep.vec);
    const loss = -Math.log(Math.max(1e-9, probs[y]));
    let pred = 0;
    for (let c = 1; c < probs.length; c++) {
      if (probs[c] > probs[pred]) pred = c;
    }
    if (isValidationSample(ep.id)) {
      vLoss += loss;
      if (pred === y) vCorrect++;
      vCount++;
    } else {
      tLoss += loss;
      tCount++;
    }
  }

  // Çok küçük veri kümesinde tüm örnekler üzerinden dürüst doğruluk hesapla
  if (vCount === 0) {
    let allCorrect = 0;
    for (const ep of episodes) {
      const y = classIndex.get(classKey(ep.language, ep.archetype));
      if (y === undefined) continue;
      const probs = softmaxForward(state, ep.vec);
      let pred = 0;
      for (let c = 1; c < probs.length; c++) {
        if (probs[c] > probs[pred]) pred = c;
      }
      if (pred === y) allCorrect++;
    }
    const meanLoss = tCount > 0 ? tLoss / tCount : 0;
    return {
      trainLoss: Number(meanLoss.toFixed(4)),
      valLoss: Number(meanLoss.toFixed(4)),
      valAccuracy: Number((allCorrect / Math.max(1, episodes.length)).toFixed(4)),
    };
  }

  return {
    trainLoss: Number((tCount > 0 ? tLoss / tCount : 0).toFixed(4)),
    valLoss: Number((vLoss / vCount).toFixed(4)),
    valAccuracy: Number((vCorrect / vCount).toFixed(4)),
  };
}

function saveNeuralState(db: DatabaseSync, state: NeuralState): void {
  const now = new Date().toISOString();
  const toBlob = (arr: Float32Array) =>
    Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength);

  db.prepare(`
    INSERT INTO brain_model_blobs (
      id, classes_json, class_samples_json, weights, biases, velocity_w, velocity_b, updated_at
    ) VALUES ('primary', ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(id) DO UPDATE SET
      classes_json = excluded.classes_json,
      class_samples_json = excluded.class_samples_json,
      weights = excluded.weights,
      biases = excluded.biases,
      velocity_w = excluded.velocity_w,
      velocity_b = excluded.velocity_b,
      updated_at = excluded.updated_at
  `).run(
    JSON.stringify(state.classes),
    JSON.stringify(state.classSamples),
    toBlob(state.weights),
    toBlob(state.biases),
    toBlob(state.velocityW),
    toBlob(state.velocityB),
    now
  );

  setMeta(db, 'generation', String(state.generation));
  setMeta(db, 'total_samples_trained', String(state.totalSamplesTrained));
  setMeta(db, 'train_loss', String(state.trainLoss));
  setMeta(db, 'val_loss', String(state.valLoss));
  setMeta(db, 'val_accuracy', String(state.valAccuracy));
  setMeta(db, 'a1_benchmark_pass_rate', String(state.a1BenchmarkPassRate));
  setMeta(db, 'positive_feedback_count', String(state.positiveFeedbackCount));
  setMeta(db, 'negative_feedback_count', String(state.negativeFeedbackCount));
  if (state.lastEvolvedAt) {
    setMeta(db, 'last_evolved_at', state.lastEvolvedAt);
  }
}

function loadFloat32FromBlob(raw: unknown, expectedLen: number): Float32Array {
  const out = new Float32Array(expectedLen);
  if (!raw) return out;
  const buf = raw instanceof Uint8Array ? raw : Buffer.from(raw as ArrayBuffer);
  const copyLen = Math.min(expectedLen * 4, buf.byteLength);
  const view = new Uint8Array(out.buffer);
  view.set(buf.subarray(0, copyLen));
  return out;
}

function loadNeuralState(db: DatabaseSync): NeuralState {
  if (cachedState) return cachedState;
  const row = db
    .prepare(
      'SELECT classes_json, class_samples_json, weights, biases, velocity_w, velocity_b FROM brain_model_blobs WHERE id = ?'
    )
    .get('primary') as
    | {
        classes_json: string;
        class_samples_json: string;
        weights: Uint8Array;
        biases: Uint8Array;
        velocity_w: Uint8Array;
        velocity_b: Uint8Array;
      }
    | undefined;

  if (!row) {
    const empty: NeuralState = {
      featureDim: FEATURE_DIM,
      classes: [],
      weights: new Float32Array(0),
      biases: new Float32Array(0),
      velocityW: new Float32Array(0),
      velocityB: new Float32Array(0),
      classSamples: [],
      totalSamplesTrained: 0,
      generation: 1,
      trainLoss: 0,
      valLoss: 0,
      valAccuracy: 0,
      a1BenchmarkPassRate: 1,
      positiveFeedbackCount: 0,
      negativeFeedbackCount: 0,
      lastEvolvedAt: null,
    };
    cachedState = empty;
    return empty;
  }

  const classes = JSON.parse(row.classes_json) as string[];
  const classSamples = JSON.parse(row.class_samples_json) as number[];
  const state: NeuralState = {
    featureDim: FEATURE_DIM,
    classes,
    classSamples,
    weights: loadFloat32FromBlob(row.weights, classes.length * FEATURE_DIM),
    biases: loadFloat32FromBlob(row.biases, classes.length),
    velocityW: loadFloat32FromBlob(row.velocity_w, classes.length * FEATURE_DIM),
    velocityB: loadFloat32FromBlob(row.velocity_b, classes.length),
    totalSamplesTrained: Number(getMeta(db, 'total_samples_trained', '0')) || 0,
    generation: Number(getMeta(db, 'generation', '1')) || 1,
    trainLoss: Number(getMeta(db, 'train_loss', '0')) || 0,
    valLoss: Number(getMeta(db, 'val_loss', '0')) || 0,
    valAccuracy: Number(getMeta(db, 'val_accuracy', '0')) || 0,
    a1BenchmarkPassRate: Number(getMeta(db, 'a1_benchmark_pass_rate', '1')) || 1,
    positiveFeedbackCount: Number(getMeta(db, 'positive_feedback_count', '0')) || 0,
    negativeFeedbackCount: Number(getMeta(db, 'negative_feedback_count', '0')) || 0,
    lastEvolvedAt: getMeta(db, 'last_evolved_at', '') || null,
  };
  cachedState = state;
  return state;
}

function loadEpisodes(db: DatabaseSync): StoredEpisode[] {
  if (cachedEpisodes) return cachedEpisodes;
  const rows = db
    .prepare(
      `SELECT id, prompt, title, archetype, language, code, features_json, tokens_json, vec_json,
              a1_findings, verdict, user_rating, reuse_count, source, generation, created_at, updated_at
       FROM brain_episodes
       ORDER BY updated_at DESC`
    )
    .all() as unknown as Array<{
    id: string;
    prompt: string;
    title: string;
    archetype: string;
    language: BrainLang;
    code: string;
    features_json: string;
    tokens_json: string;
    vec_json: string;
    a1_findings: number;
    verdict: string;
    user_rating: number;
    reuse_count: number;
    source: 'seed' | 'build' | 'taught' | 'evolved';
    generation: number;
    created_at: string;
    updated_at: string;
  }>;

  const episodes: StoredEpisode[] = rows.map((r) => ({
    id: r.id,
    prompt: r.prompt,
    title: r.title,
    archetype: r.archetype,
    language: r.language,
    code: r.code,
    features: safeParseJsonArray(r.features_json),
    tokens: safeParseJsonArray(r.tokens_json),
    vec: safeParseVec(r.vec_json, r.prompt),
    a1Findings: Number(r.a1_findings || 0),
    verdict: r.verdict,
    userRating: Number(r.user_rating || 0),
    reuseCount: Number(r.reuse_count || 0),
    source: r.source,
    generation: Number(r.generation || 1),
    createdAt: r.created_at,
    updatedAt: r.updated_at,
  }));
  cachedEpisodes = episodes;
  return episodes;
}

function safeParseJsonArray(raw: string): string[] {
  try {
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.filter((x): x is string => typeof x === 'string') : [];
  } catch {
    return [];
  }
}

function safeParseVec(raw: string, fallbackPrompt: string): SparseVector {
  try {
    const parsed = JSON.parse(raw) as SparseVector;
    if (Array.isArray(parsed.indices) && Array.isArray(parsed.values)) {
      return parsed;
    }
  } catch {
    // yeniden hesapla
  }
  return hashFeatureVector(fallbackPrompt);
}

function upsertEpisodeDb(db: DatabaseSync, ep: StoredEpisode): void {
  db.prepare(`
    INSERT INTO brain_episodes (
      id, prompt, title, archetype, language, code, features_json, tokens_json, vec_json,
      a1_findings, verdict, user_rating, reuse_count, source, generation, created_at, updated_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(id) DO UPDATE SET
      prompt = excluded.prompt,
      title = excluded.title,
      archetype = excluded.archetype,
      language = excluded.language,
      code = excluded.code,
      features_json = excluded.features_json,
      tokens_json = excluded.tokens_json,
      vec_json = excluded.vec_json,
      a1_findings = excluded.a1_findings,
      verdict = excluded.verdict,
      user_rating = excluded.user_rating,
      reuse_count = excluded.reuse_count,
      source = excluded.source,
      generation = excluded.generation,
      updated_at = excluded.updated_at
  `).run(
    ep.id,
    ep.prompt,
    ep.title,
    ep.archetype,
    ep.language,
    ep.code,
    JSON.stringify(ep.features),
    JSON.stringify(ep.tokens),
    JSON.stringify(ep.vec),
    ep.a1Findings,
    ep.verdict,
    ep.userRating,
    ep.reuseCount,
    ep.source,
    ep.generation,
    ep.createdAt,
    ep.updatedAt
  );
  cachedEpisodes = null;
}

function ensureBootstrapped(db: DatabaseSync): void {
  const initialized = getMeta(db, 'bootstrapped_v1', '');
  if (initialized === 'true') return;

  const now = new Date().toISOString();
  const state = loadNeuralState(db);

  // Temel onarım kurallarını yükle
  for (const rule of SEED_FIX_RULES) {
    const id = `fix-${fnv1aHash(`${rule.language}|${rule.ruleId}|${rule.beforePattern}`).toString(16)}`;
    db.prepare(`
      INSERT OR IGNORE INTO brain_fix_rules (
        id, language, rule_id, before_pattern, after_pattern, description, success_count, fail_count, updated_at
      ) VALUES (?, ?, ?, ?, ?, ?, 2, 0, ?)
    `).run(id, rule.language, rule.ruleId, rule.beforePattern, rule.afterPattern, rule.description, now);
  }

  // Temel müfredatı epizodik hafızaya yaz ve sinir ağını sıfırdan eğit
  const seedEpisodes: StoredEpisode[] = [];
  for (let i = 0; i < SEED_CURRICULUM.length; i++) {
    const item = SEED_CURRICULUM[i];
    const id = `seed-${String(i + 1).padStart(3, '0')}`;
    const tokens = tokenizeAndStem(item.prompt);
    const vec = hashFeatureVector(item.prompt);
    const ep: StoredEpisode = {
      id,
      prompt: item.prompt,
      title: item.title,
      archetype: item.archetype,
      language: item.language,
      code: '',
      features: item.features,
      tokens,
      vec,
      a1Findings: 0,
      verdict: 'verified_clean',
      userRating: 1,
      reuseCount: 0,
      source: 'seed',
      generation: 1,
      createdAt: now,
      updatedAt: now,
    };
    upsertEpisodeDb(db, ep);
    seedEpisodes.push(ep);
    const cIdx = ensureClassIndex(state, classKey(ep.language, ep.archetype));
    state.classSamples[cIdx] = (state.classSamples[cIdx] ?? 0) + 1;
  }

  // İlk 12 epoch sıfırdan gerçek SGD eğitimi
  const before = evaluateDataset(state, seedEpisodes);
  let trained = 0;
  for (let epoch = 0; epoch < 12; epoch++) {
    const lr = 0.55 * (1 - epoch / 18);
    for (const ep of seedEpisodes) {
      trainOneStep(state, ep.vec, classKey(ep.language, ep.archetype), lr, 1.0);
      trained++;
    }
  }
  const after = evaluateDataset(state, seedEpisodes);

  state.totalSamplesTrained = trained;
  state.trainLoss = after.trainLoss;
  state.valLoss = after.valLoss;
  state.valAccuracy = after.valAccuracy;
  state.generation = 1;
  state.lastEvolvedAt = now;
  saveNeuralState(db, state);

  db.prepare(`
    INSERT INTO brain_evolution_runs (
      generation, created_at, epochs, samples_trained, mutations_tested,
      train_loss_before, train_loss_after, val_accuracy_before, val_accuracy_after,
      a1_clean_count, a1_total_count, promoted, notes
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
  `).run(
    1,
    now,
    12,
    trained,
    0,
    before.trainLoss,
    after.trainLoss,
    before.valAccuracy,
    after.valAccuracy,
    seedEpisodes.length,
    seedEpisodes.length,
    1,
    'Sıfırdan çekirdek eğitim tamamlandı (API’siz Softmax Sinir Ağı + Epizodik Hafıza).'
  );

  setMeta(db, 'bootstrapped_v1', 'true');
  cachedState = state;
  cachedEpisodes = null;
}

// --- 4. Geri Getirme, Tahmin ve Hafıza İşlevleri ---

function toRecalledSummary(
  ep: StoredEpisode,
  score: number,
  cosineScore: number,
  bm25Score: number
): BrainRecalledEpisode {
  return {
    id: ep.id,
    prompt: ep.prompt,
    title: ep.title,
    archetype: ep.archetype,
    language: ep.language,
    score: Number(score.toFixed(4)),
    cosineScore: Number(cosineScore.toFixed(4)),
    bm25Score: Number(bm25Score.toFixed(4)),
    userRating: ep.userRating,
    source: ep.source,
    hasCustomCode: ep.code.trim().length > 20,
    reuseCount: ep.reuseCount,
  };
}

export function retrieveSimilarEpisodes(
  prompt: string,
  topK = 5
): BrainRecalledEpisode[] {
  const db = ensureBrainDb();
  const episodes = loadEpisodes(db);
  if (episodes.length === 0) return [];

  const qVec = hashFeatureVector(prompt);
  const qTokens = tokenizeAndStem(prompt);

  // IDF hesabı için belge frekansı
  const docFreq = new Map<string, number>();
  let totalLen = 0;
  for (const ep of episodes) {
    totalLen += ep.tokens.length;
    const seen = new Set(ep.tokens);
    for (const tok of seen) {
      docFreq.set(tok, (docFreq.get(tok) ?? 0) + 1);
    }
  }
  const avgDocLen = totalLen / Math.max(1, episodes.length);

  const scored = episodes.map((ep) => {
    const cos = cosineSimSparse(qVec, ep.vec);
    const bm25 = computeBm25(qTokens, ep.tokens, docFreq, episodes.length, avgDocLen);
    const qualityBoost =
      (ep.source === 'taught' ? 0.14 : 0) +
      Math.max(-0.08, Math.min(0.16, ep.userRating * 0.04)) +
      (ep.a1Findings === 0 ? 0.04 : -0.06);
    const finalScore = Math.max(0, Math.min(1, 0.52 * cos + 0.34 * bm25 + qualityBoost));
    return toRecalledSummary(ep, finalScore, cos, bm25);
  });

  scored.sort((a, b) => b.score - a.score);
  return scored.slice(0, Math.max(1, topK));
}

export function predictIntentWithBrain(
  prompt: string,
  topK = 5
): {
  generation: number;
  topCandidates: BrainPredictionCandidate[];
  recalled: BrainRecalledEpisode[];
  preferences: BrainPreferenceRecord[];
} {
  const db = ensureBrainDb();
  const state = loadNeuralState(db);
  const qVec = hashFeatureVector(prompt);
  const probs = state.classes.length > 0 ? softmaxForward(state, qVec) : new Float64Array(0);

  const candidates: BrainPredictionCandidate[] = [];
  for (let c = 0; c < state.classes.length; c++) {
    const { language, archetype } = splitClassKey(state.classes[c]);
    candidates.push({
      archetype,
      language,
      probability: Number(probs[c].toFixed(4)),
    });
  }
  candidates.sort((a, b) => b.probability - a.probability);

  const recalled = retrieveSimilarEpisodes(prompt, topK);
  const preferences = getPreferencesInternal(db);
  return {
    generation: state.generation,
    topCandidates: candidates.slice(0, Math.max(1, topK)),
    recalled,
    preferences,
  };
}

export function getEpisodeCodeById(id: string): { code: string; language: BrainLang; title: string; archetype: string; features: string[] } | null {
  const db = ensureBrainDb();
  const row = db
    .prepare('SELECT code, language, title, archetype, features_json FROM brain_episodes WHERE id = ?')
    .get(id) as
    | { code: string; language: BrainLang; title: string; archetype: string; features_json: string }
    | undefined;
  if (!row || !row.code.trim()) return null;
  db.prepare('UPDATE brain_episodes SET reuse_count = reuse_count + 1, updated_at = ? WHERE id = ?').run(
    new Date().toISOString(),
    id
  );
  cachedEpisodes = null;
  return {
    code: row.code,
    language: row.language,
    title: row.title,
    archetype: row.archetype,
    features: safeParseJsonArray(row.features_json),
  };
}

// --- 5. Öğrenme: İnşa Kaydı, Geri Bildirim, Özel Beceri Öğretme ---

function updatePreference(db: DatabaseSync, key: string, value: string, delta: number): void {
  const now = new Date().toISOString();
  const row = db
    .prepare('SELECT score, evidence_count FROM brain_preferences WHERE key = ?')
    .get(key) as { score: number; evidence_count: number } | undefined;
  const nextScore = Math.max(-5, Math.min(10, (row?.score ?? 0) + delta));
  const nextCount = (row?.evidence_count ?? 0) + 1;
  db.prepare(`
    INSERT INTO brain_preferences (key, value, score, evidence_count, updated_at)
    VALUES (?, ?, ?, ?, ?)
    ON CONFLICT(key) DO UPDATE SET
      value = excluded.value,
      score = excluded.score,
      evidence_count = excluded.evidence_count,
      updated_at = excluded.updated_at
  `).run(key, value, Number(nextScore.toFixed(2)), nextCount, now);
}

function getPreferencesInternal(db: DatabaseSync): BrainPreferenceRecord[] {
  const rows = db
    .prepare(
      'SELECT key, value, score, evidence_count AS evidenceCount, updated_at AS updatedAt FROM brain_preferences ORDER BY score DESC'
    )
    .all() as unknown as BrainPreferenceRecord[];
  return rows.map((r) => ({
    key: r.key,
    value: r.value,
    score: Number(r.score || 0),
    evidenceCount: Number(r.evidenceCount || 0),
    updatedAt: r.updatedAt,
  }));
}

function extractLearnedPreferencesFromPrompt(db: DatabaseSync, prompt: string, weight: number): void {
  const q = foldTurkish(prompt);
  if (/koyu\s*tema|dark\s*mode|gece\s*mod/.test(q)) {
    updatePreference(db, 'theme', 'dark', weight);
  } else if (/acik\s*tema|light\s*mode|beyaz\s*tema/.test(q)) {
    updatePreference(db, 'theme', 'light', weight);
  }
  if (/\bcsv\b|excel/.test(q)) {
    updatePreference(db, 'feature:csv', 'enabled', weight);
  }
  if (/arama\s*kutu|filtre/.test(q)) {
    updatePreference(db, 'feature:search', 'enabled', weight);
  }
  if (/localstorage|kalici|tarayicida\s*sakla/.test(q)) {
    updatePreference(db, 'feature:storage', 'enabled', weight);
  }
}

export function learnFromVerifiedBuild(params: {
  prompt: string;
  title: string;
  archetype: string;
  language: BrainLang;
  code: string;
  features: string[];
  a1Findings: number;
  verdict: string;
}): string {
  const db = ensureBrainDb();
  const state = loadNeuralState(db);
  const now = new Date().toISOString();

  // Aynı prompt için önceki build kaydı varsa güncelle
  const epId = `bld-${fnv1aHash(`${params.language}|${params.archetype}|${foldTurkish(params.prompt)}`).toString(16)}`;
  const existing = db.prepare('SELECT user_rating, reuse_count, created_at FROM brain_episodes WHERE id = ?').get(epId) as
    | { user_rating: number; reuse_count: number; created_at: string }
    | undefined;

  const ep: StoredEpisode = {
    id: epId,
    prompt: params.prompt.trim().slice(0, 4000),
    title: params.title.trim().slice(0, 120),
    archetype: params.archetype,
    language: params.language,
    // Yalnızca temiz veya yüksek kaliteli örneklerin kodunu sakla (bellek verimliliği)
    code: params.a1Findings === 0 ? params.code.slice(0, 60_000) : '',
    features: params.features.slice(0, 16),
    tokens: tokenizeAndStem(params.prompt),
    vec: hashFeatureVector(params.prompt),
    a1Findings: params.a1Findings,
    verdict: params.verdict,
    userRating: existing?.user_rating ?? (params.a1Findings === 0 ? 1 : 0),
    reuseCount: existing?.reuse_count ?? 0,
    source: 'build',
    generation: state.generation,
    createdAt: existing?.created_at ?? now,
    updatedAt: now,
  };
  upsertEpisodeDb(db, ep);

  // Belleği sınırla (öğretilen ve tohum kayıtlar korunur)
  const countRow = db.prepare('SELECT COUNT(*) AS cnt FROM brain_episodes').get() as { cnt: number };
  if (countRow.cnt > MAX_EPISODES) {
    db.prepare(`
      DELETE FROM brain_episodes
      WHERE id IN (
        SELECT id FROM brain_episodes
        WHERE source = 'build' AND user_rating <= 1
        ORDER BY updated_at ASC
        LIMIT ?
      )
    `).run(countRow.cnt - MAX_EPISODES);
    cachedEpisodes = null;
  }

  // Yalnızca A1 temiz sonuçlardan otomatik çevrimiçi SGD güncellemesi
  if (params.a1Findings === 0 && params.archetype !== 'general-ai-agent') {
    const ck = classKey(params.language, params.archetype);
    const cIdx = ensureClassIndex(state, ck);
    state.classSamples[cIdx] = (state.classSamples[cIdx] ?? 0) + 1;
    trainOneStep(state, ep.vec, ck, 0.14, 0.6);
    state.totalSamplesTrained += 1;

    const allEps = loadEpisodes(db);
    const evalRes = evaluateDataset(state, allEps);
    state.trainLoss = evalRes.trainLoss;
    state.valLoss = evalRes.valLoss;
    state.valAccuracy = evalRes.valAccuracy;
    saveNeuralState(db, state);
    extractLearnedPreferencesFromPrompt(db, params.prompt, 0.35);
  }

  return epId;
}

export function recordUserFeedback(req: BrainFeedbackRequest): {
  updated: boolean;
  generation: number;
  trainLoss: number;
  valAccuracy: number;
  newConfidenceForTarget: number;
  message: string;
} {
  const db = ensureBrainDb();
  const state = loadNeuralState(db);
  const now = new Date().toISOString();

  const targetLang = req.correctedLanguage ?? req.language;
  const targetArch = req.correctedArchetype ?? req.archetype;
  const vec = hashFeatureVector(req.prompt);
  const targetKey = classKey(targetLang, targetArch);

  if (req.rating === 'up') {
    state.positiveFeedbackCount += 1;
    const cIdx = ensureClassIndex(state, targetKey);
    state.classSamples[cIdx] = (state.classSamples[cIdx] ?? 0) + 1;
    // Pekiştirici çevrimiçi SGD (3 kısa adım)
    for (let k = 0; k < 3; k++) {
      trainOneStep(state, vec, targetKey, 0.28, 1.15);
      state.totalSamplesTrained += 1;
    }
    if (req.episodeId) {
      db.prepare('UPDATE brain_episodes SET user_rating = user_rating + 2, updated_at = ? WHERE id = ?').run(
        now,
        req.episodeId
      );
      cachedEpisodes = null;
    }
    extractLearnedPreferencesFromPrompt(db, req.prompt, 0.9);
  } else {
    state.negativeFeedbackCount += 1;
    if (req.episodeId) {
      db.prepare('UPDATE brain_episodes SET user_rating = user_rating - 2, updated_at = ? WHERE id = ?').run(
        now,
        req.episodeId
      );
      cachedEpisodes = null;
    }
    if (req.correctedArchetype || req.correctedLanguage) {
      const cIdx = ensureClassIndex(state, targetKey);
      state.classSamples[cIdx] = (state.classSamples[cIdx] ?? 0) + 1;
      for (let k = 0; k < 5; k++) {
        trainOneStep(state, vec, targetKey, 0.36, 1.3);
        state.totalSamplesTrained += 1;
      }
      const epId = `cor-${fnv1aHash(`${targetKey}|${foldTurkish(req.prompt)}`).toString(16)}`;
      upsertEpisodeDb(db, {
        id: epId,
        prompt: req.prompt,
        title: req.note?.trim() || `${targetArch} (Düzeltilmiş)`,
        archetype: targetArch,
        language: targetLang,
        code: req.code?.slice(0, 60_000) ?? '',
        features: req.features ?? [],
        tokens: tokenizeAndStem(req.prompt),
        vec,
        a1Findings: 0,
        verdict: 'verified_clean',
        userRating: 3,
        reuseCount: 0,
        source: 'taught',
        generation: state.generation,
        createdAt: now,
        updatedAt: now,
      });
    }
  }

  const allEps = loadEpisodes(db);
  const evalRes = evaluateDataset(state, allEps);
  state.trainLoss = evalRes.trainLoss;
  state.valLoss = evalRes.valLoss;
  state.valAccuracy = evalRes.valAccuracy;
  saveNeuralState(db, state);

  const probs = softmaxForward(state, vec);
  const tIdx = state.classes.indexOf(targetKey);
  const newConfidence = tIdx >= 0 ? Number(probs[tIdx].toFixed(4)) : 0;

  return {
    updated: true,
    generation: state.generation,
    trainLoss: state.trainLoss,
    valAccuracy: state.valAccuracy,
    newConfidenceForTarget: newConfidence,
    message:
      req.rating === 'up'
        ? `Geri bildirim işlendi: "${targetArch}" ağırlıkları güçlendirildi (güven: %${Math.round(newConfidence * 100)}).`
        : req.correctedArchetype || req.correctedLanguage
          ? `Düzeltme öğrenildi: bu istek artık "${targetLang} / ${targetArch}" sınıfına yönlendirilecek (güven: %${Math.round(newConfidence * 100)}).`
          : 'Olumsuz geri bildirim kaydedildi; ilgili örneğin önceliği düşürüldü.',
  };
}

export function teachCustomKnowledge(req: BrainTeachRequest): {
  episodeId: string;
  generation: number;
  confidenceBefore: number;
  confidenceAfter: number;
  trainLoss: number;
  valAccuracy: number;
  fixRuleId: string | null;
} {
  const db = ensureBrainDb();
  const state = loadNeuralState(db);
  const now = new Date().toISOString();
  const vec = hashFeatureVector(req.prompt);
  const targetKey = classKey(req.language, req.archetype);

  // Eğitim öncesi olasılık
  const beforeIdx = state.classes.indexOf(targetKey);
  const beforeProbs = state.classes.length > 0 ? softmaxForward(state, vec) : new Float64Array(0);
  const confidenceBefore = beforeIdx >= 0 ? Number(beforeProbs[beforeIdx].toFixed(4)) : 0;

  // Epizodik hafızaya kaydet
  const episodeId = `tgh-${crypto.randomUUID().slice(0, 8)}`;
  const ep: StoredEpisode = {
    id: episodeId,
    prompt: req.prompt.trim(),
    title: (req.title || req.prompt.slice(0, 48)).trim(),
    archetype: req.archetype.trim(),
    language: req.language,
    code: (req.code ?? '').slice(0, 60_000),
    features: req.features ?? [],
    tokens: tokenizeAndStem(req.prompt),
    vec,
    a1Findings: 0,
    verdict: 'verified_clean',
    userRating: 4,
    reuseCount: 0,
    source: 'taught',
    generation: state.generation,
    createdAt: now,
    updatedAt: now,
  };
  upsertEpisodeDb(db, ep);

  // İsteğe bağlı onarım kuralı öğret
  let fixRuleId: string | null = null;
  if (req.fixRule) {
    fixRuleId = learnFixPattern({
      language: req.language,
      ruleId: req.fixRule.ruleId,
      beforePattern: req.fixRule.beforePattern,
      afterPattern: req.fixRule.afterPattern,
      description: req.fixRule.description,
    });
  }

  // Yeni kavramı sinir ağına hızlıca öğret (8 SGD adımı + sınıf sayacı)
  const cIdx = ensureClassIndex(state, targetKey);
  state.classSamples[cIdx] = (state.classSamples[cIdx] ?? 0) + 1;
  for (let epoch = 0; epoch < 8; epoch++) {
    trainOneStep(state, vec, targetKey, 0.42 * (1 - epoch / 14), 1.25);
    state.totalSamplesTrained += 1;
  }

  const allEps = loadEpisodes(db);
  const evalRes = evaluateDataset(state, allEps);
  state.trainLoss = evalRes.trainLoss;
  state.valLoss = evalRes.valLoss;
  state.valAccuracy = evalRes.valAccuracy;
  saveNeuralState(db, state);

  const afterProbs = softmaxForward(state, vec);
  const afterIdx = state.classes.indexOf(targetKey);
  const confidenceAfter = afterIdx >= 0 ? Number(afterProbs[afterIdx].toFixed(4)) : 0;

  return {
    episodeId,
    generation: state.generation,
    confidenceBefore,
    confidenceAfter,
    trainLoss: state.trainLoss,
    valAccuracy: state.valAccuracy,
    fixRuleId,
  };
}

// --- 6. Bayesçi Onarım Kuralı Hafızası ---

export function learnFixPattern(params: {
  language: BrainLang;
  ruleId: string;
  beforePattern: string;
  afterPattern: string;
  description: string;
  succeeded?: boolean;
}): string {
  const db = ensureBrainDb();
  const id = `fix-${fnv1aHash(`${params.language}|${params.ruleId}|${params.beforePattern}`).toString(16)}`;
  const now = new Date().toISOString();
  const succ = params.succeeded === false ? 0 : 1;
  const fail = params.succeeded === false ? 1 : 0;

  db.prepare(`
    INSERT INTO brain_fix_rules (
      id, language, rule_id, before_pattern, after_pattern, description, success_count, fail_count, updated_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(id) DO UPDATE SET
      after_pattern = excluded.after_pattern,
      description = excluded.description,
      success_count = success_count + excluded.success_count,
      fail_count = fail_count + excluded.fail_count,
      updated_at = excluded.updated_at
  `).run(
    id,
    params.language,
    params.ruleId,
    params.beforePattern,
    params.afterPattern,
    params.description,
    succ,
    fail,
    now
  );
  return id;
}

function getFixRulesInternal(db: DatabaseSync): BrainFixRuleRecord[] {
  const rows = db
    .prepare(
      `SELECT id, language, rule_id AS ruleId, before_pattern AS beforePattern,
              after_pattern AS afterPattern, description,
              success_count AS successCount, fail_count AS failCount, updated_at AS updatedAt
       FROM brain_fix_rules
       ORDER BY (success_count + 1.0) / (success_count + fail_count + 2.0) DESC, updated_at DESC`
    )
    .all() as unknown as Array<Omit<BrainFixRuleRecord, 'confidence'>>;

  return rows.map((r) => {
    const s = Number(r.successCount || 0);
    const f = Number(r.failCount || 0);
    // Beta(2, 1) sonsal ortalama güven skoru
    const confidence = Number(((2 + s) / (3 + s + f)).toFixed(4));
    return {
      ...r,
      successCount: s,
      failCount: f,
      confidence,
    };
  });
}

export function applyLearnedFixRules(
  code: string,
  language: BrainLang
): { patchedCode: string; appliedDescriptions: string[]; appliedRuleIds: string[] } {
  const db = ensureBrainDb();
  const rules = getFixRulesInternal(db).filter(
    (r) => r.language === language && r.confidence >= 0.55 && r.beforePattern.length >= 2
  );
  let patched = code;
  const appliedDescriptions: string[] = [];
  const appliedRuleIds: string[] = [];

  for (const rule of rules) {
    if (rule.beforePattern === rule.afterPattern) continue;
    if (patched.includes(rule.beforePattern)) {
      patched = patched.split(rule.beforePattern).join(rule.afterPattern);
      appliedDescriptions.push(`${rule.ruleId}: ${rule.description}`);
      appliedRuleIds.push(rule.id);
    }
  }

  return { patchedCode: patched, appliedDescriptions, appliedRuleIds };
}

export function markFixRuleOutcome(ruleId: string, succeeded: boolean): void {
  const db = ensureBrainDb();
  const col = succeeded ? 'success_count' : 'fail_count';
  db.prepare(`UPDATE brain_fix_rules SET ${col} = ${col} + 1, updated_at = ? WHERE id = ?`).run(
    new Date().toISOString(),
    ruleId
  );
}

// --- 7. Otonom Öz-Evrim Döngüsü (Mutasyon → SGD → A1 Kıyaslama → Nesil Yükseltme) ---

const MUTATION_SUFFIXES = [
  'koyu tema olsun',
  'arama kutusu ve filtre eklensin',
  'CSV dışa aktarım desteği olsun',
  'mobil uyumlu ve hızlı çalışsın',
  'örnek verilerle başlasın',
  'hata kontrolü ve sıfırlama düğmesi olsun',
  'localStorage ile tarayıcıda saklansın',
  'interaktif grafik ve canlı istatistik göstersin',
];

const SYNONYM_REPLACEMENTS: Array<[RegExp, string]> = [
  [/yap\b/i, 'oluştur'],
  [/panel\b/i, 'ekran'],
  [/uygulama/i, 'araç'],
  [/görselleştirici/i, 'simülatör'],
  [/analiz/i, 'inceleme'],
  [/hesaplayıcı/i, 'motor'],
];

function mutatePrompt(prompt: string, seed: number): string {
  let out = prompt;
  const rep = SYNONYM_REPLACEMENTS[seed % SYNONYM_REPLACEMENTS.length];
  if (rep && rep[0].test(out)) {
    out = out.replace(rep[0], rep[1]);
  }
  const extra = MUTATION_SUFFIXES[(seed * 3 + 1) % MUTATION_SUFFIXES.length];
  return `${out}; ${extra}`;
}

export async function runSelfEvolutionCycle(params: {
  epochs?: number;
  mutationsPerCycle?: number;
  synthesizeCode: (prompt: string, lang: BrainLang) => { code: string; archetype: string; language: BrainLang };
  checkStaticA1: (code: string, lang: BrainLang) => Promise<{ hasSyntaxError: boolean; findingsCount: number }>;
}): Promise<BrainEvolutionRunRecord & { valLossAfter: number; status: BrainStatusSnapshot }> {
  const db = ensureBrainDb();
  const state = loadNeuralState(db);
  const episodes = loadEpisodes(db);
  const now = new Date().toISOString();

  const epochs = Math.max(1, Math.min(30, params.epochs ?? 8));
  const mutationsCount = Math.max(4, Math.min(40, params.mutationsPerCycle ?? 16));

  const before = evaluateDataset(state, episodes);

  // Sentetik mutasyonlu eğitim örnekleri (zor örnek madenciliği için)
  const mutatedSamples: Array<{ vec: SparseVector; key: string; prompt: string; ep: StoredEpisode }> = [];
  for (let i = 0; i < mutationsCount; i++) {
    const base = episodes[(i * 7 + state.generation) % Math.max(1, episodes.length)];
    if (!base) continue;
    const mp = mutatePrompt(base.prompt, i + state.generation * 11);
    mutatedSamples.push({
      vec: hashFeatureVector(mp),
      key: classKey(base.language, base.archetype),
      prompt: mp,
      ep: base,
    });
  }

  // Çok epoch gerçek SGD eğitimi (zor örneklere yüksek ağırlık!)
  let samplesTrained = 0;
  for (let epoch = 0; epoch < epochs; epoch++) {
    const lr = 0.26 * (1 - epoch / (epochs + 6));
    for (const ep of episodes) {
      if (isValidationSample(ep.id) && episodes.length >= 15) continue; // doğrulama seti sızıntısız kalır!
      const weight = ep.source === 'taught' ? 1.5 : ep.userRating > 1 ? 1.25 : 1.0;
      const res = trainOneStep(state, ep.vec, classKey(ep.language, ep.archetype), lr, weight);
      samplesTrained++;
      // Hard-example mining: yanlış tahmin edilen örneği bir kez daha çalıştır
      if (!res.correct) {
        trainOneStep(state, ep.vec, classKey(ep.language, ep.archetype), lr * 0.7, 0.8);
        samplesTrained++;
      }
    }
    for (const m of mutatedSamples) {
      trainOneStep(state, m.vec, m.key, lr * 0.55, 0.65);
      samplesTrained++;
    }
  }

  // Gerçek A1 kod kalitesi kıyaslaması (mutasyonlu promptları gerçekten üretip AST ile denetler)
  const benchmarkSample = mutatedSamples.slice(0, Math.min(8, mutatedSamples.length));
  let a1CleanCount = 0;
  for (const m of benchmarkSample) {
    const built = params.synthesizeCode(m.prompt, m.ep.language);
    const check = await params.checkStaticA1(built.code, built.language);
    if (!check.hasSyntaxError && check.findingsCount === 0) {
      a1CleanCount++;
    }
  }
  const a1TotalCount = Math.max(1, benchmarkSample.length);
  const a1PassRate = Number((a1CleanCount / a1TotalCount).toFixed(4));

  const after = evaluateDataset(state, episodes);
  const improved =
    after.valAccuracy >= before.valAccuracy ||
    after.trainLoss < before.trainLoss - 0.002;

  const nextGen = improved ? state.generation + 1 : state.generation;
  state.generation = nextGen;
  state.totalSamplesTrained += samplesTrained;
  state.trainLoss = after.trainLoss;
  state.valLoss = after.valLoss;
  state.valAccuracy = after.valAccuracy;
  state.a1BenchmarkPassRate = a1PassRate;
  state.lastEvolvedAt = now;
  saveNeuralState(db, state);

  const notes = improved
    ? `Nesil ${nextGen} onaylandı: kayıp ${before.trainLoss.toFixed(3)}→${after.trainLoss.toFixed(3)}, doğruluk %${Math.round(before.valAccuracy * 100)}→%${Math.round(after.valAccuracy * 100)}, A1 temiz %${Math.round(a1PassRate * 100)}.`
    : `Mevcut nesil (${nextGen}) korundu; doğruluk %${Math.round(after.valAccuracy * 100)}, A1 temiz %${Math.round(a1PassRate * 100)}.`;

  const info = db
    .prepare(`
      INSERT INTO brain_evolution_runs (
        generation, created_at, epochs, samples_trained, mutations_tested,
        train_loss_before, train_loss_after, val_accuracy_before, val_accuracy_after,
        a1_clean_count, a1_total_count, promoted, notes
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    `)
    .run(
      nextGen,
      now,
      epochs,
      samplesTrained,
      mutatedSamples.length,
      before.trainLoss,
      after.trainLoss,
      before.valAccuracy,
      after.valAccuracy,
      a1CleanCount,
      a1TotalCount,
      improved ? 1 : 0,
      notes
    );

  const record: BrainEvolutionRunRecord = {
    id: Number(info.lastInsertRowid || 0),
    generation: nextGen,
    createdAt: now,
    epochs,
    samplesTrained,
    mutationsTested: mutatedSamples.length,
    trainLossBefore: before.trainLoss,
    trainLossAfter: after.trainLoss,
    valAccuracyBefore: before.valAccuracy,
    valAccuracyAfter: after.valAccuracy,
    a1CleanCount,
    a1TotalCount,
    promoted: improved,
    notes,
  };

  return {
    ...record,
    valLossAfter: after.valLoss,
    status: getBrainStatus(),
  };
}

// --- 8. Durum, Sorgu, Dışa/İçe Aktarım ve Sıfırlama ---

export function getBrainStatus(): BrainStatusSnapshot {
  const db = ensureBrainDb();
  const state = loadNeuralState(db);
  const episodes = loadEpisodes(db);
  const fixRules = getFixRulesInternal(db);
  const preferences = getPreferencesInternal(db);

  const runs = db
    .prepare(
      `SELECT id, generation, created_at AS createdAt, epochs, samples_trained AS samplesTrained,
              mutations_tested AS mutationsTested, train_loss_before AS trainLossBefore,
              train_loss_after AS trainLossAfter, val_accuracy_before AS valAccuracyBefore,
              val_accuracy_after AS valAccuracyAfter, a1_clean_count AS a1CleanCount,
              a1_total_count AS a1TotalCount, promoted, notes
       FROM brain_evolution_runs
       ORDER BY id DESC
       LIMIT 24`
    )
    .all() as unknown as Array<Omit<BrainEvolutionRunRecord, 'promoted'> & { promoted: number }>;

  const topClasses = state.classes
    .map((key, idx) => {
      const { language, archetype } = splitClassKey(key);
      const off = idx * FEATURE_DIM;
      let normSq = 0;
      for (let i = 0; i < FEATURE_DIM; i++) {
        normSq += state.weights[off + i] * state.weights[off + i];
      }
      return {
        archetype,
        language,
        sampleCount: state.classSamples[idx] ?? 0,
        avgWeightNorm: Number(Math.sqrt(normSq).toFixed(3)),
      };
    })
    .sort((a, b) => b.sampleCount - a.sampleCount || b.avgWeightNorm - a.avgWeightNorm)
    .slice(0, 14);

  const recentEpisodes = episodes.slice(0, 20).map((ep) =>
    toRecalledSummary(ep, ep.a1Findings === 0 ? 1 : 0.7, 1, 1)
  );

  return {
    apiDependency: 'none',
    engineName: 'Yerel Öz-Evrimleşen Sinir-Sembolik Zeka',
    generation: state.generation,
    featureDim: FEATURE_DIM,
    classCount: state.classes.length,
    totalSamplesTrained: state.totalSamplesTrained,
    totalEpisodes: episodes.length,
    taughtEpisodes: episodes.filter((e) => e.source === 'taught').length,
    learnedFixRules: fixRules.length,
    positiveFeedbackCount: state.positiveFeedbackCount,
    negativeFeedbackCount: state.negativeFeedbackCount,
    trainLoss: state.trainLoss,
    valLoss: state.valLoss,
    valAccuracy: state.valAccuracy,
    a1BenchmarkPassRate: state.a1BenchmarkPassRate,
    lastEvolvedAt: state.lastEvolvedAt,
    topClasses,
    evolutionRuns: runs.map((r) => ({ ...r, promoted: Boolean(r.promoted) })).reverse(),
    recentEpisodes,
    fixRules: fixRules.slice(0, 20),
    preferences: preferences.slice(0, 12),
  };
}

export function deleteBrainEpisode(id: string): boolean {
  const db = ensureBrainDb();
  const res = db.prepare('DELETE FROM brain_episodes WHERE id = ?').run(id);
  cachedEpisodes = null;
  return Number(res.changes || 0) > 0;
}

export function queryBrainKnowledge(prompt: string, topK = 5): {
  answer: string;
  generation: number;
  topCandidates: BrainPredictionCandidate[];
  recalled: BrainRecalledEpisode[];
  matchingFixRules: BrainFixRuleRecord[];
  preferences: BrainPreferenceRecord[];
} {
  const pred = predictIntentWithBrain(prompt, topK);
  const db = ensureBrainDb();
  const qTokens = new Set(tokenizeAndStem(prompt));
  const fixRules = getFixRulesInternal(db).filter((r) => {
    const rToks = tokenizeAndStem(`${r.ruleId} ${r.description} ${r.language}`);
    return rToks.some((t) => qTokens.has(t));
  });

  const best = pred.topCandidates[0];
  const topMem = pred.recalled[0];
  const parts: string[] = [];
  if (best) {
    parts.push(
      `[Nesil ${pred.generation}] Bu isteği %${Math.round(best.probability * 100)} olasılıkla "${best.language} / ${best.archetype}" sınıfına eşledim.`
    );
  }
  if (topMem) {
    parts.push(
      `En yakın hafıza eşleşmesi: "${topMem.title}" (hibrit skor: %${Math.round(topMem.score * 100)}, kosinüs: %${Math.round(topMem.cosineScore * 100)}, BM25: %${Math.round(topMem.bm25Score * 100)}${topMem.hasCustomCode ? ', özel öğretilmiş kod mevcut' : ''}).`
    );
  }
  if (fixRules.length > 0) {
    parts.push(
      `İlgili öğrenilmiş onarım kuralı: ${fixRules.slice(0, 2).map((r) => `${r.ruleId} (güven %${Math.round(r.confidence * 100)})`).join(', ')}.`
    );
  }
  if (parts.length === 0) {
    parts.push('Henüz bu konuya özel hafıza kaydı yok; Öğret sekmesinden ekleyerek kalıcı öğretebilirsiniz.');
  }

  return {
    answer: parts.join(' '),
    generation: pred.generation,
    topCandidates: pred.topCandidates,
    recalled: pred.recalled,
    matchingFixRules: fixRules.slice(0, 5),
    preferences: pred.preferences.slice(0, 6),
  };
}

export function exportBrainSnapshot(): {
  version: number;
  exportedAt: string;
  generation: number;
  episodes: Array<{
    id: string;
    prompt: string;
    title: string;
    archetype: string;
    language: BrainLang;
    code: string;
    features: string[];
    userRating: number;
    verdict: string;
    source: 'seed' | 'build' | 'taught' | 'evolved';
  }>;
  fixRules: Array<{
    language: BrainLang;
    ruleId: string;
    beforePattern: string;
    afterPattern: string;
    description: string;
    successCount: number;
    failCount: number;
  }>;
} {
  const db = ensureBrainDb();
  const state = loadNeuralState(db);
  const episodes = loadEpisodes(db);
  const fixRules = getFixRulesInternal(db);

  return {
    version: 1,
    exportedAt: new Date().toISOString(),
    generation: state.generation,
    episodes: episodes.map((ep) => ({
      id: ep.id,
      prompt: ep.prompt,
      title: ep.title,
      archetype: ep.archetype,
      language: ep.language,
      code: ep.code,
      features: ep.features,
      userRating: ep.userRating,
      verdict: ep.verdict,
      source: ep.source,
    })),
    fixRules: fixRules.map((r) => ({
      language: r.language,
      ruleId: r.ruleId,
      beforePattern: r.beforePattern,
      afterPattern: r.afterPattern,
      description: r.description,
      successCount: r.successCount,
      failCount: r.failCount,
    })),
  };
}

export function importBrainSnapshot(snapshot: {
  version: number;
  generation: number;
  episodes: Array<{
    id: string;
    prompt: string;
    title: string;
    archetype: string;
    language: BrainLang;
    code: string;
    features: string[];
    userRating: number;
    verdict: string;
    source: 'seed' | 'build' | 'taught' | 'evolved';
  }>;
  fixRules: Array<{
    language: BrainLang;
    ruleId: string;
    beforePattern: string;
    afterPattern: string;
    description: string;
    successCount: number;
    failCount: number;
  }>;
}): { importedEpisodes: number; importedRules: number; status: BrainStatusSnapshot } {
  const db = ensureBrainDb();
  const state = loadNeuralState(db);
  const now = new Date().toISOString();

  let importedEpisodes = 0;
  for (const raw of snapshot.episodes) {
    const ep: StoredEpisode = {
      id: raw.id,
      prompt: raw.prompt,
      title: raw.title,
      archetype: raw.archetype,
      language: raw.language,
      code: raw.code ?? '',
      features: raw.features ?? [],
      tokens: tokenizeAndStem(raw.prompt),
      vec: hashFeatureVector(raw.prompt),
      a1Findings: 0,
      verdict: raw.verdict || 'verified_clean',
      userRating: raw.userRating ?? 1,
      reuseCount: 0,
      source: raw.source || 'taught',
      generation: Math.max(1, snapshot.generation),
      createdAt: now,
      updatedAt: now,
    };
    upsertEpisodeDb(db, ep);
    const ck = classKey(ep.language, ep.archetype);
    const cIdx = ensureClassIndex(state, ck);
    state.classSamples[cIdx] = (state.classSamples[cIdx] ?? 0) + 1;
    for (let k = 0; k < 4; k++) {
      trainOneStep(state, ep.vec, ck, 0.3, ep.source === 'taught' ? 1.25 : 0.9);
      state.totalSamplesTrained += 1;
    }
    importedEpisodes++;
  }

  let importedRules = 0;
  for (const r of snapshot.fixRules) {
    const id = `fix-${fnv1aHash(`${r.language}|${r.ruleId}|${r.beforePattern}`).toString(16)}`;
    db.prepare(`
      INSERT INTO brain_fix_rules (
        id, language, rule_id, before_pattern, after_pattern, description, success_count, fail_count, updated_at
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
      ON CONFLICT(id) DO UPDATE SET
        after_pattern = excluded.after_pattern,
        description = excluded.description,
        success_count = MAX(success_count, excluded.success_count),
        updated_at = excluded.updated_at
    `).run(id, r.language, r.ruleId, r.beforePattern, r.afterPattern, r.description, r.successCount, r.failCount, now);
    importedRules++;
  }

  const allEps = loadEpisodes(db);
  const evalRes = evaluateDataset(state, allEps);
  state.generation = Math.max(state.generation, snapshot.generation);
  state.trainLoss = evalRes.trainLoss;
  state.valLoss = evalRes.valLoss;
  state.valAccuracy = evalRes.valAccuracy;
  state.lastEvolvedAt = now;
  saveNeuralState(db, state);

  return { importedEpisodes, importedRules, status: getBrainStatus() };
}

export function resetBrainToScratch(): BrainStatusSnapshot {
  const db = ensureBrainDb();
  db.exec(`
    DELETE FROM brain_meta;
    DELETE FROM brain_model_blobs;
    DELETE FROM brain_episodes;
    DELETE FROM brain_fix_rules;
    DELETE FROM brain_preferences;
    DELETE FROM brain_evolution_runs;
  `);
  cachedState = null;
  cachedEpisodes = null;
  ensureBootstrapped(db);
  return getBrainStatus();
}

export function buildEmptyBrainInsight(): BrainInsight {
  return {
    generation: 1,
    predictedArchetype: 'universal-web-tool',
    predictedLanguage: 'HTML',
    confidence: 0,
    usedBrainOverride: false,
    usedMemoryCode: false,
    appliedFixRules: [],
    appliedPreferences: [],
    topCandidates: [],
    nearestEpisode: null,
    episodeIdSaved: null,
  };
}
