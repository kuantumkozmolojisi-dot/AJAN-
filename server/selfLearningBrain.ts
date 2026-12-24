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
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { resolveWritableDataPath } from './writableDataPath.ts';
import { teachOpenTextAndTrain, generateWithTransformer } from './transformerEngine.ts';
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
let cachedSemanticMlp: SemanticMlpState | null = null;
let cachedConceptEntries: CachedConceptEntry[] | null = null;
let cachedFacts: KnowledgeFactRecord[] | null = null;

function invalidateOpenLearningCaches(): void {
  cachedSemanticMlp = null;
  cachedConceptEntries = null;
  cachedFacts = null;
}

function resolveBrainDbPath(): string {
  return resolveWritableDataPath('BRAIN_DB_PATH', 'self_brain.db');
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
    invalidateOpenLearningCaches();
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

    CREATE TABLE IF NOT EXISTS brain_concepts (
      id TEXT PRIMARY KEY,
      input_text TEXT NOT NULL,
      answer_text TEXT NOT NULL,
      category TEXT NOT NULL,
      tokens_json TEXT NOT NULL,
      vec_json TEXT NOT NULL,
      proto_weights_json TEXT NOT NULL,
      trained_count INTEGER NOT NULL DEFAULT 1,
      last_loss REAL NOT NULL DEFAULT 0,
      created_at TEXT NOT NULL,
      updated_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_concept_cat ON brain_concepts(category);

    CREATE TABLE IF NOT EXISTS brain_concept_embeddings (
      concept_id TEXT PRIMARY KEY,
      embed_json TEXT NOT NULL,
      updated_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS brain_semantic_mlp (
      id TEXT PRIMARY KEY,
      w1 BLOB NOT NULL,
      w2 BLOB NOT NULL,
      train_steps INTEGER NOT NULL DEFAULT 0,
      updated_at TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS brain_facts (
      id TEXT PRIMARY KEY,
      subject TEXT NOT NULL,
      subject_norm TEXT NOT NULL,
      relation TEXT NOT NULL,
      object TEXT NOT NULL,
      object_norm TEXT NOT NULL,
      confidence REAL NOT NULL DEFAULT 0.92,
      evidence_text TEXT NOT NULL,
      source_concept_id TEXT,
      created_at TEXT NOT NULL,
      updated_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_facts_subj ON brain_facts(subject_norm);
    CREATE INDEX IF NOT EXISTS idx_facts_rel ON brain_facts(relation);
    CREATE INDEX IF NOT EXISTS idx_facts_obj ON brain_facts(object_norm);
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
  invalidateOpenLearningCaches();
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

  db.exec('BEGIN IMMEDIATE;');
  try {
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
    db.exec('COMMIT;');
  } catch (err) {
    try {
      db.exec('ROLLBACK;');
    } catch {
      // ignore rollback error
    }
    throw err;
  }

  cachedState = state;
  cachedEpisodes = null;
  invalidateOpenLearningCaches();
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
    DELETE FROM brain_concepts;
    DELETE FROM brain_concept_embeddings;
    DELETE FROM brain_semantic_mlp;
    DELETE FROM brain_facts;
  `);
  cachedState = null;
  cachedEpisodes = null;
  invalidateOpenLearningCaches();
  ensureBootstrapped(db);
  return getBrainStatus();
}

// --- 6. Açık Uçlu Kavram Öğrenici + Bilgi Çizgesi + Çok Adımlı Çıkarım ---

export type KnowledgeRelation =
  | 'IS_A'
  | 'HAS_PROPERTY'
  | 'CONTAINS'
  | 'CAUSES'
  | 'HAS_PART'
  | 'USED_FOR'
  | 'LOCATED_IN'
  | 'DEPENDS_ON'
  | 'GENERAL';

export interface KnowledgeFactRecord {
  id: string;
  subject: string;
  subjectNorm: string;
  relation: KnowledgeRelation;
  object: string;
  objectNorm: string;
  confidence: number;
  evidenceText: string;
  sourceConceptId: string | null;
  createdAt: string;
  updatedAt: string;
}

export interface InferredFact {
  subject: string;
  subjectNorm: string;
  relation: KnowledgeRelation;
  object: string;
  objectNorm: string;
  hops: number;
  confidence: number;
  chain: string[];
  sourceFactIds: string[];
}

export interface OpenConceptRecord {
  id: string;
  inputText: string;
  answerText: string;
  category: string;
  trainedCount: number;
  lastLoss: number;
  createdAt: string;
  updatedAt: string;
}

interface CachedConceptEntry {
  id: string;
  inputText: string;
  answerText: string;
  category: string;
  trainedCount: number;
  lastLoss: number;
  createdAt: string;
  updatedAt: string;
  xVec: SparseVector;
  protoDense: Float64Array;
  embed: Float64Array | null;
}

interface StoredConceptRow {
  id: string;
  input_text: string;
  answer_text: string;
  category: string;
  tokens_json: string;
  vec_json: string;
  proto_weights_json: string;
  trained_count: number;
  last_loss: number;
  created_at: string;
  updated_at: string;
}

function sparseVecNorm(vec: SparseVector): number {
  let sq = 0;
  for (let i = 0; i < vec.values.length; i++) sq += vec.values[i] * vec.values[i];
  return Math.sqrt(sq);
}

function dotSparseDense(sparse: SparseVector, dense: Float64Array): number {
  let s = 0;
  for (let i = 0; i < sparse.indices.length; i++) {
    s += sparse.values[i] * dense[sparse.indices[i]];
  }
  return s;
}

function cosineSparseDense(sparse: SparseVector, dense: Float64Array): number {
  let dSq = 0;
  for (let i = 0; i < dense.length; i++) dSq += dense[i] * dense[i];
  const sNorm = sparseVecNorm(sparse);
  const dNorm = Math.sqrt(dSq);
  if (sNorm < 1e-8 || dNorm < 1e-8) return 0;
  return dotSparseDense(sparse, dense) / (sNorm * dNorm);
}

function sparseToDense64(vec: SparseVector): Float64Array {
  const arr = new Float64Array(FEATURE_DIM);
  for (let i = 0; i < vec.indices.length; i++) {
    const idx = vec.indices[i];
    if (idx >= 0 && idx < FEATURE_DIM) arr[idx] = vec.values[i];
  }
  return arr;
}

function dense64ToSparse(arr: Float64Array, maxNonZero = 256): SparseVector {
  const entries: Array<{ idx: number; val: number; abs: number }> = [];
  for (let i = 0; i < arr.length; i++) {
    const v = arr[i];
    if (Math.abs(v) > 1e-5) entries.push({ idx: i, val: v, abs: Math.abs(v) });
  }
  entries.sort((a, b) => b.abs - a.abs);
  const kept = entries.slice(0, maxNonZero).sort((a, b) => a.idx - b.idx);
  return {
    indices: kept.map((e) => e.idx),
    values: kept.map((e) => Number(e.val.toFixed(6))),
  };
}

function normalizeTrText(s: string): string {
  return s
    .trim()
    .toLowerCase()
    .replace(/[çğıöşü]/g, (c) => TR_CHAR_MAP[c] ?? c)
    .replace(/[^a-z0-9\s]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

// --- 7b. Gerçek 2-Katmanlı Sinirsel Anlamsal Kodlayıcı (SiLU MLP + Analitik Backprop + Genelleme Kanıtı) ---

const SEMANTIC_HIDDEN_DIM = 32;
const SEMANTIC_EMBED_DIM = 32;

interface SemanticMlpState {
  w1: Float64Array; // [SEMANTIC_HIDDEN_DIM * FEATURE_DIM]
  w2: Float64Array; // [SEMANTIC_EMBED_DIM * SEMANTIC_HIDDEN_DIM]
  trainSteps: number;
}

function deterministicUnitSeed(seedStr: string, dim: number): Float64Array {
  const arr = new Float64Array(dim);
  let state = fnv1aHash(seedStr) || 1337;
  let sq = 0;
  for (let i = 0; i < dim; i++) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    const v = (state / 0xffffffff) * 2 - 1;
    arr[i] = v;
    sq += v * v;
  }
  const inv = 1 / Math.max(Math.sqrt(sq), 1e-8);
  for (let i = 0; i < dim; i++) arr[i] *= inv;
  return arr;
}

function deterministicSparseBackground(seedNum: number): SparseVector {
  let state = (0x9e3779b9 ^ Math.imul(seedNum + 1, 2654435761)) >>> 0;
  const k = 24;
  const indices: number[] = [];
  const values: number[] = [];
  const used = new Set<number>();
  const val = 1 / Math.sqrt(k);
  while (indices.length < k) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    const idx = state % FEATURE_DIM;
    if (!used.has(idx)) {
      used.add(idx);
      indices.push(idx);
      values.push((state & 1) === 0 ? val : -val);
    }
  }
  return { indices, values };
}

function initSemanticMlp(): SemanticMlpState {
  const w1 = new Float64Array(SEMANTIC_HIDDEN_DIM * FEATURE_DIM);
  const w2 = new Float64Array(SEMANTIC_EMBED_DIM * SEMANTIC_HIDDEN_DIM);

  let s = 0x51a7b3c9;
  const nextGauss = () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    const u1 = Math.max(1e-7, s / 0xffffffff);
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    const u2 = s / 0xffffffff;
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };

  const scale1 = 1 / Math.sqrt(SEMANTIC_HIDDEN_DIM);
  for (let i = 0; i < w1.length; i++) w1[i] = nextGauss() * scale1;
  const scale2 = 1 / Math.sqrt(SEMANTIC_HIDDEN_DIM);
  for (let i = 0; i < w2.length; i++) w2[i] = nextGauss() * scale2;

  return { w1, w2, trainSteps: 0 };
}

function loadSemanticMlp(db: DatabaseSync): SemanticMlpState {
  if (cachedSemanticMlp) return cachedSemanticMlp;
  const row = db
    .prepare('SELECT w1, w2, train_steps FROM brain_semantic_mlp WHERE id = ?')
    .get('default') as { w1: Uint8Array; w2: Uint8Array; train_steps: number } | undefined;
  if (!row) {
    cachedSemanticMlp = initSemanticMlp();
    return cachedSemanticMlp;
  }
  const expected1 = SEMANTIC_HIDDEN_DIM * FEATURE_DIM;
  const expected2 = SEMANTIC_EMBED_DIM * SEMANTIC_HIDDEN_DIM;
  const f1 = new Float32Array(row.w1.buffer, row.w1.byteOffset, row.w1.byteLength / 4);
  const f2 = new Float32Array(row.w2.buffer, row.w2.byteOffset, row.w2.byteLength / 4);
  if (f1.length === expected1 && f2.length === expected2) {
    cachedSemanticMlp = {
      w1: Float64Array.from(f1),
      w2: Float64Array.from(f2),
      trainSteps: row.train_steps ?? 0,
    };
    return cachedSemanticMlp;
  }
  cachedSemanticMlp = initSemanticMlp();
  return cachedSemanticMlp;
}

function saveSemanticMlp(db: DatabaseSync, mlp: SemanticMlpState): void {
  const f1 = Float32Array.from(mlp.w1);
  const f2 = Float32Array.from(mlp.w2);
  const b1 = Buffer.from(f1.buffer, f1.byteOffset, f1.byteLength);
  const b2 = Buffer.from(f2.buffer, f2.byteOffset, f2.byteLength);
  db.prepare(
    `INSERT INTO brain_semantic_mlp (id, w1, w2, train_steps, updated_at)
     VALUES (?, ?, ?, ?, ?)
     ON CONFLICT(id) DO UPDATE SET
       w1 = excluded.w1,
       w2 = excluded.w2,
       train_steps = excluded.train_steps,
       updated_at = excluded.updated_at`
  ).run('default', b1, b2, mlp.trainSteps, new Date().toISOString());
  cachedSemanticMlp = mlp;
}

function loadConceptEntries(db: DatabaseSync): CachedConceptEntry[] {
  if (cachedConceptEntries) return cachedConceptEntries;
  const rows = db
    .prepare(
      `SELECT c.*, e.embed_json
       FROM brain_concepts c
       LEFT JOIN brain_concept_embeddings e ON e.concept_id = c.id
       ORDER BY c.updated_at DESC`
    )
    .all() as unknown as Array<StoredConceptRow & { embed_json: string | null }>;

  cachedConceptEntries = rows.map((r) => ({
    id: r.id,
    inputText: r.input_text,
    answerText: r.answer_text,
    category: r.category,
    trainedCount: r.trained_count,
    lastLoss: r.last_loss,
    createdAt: r.created_at,
    updatedAt: r.updated_at,
    xVec: JSON.parse(r.vec_json) as SparseVector,
    protoDense: sparseToDense64(JSON.parse(r.proto_weights_json) as SparseVector),
    embed: r.embed_json ? Float64Array.from(JSON.parse(r.embed_json) as number[]) : null,
  }));
  return cachedConceptEntries;
}

function loadFacts(db: DatabaseSync): KnowledgeFactRecord[] {
  if (cachedFacts) return cachedFacts;
  const rows = db
    .prepare(
      `SELECT id, subject, subject_norm AS subjectNorm, relation, object, object_norm AS objectNorm,
              confidence, evidence_text AS evidenceText, source_concept_id AS sourceConceptId,
              created_at AS createdAt, updated_at AS updatedAt
       FROM brain_facts
       ORDER BY updated_at DESC`
    )
    .all() as unknown as KnowledgeFactRecord[];
  cachedFacts = rows;
  return cachedFacts;
}

interface SemanticForwardCache {
  z1: Float64Array;
  sig1: Float64Array;
  h1: Float64Array;
  u: Float64Array;
  uNorm: number;
  embed: Float64Array;
}

function forwardSemanticMlp(mlp: SemanticMlpState, x: SparseVector): SemanticForwardCache {
  const z1 = new Float64Array(SEMANTIC_HIDDEN_DIM);
  const sig1 = new Float64Array(SEMANTIC_HIDDEN_DIM);
  const h1 = new Float64Array(SEMANTIC_HIDDEN_DIM);

  for (let h = 0; h < SEMANTIC_HIDDEN_DIM; h++) {
    let sum = 0;
    const rowOff = h * FEATURE_DIM;
    for (let i = 0; i < x.indices.length; i++) {
      sum += mlp.w1[rowOff + x.indices[i]] * x.values[i];
    }
    z1[h] = sum;
    const s = 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, sum))));
    sig1[h] = s;
    h1[h] = sum * s; // SiLU(z) = z * sigmoid(z)
  }

  const u = new Float64Array(SEMANTIC_EMBED_DIM);
  let sq = 0;
  for (let o = 0; o < SEMANTIC_EMBED_DIM; o++) {
    let sum = 0;
    const rowOff = o * SEMANTIC_HIDDEN_DIM;
    for (let h = 0; h < SEMANTIC_HIDDEN_DIM; h++) {
      sum += mlp.w2[rowOff + h] * h1[h];
    }
    u[o] = sum;
    sq += sum * sum;
  }

  const uNorm = Math.max(Math.sqrt(sq), 1e-8);
  const inv = 1 / uNorm;
  const embed = new Float64Array(SEMANTIC_EMBED_DIM);
  for (let o = 0; o < SEMANTIC_EMBED_DIM; o++) {
    embed[o] = u[o] * inv;
  }

  return { z1, sig1, h1, u, uNorm, embed };
}

function dotDense(a: Float64Array, b: Float64Array): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function normalizeDenseInPlace(v: Float64Array): void {
  let sq = 0;
  for (let i = 0; i < v.length; i++) sq += v[i] * v[i];
  const inv = 1 / Math.max(Math.sqrt(sq), 1e-8);
  for (let i = 0; i < v.length; i++) v[i] *= inv;
}

function backpropThroughEncoder(
  mlp: SemanticMlpState,
  x: SparseVector,
  fwd: SemanticForwardCache,
  dEmbed: Float64Array,
  lr: number
): void {
  // L2-normalizasyon Jacobian'ı: dL/du = (dL/de - (dL/de · e) e) / ||u||
  const dotDe = dotDense(dEmbed, fwd.embed);
  const dU = new Float64Array(SEMANTIC_EMBED_DIM);
  const invNorm = 1 / fwd.uNorm;
  for (let o = 0; o < SEMANTIC_EMBED_DIM; o++) {
    dU[o] = (dEmbed[o] - dotDe * fwd.embed[o]) * invNorm;
  }

  const dH1 = new Float64Array(SEMANTIC_HIDDEN_DIM);
  for (let o = 0; o < SEMANTIC_EMBED_DIM; o++) {
    const du = dU[o];
    const rowOff = o * SEMANTIC_HIDDEN_DIM;
    for (let h = 0; h < SEMANTIC_HIDDEN_DIM; h++) {
      dH1[h] += mlp.w2[rowOff + h] * du;
      mlp.w2[rowOff + h] -= lr * (du * fwd.h1[h] + 2e-4 * mlp.w2[rowOff + h]);
    }
  }

  for (let h = 0; h < SEMANTIC_HIDDEN_DIM; h++) {
    const s = fwd.sig1[h];
    const dSilu = s + fwd.z1[h] * s * (1 - s);
    const dZ1 = dH1[h] * dSilu;
    const rowOff = h * FEATURE_DIM;
    for (let i = 0; i < x.indices.length; i++) {
      const idx = x.indices[i];
      mlp.w1[rowOff + idx] -= lr * (dZ1 * x.values[i] + 1e-4 * mlp.w1[rowOff + idx]);
    }
  }
}

function backpropSemanticContrastiveStep(params: {
  mlp: SemanticMlpState;
  xPos: SparseVector;
  targetVec: Float64Array;
  negSparseVecs: SparseVector[];
  negTargetVecs: Float64Array[];
  lr: number;
  updateTarget: boolean;
}): number {
  const { mlp, xPos, targetVec, negSparseVecs, negTargetVecs, lr, updateTarget } = params;
  const fwdPos = forwardSemanticMlp(mlp, xPos);
  const simPos = dotDense(fwdPos.embed, targetVec);

  // Pozitif hizalama: L_pos = log(1 + exp(6 * (0.92 - simPos)))
  const posMargin = 6 * (0.92 - simPos);
  const posLoss = posMargin > 20 ? posMargin : Math.log1p(Math.exp(posMargin));
  const dPosWeight = -6 / (1 + Math.exp(-Math.max(-30, Math.min(30, posMargin))));

  const dEmbedPos = new Float64Array(SEMANTIC_EMBED_DIM);
  for (let o = 0; o < SEMANTIC_EMBED_DIM; o++) {
    dEmbedPos[o] = dPosWeight * targetVec[o];
  }

  let negLossSum = 0;
  if (negTargetVecs.length > 0) {
    const negScale = 0.65 / negTargetVecs.length;
    for (const nv of negTargetVecs) {
      const sn = dotDense(fwdPos.embed, nv);
      const negMargin = 6 * (sn - 0.05);
      negLossSum += negMargin > 20 ? negMargin : Math.log1p(Math.exp(negMargin));
      const dNegWeight = (6 * negScale) / (1 + Math.exp(-Math.max(-30, Math.min(30, negMargin))));
      for (let o = 0; o < SEMANTIC_EMBED_DIM; o++) {
        dEmbedPos[o] += dNegWeight * nv[o];
      }
    }
    negLossSum *= negScale;
  }

  backpropThroughEncoder(mlp, xPos, fwdPos, dEmbedPos, lr);

  // Karşıt itme (background & diğer örneklerin encoder çıktısı bu kavrama yaklaşmasın!)
  if (negSparseVecs.length > 0) {
    const bgScale = 0.75 / negSparseVecs.length;
    for (const nx of negSparseVecs) {
      const fwdNeg = forwardSemanticMlp(mlp, nx);
      const sn = dotDense(fwdNeg.embed, targetVec);
      if (sn > 0.0) {
        const bgMargin = 6 * sn;
        const dBgWeight = (6 * bgScale) / (1 + Math.exp(-Math.max(-30, Math.min(30, bgMargin))));
        const dEmbedNeg = new Float64Array(SEMANTIC_EMBED_DIM);
        for (let o = 0; o < SEMANTIC_EMBED_DIM; o++) {
          dEmbedNeg[o] = dBgWeight * targetVec[o];
        }
        backpropThroughEncoder(mlp, nx, fwdNeg, dEmbedNeg, lr * 0.7);
      }
    }
  }

  if (updateTarget) {
    for (let o = 0; o < SEMANTIC_EMBED_DIM; o++) {
      targetVec[o] -= lr * 0.65 * dPosWeight * fwdPos.embed[o];
    }
    normalizeDenseInPlace(targetVec);
  }

  mlp.trainSteps += 1;
  return posLoss + negLossSum;
}

function buildConceptParaphraseProbe(input: string, category: string): string {
  const stop = new Set(['nedir', 'nasil', 'neden', 'kimdir', 'hangi', 'ne', 'demek', 'hakkinda', 'bir', 've', 'ile', 'bu', 'what', 'is', 'the', 'a', 'an']);
  const foldedTokens = foldTurkish(input)
    .split(/[\s,.;:!?()[\]{}"'`/\\|=<>-]+/)
    .map((t) => t.trim())
    .filter((t) => t.length >= 2 && !stop.has(t));
  const core = foldedTokens.length > 0 ? foldedTokens : [foldTurkish(input) || 'kavram'];
  if (core.length >= 2) {
    const rotated = [...core.slice(1), core[0]];
    return `${rotated.join(' ')} tanimi ozeti`;
  }
  const catTok = foldTurkish(category).split(/\s+/).filter((t) => t.length >= 2 && t !== core[0])[0];
  return catTok ? `${catTok} icinde ${core[0]} aciklamasi` : `${core[0]} ozet aciklamasi`;
}

// --- 7c. Türkçe / İngilizce Bilgi Üçlüsü Çıkarımı ve Çok Adımlı Çıkarım Motoru ---

const RELATION_LABELS_TR: Record<KnowledgeRelation, string> = {
  IS_A: 'tür',
  HAS_PROPERTY: 'özellik',
  CONTAINS: 'içerir',
  CAUSES: 'etki',
  HAS_PART: 'parça',
  USED_FOR: 'amaç',
  LOCATED_IN: 'konum',
  DEPENDS_ON: 'bağımlılık',
  GENERAL: 'bilgi',
};

const COLOR_WORDS = new Set([
  'kirmizi',
  'yesil',
  'mavi',
  'sari',
  'mor',
  'turuncu',
  'pembe',
  'beyaz',
  'siyah',
  'gri',
  'kahverengi',
  'lacivert',
  'bordo',
  'red',
  'green',
  'blue',
  'yellow',
  'purple',
  'orange',
  'pink',
  'white',
  'black',
]);

const KNOWN_ADJECTIVE_HINTS = new Set([
  ...COLOR_WORDS,
  'tatli',
  'eksi',
  'aci',
  'tuzlu',
  'sulu',
  'sert',
  'yumusak',
  'buyuk',
  'kucuk',
  'uzun',
  'kisa',
  'hizli',
  'yavas',
  'sicak',
  'soguk',
  'canli',
  'dogal',
  'saglikli',
  'faydali',
  'zararli',
  'guclu',
  'zayif',
  'hafif',
  'agir',
  'parlak',
  'mat',
  'yuvarlak',
  'taze',
  'kuru',
  'yuksek',
  'alcak',
  'akilli',
  'basit',
  'karmasik',
  'sevimli',
  'evcil',
  'vahsi',
  'sweet',
  'sour',
  'bitter',
  'fresh',
  'healthy',
  'fast',
  'slow',
  'big',
  'small',
  'hot',
  'cold',
]);

const TR_STOP_QUERY = new Set([
  'ne',
  'nedir',
  'neler',
  'nelerdir',
  'nasil',
  'neden',
  'kimdir',
  'kimler',
  'hangi',
  'hangisi',
  'hangileri',
  'mi',
  'mu',
  'var',
  'yok',
  'bir',
  've',
  'ile',
  'bu',
  'su',
  'o',
  'icin',
  'gibi',
  'kadar',
  'olan',
  'ozellik',
  'ozelligi',
  'ozellikleri',
  'ortak',
  'fark',
  'farki',
  'benzer',
  'arasindaki',
  'ikisi',
  'hakkinda',
  'soyle',
  'anlat',
  'acikla',
  'demek',
  'what',
  'is',
  'are',
  'does',
  'do',
  'can',
  'which',
  'the',
  'a',
  'an',
  'common',
  'between',
  'and',
]);

function foldTrClean(s: string): string {
  return s
    .trim()
    .toLocaleLowerCase('tr-TR')
    .replace(/[çğıöşü]/g, (c) => TR_CHAR_MAP[c] ?? c)
    .replace(/[’'`"“”]/g, '')
    .replace(/[^a-z0-9\s]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

function normalizeTrWord(raw: string): string {
  let w = foldTrClean(raw);
  if (!w || w.length <= 3) return w;

  // Ekleri sırayla temizle (kopula -> iyelik/çoğul -> hâl eki -> yumuşama düzeltmesi)
  const copulas = ['dir', 'tir'];
  for (const c of copulas) {
    if (w.length > 5 && w.endsWith(c)) {
      w = w.slice(0, -c.length);
      break;
    }
  }
  const plurals = ['lari', 'leri', 'lar', 'ler'];
  for (const p of plurals) {
    if (w.length - p.length >= 3 && w.endsWith(p)) {
      w = w.slice(0, -p.length);
      break;
    }
  }
  // Belirtme/yönelme/bulunma/ayrılma/ilgi
  const cases = ['indan', 'inden', 'undan', 'unden', 'inin', 'unun', 'dan', 'den', 'tan', 'ten', 'nin', 'nun', 'yla', 'yle', 'da', 'de', 'ta', 'te', 'ya', 'ye', 'yi', 'yu', 'ni', 'nu'];
  for (const cs of cases) {
    if (w.length - cs.length >= 3 && w.endsWith(cs)) {
      w = w.slice(0, -cs.length);
      break;
    }
  }
  // Tek ünlü belirtme eki (-i/-u) sadece uzun gövdelerde (ör. vitamini -> vitamin, bagisikligi -> bagisiklik)
  if (w.length >= 5 && (w.endsWith('i') || w.endsWith('u'))) {
    const stem = w.slice(0, -1);
    const keepVowelEnd = new Set(['kirmiz', 'yesil', 'tatl', 'ekş', 'eks', 'sar', 'mav', 'meyv', 'sebz', 'ked', 'bilg', 'enerj', 'teknoloj', 'kavram', 'kalit', 'kapasit', 'yontem']);
    if (!keepVowelEnd.has(stem) && stem.endsWith('g')) {
      w = `${stem.slice(0, -1)}k`; // bagisiklig -> bagisiklik, reng -> renk
    } else if (stem.length >= 6 && !stem.endsWith('l') && !stem.endsWith('t') && !stem.endsWith('m') && !stem.endsWith('s') && !stem.endsWith('d') && !stem.endsWith('z') && !stem.endsWith('v')) {
      w = stem;
    } else if (stem === 'vitamin' || stem === 'protein' || stem === 'mineral' || stem === 'oksijen' || stem === 'hidrojen' || stem === 'karbon' || stem === 'elektron' || stem === 'proton' || stem === 'notron' || stem === 'enerji' || stem === 'besin') {
      w = stem;
    }
  }
  // Ünlü düşmüş/yumuşamış kısa sonlar
  if (w.endsWith('igi') || w.endsWith('ugu')) w = `${w.slice(0, -2)}k`;
  if (w === 'bagisiklig') w = 'bagisiklik';
  if (w === 'reng') w = 'renk';
  if (w === 'agac') w = 'agac';
  if (w === 'icerir' || w === 'iceriyor' || w === 'iceren' || w === 'icerme') w = 'icer';
  if (w === 'guclendirir' || w === 'guclendiriyor' || w === 'guclendiren' || w === 'guclendirme') w = 'guclendir';
  if (w === 'artirir' || w === 'artiriyor' || w === 'artiran' || w === 'artirma') w = 'artir';
  if (w === 'destekler' || w === 'destekliyor' || w === 'destekleyen') w = 'destekle';
  if (w === 'saglar' || w === 'sagliyor' || w === 'saglayan') w = 'sagla';
  if (w === 'korur' || w === 'koruyor' || w === 'koruyan') w = 'koru';
  if (w === 'azaltir' || w === 'azaltiyor' || w === 'azaltan') w = 'azalt';
  if (w === 'engeller' || w === 'engelliyor' || w === 'engelleyen') w = 'engelle';
  if (w === 'iyilestirir' || w === 'iyilestiriyor' || w === 'iyilestiren') w = 'iyilestir';
  if (w === 'gelistirir' || w === 'gelistiriyor' || w === 'gelistiren') w = 'gelistir';
  if (w === 'urettirir' || w === 'uretir' || w === 'uretiyor' || w === 'ureten') w = 'uret';
  if (w === 'hizlandirir' || w === 'hizlandiriyor' || w === 'hizlandiran') w = 'hizlandir';
  if (w === 'yavaslatir' || w === 'yavaslatiyor' || w === 'yavaslatan') w = 'yavaslat';
  if (w === 'dusurur' || w === 'dusuruyor' || w === 'dusuren') w = 'dusur';
  if (w === 'besler' || w === 'besliyor' || w === 'besleyen') w = 'besle';
  if (w === 'bulunur' || w === 'bulunuyor') w = 'bulun';
  if (w === 'yasar' || w === 'yasiyor') w = 'yasa';
  if (w === 'kullanilir' || w === 'kullaniliyor') w = 'kullanil';
  if (w === 'contains' || w === 'contain') w = 'icer';
  if (w === 'boosts' || w === 'strengthens' || w === 'boost' || w === 'strengthen') w = 'guclendir';
  return w;
}

function normalizeEntityTerm(raw: string): string {
  const words = foldTrClean(raw)
    .split(' ')
    .filter((w) => w.length > 0 && w !== 'bir' && w !== 'the' && w !== 'a' && w !== 'an');
  return words.map((w) => normalizeTrWord(w)).join(' ').trim();
}

function cleanDisplayTerm(raw: string): string {
  return raw
    .trim()
    .replace(/^[.,;:!?\s-]+|[.,;:!?\s-]+$/g, '')
    .replace(/\s+/g, ' ')
    .trim();
}

function stripTrCopulaDisplay(raw: string): string {
  const cleaned = cleanDisplayTerm(raw);
  const lower = cleaned.toLocaleLowerCase('tr-TR');
  const copulaSuffixes = ['dır', 'dir', 'dur', 'dür', 'tır', 'tir', 'tur', 'tür', 'ydır', 'ydir', 'ydur', 'ydür'];
  for (const suf of copulaSuffixes) {
    if (lower.length - suf.length >= 2 && lower.endsWith(suf)) {
      return cleaned.slice(0, cleaned.length - suf.length).replace(/['’]$/, '').trim();
    }
  }
  return cleaned;
}

function stripTrPluralDisplay(raw: string): string {
  const cleaned = cleanDisplayTerm(raw);
  const words = cleaned.split(/\s+/);
  if (words.length !== 1) return cleaned;
  const w = words[0];
  const lower = w.toLocaleLowerCase('tr-TR');
  if (lower.length > 5 && (lower.endsWith('lar') || lower.endsWith('ler'))) {
    return w.slice(0, -3);
  }
  return cleaned;
}

function splitCoordinatedList(raw: string): string[] {
  const cleaned = cleanDisplayTerm(raw);
  if (!cleaned) return [];
  return cleaned
    .split(/\s*(?:,|\s+ve\s+|\s+ile\s+|\s+and\s+)\s*/i)
    .map((p) => cleanDisplayTerm(p))
    .filter((p) => p.length >= 2 && p.length <= 60);
}

interface ExtractedTriple {
  subject: string;
  subjectNorm: string;
  relation: KnowledgeRelation;
  object: string;
  objectNorm: string;
  confidence: number;
  evidenceText: string;
}

function pushTriple(
  out: ExtractedTriple[],
  seen: Set<string>,
  subjectRaw: string,
  relation: KnowledgeRelation,
  objectRaw: string,
  evidenceText: string,
  confidence = 0.92
): void {
  const subjectDisp = stripTrPluralDisplay(cleanDisplayTerm(subjectRaw)).toLocaleLowerCase('tr-TR');
  const objectDisp = stripTrCopulaDisplay(cleanDisplayTerm(objectRaw)).toLocaleLowerCase('tr-TR');
  const subjectNorm = normalizeEntityTerm(subjectDisp);
  const objectNorm = normalizeEntityTerm(objectDisp);
  if (
    !subjectNorm ||
    !objectNorm ||
    subjectNorm.length < 2 ||
    objectNorm.length < 2 ||
    subjectNorm === objectNorm ||
    subjectNorm.split(' ').length > 5 ||
    objectNorm.split(' ').length > 8
  ) {
    return;
  }
  const key = `${subjectNorm}|${relation}|${objectNorm}`;
  if (seen.has(key)) return;
  seen.add(key);
  out.push({
    subject: subjectDisp,
    subjectNorm,
    relation,
    object: objectDisp,
    objectNorm,
    confidence,
    evidenceText: evidenceText.trim().slice(0, 220),
  });
}

function extractFallbackSubjectFromQuestion(input: string): string | null {
  const cleaned = cleanDisplayTerm(input).replace(/\?+$/, '').trim();
  const stripped = cleaned
    .replace(/\b(nedir|nelerdir|nasil|nasıl|neden|kimdir|ne demek|hakkinda|hakkında|ozellikleri|özellikleri|what is|who is|define|explain)\b/gi, '')
    .replace(/\s+/g, ' ')
    .trim();
  if (stripped.length >= 2 && stripped.split(/\s+/).length <= 4) {
    return stripped;
  }
  return null;
}

export function extractKnowledgeTriples(text: string, fallbackSubject?: string | null): ExtractedTriple[] {
  const out: ExtractedTriple[] = [];
  const seen = new Set<string>();
  const sentences = text
    .split(/[.!?;\n]+/)
    .map((s) => s.trim())
    .filter((s) => s.length >= 3);

  const fallbackDisp = fallbackSubject ? cleanDisplayTerm(fallbackSubject) : null;

  for (const rawSentence of sentences) {
    const sentence = rawSentence.replace(/\s+/g, ' ').trim();
    const lower = sentence.toLocaleLowerCase('tr-TR');

    // 1. "<özne>'nin rengi/tadı/özelliği <değer>dır"
    const genPropMatch = sentence.match(
      /^(.+?)(?:['’]?(?:nın|nin|nun|nün|ın|in|un|ün))\s+(rengi|tadı|tadi|kokusu|şekli|sekli|türü|turu|sınıfı|sinifi|kaynağı|kaynagi)\s+(.+)$/i
    );
    if (genPropMatch) {
      const subj = genPropMatch[1];
      const attr = foldTrClean(genPropMatch[2]);
      const val = stripTrCopulaDisplay(genPropMatch[3]);
      if (attr === 'turu' || attr === 'sinifi') {
        pushTriple(out, seen, subj, 'IS_A', val, sentence, 0.94);
      } else {
        for (const item of splitCoordinatedList(val)) {
          pushTriple(out, seen, subj, 'HAS_PROPERTY', item, sentence, 0.94);
        }
      }
      continue;
    }

    // 2. Türkçe içerir / barındırır / sahiptir / taşır
    const containsMatch = sentence.match(
      /^(.+?)\s+(.+?)\s+(içerir|icerir|barındırır|barindirir|taşır|tasir|sahiptir|zengindir|kapsar|ihtiva eder)$/i
    );
    if (containsMatch) {
      const subj = containsMatch[1];
      const objs = splitCoordinatedList(containsMatch[2].replace(/\b(bol|zengin|yuksek|yüksek|cesitli|çeşitli|birçok|bircok)\b/gi, '').trim());
      for (const o of objs) {
        pushTriple(out, seen, subj, 'CONTAINS', o, sentence, 0.95);
      }
      continue;
    }

    // 3. Türkçe neden olur / yol açar
    const causesPhraseMatch = sentence.match(
      /^(.+?)\s+(.+?)(?:['’]?(?:ya|ye|a|e))?\s+(neden olur|yol açar|yol acar|sebep olur)$/i
    );
    if (causesPhraseMatch) {
      const subj = causesPhraseMatch[1];
      const objs = splitCoordinatedList(causesPhraseMatch[2]);
      for (const o of objs) {
        pushTriple(out, seen, subj, 'CAUSES', o, sentence, 0.94);
      }
      continue;
    }

    // 4. Türkçe etki fiilleri (güçlendirir, artırır, sağlar, destekler, korur, azaltır, vb.)
    const effectMatch = sentence.match(
      /^(.+?)\s+(.+?)\s+(güçlendirir|guclendirir|artırır|artirir|destekler|korur|iyileştirir|iyilestirir|geliştirir|gelistirir|azaltır|azaltir|engeller|düşürür|dusurur|hızlandırır|hizlandirir|yavaşlatır|yavaslatir|sağlar|saglar|besler|üretir|uretir|oluşturur|olusturur|temizler|yeniler|dengeler|önler|onler)$/i
    );
    if (effectMatch) {
      const subj = effectMatch[1];
      const targetObj = cleanDisplayTerm(effectMatch[2]);
      const verb = cleanDisplayTerm(effectMatch[3]).toLocaleLowerCase('tr-TR');
      if (targetObj.length >= 2) {
        const objPhrase = `${targetObj} ${verb}`;
        pushTriple(out, seen, subj, 'CAUSES', objPhrase, sentence, 0.93);
      }
      continue;
    }

    // 5. Türkçe kullanılır / işe yarar
    const usedForMatch = sentence.match(
      /^(.+?)\s+(.+?)\s+(?:için|icin|amacıyla|amaciyla)\s+(kullanılır|kullanilir|gereklidir|faydalıdır|faydalidir|işe yarar|ise yarar)$/i
    );
    if (usedForMatch) {
      pushTriple(out, seen, usedForMatch[1], 'USED_FOR', usedForMatch[2], sentence, 0.92);
      continue;
    }

    // 6. Türkçe konum (bulunur, yaşar, yer alır, yetişir)
    const locMatch = sentence.match(
      /^(.+?)\s+(.+?)(?:['’]?(?:da|de|ta|te))\s+(bulunur|yaşar|yasar|yer alır|yer alir|yetişir|yetisir|üretilir|uretilir)$/i
    );
    if (locMatch) {
      pushTriple(out, seen, locMatch[1], 'LOCATED_IN', locMatch[2], sentence, 0.92);
      continue;
    }

    // 7. Türkçe bağımlılık (gerektirir, ihtiyaç duyar, bağlıdır)
    const depMatch = sentence.match(
      /^(.+?)\s+(.+?)(?:['’]?(?:ya|ye|a|e))?\s+(gerektirir|ihtiyaç duyar|ihtiyac duyar|bağlıdır|baglidir)$/i
    );
    if (depMatch) {
      pushTriple(out, seen, depMatch[1], 'DEPENDS_ON', depMatch[2], sentence, 0.92);
      continue;
    }

    // 8. Türkçe parça ilişkisi ("X, Y'nin bir parçasıdır")
    const partMatch = sentence.match(
      /^(.+?)\s+(.+?)(?:['’]?(?:nın|nin|nun|nün|ın|in|un|ün))\s+(?:bir\s+)?(parçasıdır|parcasidir|bölümüdür|bolumudur|bileşenidir|bilesenidir)$/i
    );
    if (partMatch) {
      pushTriple(out, seen, partMatch[2], 'HAS_PART', partMatch[1], sentence, 0.92);
      continue;
    }

    // 9. Türkçe "<özne> <sıfatlar> bir <tür>dir" (ör. "Elma kırmızı ve tatlı bir meyvedir")
    const birMatch = sentence.match(/^(.+?)\s+bir\s+(.+)$/i);
    if (birMatch) {
      const left = cleanDisplayTerm(birMatch[1]);
      const right = stripTrCopulaDisplay(birMatch[2]);
      const leftWords = left.split(/\s+/);
      const rightWords = right.split(/\s+/);

      // Eğer fallbackSubject varsa ve cümle "kırmızı ve tatlı bir meyvedir" şeklinde öznesiz geldiyse:
      const isSubjectlessAnswer =
        fallbackDisp &&
        leftWords.every((w) => KNOWN_ADJECTIVE_HINTS.has(foldTrClean(w)) || ['ve', 'ile', 'hem', 'cok', 'çok'].includes(foldTrClean(w)));

      if (isSubjectlessAnswer && fallbackDisp) {
        for (const adj of splitCoordinatedList(left)) {
          if (adj.length >= 2) pushTriple(out, seen, fallbackDisp, 'HAS_PROPERTY', adj, sentence, 0.93);
        }
        pushTriple(out, seen, fallbackDisp, 'IS_A', right, sentence, 0.95);
        continue;
      }

      if (leftWords.length >= 1) {
        const subject = leftWords[0];
        const middleAdjs = leftWords.slice(1).join(' ');
        if (middleAdjs) {
          for (const adj of splitCoordinatedList(middleAdjs)) {
            if (adj.length >= 2) pushTriple(out, seen, subject, 'HAS_PROPERTY', adj, sentence, 0.94);
          }
        }
        if (rightWords.length >= 2 && KNOWN_ADJECTIVE_HINTS.has(foldTrClean(rightWords[0]))) {
          const adjTokens = rightWords.slice(0, -1).join(' ');
          const noun = rightWords[rightWords.length - 1];
          for (const adj of splitCoordinatedList(adjTokens)) {
            if (adj.length >= 2) pushTriple(out, seen, subject, 'HAS_PROPERTY', adj, sentence, 0.92);
          }
          pushTriple(out, seen, subject, 'IS_A', noun, sentence, 0.95);
        } else {
          pushTriple(out, seen, subject, 'IS_A', right, sentence, 0.95);
        }
        continue;
      }
    }

    // 10. İngilizce kalıplar: "X is a [adjs] Y", "X contains Y", "X causes/boosts/strengthens Y"
    const enIsA = sentence.match(/^(.+?)\s+(?:is|are)\s+(?:an?\s+)?(.+)$/i);
    if (enIsA) {
      const subj = enIsA[1];
      const rhsWords = cleanDisplayTerm(enIsA[2]).split(/\s+/);
      if (rhsWords.length >= 2 && rhsWords.slice(0, -1).every((w) => KNOWN_ADJECTIVE_HINTS.has(foldTrClean(w)))) {
        for (const adj of rhsWords.slice(0, -1)) {
          pushTriple(out, seen, subj, 'HAS_PROPERTY', adj, sentence, 0.92);
        }
        pushTriple(out, seen, subj, 'IS_A', rhsWords[rhsWords.length - 1], sentence, 0.94);
      } else if (rhsWords.length === 1 && KNOWN_ADJECTIVE_HINTS.has(foldTrClean(rhsWords[0]))) {
        pushTriple(out, seen, subj, 'HAS_PROPERTY', rhsWords[0], sentence, 0.92);
      } else {
        pushTriple(out, seen, subj, 'IS_A', enIsA[2], sentence, 0.92);
      }
      continue;
    }

    const enContains = sentence.match(/^(.+?)\s+(?:contains?|includes?|has)\s+(.+)$/i);
    if (enContains) {
      for (const o of splitCoordinatedList(enContains[2])) {
        pushTriple(out, seen, enContains[1], 'CONTAINS', o, sentence, 0.93);
      }
      continue;
    }

    const enCauses = sentence.match(/^(.+?)\s+(causes?|boosts?|strengthens?|improves?|produces?)\s+(.+)$/i);
    if (enCauses) {
      pushTriple(out, seen, enCauses[1], 'CAUSES', `${enCauses[2]} ${enCauses[3]}`, sentence, 0.92);
      continue;
    }

    // 11. Basit Türkçe kopula: "Elma kırmızıdır." veya "Elma meyvedir." veya öznesiz "kırmızı ve tatlıdır."
    const copulaMatch = sentence.match(/^(.+?)(?:['’]?(?:dır|dir|dur|dür|tır|tir|tur|tür))$/i);
    if (copulaMatch) {
      const words = cleanDisplayTerm(copulaMatch[1]).split(/\s+/);
      if (words.length === 1 && fallbackDisp) {
        const val = words[0];
        const rel: KnowledgeRelation = KNOWN_ADJECTIVE_HINTS.has(foldTrClean(val)) ? 'HAS_PROPERTY' : 'IS_A';
        pushTriple(out, seen, fallbackDisp, rel, val, sentence, 0.9);
      } else if (words.length >= 2) {
        const subj = words[0];
        const rest = words.slice(1).join(' ');
        const items = splitCoordinatedList(rest);
        if (items.length > 0) {
          for (const item of items) {
            const rel: KnowledgeRelation =
              item.split(/\s+/).length === 1 && KNOWN_ADJECTIVE_HINTS.has(foldTrClean(item))
                ? 'HAS_PROPERTY'
                : 'IS_A';
            pushTriple(out, seen, subj, rel, item, sentence, 0.88);
          }
        }
      }
      continue;
    }

    // 12. Fallback soru-cevap durumunda tek satır kısa cevap
    if (fallbackDisp && sentences.length === 1 && lower.split(/\s+/).length <= 8) {
      pushTriple(out, seen, fallbackDisp, 'GENERAL', sentence, sentence, 0.78);
    }
  }

  return out;
}

function upsertKnowledgeFacts(
  db: DatabaseSync,
  triples: ExtractedTriple[],
  sourceConceptId: string | null
): KnowledgeFactRecord[] {
  if (triples.length === 0) return [];
  const now = new Date().toISOString();
  const stmt = db.prepare(`
    INSERT INTO brain_facts (
      id, subject, subject_norm, relation, object, object_norm,
      confidence, evidence_text, source_concept_id, created_at, updated_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(id) DO UPDATE SET
      subject = excluded.subject,
      object = excluded.object,
      confidence = MAX(brain_facts.confidence, excluded.confidence),
      evidence_text = excluded.evidence_text,
      source_concept_id = COALESCE(excluded.source_concept_id, brain_facts.source_concept_id),
      updated_at = excluded.updated_at
  `);

  const stored: KnowledgeFactRecord[] = [];
  for (const t of triples) {
    const id = `fct-${fnv1aHash(`${t.subjectNorm}|${t.relation}|${t.objectNorm}`).toString(16)}`;
    stmt.run(
      id,
      t.subject,
      t.subjectNorm,
      t.relation,
      t.object,
      t.objectNorm,
      t.confidence,
      t.evidenceText,
      sourceConceptId,
      now,
      now
    );
    stored.push({
      id,
      subject: t.subject,
      subjectNorm: t.subjectNorm,
      relation: t.relation,
      object: t.object,
      objectNorm: t.objectNorm,
      confidence: t.confidence,
      evidenceText: t.evidenceText,
      sourceConceptId,
      createdAt: now,
      updatedAt: now,
    });
  }
  cachedFacts = null;
  return stored;
}

export function listKnowledgeFacts(limit = 160): KnowledgeFactRecord[] {
  const db = ensureBrainDb();
  return loadFacts(db).slice(0, limit);
}

export function deleteKnowledgeFact(id: string): boolean {
  const db = ensureBrainDb();
  const res = db.prepare('DELETE FROM brain_facts WHERE id = ?').run(id);
  cachedFacts = null;
  return Number(res.changes || 0) > 0;
}

function buildFactAdjacency(facts: KnowledgeFactRecord[]): Map<string, KnowledgeFactRecord[]> {
  const adj = new Map<string, KnowledgeFactRecord[]>();
  for (const f of facts) {
    const list = adj.get(f.subjectNorm);
    if (list) list.push(f);
    else adj.set(f.subjectNorm, [f]);
  }
  return adj;
}

function inferFactsForSubject(
  subjectNorm: string,
  facts: KnowledgeFactRecord[],
  adj: Map<string, KnowledgeFactRecord[]>,
  maxHops = 4
): InferredFact[] {
  const directDisplay = facts.find((f) => f.subjectNorm === subjectNorm)?.subject ?? subjectNorm;
  const results = new Map<string, InferredFact>();
  const queue: Array<{
    nodeNorm: string;
    nodeDisp: string;
    viaRel: KnowledgeRelation | null;
    hops: number;
    conf: number;
    chain: string[];
    factIds: string[];
    visited: Set<string>;
  }> = [
    {
      nodeNorm: subjectNorm,
      nodeDisp: directDisplay,
      viaRel: null,
      hops: 0,
      conf: 1,
      chain: [],
      factIds: [],
      visited: new Set([subjectNorm]),
    },
  ];

  while (queue.length > 0) {
    const cur = queue.shift()!;
    const outgoing = adj.get(cur.nodeNorm) ?? [];
    for (const edge of outgoing) {
      const canPropagate =
        cur.viaRel === null ||
        cur.viaRel === 'IS_A' ||
        (cur.viaRel === 'CONTAINS' && edge.relation === 'CAUSES') ||
        (cur.viaRel === 'HAS_PART' && (edge.relation === 'CONTAINS' || edge.relation === 'HAS_PROPERTY'));
      if (!canPropagate) continue;

      const stepLabel = `${edge.subject} → ${edge.object} (${RELATION_LABELS_TR[edge.relation]})`;
      const nextChain = [...cur.chain, stepLabel];
      const nextIds = [...cur.factIds, edge.id];
      const nextConf = Number((cur.conf * edge.confidence * (cur.hops === 0 ? 1 : 0.92)).toFixed(4));
      const key = `${edge.relation}|${edge.objectNorm}`;

      const existing = results.get(key);
      if (!existing || cur.hops < existing.hops || (cur.hops === existing.hops && nextConf > existing.confidence)) {
        results.set(key, {
          subject: directDisplay,
          subjectNorm,
          relation: edge.relation,
          object: edge.object,
          objectNorm: edge.objectNorm,
          hops: cur.hops,
          confidence: nextConf,
          chain: nextChain,
          sourceFactIds: nextIds,
        });
      }

      const canFollowNode =
        cur.hops + 1 < maxHops &&
        (edge.relation === 'IS_A' || edge.relation === 'CONTAINS' || edge.relation === 'HAS_PART') &&
        !cur.visited.has(edge.objectNorm);

      if (canFollowNode) {
        const nextVisited = new Set(cur.visited);
        nextVisited.add(edge.objectNorm);
        queue.push({
          nodeNorm: edge.objectNorm,
          nodeDisp: edge.object,
          viaRel: edge.relation,
          hops: cur.hops + 1,
          conf: nextConf,
          chain: nextChain,
          factIds: nextIds,
          visited: nextVisited,
        });
      }
    }
  }

  return Array.from(results.values()).sort((a, b) => a.hops - b.hops || b.confidence - a.confidence);
}

function computeAllInferredFacts(facts: KnowledgeFactRecord[]): InferredFact[] {
  const adj = buildFactAdjacency(facts);
  const subjects = Array.from(adj.keys());
  const allInferred: InferredFact[] = [];
  for (const s of subjects) {
    const inferred = inferFactsForSubject(s, facts, adj, 4).filter((f) => f.hops >= 1);
    allInferred.push(...inferred);
  }
  return allInferred;
}

function findExactSubjectsInQuery(query: string, facts: KnowledgeFactRecord[]): string[] {
  const qFold = foldTrClean(query);
  const qWords = qFold.split(' ').filter(Boolean);
  const qNormWords = qWords.map((w) => normalizeTrWord(w));
  const qWordSet = new Set([...qWords, ...qNormWords]);

  const subjectMap = new Map<string, { subjectNorm: string; tokens: string[] }>();
  for (const f of facts) {
    if (!subjectMap.has(f.subjectNorm)) {
      subjectMap.set(f.subjectNorm, {
        subjectNorm: f.subjectNorm,
        tokens: f.subjectNorm.split(' ').filter(Boolean),
      });
    }
  }

  const matched: Array<{ subjectNorm: string; len: number }> = [];
  for (const entry of subjectMap.values()) {
    const allPresent = entry.tokens.every((tok) => qWordSet.has(tok));
    if (allPresent) {
      matched.push({ subjectNorm: entry.subjectNorm, len: entry.tokens.length });
    }
  }

  matched.sort((a, b) => b.len - a.len);
  // Daha uzun bir eşleşme kapsıyorsa tekil alt-özneyi ele
  const chosen: string[] = [];
  for (const m of matched) {
    const coveredByLonger = chosen.some((c) => c !== m.subjectNorm && c.split(' ').includes(m.subjectNorm));
    if (!coveredByLonger) chosen.push(m.subjectNorm);
  }
  return chosen;
}

function factMatchesTerms(fact: InferredFact, terms: string[]): boolean {
  const fTokens = new Set([
    ...foldTrClean(fact.object).split(' '),
    ...fact.objectNorm.split(' '),
  ]);
  return terms.every((t) => {
    const tn = normalizeTrWord(t);
    return fTokens.has(t) || fTokens.has(tn);
  });
}

function formatFactPhrase(f: InferredFact): string {
  switch (f.relation) {
    case 'IS_A':
      return `${f.object} türündedir`;
    case 'HAS_PROPERTY':
      return `${f.object} özelliğine sahiptir`;
    case 'CONTAINS':
      return `${f.object} içerir`;
    case 'CAUSES':
      return f.object;
    case 'HAS_PART':
      return `${f.object} parçasına sahiptir`;
    case 'USED_FOR':
      return `${f.object} için kullanılır`;
    case 'LOCATED_IN':
      return `${f.object} konumunda bulunur`;
    case 'DEPENDS_ON':
      return `${f.object} gerektirir`;
    default:
      return f.object;
  }
}

interface ReasoningResult {
  answer: string;
  confidence: number;
  reasoningMode: 'inferred' | 'composed' | 'recalled';
  reasoningChain: string[];
  matchedFacts: InferredFact[];
}

function reasonOverKnowledgeGraph(query: string, facts: KnowledgeFactRecord[]): ReasoningResult | null {
  if (facts.length === 0) return null;
  const qFold = foldTrClean(query);
  const qWords = qFold.split(' ').filter(Boolean);
  if (qWords.length === 0) return null;

  const adj = buildFactAdjacency(facts);
  const matchedSubjects = findExactSubjectsInQuery(query, facts);

  const isComparison =
    matchedSubjects.length >= 2 &&
    /\b(ortak|benzer|fark|farki|farklari|ikisi|arasindaki|common|compare|difference|both)\b/.test(qFold);
  const isYesNo =
    /(?:\b(mi|mu)\b|\?$|^(?:is|are|does|do|can)\b)/.test(qFold) &&
    !/\b(nedir|neler|nelerdir|nasil|neden|hangi|hangisi|hangileri|kimdir|kimler|ne|what|which)\b/.test(qFold);
  const isReverse =
    /\b(hangisi|hangileri|hangi|kimler|what is a|which)\b/.test(qFold) &&
    !(/\b(hangi renk|hangi renkte|hangi tat|hangi tur|hangi sinif)\b/.test(qFold) && matchedSubjects.length >= 1);

  // 1. Karşılaştırma: "elma ve armut ortak özelliği nedir?"
  if (isComparison) {
    const sA = matchedSubjects[0];
    const sB = matchedSubjects[1];
    const infA = inferFactsForSubject(sA, facts, adj, 4);
    const infB = inferFactsForSubject(sB, facts, adj, 4);
    const dispA = infA[0]?.subject ?? sA;
    const dispB = infB[0]?.subject ?? sB;

    const mapB = new Map(infB.map((f) => [`${f.relation}|${f.objectNorm}`, f]));
    const common: InferredFact[] = [];
    const onlyA: InferredFact[] = [];
    const mapA = new Set(infA.map((f) => `${f.relation}|${f.objectNorm}`));
    const onlyB = infB.filter((f) => !mapA.has(`${f.relation}|${f.objectNorm}`));

    for (const fa of infA) {
      if (mapB.has(`${fa.relation}|${fa.objectNorm}`)) {
        common.push(fa);
      } else {
        onlyA.push(fa);
      }
    }

    if (common.length === 0 && onlyA.length === 0 && onlyB.length === 0) return null;

    const parts: string[] = [];
    if (common.length > 0) {
      const commonList = common.slice(0, 4).map((f) => f.object).join(', ');
      parts.push(`${dispA} ve ${dispB} ortak özellikleri: ${commonList}.`);
    } else {
      parts.push(`${dispA} ve ${dispB} arasında öğretilmiş ortak bir özellik bulunamadı.`);
    }
    if (onlyA.length > 0 || onlyB.length > 0) {
      const diffParts: string[] = [];
      if (onlyA.length > 0) diffParts.push(`${dispA}: ${onlyA.slice(0, 3).map((f) => f.object).join(', ')}`);
      if (onlyB.length > 0) diffParts.push(`${dispB}: ${onlyB.slice(0, 3).map((f) => f.object).join(', ')}`);
      parts.push(`Farkları: ${diffParts.join(' · ')}.`);
    }

    const usedFacts = [...common.slice(0, 4), ...onlyA.slice(0, 2), ...onlyB.slice(0, 2)];
    const hasInferred = usedFacts.some((f) => f.hops >= 1);
    return {
      answer: parts.join(' '),
      confidence: Number((hasInferred ? 0.91 : 0.95).toFixed(4)),
      reasoningMode: 'composed',
      reasoningChain: usedFacts.flatMap((f) => f.chain).slice(0, 6),
      matchedFacts: usedFacts,
    };
  }

  // 2. Tersine arama: "kırmızı meyve hangisi?", "vitamin içeren şeyler hangileri?"
  if (isReverse) {
    const filterTerms = qWords
      .filter((w) => !TR_STOP_QUERY.has(w) && w.length >= 2 && w !== 'seyler' && w !== 'sey' && w !== 'nesne' && w !== 'icerir' && w !== 'iceren' && w !== 'tasiyan' && w !== 'olan' && w !== 'saglayan')
      .map((w) => normalizeTrWord(w));

    if (filterTerms.length > 0) {
      const allSubjects = Array.from(adj.keys());
      const hits: Array<{ subject: string; subjectNorm: string; evidence: InferredFact[]; hops: number }> = [];
      for (const sNorm of allSubjects) {
        const inf = inferFactsForSubject(sNorm, facts, adj, 4);
        const tokenPool = new Set<string>();
        const matchedEvidence: InferredFact[] = [];
        for (const f of inf) {
          const toks = [...foldTrClean(f.object).split(' '), ...f.objectNorm.split(' ')];
          let used = false;
          for (const tk of toks) {
            tokenPool.add(tk);
            if (filterTerms.includes(tk)) used = true;
          }
          if (used) matchedEvidence.push(f);
        }
        if (filterTerms.every((ft) => tokenPool.has(ft))) {
          const maxHop = matchedEvidence.reduce((acc, f) => Math.max(acc, f.hops), 0);
          hits.push({
            subject: inf[0]?.subject ?? sNorm,
            subjectNorm: sNorm,
            evidence: matchedEvidence,
            hops: maxHop,
          });
        }
      }

      if (hits.length > 0) {
        hits.sort((a, b) => a.hops - b.hops || a.subject.localeCompare(b.subject));
        const names = hits.map((h) => h.subject).join(', ');
        const hasInf = hits.some((h) => h.hops >= 1);
        const topFacts = hits.flatMap((h) => h.evidence.slice(0, 2)).slice(0, 6);
        return {
          answer: hasInf
            ? `Çıkarım yaparak buldum: ${names}.`
            : `Öğrendiğim bilgilere göre buna uyan: ${names}.`,
          confidence: Number((hasInf ? 0.9 : 0.94).toFixed(4)),
          reasoningMode: hasInf ? 'inferred' : 'composed',
          reasoningChain: topFacts.flatMap((f) => f.chain).slice(0, 6),
          matchedFacts: topFacts,
        };
      }
    }
  }

  // 3. Tekil özne yoksa bilgi çizgesi cevap vermesin (dürüst open-set reddi!)
  if (matchedSubjects.length === 0) return null;

  const subjectNorm = matchedSubjects[0];
  const subjTokens = new Set(subjectNorm.split(' '));
  const inferred = inferFactsForSubject(subjectNorm, facts, adj, 4);
  if (inferred.length === 0) return null;
  const subjDisp = inferred[0].subject;

  // 4. Evet / Hayır doğrulama (ör. "elma meyve mi?", "elma bağışıklığı güçlendirir mi?", "elma mavi mi?")
  if (isYesNo) {
    const claimTerms = qWords
      .filter((w) => !TR_STOP_QUERY.has(w) && !subjTokens.has(w) && !subjTokens.has(normalizeTrWord(w)) && w.length >= 2)
      .map((w) => normalizeTrWord(w));

    if (claimTerms.length > 0) {
      const matched = inferred.find((f) => factMatchesTerms(f, claimTerms));
      if (matched) {
        const isInf = matched.hops >= 1;
        return {
          answer: isInf
            ? `Evet, çıkarım yaparak doğruladım: ${subjDisp} ${formatFactPhrase(matched)}.`
            : `Evet, ${subjDisp} ${formatFactPhrase(matched)}.`,
          confidence: matched.confidence,
          reasoningMode: isInf ? 'inferred' : 'recalled',
          reasoningChain: matched.chain,
          matchedFacts: [matched],
        };
      }

      // Renk çelişkisi kontrolü (ör. "elma mavi mi?" -> elmanın rengi kırmızı)
      const askedColor = claimTerms.find((t) => COLOR_WORDS.has(t));
      if (askedColor) {
        const knownColors = inferred.filter(
          (f) => f.relation === 'HAS_PROPERTY' && COLOR_WORDS.has(f.objectNorm)
        );
        if (knownColors.length > 0) {
          const colorNames = knownColors.map((c) => c.object).join(', ');
          return {
            answer: `Hayır, öğrendiğime göre ${subjDisp} ${colorNames} (${askedColor} değil).`,
            confidence: 0.9,
            reasoningMode: 'recalled',
            reasoningChain: knownColors.flatMap((c) => c.chain),
            matchedFacts: knownColors,
          };
        }
      }

      // Tür çelişkisi kontrolü yalnızca çok açık farklı bir IS_A öğretilmişse
      const knownTypes = inferred.filter((f) => f.relation === 'IS_A');
      if (claimTerms.length === 1 && knownTypes.length > 0) {
        const askedType = claimTerms[0];
        const otherSubjectIsType = facts.some((f) => f.relation === 'IS_A' && f.objectNorm === askedType);
        if (otherSubjectIsType) {
          return {
            answer: `Hayır, öğrendiğime göre ${subjDisp} bir ${knownTypes[0].object} (${askedType} değil).`,
            confidence: 0.86,
            reasoningMode: 'recalled',
            reasoningChain: knownTypes[0].chain,
            matchedFacts: [knownTypes[0]],
          };
        }
      }
    }
  }

  // 5. Özellik / nitelik / içerik / etki soruları
  const asksColor = /\b(renk|rengi|renkte|color)\b/.test(qFold);
  const asksContains = /\b(icerir|icinde|bulunur|barindirir|contains?)\b/.test(qFold);
  const asksEffect = /\b(saglar|neye iyi|etki|guclendir|fayda|ne yapar|neden olur|causes?|does)\b/.test(qFold);
  const asksPurpose = /\b(ise yarar|kullanilir|amaci|used for)\b/.test(qFold);
  const asksLocation = /\b(nerede|konum|yasar|yetisir|where)\b/.test(qFold);
  const asksDefinition =
    /\b(nedir|nelerdir|ozellik|ozellikleri|hakkinda|anlat|acikla|what is|define)\b/.test(qFold) ||
    qWords.every((w) => subjTokens.has(w) || subjTokens.has(normalizeTrWord(w)));

  if (asksColor) {
    const colors = inferred.filter((f) => f.relation === 'HAS_PROPERTY' && COLOR_WORDS.has(f.objectNorm));
    if (colors.length > 0) {
      const hasInf = colors.some((f) => f.hops >= 1);
      return {
        answer: `${subjDisp} ${colors.map((c) => c.object).join(', ')} renktedir.`,
        confidence: colors[0].confidence,
        reasoningMode: hasInf ? 'inferred' : 'recalled',
        reasoningChain: colors.flatMap((c) => c.chain),
        matchedFacts: colors,
      };
    }
  }

  if (asksContains) {
    const items = inferred.filter((f) => f.relation === 'CONTAINS');
    if (items.length > 0) {
      const hasInf = items.some((f) => f.hops >= 1);
      return {
        answer: hasInf
          ? `Çıkarım sonucu: ${subjDisp} ${items.map((i) => i.object).join(', ')} içerir.`
          : `${subjDisp} ${items.map((i) => i.object).join(', ')} içerir.`,
        confidence: items[0].confidence,
        reasoningMode: hasInf ? 'inferred' : 'recalled',
        reasoningChain: items.flatMap((i) => i.chain).slice(0, 6),
        matchedFacts: items,
      };
    }
  }

  if (asksEffect) {
    const effects = inferred.filter((f) => f.relation === 'CAUSES');
    if (effects.length > 0) {
      const hasInf = effects.some((f) => f.hops >= 1);
      return {
        answer: hasInf
          ? `Çok adımlı çıkarım: ${subjDisp} ${effects.map((e) => e.object).join(', ')}.`
          : `${subjDisp} ${effects.map((e) => e.object).join(', ')}.`,
        confidence: effects[0].confidence,
        reasoningMode: hasInf ? 'inferred' : 'recalled',
        reasoningChain: effects.flatMap((e) => e.chain).slice(0, 6),
        matchedFacts: effects,
      };
    }
  }

  if (asksPurpose) {
    const purposes = inferred.filter((f) => f.relation === 'USED_FOR');
    if (purposes.length > 0) {
      const hasInf = purposes.some((f) => f.hops >= 1);
      return {
        answer: `${subjDisp} ${purposes.map((p) => p.object).join(', ')} için kullanılır.`,
        confidence: purposes[0].confidence,
        reasoningMode: hasInf ? 'inferred' : 'recalled',
        reasoningChain: purposes.flatMap((p) => p.chain).slice(0, 6),
        matchedFacts: purposes,
      };
    }
  }

  if (asksLocation) {
    const locs = inferred.filter((f) => f.relation === 'LOCATED_IN');
    if (locs.length > 0) {
      const hasInf = locs.some((f) => f.hops >= 1);
      return {
        answer: `${subjDisp} ${locs.map((l) => l.object).join(', ')} konumunda bulunur.`,
        confidence: locs[0].confidence,
        reasoningMode: hasInf ? 'inferred' : 'recalled',
        reasoningChain: locs.flatMap((l) => l.chain).slice(0, 6),
        matchedFacts: locs,
      };
    }
  }

  if (asksDefinition) {
    const direct = inferred.filter((f) => f.hops === 0);
    const derived = inferred.filter((f) => f.hops >= 1);
    const chosen = [...direct, ...derived.slice(0, 3)];
    const parts: string[] = [];
    const props = chosen.filter((f) => f.relation === 'HAS_PROPERTY').map((f) => f.object);
    const types = chosen.filter((f) => f.relation === 'IS_A').map((f) => f.object);
    const contains = chosen.filter((f) => f.relation === 'CONTAINS').map((f) => f.object);
    const causes = chosen.filter((f) => f.relation === 'CAUSES').map((f) => f.object);
    const others = chosen.filter(
      (f) => f.relation === 'HAS_PART' || f.relation === 'USED_FOR' || f.relation === 'LOCATED_IN' || f.relation === 'DEPENDS_ON' || f.relation === 'GENERAL'
    );

    if (types.length > 0) {
      parts.push(`${subjDisp}${props.length > 0 ? ` ${props.join(', ')}` : ''} bir ${types[0]} türüdür.`);
    } else if (props.length > 0) {
      parts.push(`${subjDisp} özellikleri: ${props.join(', ')}.`);
    }
    if (contains.length > 0) parts.push(`İçerir: ${contains.join(', ')}.`);
    if (causes.length > 0) parts.push(`Etkisi: ${causes.join(', ')}.`);
    for (const o of others.slice(0, 2)) parts.push(`${formatFactPhrase(o)}.`);

    if (parts.length > 0) {
      const hasInf = derived.length > 0;
      return {
        answer: parts.join(' '),
        confidence: hasInf ? 0.93 : 0.96,
        reasoningMode: hasInf ? 'inferred' : 'recalled',
        reasoningChain: derived.flatMap((d) => d.chain).slice(0, 6),
        matchedFacts: chosen,
      };
    }
  }

  return null;
}

function buildMeaningGroundedTarget(
  seedKey: string,
  category: string,
  triples: ExtractedTriple[]
): Float64Array {
  const base = deterministicUnitSeed(`target:${seedKey}`, SEMANTIC_EMBED_DIM);
  const anchorKeys: string[] = [];
  const normCat = normalizeEntityTerm(category);
  if (normCat && normCat !== 'genel') {
    anchorKeys.push(`cat:${normCat}`);
  }
  for (const t of triples) {
    if (t.relation !== 'GENERAL') {
      anchorKeys.push(`rel:${t.relation}:${t.objectNorm}`);
    }
  }
  if (anchorKeys.length === 0) return base;

  const centroid = new Float64Array(SEMANTIC_EMBED_DIM);
  for (const ak of anchorKeys) {
    const v = deterministicUnitSeed(ak, SEMANTIC_EMBED_DIM);
    for (let o = 0; o < SEMANTIC_EMBED_DIM; o++) centroid[o] += v[o];
  }
  normalizeDenseInPlace(centroid);

  const blended = new Float64Array(SEMANTIC_EMBED_DIM);
  for (let o = 0; o < SEMANTIC_EMBED_DIM; o++) {
    blended[o] = 0.62 * base[o] + 0.38 * centroid[o];
  }
  normalizeDenseInPlace(blended);
  return blended;
}

export function listOpenConcepts(): OpenConceptRecord[] {
  const db = ensureBrainDb();
  return loadConceptEntries(db)
    .slice(0, 150)
    .map((c) => ({
      id: c.id,
      inputText: c.inputText,
      answerText: c.answerText,
      category: c.category,
      trainedCount: c.trainedCount,
      lastLoss: c.lastLoss,
      createdAt: c.createdAt,
      updatedAt: c.updatedAt,
    }));
}

export function deleteOpenConcept(id: string): boolean {
  const db = ensureBrainDb();
  const res = db.prepare('DELETE FROM brain_concepts WHERE id = ?').run(id);
  db.prepare('DELETE FROM brain_concept_embeddings WHERE concept_id = ?').run(id);
  db.prepare('DELETE FROM brain_facts WHERE source_concept_id = ?').run(id);
  cachedConceptEntries = null;
  cachedFacts = null;
  return Number(res.changes || 0) > 0;
}

export function teachOpenConcept(params: {
  input: string;
  answer: string;
  category?: string;
  steps?: number;
  syncTransformer?: boolean;
}): {
  concept: OpenConceptRecord;
  lossBefore: number;
  lossAfter: number;
  similarityBefore: number;
  similarityAfter: number;
  paraphraseSimBefore: number;
  paraphraseSimAfter: number;
  neuralWeightDelta: number;
  stepsRun: number;
  totalConcepts: number;
  factsLearned: KnowledgeFactRecord[];
  inferredFactsCount: number;
  durationMs: number;
  transformerSync: {
    stepsRun: number;
    vocabSizeAfter: number;
    newTokensAdded: number;
    unkCount: number;
    targetLossBefore: number;
    targetLossAfter: number;
    heldOutLossBefore: number;
    heldOutLossAfter: number;
    tokenAccuracyBefore: number;
    tokenAccuracyAfter: number;
    weightDeltaNorm: number;
    generatedPreview: string;
  } | null;
} {
  const startedAt = performance.now();
  const db = ensureBrainDb();
  const input = params.input.trim();
  const answer = params.answer.trim();
  const category = (params.category?.trim() || 'genel').slice(0, 60);
  if (input.length < 1 || answer.length < 1) {
    throw new Error('Kavram girdisi ve yanıtı boş olamaz.');
  }

  const now = new Date().toISOString();
  const normKey = normalizeTrText(input) || input.toLowerCase();
  const id = `cpt-${fnv1aHash(normKey).toString(16)}`;
  const tokens = tokenizeAndStem(`${input} ${category}`);
  const xVec = hashFeatureVector(`${input} ${category}`);
  const answerBridgeVec = hashFeatureVector(`${input} ${answer.slice(0, 120)}`);
  const paraphraseProbe = buildConceptParaphraseProbe(input, category);
  const paraphraseVec = hashFeatureVector(paraphraseProbe);

  // Anlamlı bilgi üçlülerini çıkar (Q/A sorusundan özneyi ayıkla)
  const fallbackSubj = extractFallbackSubjectFromQuestion(input);
  const extractedTriples = extractKnowledgeTriples(answer, fallbackSubj);

  const existing = db
    .prepare('SELECT * FROM brain_concepts WHERE id = ?')
    .get(id) as StoredConceptRow | undefined;

  const existingEmbedRow = db
    .prepare('SELECT embed_json FROM brain_concept_embeddings WHERE concept_id = ?')
    .get(id) as { embed_json: string } | undefined;

  const mlp = loadSemanticMlp(db);
  const wDense = existing
    ? sparseToDense64(JSON.parse(existing.proto_weights_json) as SparseVector)
    : new Float64Array(FEATURE_DIM);

  if (!existing) {
    for (let i = 0; i < xVec.indices.length; i++) {
      wDense[xVec.indices[i]] = xVec.values[i] * 0.25;
    }
    const sIdx = fnv1aHash(normKey) % FEATURE_DIM;
    wDense[sIdx] += 0.05;
  }

  // Anlam-temelli hedef gömme (aynı tür/özelliği paylaşan kavramlar uzayda yakınlaşır)
  const targetEmbed = existingEmbedRow
    ? Float64Array.from(JSON.parse(existingEmbedRow.embed_json) as number[])
    : buildMeaningGroundedTarget(normKey, category, extractedTriples);
  normalizeDenseInPlace(targetEmbed);

  const allConcepts = loadConceptEntries(db);
  const otherConcepts = allConcepts.filter((c) => c.id !== id).slice(0, 6);
  const otherSparseNegs = otherConcepts.map((c) => c.xVec);
  const episodes = loadEpisodes(db).slice(0, 4);
  const bgNegatives = [
    deterministicSparseBackground(101),
    deterministicSparseBackground(202),
    deterministicSparseBackground(303),
  ];
  const negatives = [...otherSparseNegs, ...episodes.map((e) => e.vec), ...bgNegatives];

  const negDenseEmbeds: Float64Array[] = [];
  for (const c of otherConcepts) {
    negDenseEmbeds.push(c.embed ? c.embed : forwardSemanticMlp(mlp, c.xVec).embed);
  }
  for (const ep of episodes) {
    negDenseEmbeds.push(forwardSemanticMlp(mlp, ep.vec).embed);
  }

  const evalJointLoss = (): { loss: number; simPos: number; paraphraseSim: number } => {
    const sparseSim = cosineSparseDense(xVec, wDense);
    const mlpEmbed = forwardSemanticMlp(mlp, xVec).embed;
    const mlpSim = dotDense(mlpEmbed, targetEmbed);
    const paraEmbed = forwardSemanticMlp(mlp, paraphraseVec).embed;
    const paraMlpSim = dotDense(paraEmbed, targetEmbed);
    const paraSparseSim = cosineSparseDense(paraphraseVec, wDense);
    const combinedSim = 0.65 * Math.max(0, mlpSim) + 0.35 * Math.max(0, sparseSim);
    const combinedParaSim = 0.65 * Math.max(0, paraMlpSim) + 0.35 * Math.max(0, paraSparseSim);

    const posMargin = 6 * (0.9 - combinedSim);
    const posTerm = posMargin > 20 ? posMargin : Math.log1p(Math.exp(posMargin));
    let negTerm = 0;
    if (negatives.length > 0) {
      for (let j = 0; j < negatives.length; j++) {
        const snSparse = cosineSparseDense(negatives[j], wDense);
        const snDense = j < negDenseEmbeds.length ? dotDense(mlpEmbed, negDenseEmbeds[j]) : 0;
        const sn = 0.65 * Math.max(0, snDense) + 0.35 * Math.max(0, snSparse);
        const nm = 5 * (sn - 0.05);
        negTerm += nm > 20 ? nm : Math.log1p(Math.exp(nm));
      }
      negTerm /= negatives.length;
    }
    return {
      loss: Number((posTerm + 0.55 * negTerm).toFixed(4)),
      simPos: Number(combinedSim.toFixed(4)),
      paraphraseSim: Number(combinedParaSim.toFixed(4)),
    };
  };

  const w1Before = Float64Array.from(mlp.w1);
  const w2Before = Float64Array.from(mlp.w2);
  const before = evalJointLoss();
  const steps = Math.max(2, Math.min(24, params.steps ?? 8));

  for (let s = 0; s < steps; s++) {
    const progress = s / steps;
    const sparseLr = 0.22 * (1 - 0.35 * progress);
    const mlpLr = 0.11 * (1 - 0.3 * progress);

    const simPos = dotSparseDense(xVec, wDense);
    const posErr = 1.25 - simPos;
    for (let i = 0; i < xVec.indices.length; i++) {
      const idx = xVec.indices[i];
      wDense[idx] += sparseLr * posErr * xVec.values[i];
    }
    if (negatives.length > 0) {
      const nv = negatives[s % negatives.length];
      const negDot = dotSparseDense(nv, wDense);
      if (negDot > 0.04) {
        for (let i = 0; i < nv.indices.length; i++) {
          const idx = nv.indices[i];
          wDense[idx] -= sparseLr * 0.45 * negDot * nv.values[i];
        }
      }
    }
    for (let i = 0; i < FEATURE_DIM; i++) {
      wDense[i] *= 0.992;
    }

    const negBatchSparse = [
      ...otherSparseNegs.slice(0, 2),
      ...episodes.slice(0, 2).map((e) => e.vec),
      bgNegatives[s % bgNegatives.length],
    ];

    backpropSemanticContrastiveStep({
      mlp,
      xPos: xVec,
      targetVec: targetEmbed,
      negSparseVecs: negBatchSparse,
      negTargetVecs: negDenseEmbeds,
      lr: mlpLr,
      updateTarget: true,
    });
    backpropSemanticContrastiveStep({
      mlp,
      xPos: answerBridgeVec,
      targetVec: targetEmbed,
      negSparseVecs: [bgNegatives[(s + 1) % bgNegatives.length]],
      negTargetVecs: negDenseEmbeds,
      lr: mlpLr * 0.45,
      updateTarget: false,
    });

    if (otherConcepts.length > 0) {
      const replayEntry = otherConcepts[s % otherConcepts.length];
      if (replayEntry.embed) {
        backpropSemanticContrastiveStep({
          mlp,
          xPos: replayEntry.xVec,
          targetVec: replayEntry.embed,
          negSparseVecs: [xVec],
          negTargetVecs: [targetEmbed],
          lr: mlpLr * 0.35,
          updateTarget: false,
        });
      }
    }
  }

  let wDeltaSq = 0;
  for (let i = 0; i < mlp.w1.length; i++) {
    const d = mlp.w1[i] - w1Before[i];
    wDeltaSq += d * d;
  }
  for (let i = 0; i < mlp.w2.length; i++) {
    const d = mlp.w2[i] - w2Before[i];
    wDeltaSq += d * d;
  }
  const neuralWeightDelta = Number(Math.sqrt(wDeltaSq).toFixed(4));

  const after = evalJointLoss();
  const protoSparse = dense64ToSparse(wDense, 256);
  const nextCount = (existing?.trained_count ?? 0) + 1;

  saveSemanticMlp(db, mlp);

  const roundedTarget = Array.from(targetEmbed, (v) => Number(v.toFixed(5)));
  db.prepare(
    `INSERT INTO brain_concept_embeddings (concept_id, embed_json, updated_at)
     VALUES (?, ?, ?)
     ON CONFLICT(concept_id) DO UPDATE SET
       embed_json = excluded.embed_json,
       updated_at = excluded.updated_at`
  ).run(id, JSON.stringify(roundedTarget), now);

  db.prepare(`
    INSERT INTO brain_concepts (
      id, input_text, answer_text, category, tokens_json, vec_json, proto_weights_json,
      trained_count, last_loss, created_at, updated_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(id) DO UPDATE SET
      input_text = excluded.input_text,
      answer_text = excluded.answer_text,
      category = excluded.category,
      tokens_json = excluded.tokens_json,
      vec_json = excluded.vec_json,
      proto_weights_json = excluded.proto_weights_json,
      trained_count = excluded.trained_count,
      last_loss = excluded.last_loss,
      updated_at = excluded.updated_at
  `).run(
    id,
    input,
    answer,
    category,
    JSON.stringify(tokens),
    JSON.stringify(xVec),
    JSON.stringify(protoSparse),
    nextCount,
    after.loss,
    existing?.created_at ?? now,
    now
  );

  // Sadece anlamlı çıkarım üçlülerini kaydet (GENERAL gürültüsü yok; 3+ kelimelik tekil özel terimler güvenli kalır)
  const structuredTriples = extractedTriples.filter((t) => t.relation !== 'GENERAL');
  const factsLearned = upsertKnowledgeFacts(db, structuredTriples, id);
  const allFacts = loadFacts(db);
  const inferredFactsCount = factsLearned.length > 0 ? computeAllInferredFacts(allFacts).length : 0;
  cachedConceptEntries = null;

  let transformerSync: {
    stepsRun: number;
    vocabSizeAfter: number;
    newTokensAdded: number;
    unkCount: number;
    targetLossBefore: number;
    targetLossAfter: number;
    heldOutLossBefore: number;
    heldOutLossAfter: number;
    tokenAccuracyBefore: number;
    tokenAccuracyAfter: number;
    weightDeltaNorm: number;
    generatedPreview: string;
  } | null = null;

  // Varsayılan FALSE (hızlı & Vercel uyumlu); kullanıcı/test açıkça isterse senkronize eder
  if (params.syncTransformer === true) {
    const trRes = teachOpenTextAndTrain({
      text: input,
      response: answer,
      steps: 4,
      lr: 0.0055,
    });
    transformerSync = {
      stepsRun: trRes.stepsRun,
      vocabSizeAfter: trRes.vocabSizeAfter,
      newTokensAdded: trRes.newTokensAdded,
      unkCount: trRes.unkCount,
      targetLossBefore: trRes.targetLossBefore,
      targetLossAfter: trRes.targetLossAfter,
      heldOutLossBefore: trRes.heldOutLossBefore,
      heldOutLossAfter: trRes.heldOutLossAfter,
      tokenAccuracyBefore: trRes.tokenAccuracyBefore,
      tokenAccuracyAfter: trRes.tokenAccuracyAfter,
      weightDeltaNorm: trRes.weightDeltaNorm,
      generatedPreview: trRes.generatedPreview,
    };
  }

  const totalConcepts = loadConceptEntries(db).length;
  const durationMs = Number((performance.now() - startedAt).toFixed(1));

  return {
    concept: {
      id,
      inputText: input,
      answerText: answer,
      category,
      trainedCount: nextCount,
      lastLoss: after.loss,
      createdAt: existing?.created_at ?? now,
      updatedAt: now,
    },
    lossBefore: before.loss,
    lossAfter: after.loss,
    similarityBefore: before.simPos,
    similarityAfter: after.simPos,
    paraphraseSimBefore: before.paraphraseSim,
    paraphraseSimAfter: after.paraphraseSim,
    neuralWeightDelta,
    stepsRun: steps,
    totalConcepts,
    factsLearned,
    inferredFactsCount,
    durationMs,
    transformerSync,
  };
}

export function learnFromParagraph(params: {
  text: string;
  category?: string;
  steps?: number;
  syncTransformer?: boolean;
}): {
  factsLearned: KnowledgeFactRecord[];
  inferredFacts: InferredFact[];
  conceptsUpdated: number;
  totalFacts: number;
  totalConcepts: number;
  durationMs: number;
  summary: string;
} {
  const startedAt = performance.now();
  const db = ensureBrainDb();
  const text = params.text.trim();
  if (text.length < 3) {
    throw new Error('Öğretilecek metin en az 3 karakter olmalıdır.');
  }
  const category = (params.category?.trim() || 'bilgi').slice(0, 60);
  const extracted = extractKnowledgeTriples(text, null);

  if (extracted.length === 0) {
    // Yapısal üçlü çıkmadıysa bile serbest cümle olarak sinir ağına öğret
    const res = teachOpenConcept({
      input: text.slice(0, 120),
      answer: text,
      category,
      steps: params.steps ?? 6,
      syncTransformer: params.syncTransformer === true,
    });
    const allFacts = loadFacts(db);
    return {
      factsLearned: res.factsLearned,
      inferredFacts: computeAllInferredFacts(allFacts).slice(0, 24),
      conceptsUpdated: 1,
      totalFacts: allFacts.length,
      totalConcepts: res.totalConcepts,
      durationMs: Number((performance.now() - startedAt).toFixed(1)),
      summary: '1 serbest bilgi kavramı sinir ağına öğretildi.',
    };
  }

  const factsLearned = upsertKnowledgeFacts(db, extracted, null);
  const grouped = new Map<string, { subject: string; triples: ExtractedTriple[] }>();
  for (const t of extracted) {
    const g = grouped.get(t.subjectNorm);
    if (g) g.triples.push(t);
    else grouped.set(t.subjectNorm, { subject: t.subject, triples: [t] });
  }

  let conceptsUpdated = 0;
  for (const group of grouped.values()) {
    const answerSummary = group.triples
      .map((t) => {
        if (t.relation === 'IS_A') return `bir ${t.object}`;
        if (t.relation === 'HAS_PROPERTY') return `${t.object}`;
        if (t.relation === 'CONTAINS') return `${t.object} içerir`;
        if (t.relation === 'CAUSES') return t.object;
        return t.object;
      })
      .join(', ');
    teachOpenConcept({
      input: group.subject,
      answer: `${group.subject}: ${answerSummary}.`,
      category,
      steps: Math.min(8, Math.max(3, params.steps ?? 5)),
      syncTransformer: false,
    });
    conceptsUpdated++;
  }

  if (params.syncTransformer === true) {
    teachOpenTextAndTrain({
      text: text.slice(0, 320),
      response: extracted.map((t) => `${t.subject} ${t.object}`).join(', ').slice(0, 320),
      steps: 4,
      lr: 0.0055,
    });
  }

  const allFacts = loadFacts(db);
  const inferredFacts = computeAllInferredFacts(allFacts);
  const totalConcepts = loadConceptEntries(db).length;
  const durationMs = Number((performance.now() - startedAt).toFixed(1));

  return {
    factsLearned,
    inferredFacts: inferredFacts.slice(0, 30),
    conceptsUpdated,
    totalFacts: allFacts.length,
    totalConcepts,
    durationMs,
    summary: `${factsLearned.length} bilgi bağı çıkarıldı, ${inferredFacts.length} yeni dolaylı çıkarım üretildi (${conceptsUpdated} kavram güncellendi).`,
  };
}

export function askOpenBrain(params: {
  query: string;
  includeGpt?: boolean;
}): {
  query: string;
  known: boolean;
  source: 'open-concept' | 'code-intelligence' | 'unknown';
  reasoningMode: 'inferred' | 'composed' | 'recalled' | 'code' | 'unknown';
  reasoningChain: string[];
  matchedFacts: InferredFact[];
  relatedConcepts: Array<{ inputText: string; category: string; similarity: number }>;
  confidence: number;
  answer: string;
  durationMs: number;
  matchedConcept: (OpenConceptRecord & { score: number; neuralSimilarity: number; denseNeuralSimilarity: number }) | null;
  conceptCandidates: Array<OpenConceptRecord & { score: number; neuralSimilarity: number; denseNeuralSimilarity: number }>;
  codeFallback: {
    language: BrainLang;
    archetype: string;
    probability: number;
    recalledCount: number;
  } | null;
  gptContinuation: string | null;
} {
  const startedAt = performance.now();
  const db = ensureBrainDb();
  const query = params.query.trim();
  const qTokens = tokenizeAndStem(query);
  const qVec = hashFeatureVector(query);
  const mlp = loadSemanticMlp(db);
  const qDense = forwardSemanticMlp(mlp, qVec).embed;

  const entries = loadConceptEntries(db);
  const scoredConcepts: Array<
    OpenConceptRecord & { score: number; neuralSimilarity: number; denseNeuralSimilarity: number }
  > = [];

  for (const c of entries) {
    const sparseSim = Math.max(0, cosineSparseDense(qVec, c.protoDense));
    const conceptEmbed = c.embed ?? forwardSemanticMlp(mlp, c.xVec).embed;
    const denseSim = Math.max(0, dotDense(qDense, conceptEmbed));

    const score = Number(Math.min(1, 0.65 * denseSim + 0.35 * sparseSim).toFixed(4));
    scoredConcepts.push({
      id: c.id,
      inputText: c.inputText,
      answerText: c.answerText,
      category: c.category,
      trainedCount: c.trainedCount,
      lastLoss: c.lastLoss,
      createdAt: c.createdAt,
      updatedAt: c.updatedAt,
      score,
      neuralSimilarity: Number(sparseSim.toFixed(4)),
      denseNeuralSimilarity: Number(denseSim.toFixed(4)),
    });
  }

  scoredConcepts.sort((a, b) => b.score - a.score);
  const bestConcept = scoredConcepts[0] ?? null;

  const relatedConcepts = scoredConcepts
    .filter((c) => c.denseNeuralSimilarity >= 0.25)
    .slice(0, 4)
    .map((c) => ({
      inputText: c.inputText,
      category: c.category,
      similarity: c.denseNeuralSimilarity,
    }));

  // Varsayılan FALSE (milisaniyede yanıt & Vercel uyumlu); açıkça istenirse GPT devamı üretir
  const gptContinuation =
    params.includeGpt === true
      ? generateWithTransformer({
          prompt: query,
          maxNewTokens: 12,
          temperature: 0.2,
          topK: 4,
          useKvCache: true,
        }).fullText
      : null;

  // 1. Önce bilgi çizgesi üzerinde çok adımlı çıkarım / karşılaştırma / tersine arama / evet-hayır dene
  const facts = loadFacts(db);
  const reasoning = reasonOverKnowledgeGraph(query, facts);
  if (reasoning) {
    return {
      query,
      known: true,
      source: 'open-concept',
      reasoningMode: reasoning.reasoningMode,
      reasoningChain: reasoning.reasoningChain,
      matchedFacts: reasoning.matchedFacts,
      relatedConcepts,
      confidence: reasoning.confidence,
      answer: reasoning.answer,
      durationMs: Number((performance.now() - startedAt).toFixed(1)),
      matchedConcept: bestConcept,
      conceptCandidates: scoredConcepts.slice(0, 5),
      codeFallback: null,
      gptContinuation,
    };
  }

  // 2. Öğrenilmiş 2-katmanlı sinirsel anlamsal uzayda eşiği geçen kavram var mı?
  if (bestConcept && bestConcept.score >= 0.48) {
    return {
      query,
      known: true,
      source: 'open-concept',
      reasoningMode: 'recalled',
      reasoningChain: [],
      matchedFacts: [],
      relatedConcepts,
      confidence: bestConcept.score,
      answer: bestConcept.answerText,
      durationMs: Number((performance.now() - startedAt).toFixed(1)),
      matchedConcept: bestConcept,
      conceptCandidates: scoredConcepts.slice(0, 5),
      codeFallback: null,
      gptContinuation,
    };
  }

  // 3. Kod zekası eşleşmesi
  const pred = predictIntentWithBrain(query, 3);
  const topCode = pred.topCandidates[0];
  const topEp = pred.recalled[0];
  const qSet = new Set(qTokens);
  const hasTokenMatchInEpisode = topEp
    ? tokenizeAndStem(topEp.prompt).some((t) => qSet.has(t))
    : false;
  const isCodeDomainQuery = Boolean(
    topCode &&
      ((topEp && topEp.cosineScore >= 0.34) ||
        (hasTokenMatchInEpisode && topCode.probability >= 0.38))
  );

  if (isCodeDomainQuery && topCode) {
    return {
      query,
      known: true,
      source: 'code-intelligence',
      reasoningMode: 'code',
      reasoningChain: [],
      matchedFacts: [],
      relatedConcepts,
      confidence: Number(topCode.probability.toFixed(4)),
      answer: `[Nesil ${pred.generation}] Kod zekası eşleşmesi: ${topCode.language} / ${topCode.archetype} (olasılık %${Math.round(topCode.probability * 100)}).${topEp ? ` En yakın örnek: "${topEp.title}".` : ''}`,
      durationMs: Number((performance.now() - startedAt).toFixed(1)),
      matchedConcept: null,
      conceptCandidates: scoredConcepts.slice(0, 5),
      codeFallback: {
        language: topCode.language,
        archetype: topCode.archetype,
        probability: topCode.probability,
        recalledCount: pred.recalled.length,
      },
      gptContinuation,
    };
  }

  // 4. Dürüst Open-Set Reddi
  return {
    query,
    known: false,
    source: 'unknown',
    reasoningMode: 'unknown',
    reasoningChain: [],
    matchedFacts: [],
    relatedConcepts,
    confidence: bestConcept ? bestConcept.score : 0,
    answer: `Bu ifade ("${query}") henüz öğretilmemiş. Üstteki kutudan serbest metin olarak yazıp hemen öğretebilirsiniz.`,
    durationMs: Number((performance.now() - startedAt).toFixed(1)),
    matchedConcept: null,
    conceptCandidates: scoredConcepts.slice(0, 5),
    codeFallback: null,
    gptContinuation,
  };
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
