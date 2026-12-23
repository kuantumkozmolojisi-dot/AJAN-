/**
 * Gerçek Sıfırdan Öğrenen Yerel Sinir Ağı & Dil Modeli (API'siz, %100 Bağımsız)
 *
 * Hiçbir harici yapay zeka API'si kullanmadan gerçek yapay zeka temelleri
 * üzerinde çalışır ve her konuşma/metinle kalıcı olarak büyür:
 *
 * 1. Dinamik Kelime Dağarcığı & Bilinmeyen Kavram Algılayıcı
 *    (Türkçe normalizasyon + morfolojik kök bulma + frekans izleme).
 * 2. 64 Boyutlu Eğitilebilir Kelime Gömme Vektörleri (Skip-Gram + Negatif Örnekleme SGD)
 *    — aynı bağlamda geçen kelimeler (örn. "merhaba/nasılsın/naber" veya "elma/armut")
 *    64B uzayda fiziksel olarak birbirine yaklaşır.
 * 3. Çok Katmanlı Sinir Ağı (MLP: 64B Embedding Pooling → 32 ReLU Gizli Katman → Softmax)
 *    — gerçek ileri yayılım (forward) ve geri yayılım (backpropagation) ile eğitilir;
 *    yeni kategoriler için dinamik nöron ekler.
 * 4. Kavram Bilgi Grafiği & Hebbian Çağrışım Ağı (nodes + typed edges)
 *    — doğal Türkçe/İngilizce cümlelerden (X bir Y'dir, X Y için kullanılır, X Z özelliğine sahiptir)
 *    otomatik üçlü çıkarır ve çok adımlı (multi-hop) çıkarım yapar.
 * 5. İstatistiksel Dil Modeli (Bigram + Trigram Olasılıkları + Perplexity)
 *    — sonraki kelime tahmini ve öğrenilen cümle tamamlama.
 * 6. Çok Turlu Konuşarak Öğrenme (pendingConcept belleği):
 *    Bilinmeyen bir kelime ("elma") yazıldığında sorar, bir sonraki cevabı otomatik bağlar!
 */

import fs from 'node:fs';
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';

const EMBED_DIM = 64;
const HIDDEN_DIM = 32;
const WINDOW_SIZE = 2;
const NEG_SAMPLES = 4;

const TR_MAP: Record<string, string> = {
  ç: 'c', ğ: 'g', ı: 'i', ö: 'o', ş: 's', ü: 'u',
  Ç: 'c', Ğ: 'g', İ: 'i', Ö: 'o', Ş: 's', Ü: 'u',
};

const DISPLAY_CATEGORY_LABELS: Record<string, string> = {
  sohbet_selamlasma: 'Günlük Konuşma / Selamlaşma',
  soru_bilgi: 'Bilgi / Kavram Sorusu',
  ogretme_tanim: 'Bilgi Öğretme / Tanım',
  duygu_ifade: 'Duygu ve İfade',
  meyve_yiyecek: 'Meyve / Yiyecek',
  hayvan_canli: 'Hayvan / Canlı',
  nesne_esya: 'Nesne / Günlük Kavram',
  yazilim_kod: 'Yazılım / Kodlama',
  matematik_bilim: 'Matematik / Bilim',
  genel_sohbet: 'Genel Kavram / İfade',
};

const CONVERSATION_ROLE_HINTS = new Set([
  'merhaba', 'selam', 'slm', 'mrb', 'nasilsin', 'nasil', 'naber', 'nbr',
  'hey', 'hi', 'hello', 'gunaydin', 'tunaydin', 'iyi', 'aksamlar', 'geceler',
  'hosgeldin', 'hosbulduk', 'tesekkur', 'tesekkurler', 'sagol', 'eyvallah',
  'rica', 'gorusuruz', 'bay', 'bye', 'hosca', 'kal', 'evet', 'hayir', 'tamam',
  'peki', 'iyiyim', 'harika', 'super', 'guzel', 'sen', 'ben', 'ne', 'var', 'yok',
  'aloha', 'selamlar', 'merhabalar', 'kanka', 'dostum', 'hocam', 'arkadasim',
]);

const LIGHT_STOP = new Set([
  'bir', 've', 'ile', 'da', 'de', 'mi', 'mu', 'ki', 'bu', 'su', 'o',
  'cok', 'ama', 'fakat', 'ya', 'yani', 'fln', 'falan', 'gibi', 'icin',
]);

const STRIP_SUFFIXES = [
  'dir', 'tir', 'dur', 'tur', 'durlar', 'dirler',
  'sindan', 'sinden', 'lardan', 'lerden',
  'lari', 'leri', 'lar', 'ler',
  'nin', 'nun', 'nın', 'nün',
  'dir', 'dır', 'dur', 'dür', 'tir', 'tır', 'tur', 'tür',
  'si', 'sı', 'su', 'sü', 'yi', 'yı', 'yu', 'yü',
];

export interface LmStatusSnapshot {
  apiDependency: 'none';
  embeddingDim: number;
  hiddenDim: number;
  vocabSize: number;
  totalTokensSeen: number;
  categoryCount: number;
  conceptCount: number;
  edgeCount: number;
  sentenceCount: number;
  mlpTrainLoss: number;
  mlpAccuracy: number;
  perplexity: number;
  epochsCompleted: number;
  lastTrainedAt: string | null;
  categories: Array<{ id: string; label: string; sampleCount: number }>;
  embeddingMap2D: Array<{
    word: string;
    x: number;
    y: number;
    category: string;
    count: number;
  }>;
  topConcepts: Array<{
    name: string;
    category: string;
    label: string;
    summary: string;
    edgeCount: number;
  }>;
  recentEdges: Array<{
    subject: string;
    predicate: string;
    object: string;
    weight: number;
    source: string;
  }>;
  pendingConcept: string | null;
}

export interface LmNeighbor {
  word: string;
  similarity: number;
  category: string;
  count: number;
}

export interface LmNextWordCandidate {
  word: string;
  probability: number;
  count: number;
  order: 2 | 3;
}

export interface LmLearnedUpdate {
  newWords: string[];
  extractedFacts: Array<{ subject: string; predicate: string; object: string }>;
  embeddingUpdates: number;
  mlpUpdated: boolean;
  lmUpdated: boolean;
  categoryBefore?: string;
  categoryAfter?: string;
  confidenceBefore?: number;
  confidenceAfter?: number;
}

export interface LmChatResponse {
  reply: string;
  detectedCategory: string;
  detectedCategoryLabel: string;
  confidence: number;
  categoryProbs: Array<{ category: string; label: string; probability: number }>;
  recognizedWords: Array<{
    word: string;
    raw: string;
    known: boolean;
    role: string;
    category: string;
    neighbors: LmNeighbor[];
  }>;
  unknownWords: string[];
  relatedFacts: Array<{ subject: string; predicate: string; object: string; weight: number }>;
  nextWordPredictions: LmNextWordCandidate[];
  learnedUpdate: LmLearnedUpdate;
  pendingConcept: string | null;
  status: LmStatusSnapshot;
}

interface VocabEntry {
  word: string;
  display: string;
  count: number;
  category: string;
  emb: Float32Array;
  ctx: Float32Array;
}

interface MlpState {
  categories: string[];
  w1: Float32Array; // [HIDDEN_DIM * EMBED_DIM]
  b1: Float32Array; // [HIDDEN_DIM]
  w2: Float32Array; // [classCount * HIDDEN_DIM]
  b2: Float32Array; // [classCount]
  classSamples: number[];
  trainLoss: number;
  accuracy: number;
  epochsCompleted: number;
  lastTrainedAt: string | null;
}

interface GraphEdge {
  subject: string;
  predicate: string;
  object: string;
  weight: number;
  source: string;
}

interface ConceptNode {
  name: string;
  category: string;
  summary: string;
}

interface TrainingSentence {
  id: number;
  text: string;
  tokens: string[];
  category: string;
  source: string;
}

// --- Seed Çekirdek Veri (Minimal, Gerçekçi Başlangıç — Kullanıcı Üstüne Her Şeyi Öğretir) ---
const SEED_SENTENCES: Array<{ text: string; category: string }> = [
  // Sohbet / Selamlaşma
  { text: 'merhaba nasılsın naber selam konuşma için kullanılan kelimelerdir', category: 'sohbet_selamlasma' },
  { text: 'merhaba selam günaydın iyi akşamlar selamlaşma kelimeleridir', category: 'sohbet_selamlasma' },
  { text: 'nasılsın naber ne var ne yok hal hatır sormak için kullanılır', category: 'sohbet_selamlasma' },
  { text: 'hey selamlar merhabalar dostum nasılsın', category: 'sohbet_selamlasma' },
  { text: 'iyiyim teşekkürler sağol sen nasılsın', category: 'sohbet_selamlasma' },
  { text: 'hoşça kal görüşürüz iyi geceler bay bay', category: 'sohbet_selamlasma' },
  { text: 'teşekkür ederim rica ederim eyvallah tamam peki', category: 'sohbet_selamlasma' },
  { text: 'hello hi hey how are you good morning', category: 'sohbet_selamlasma' },
  // Duygu ve İfade
  { text: 'harika süper çok güzel mutlu sevindim mükemmel', category: 'duygu_ifade' },
  { text: 'üzgün kötü yorgun sıkıldım sinirli kızgın', category: 'duygu_ifade' },
  { text: 'heyecanlı şaşkın meraklı umutlu harika hissediyorum', category: 'duygu_ifade' },
  // Bilgi / Kavram Sorusu
  { text: 'nedir ne demek nasıl çalışır neden böyle açıkla', category: 'soru_bilgi' },
  { text: 'kimdir nerede ne zaman hangi anlamı nedir', category: 'soru_bilgi' },
  { text: 'bu kelime ne işe yarar anlat bana örnek ver', category: 'soru_bilgi' },
  // Öğretme / Tanım
  { text: 'bir kelimedir bir nesnedir için kullanılır anlamına gelir', category: 'ogretme_tanim' },
  { text: 'öğren yeni bilgi kavram tanımı şöyle demektir', category: 'ogretme_tanim' },
  // Yazılım / Kodlama
  { text: 'javascript python typescript html algoritma fonksiyon döngü değişken', category: 'yazilim_kod' },
  { text: 'kod yazma veritabanı sql sorgu api sunucu hata düzeltme', category: 'yazilim_kod' },
  { text: 'yapay zeka sinir ağı eğitim vektör model öğrenme', category: 'yazilim_kod' },
  // Matematik / Bilim
  { text: 'matematik sayı denklem toplam çarpım oran grafik fizik enerji', category: 'matematik_bilim' },
  { text: 'dalga frekans yerçekimi hız ivme atom molekül bilim', category: 'matematik_bilim' },
];

const SEED_FACTS: Array<{ s: string; p: string; o: string; cat: string; summary: string }> = [
  { s: 'merhaba', p: 'used_for', o: 'konuşma ve selamlaşma', cat: 'sohbet_selamlasma', summary: 'Günlük konuşmada selamlaşmak için kullanılan kelime.' },
  { s: 'selam', p: 'used_for', o: 'konuşma ve selamlaşma', cat: 'sohbet_selamlasma', summary: 'Samimi selamlaşma ve konuşma başlangıç kelimesi.' },
  { s: 'nasilsin', p: 'used_for', o: 'hal hatır sorma ve konuşma', cat: 'sohbet_selamlasma', summary: 'Karşıdakinin durumunu sormak için kullanılan konuşma kelimesi.' },
  { s: 'naber', p: 'used_for', o: 'hal hatır sorma ve konuşma', cat: 'sohbet_selamlasma', summary: 'Günlük sohbetlerde "ne haber" anlamında kullanılan samimi selamlaşma kelimesi.' },
  { s: 'gunaydin', p: 'used_for', o: 'sabah selamlaşması', cat: 'sohbet_selamlasma', summary: 'Sabahları konuşmaya başlarken söylenen selamlaşma kelimesi.' },
  { s: 'tesekkurler', p: 'used_for', o: 'minnet ve teşekkür ifade etme', cat: 'sohbet_selamlasma', summary: 'Konuşmada teşekkür etmek için kullanılan nezaket kelimesi.' },
  { s: 'gorusuruz', p: 'used_for', o: 'vedalaşma ve konuşma bitirme', cat: 'sohbet_selamlasma', summary: 'Ayrılırken kullanılan vedalaşma kelimesi.' },
  { s: 'iyiyim', p: 'used_for', o: 'hal hatır sorusuna yanıt verme', cat: 'sohbet_selamlasma', summary: 'Nasılsın/naber sorularına verilen olumlu konuşma yanıtı.' },
  { s: 'hello', p: 'used_for', o: 'konuşma ve selamlaşma (İngilizce)', cat: 'sohbet_selamlasma', summary: 'İngilizce selamlaşma kelimesi.' },
  { s: 'hi', p: 'used_for', o: 'konuşma ve selamlaşma (İngilizce)', cat: 'sohbet_selamlasma', summary: 'İngilizce samimi selamlaşma kelimesi.' },
  { s: 'python', p: 'is_a', o: 'programlama dili', cat: 'yazilim_kod', summary: 'Okunabilir ve güçlü bir programlama dili.' },
  { s: 'javascript', p: 'is_a', o: 'programlama dili', cat: 'yazilim_kod', summary: 'Web ve sunucu uygulamaları geliştirmek için kullanılan dil.' },
  { s: 'algoritma', p: 'is_a', o: 'adım adım çözüm yöntemi', cat: 'yazilim_kod', summary: 'Bir problemi çözmek için izlenen sıralı mantık adımları.' },
];

// --- DB & Bellek Önbelleği ---

let lmDb: DatabaseSync | null = null;
let lmDbPath: string | null = null;
let cachedVocab: Map<string, VocabEntry> | null = null;
let cachedMlp: MlpState | null = null;
let rngState = 133742;

function nextRand(): number {
  rngState = (Math.imul(rngState, 1664525) + 1013904223) >>> 0;
  return rngState / 0x100000000;
}

function deterministicSeedForWord(word: string): number {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < word.length; i++) {
    h ^= word.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h || 1;
}

function makeInitialVector(word: string, salt = 0): Float32Array {
  let s = (deterministicSeedForWord(word) ^ Math.imul(salt + 1, 0x9e3779b1)) >>> 0;
  const vec = new Float32Array(EMBED_DIM);
  for (let i = 0; i < EMBED_DIM; i++) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    vec[i] = ((s / 0x100000000) - 0.5) * 0.45;
  }
  return vec;
}

export function normalizeWord(raw: string): string {
  return raw
    .toLocaleLowerCase('tr-TR')
    .split('')
    .map((ch) => TR_MAP[ch] ?? ch)
    .join('')
    .replace(/[^a-z0-9]/g, '')
    .trim();
}

export function canonicalConcept(raw: string): string {
  let w = normalizeWord(raw);
  if (w.length <= 3) return w;
  for (const suf of STRIP_SUFFIXES) {
    const f = normalizeWord(suf);
    if (f.length >= 2 && w.length - f.length >= 3 && w.endsWith(f)) {
      w = w.slice(0, w.length - f.length);
      break;
    }
  }
  return w;
}

function tokenizeSentence(text: string): { raw: string[]; norm: string[] } {
  const parts = text
    .split(/[\s,.;:!?()[\]{}"'`/\\|=<>]+/)
    .map((t) => t.trim())
    .filter((t) => t.length >= 1);
  const raw: string[] = [];
  const norm: string[] = [];
  for (const p of parts) {
    const n = normalizeWord(p);
    if (!n || n.length < 1) continue;
    raw.push(p);
    norm.push(n);
  }
  return { raw, norm };
}

function resolveLmDbPath(): string {
  const envCustom = process.env.NEURAL_LM_DB_PATH?.trim();
  if (envCustom) return envCustom;
  return path.resolve(process.cwd(), 'data', 'local_neural_lm.db');
}

function ensureLmDb(): DatabaseSync {
  const target = resolveLmDbPath();
  if (lmDb && lmDbPath === target) return lmDb;
  if (lmDb) {
    try {
      lmDb.close();
    } catch {
      // ignore
    }
    lmDb = null;
    cachedVocab = null;
    cachedMlp = null;
  }

  if (target !== ':memory:') {
    fs.mkdirSync(path.dirname(target), { recursive: true });
  }
  const db = new DatabaseSync(target);
  if (target !== ':memory:') {
    db.exec('PRAGMA journal_mode = WAL;');
  }
  db.exec(`
    CREATE TABLE IF NOT EXISTS lm_meta (
      key TEXT PRIMARY KEY,
      value TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS lm_vocab (
      word TEXT PRIMARY KEY,
      display TEXT NOT NULL,
      count INTEGER NOT NULL DEFAULT 1,
      category TEXT NOT NULL DEFAULT 'genel_sohbet',
      emb BLOB NOT NULL,
      ctx BLOB NOT NULL,
      updated_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS lm_mlp (
      id TEXT PRIMARY KEY,
      categories_json TEXT NOT NULL,
      class_samples_json TEXT NOT NULL,
      w1 BLOB NOT NULL,
      b1 BLOB NOT NULL,
      w2 BLOB NOT NULL,
      b2 BLOB NOT NULL,
      updated_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS lm_concepts (
      name TEXT PRIMARY KEY,
      category TEXT NOT NULL DEFAULT 'genel_sohbet',
      summary TEXT NOT NULL DEFAULT '',
      updated_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS lm_edges (
      subject TEXT NOT NULL,
      predicate TEXT NOT NULL,
      object TEXT NOT NULL,
      weight REAL NOT NULL DEFAULT 1,
      source TEXT NOT NULL DEFAULT 'chat',
      updated_at TEXT NOT NULL,
      PRIMARY KEY (subject, predicate, object)
    );
    CREATE TABLE IF NOT EXISTS lm_sentences (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      text TEXT NOT NULL,
      tokens_json TEXT NOT NULL,
      category TEXT NOT NULL,
      source TEXT NOT NULL DEFAULT 'chat',
      created_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS lm_ngrams (
      ctx TEXT NOT NULL,
      next_word TEXT NOT NULL,
      count INTEGER NOT NULL DEFAULT 1,
      ord INTEGER NOT NULL,
      PRIMARY KEY (ctx, next_word, ord)
    );
  `);

  lmDb = db;
  lmDbPath = target;
  ensureBootstrappedLm(db);
  return db;
}

export function resetNeuralLmForTests(customPath?: string): void {
  if (lmDb) {
    try {
      lmDb.close();
    } catch {
      // ignore
    }
  }
  lmDb = null;
  lmDbPath = null;
  cachedVocab = null;
  cachedMlp = null;
  rngState = 133742;
  if (customPath !== undefined) {
    process.env.NEURAL_LM_DB_PATH = customPath;
  }
}

function getLmMeta(db: DatabaseSync, key: string, fallback = ''): string {
  const row = db.prepare('SELECT value FROM lm_meta WHERE key = ?').get(key) as
    | { value: string }
    | undefined;
  return row ? row.value : fallback;
}

function setLmMeta(db: DatabaseSync, key: string, value: string): void {
  db.prepare(
    'INSERT INTO lm_meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value'
  ).run(key, value);
}

function toBlob(arr: Float32Array): Buffer {
  return Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength);
}

function fromBlob(raw: unknown, len: number): Float32Array {
  const out = new Float32Array(len);
  if (!raw) return out;
  const buf = raw instanceof Uint8Array ? raw : Buffer.from(raw as ArrayBuffer);
  new Uint8Array(out.buffer).set(buf.subarray(0, Math.min(len * 4, buf.byteLength)));
  return out;
}

function loadVocab(db: DatabaseSync): Map<string, VocabEntry> {
  if (cachedVocab) return cachedVocab;
  const rows = db
    .prepare('SELECT word, display, count, category, emb, ctx FROM lm_vocab')
    .all() as unknown as Array<{
    word: string;
    display: string;
    count: number;
    category: string;
    emb: Uint8Array;
    ctx: Uint8Array;
  }>;
  const map = new Map<string, VocabEntry>();
  for (const r of rows) {
    map.set(r.word, {
      word: r.word,
      display: r.display,
      count: Number(r.count || 1),
      category: r.category,
      emb: fromBlob(r.emb, EMBED_DIM),
      ctx: fromBlob(r.ctx, EMBED_DIM),
    });
  }
  cachedVocab = map;
  return map;
}

function saveVocabEntry(db: DatabaseSync, entry: VocabEntry): void {
  db.prepare(`
    INSERT INTO lm_vocab (word, display, count, category, emb, ctx, updated_at)
    VALUES (?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(word) DO UPDATE SET
      display = excluded.display,
      count = excluded.count,
      category = excluded.category,
      emb = excluded.emb,
      ctx = excluded.ctx,
      updated_at = excluded.updated_at
  `).run(
    entry.word,
    entry.display,
    entry.count,
    entry.category,
    toBlob(entry.emb),
    toBlob(entry.ctx),
    new Date().toISOString()
  );
}

function ensureWordEntry(
  db: DatabaseSync,
  vocab: Map<string, VocabEntry>,
  word: string,
  display: string,
  categoryHint = 'genel_sohbet'
): { entry: VocabEntry; isNew: boolean } {
  const existing = vocab.get(word);
  if (existing) {
    existing.count += 1;
    if (existing.category === 'genel_sohbet' && categoryHint !== 'genel_sohbet') {
      existing.category = categoryHint;
    }
    return { entry: existing, isNew: false };
  }
  const entry: VocabEntry = {
    word,
    display: display || word,
    count: 1,
    category: categoryHint,
    emb: makeInitialVector(word, 1),
    ctx: makeInitialVector(word, 2),
  };
  vocab.set(word, entry);
  saveVocabEntry(db, entry);
  return { entry, isNew: true };
}

function loadMlp(db: DatabaseSync): MlpState {
  if (cachedMlp) return cachedMlp;
  const row = db
    .prepare('SELECT categories_json, class_samples_json, w1, b1, w2, b2 FROM lm_mlp WHERE id = ?')
    .get('primary') as
    | {
        categories_json: string;
        class_samples_json: string;
        w1: Uint8Array;
        b1: Uint8Array;
        w2: Uint8Array;
        b2: Uint8Array;
      }
    | undefined;

  if (!row) {
    const categories = [
      'sohbet_selamlasma',
      'soru_bilgi',
      'ogretme_tanim',
      'duygu_ifade',
      'yazilim_kod',
      'matematik_bilim',
      'genel_sohbet',
    ];
    const w1 = new Float32Array(HIDDEN_DIM * EMBED_DIM);
    for (let i = 0; i < w1.length; i++) {
      w1[i] = (nextRand() - 0.5) * Math.sqrt(2 / EMBED_DIM);
    }
    const w2 = new Float32Array(categories.length * HIDDEN_DIM);
    for (let i = 0; i < w2.length; i++) {
      w2[i] = (nextRand() - 0.5) * Math.sqrt(2 / HIDDEN_DIM);
    }
    const state: MlpState = {
      categories,
      w1,
      b1: new Float32Array(HIDDEN_DIM),
      w2,
      b2: new Float32Array(categories.length),
      classSamples: categories.map(() => 0),
      trainLoss: 0,
      accuracy: 0,
      epochsCompleted: 0,
      lastTrainedAt: null,
    };
    cachedMlp = state;
    return state;
  }

  const categories = JSON.parse(row.categories_json) as string[];
  const classSamples = JSON.parse(row.class_samples_json) as number[];
  const state: MlpState = {
    categories,
    classSamples,
    w1: fromBlob(row.w1, HIDDEN_DIM * EMBED_DIM),
    b1: fromBlob(row.b1, HIDDEN_DIM),
    w2: fromBlob(row.w2, categories.length * HIDDEN_DIM),
    b2: fromBlob(row.b2, categories.length),
    trainLoss: Number(getLmMeta(db, 'mlp_train_loss', '0')) || 0,
    accuracy: Number(getLmMeta(db, 'mlp_accuracy', '0')) || 0,
    epochsCompleted: Number(getLmMeta(db, 'epochs_completed', '0')) || 0,
    lastTrainedAt: getLmMeta(db, 'last_trained_at', '') || null,
  };
  cachedMlp = state;
  return state;
}

function saveMlp(db: DatabaseSync, state: MlpState): void {
  const now = new Date().toISOString();
  db.prepare(`
    INSERT INTO lm_mlp (id, categories_json, class_samples_json, w1, b1, w2, b2, updated_at)
    VALUES ('primary', ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(id) DO UPDATE SET
      categories_json = excluded.categories_json,
      class_samples_json = excluded.class_samples_json,
      w1 = excluded.w1,
      b1 = excluded.b1,
      w2 = excluded.w2,
      b2 = excluded.b2,
      updated_at = excluded.updated_at
  `).run(
    JSON.stringify(state.categories),
    JSON.stringify(state.classSamples),
    toBlob(state.w1),
    toBlob(state.b1),
    toBlob(state.w2),
    toBlob(state.b2),
    now
  );
  setLmMeta(db, 'mlp_train_loss', String(state.trainLoss));
  setLmMeta(db, 'mlp_accuracy', String(state.accuracy));
  setLmMeta(db, 'epochs_completed', String(state.epochsCompleted));
  if (state.lastTrainedAt) setLmMeta(db, 'last_trained_at', state.lastTrainedAt);
}

function ensureCategoryNeuron(state: MlpState, category: string): number {
  const idx = state.categories.indexOf(category);
  if (idx !== -1) return idx;

  const oldC = state.categories.length;
  const newC = oldC + 1;
  const nextW2 = new Float32Array(newC * HIDDEN_DIM);
  nextW2.set(state.w2);
  for (let h = 0; h < HIDDEN_DIM; h++) {
    nextW2[oldC * HIDDEN_DIM + h] = (nextRand() - 0.5) * Math.sqrt(2 / HIDDEN_DIM);
  }
  const nextB2 = new Float32Array(newC);
  nextB2.set(state.b2);

  state.categories.push(category);
  state.classSamples.push(0);
  state.w2 = nextW2;
  state.b2 = nextB2;
  return oldC;
}

// --- 1. Matematik: Kosinüs, Sigmoid, Pool, Skip-Gram SGNS ve MLP Backprop ---

function cosineFloat(a: Float32Array, b: Float32Array): number {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom > 1e-8 ? dot / denom : 0;
}

function sigmoid(x: number): number {
  const c = Math.max(-18, Math.min(18, x));
  return 1 / (1 + Math.exp(-c));
}

function skipGramPairStep(
  target: VocabEntry,
  context: VocabEntry,
  label: number,
  lr: number
): void {
  let dot = 0;
  for (let i = 0; i < EMBED_DIM; i++) {
    dot += target.emb[i] * context.ctx[i];
  }
  const pred = sigmoid(dot);
  const grad = (pred - label) * lr;
  for (let i = 0; i < EMBED_DIM; i++) {
    const tVal = target.emb[i];
    const cVal = context.ctx[i];
    target.emb[i] = Math.max(-3, Math.min(3, tVal - grad * cVal));
    context.ctx[i] = Math.max(-3, Math.min(3, cVal - grad * tVal));
  }
}

function trainSkipGramOnTokens(
  vocab: Map<string, VocabEntry>,
  tokens: string[],
  lr: number
): number {
  if (tokens.length < 2) return 0;
  const vocabList = Array.from(vocab.values());
  let updates = 0;

  for (let i = 0; i < tokens.length; i++) {
    const tEntry = vocab.get(tokens[i]);
    if (!tEntry) continue;
    const start = Math.max(0, i - WINDOW_SIZE);
    const end = Math.min(tokens.length - 1, i + WINDOW_SIZE);
    for (let j = start; j <= end; j++) {
      if (i === j) continue;
      const cEntry = vocab.get(tokens[j]);
      if (!cEntry) continue;
      // Pozitif çift
      skipGramPairStep(tEntry, cEntry, 1.0, lr);
      updates++;
      // Negatif örnekleme
      for (let k = 0; k < Math.min(NEG_SAMPLES, vocabList.length); k++) {
        const neg = vocabList[Math.floor(nextRand() * vocabList.length)];
        if (!neg || neg.word === cEntry.word || neg.word === tEntry.word) continue;
        skipGramPairStep(tEntry, neg, 0.0, lr * 0.65);
        updates++;
      }
    }
  }
  return updates;
}

function poolSentenceEmbeddings(vocab: Map<string, VocabEntry>, tokens: string[]): Float32Array {
  const out = new Float32Array(EMBED_DIM);
  let count = 0;
  for (const tok of tokens) {
    const entry = vocab.get(tok);
    if (!entry) continue;
    for (let i = 0; i < EMBED_DIM; i++) {
      out[i] += entry.emb[i];
    }
    count++;
  }
  if (count > 0) {
    const inv = 1 / count;
    let normSq = 0;
    for (let i = 0; i < EMBED_DIM; i++) {
      out[i] *= inv;
      normSq += out[i] * out[i];
    }
    const norm = Math.sqrt(normSq) || 1;
    for (let i = 0; i < EMBED_DIM; i++) {
      out[i] /= norm;
    }
  }
  return out;
}

function mlpForward(
  state: MlpState,
  input: Float32Array
): { hiddenPre: Float32Array; hidden: Float32Array; probs: Float64Array } {
  const hiddenPre = new Float32Array(HIDDEN_DIM);
  const hidden = new Float32Array(HIDDEN_DIM);
  for (let h = 0; h < HIDDEN_DIM; h++) {
    let sum = state.b1[h];
    const off = h * EMBED_DIM;
    for (let i = 0; i < EMBED_DIM; i++) {
      sum += state.w1[off + i] * input[i];
    }
    hiddenPre[h] = sum;
    hidden[h] = sum > 0 ? sum : 0; // ReLU
  }

  const cCount = state.categories.length;
  const logits = new Float64Array(cCount);
  let maxLogit = -Infinity;
  for (let c = 0; c < cCount; c++) {
    let z = state.b2[c];
    const off = c * HIDDEN_DIM;
    for (let h = 0; h < HIDDEN_DIM; h++) {
      z += state.w2[off + h] * hidden[h];
    }
    logits[c] = z;
    if (z > maxLogit) maxLogit = z;
  }

  const probs = new Float64Array(cCount);
  let sumExp = 0;
  for (let c = 0; c < cCount; c++) {
    const e = Math.exp(Math.max(-35, Math.min(35, logits[c] - maxLogit)));
    probs[c] = e;
    sumExp += e;
  }
  const inv = sumExp > 0 ? 1 / sumExp : 1 / Math.max(1, cCount);
  for (let c = 0; c < cCount; c++) probs[c] *= inv;
  return { hiddenPre, hidden, probs };
}

function mlpTrainStep(
  state: MlpState,
  vocab: Map<string, VocabEntry>,
  tokens: string[],
  targetCategory: string,
  lr: number
): { loss: number; correct: boolean } {
  const y = ensureCategoryNeuron(state, targetCategory);
  const input = poolSentenceEmbeddings(vocab, tokens);
  const { hiddenPre, hidden, probs } = mlpForward(state, input);
  const cCount = state.categories.length;

  let pred = 0;
  for (let c = 1; c < cCount; c++) {
    if (probs[c] > probs[pred]) pred = c;
  }
  const loss = -Math.log(Math.max(1e-9, probs[y]));

  // Çıktı katmanı gradyanı + gizli katmana geri yayılım
  const dHidden = new Float32Array(HIDDEN_DIM);
  for (let c = 0; c < cCount; c++) {
    const dOut = probs[c] - (c === y ? 1 : 0);
    const off = c * HIDDEN_DIM;
    for (let h = 0; h < HIDDEN_DIM; h++) {
      dHidden[h] += dOut * state.w2[off + h];
      state.w2[off + h] -= lr * (dOut * hidden[h] + 1e-4 * state.w2[off + h]);
    }
    state.b2[c] -= lr * dOut;
  }

  // ReLU + giriş katmanı geri yayılımı + embedding uçtan uca ince ayar
  const dInput = new Float32Array(EMBED_DIM);
  for (let h = 0; h < HIDDEN_DIM; h++) {
    if (hiddenPre[h] <= 0) continue;
    const dh = dHidden[h];
    const off = h * EMBED_DIM;
    for (let i = 0; i < EMBED_DIM; i++) {
      dInput[i] += dh * state.w1[off + i];
      state.w1[off + i] -= lr * (dh * input[i] + 1e-4 * state.w1[off + i]);
    }
    state.b1[h] -= lr * dh;
  }

  // End-to-end embedding güncellemesi (kelimelerin anlam uzayı kategoriyle hizalanır!)
  const tokLen = Math.max(1, tokens.length);
  const embLr = (lr * 0.25) / tokLen;
  for (const tok of tokens) {
    const e = vocab.get(tok);
    if (!e) continue;
    for (let i = 0; i < EMBED_DIM; i++) {
      e.emb[i] = Math.max(-3, Math.min(3, e.emb[i] - embLr * dInput[i]));
    }
  }

  return { loss, correct: pred === y };
}

// --- 2. N-gram İstatistiksel Dil Modeli ---

function recordNgrams(db: DatabaseSync, tokens: string[]): void {
  const stmt = db.prepare(`
    INSERT INTO lm_ngrams (ctx, next_word, count, ord)
    VALUES (?, ?, 1, ?)
    ON CONFLICT(ctx, next_word, ord) DO UPDATE SET count = count + 1
  `);
  for (let i = 0; i < tokens.length - 1; i++) {
    stmt.run(tokens[i], tokens[i + 1], 2);
    if (i + 2 < tokens.length) {
      stmt.run(`${tokens[i]} ${tokens[i + 1]}`, tokens[i + 2], 3);
    }
  }
}

export function predictNextWords(prompt: string, topK = 5): LmNextWordCandidate[] {
  const db = ensureLmDb();
  const { norm } = tokenizeSentence(prompt);
  if (norm.length === 0) return [];

  const results: LmNextWordCandidate[] = [];
  const seen = new Set<string>();

  if (norm.length >= 2) {
    const triCtx = `${norm[norm.length - 2]} ${norm[norm.length - 1]}`;
    const triRows = db
      .prepare('SELECT next_word, count FROM lm_ngrams WHERE ctx = ? AND ord = 3 ORDER BY count DESC LIMIT 10')
      .all(triCtx) as unknown as Array<{ next_word: string; count: number }>;
    const triTotal = triRows.reduce((s, r) => s + Number(r.count || 0), 0);
    for (const r of triRows) {
      results.push({
        word: r.next_word,
        probability: Number((Number(r.count) / Math.max(1, triTotal)).toFixed(4)),
        count: Number(r.count),
        order: 3,
      });
      seen.add(r.next_word);
    }
  }

  const biCtx = norm[norm.length - 1];
  const biRows = db
    .prepare('SELECT next_word, count FROM lm_ngrams WHERE ctx = ? AND ord = 2 ORDER BY count DESC LIMIT 10')
    .all(biCtx) as unknown as Array<{ next_word: string; count: number }>;
  const biTotal = biRows.reduce((s, r) => s + Number(r.count || 0), 0);
  for (const r of biRows) {
    if (seen.has(r.next_word)) continue;
    results.push({
      word: r.next_word,
      probability: Number(((Number(r.count) / Math.max(1, biTotal)) * (results.length > 0 ? 0.65 : 1)).toFixed(4)),
      count: Number(r.count),
      order: 2,
    });
  }

  results.sort((a, b) => b.probability - a.probability);
  return results.slice(0, Math.max(1, topK));
}

function computePerplexity(db: DatabaseSync, sentences: TrainingSentence[]): number {
  const vocabCountRow = db.prepare('SELECT COUNT(*) AS cnt FROM lm_vocab').get() as { cnt: number };
  const vSize = Math.max(10, Number(vocabCountRow.cnt || 10));
  let logProbSum = 0;
  let tokenCount = 0;

  for (const s of sentences.slice(0, 60)) {
    for (let i = 0; i < s.tokens.length - 1; i++) {
      const ctx = s.tokens[i];
      const next = s.tokens[i + 1];
      const totalRow = db
        .prepare('SELECT COALESCE(SUM(count), 0) AS total FROM lm_ngrams WHERE ctx = ? AND ord = 2')
        .get(ctx) as { total: number };
      const matchRow = db
        .prepare('SELECT count FROM lm_ngrams WHERE ctx = ? AND next_word = ? AND ord = 2')
        .get(ctx, next) as { count: number } | undefined;
      // Laplace (add-1) yumuşatması
      const p = (Number(matchRow?.count || 0) + 1) / (Number(totalRow.total || 0) + vSize);
      logProbSum += Math.log(p);
      tokenCount++;
    }
  }
  if (tokenCount === 0) return Number(vSize.toFixed(2));
  return Number(Math.exp(-logProbSum / tokenCount).toFixed(2));
}

// --- 3. Bilgi Grafiği (Concepts + Typed Edges + Natural Fact Extraction) ---

function upsertConcept(db: DatabaseSync, name: string, category: string, summary: string): void {
  const cName = canonicalConcept(name);
  if (!cName || cName.length < 2) return;
  const now = new Date().toISOString();
  db.prepare(`
    INSERT INTO lm_concepts (name, category, summary, updated_at)
    VALUES (?, ?, ?, ?)
    ON CONFLICT(name) DO UPDATE SET
      category = CASE WHEN excluded.category != 'genel_sohbet' THEN excluded.category ELSE lm_concepts.category END,
      summary = CASE WHEN length(excluded.summary) > 0 THEN excluded.summary ELSE lm_concepts.summary END,
      updated_at = excluded.updated_at
  `).run(cName, category || 'genel_sohbet', summary.trim().slice(0, 320), now);
}

function upsertEdge(
  db: DatabaseSync,
  subject: string,
  predicate: string,
  object: string,
  source = 'chat',
  delta = 1
): void {
  const s = canonicalConcept(subject);
  const p = predicate.trim().slice(0, 40);
  const o = object.trim().slice(0, 120);
  if (!s || !o || s.length < 2 || o.length < 2) return;
  db.prepare(`
    INSERT INTO lm_edges (subject, predicate, object, weight, source, updated_at)
    VALUES (?, ?, ?, ?, ?, ?)
    ON CONFLICT(subject, predicate, object) DO UPDATE SET
      weight = weight + excluded.weight,
      updated_at = excluded.updated_at
  `).run(s, p, o, delta, source, new Date().toISOString());
}

function inferCategoryFromObject(objText: string): string {
  const n = normalizeWord(objText);
  if (/selam|konusma|sohbet|halhatir|vedalas/.test(n)) return 'sohbet_selamlasma';
  if (/meyve|yiyecek|sebze|tatli|besin|yemek|icecek/.test(n)) return 'meyve_yiyecek';
  if (/hayvan|canli|kus|balik|memeli|evcil/.test(n)) return 'hayvan_canli';
  if (/duygu|his|ruh/.test(n)) return 'duygu_ifade';
  if (/yazilim|kod|program|dil|algoritma|veri|yapayzeka|bilgisayar/.test(n)) return 'yazilim_kod';
  if (/matematik|fizik|kimya|bilim|sayisal|enerji/.test(n)) return 'matematik_bilim';
  if (/nesne|esya|alet|arac/.test(n)) return 'nesne_esya';
  return 'genel_sohbet';
}

function extractNaturalFacts(text: string): Array<{ subject: string; predicate: string; object: string; inferredCat: string }> {
  const cleaned = text
    .replace(/^(?:öğren|ogren|kaydet|bilgi|hatırla|hatirla)\s*[:=-]\s*/i, '')
    .trim();
  const facts: Array<{ subject: string; predicate: string; object: string; inferredCat: string }> = [];

  // Kalıp 1: "X ve Y bir Z'dir" veya "X ve Y Z'dir"
  const pairMatch = cleaned.match(
    /^([a-zA-ZçğıöşüÇĞİÖŞÜ0-9]+)\s+(?:ve|ile|,)\s+([a-zA-ZçğıöşüÇĞİÖŞÜ0-9]+)\s+(?:da|de)?\s*(?:bir\s+)?([a-zA-ZçğıöşüÇĞİÖŞÜ0-9\s]{2,48}?)(?:dir|dır|dur|dür|tir|tır|tur|tür|ler|lar|d[ıi]r)?\.?$/i
  );
  if (pairMatch) {
    const s1 = canonicalConcept(pairMatch[1]);
    const s2 = canonicalConcept(pairMatch[2]);
    const obj = pairMatch[3].trim();
    const cat = inferCategoryFromObject(obj);
    if (s1 && s2 && obj) {
      facts.push({ subject: s1, predicate: 'is_a', object: obj, inferredCat: cat });
      facts.push({ subject: s2, predicate: 'is_a', object: obj, inferredCat: cat });
      facts.push({ subject: s1, predicate: 'related_to', object: s2, inferredCat: cat });
      return facts;
    }
  }

  // Kalıp 2: "X ... için kullanılır"
  const usedForMatch = cleaned.match(
    /^([a-zA-ZçğıöşüÇĞİÖŞÜ0-9,\s]{2,40}?)\s+([a-zA-ZçğıöşüÇĞİÖŞÜ0-9\s]{2,60}?)\s+(?:için|icin)\s+(?:kullanılır|kullanilir|söylenir|soylenir|yazılır|yazilir)\.?$/i
  );
  if (usedForMatch) {
    const subjects = usedForMatch[1]
      .split(/[\s,]+/)
      .map((x) => canonicalConcept(x))
      .filter((x) => x.length >= 2 && !LIGHT_STOP.has(x));
    const obj = usedForMatch[2].trim();
    const cat = inferCategoryFromObject(obj);
    for (const s of subjects) {
      facts.push({ subject: s, predicate: 'used_for', object: obj, inferredCat: cat });
    }
    if (facts.length > 0) return facts;
  }

  // Kalıp 3: "X bir Y'dir" / "X Y demektir" / "X: Y"
  const isAMatch = cleaned.match(
    /^([a-zA-ZçğıöşüÇĞİÖŞÜ0-9]{2,32})\s+(?:da|de)?\s*(?:bir\s+)?([a-zA-ZçğıöşüÇĞİÖŞÜ0-9\s]{2,60}?)(?:dir|dır|dur|dür|tir|tır|tur|tür|demektir|anlamına gelir|anlamina gelir)\.?$/i
  );
  if (isAMatch && !/^(bir|bu|su|şu|o|ne|kim|nasil|nasıl|cok|çok|ve|ile|da|de|ben|sen)$/i.test(isAMatch[1])) {
    const s = canonicalConcept(isAMatch[1]);
    const obj = isAMatch[2]
      .replace(/^(?:bir)\s+/i, '')
      .replace(/(?:dir|dır|dur|dür|tir|tır|tur|tür)$/i, '')
      .trim();
    if (s && obj && obj.length >= 2) {
      facts.push({
        subject: s,
        predicate: 'is_a',
        object: obj,
        inferredCat: inferCategoryFromObject(obj),
      });
      return facts;
    }
  }

  const colonMatch = cleaned.match(/^([a-zA-ZçğıöşüÇĞİÖŞÜ0-9]{2,32})\s*[:=]\s*([a-zA-ZçğıöşüÇĞİÖŞÜ0-9\s,]{2,80})$/);
  if (colonMatch) {
    const s = canonicalConcept(colonMatch[1]);
    const obj = colonMatch[2].trim();
    facts.push({
      subject: s,
      predicate: 'is_a',
      object: obj,
      inferredCat: inferCategoryFromObject(obj),
    });
    return facts;
  }

  return facts;
}

function getEdgesForConcept(db: DatabaseSync, concept: string): GraphEdge[] {
  const c = canonicalConcept(concept);
  const rows = db
    .prepare(
      `SELECT subject, predicate, object, weight, source
       FROM lm_edges
       WHERE subject = ? OR object = ?
       ORDER BY weight DESC
       LIMIT 12`
    )
    .all(c, c) as unknown as GraphEdge[];
  return rows.map((r) => ({
    ...r,
    weight: Number(r.weight || 1),
  }));
}

function getConceptMultiHopFacts(db: DatabaseSync, concept: string): GraphEdge[] {
  const firstHop = getEdgesForConcept(db, concept);
  const seen = new Set(firstHop.map((e) => `${e.subject}|${e.predicate}|${e.object}`));
  const results = [...firstHop];

  for (const edge of firstHop.slice(0, 4)) {
    const hopTarget = edge.subject === canonicalConcept(concept) ? edge.object : edge.subject;
    const secondHop = getEdgesForConcept(db, hopTarget).slice(0, 3);
    for (const e2 of secondHop) {
      const key = `${e2.subject}|${e2.predicate}|${e2.object}`;
      if (!seen.has(key)) {
        seen.add(key);
        results.push(e2);
      }
    }
  }
  return results.slice(0, 12);
}

// --- 4. Boot & Toplu Eğitim ---

function loadSentences(db: DatabaseSync): TrainingSentence[] {
  const rows = db
    .prepare('SELECT id, text, tokens_json, category, source FROM lm_sentences ORDER BY id DESC LIMIT 400')
    .all() as unknown as Array<{
    id: number;
    text: string;
    tokens_json: string;
    category: string;
    source: string;
  }>;
  return rows.map((r) => ({
    id: Number(r.id),
    text: r.text,
    tokens: JSON.parse(r.tokens_json) as string[],
    category: r.category,
    source: r.source,
  }));
}

function ensureBootstrappedLm(db: DatabaseSync): void {
  if (getLmMeta(db, 'lm_boot_v1', '') === 'true') return;
  const now = new Date().toISOString();
  const vocab = loadVocab(db);
  const mlp = loadMlp(db);

  for (const f of SEED_FACTS) {
    upsertConcept(db, f.s, f.cat, f.summary);
    upsertEdge(db, f.s, f.p, f.o, 'seed', 2);
    const { entry } = ensureWordEntry(db, vocab, f.s, f.s, f.cat);
    entry.category = f.cat;
    saveVocabEntry(db, entry);
  }

  for (const s of SEED_SENTENCES) {
    const { raw, norm } = tokenizeSentence(s.text);
    for (let i = 0; i < norm.length; i++) {
      ensureWordEntry(db, vocab, norm[i], raw[i], s.category);
    }
    db.prepare(
      'INSERT INTO lm_sentences (text, tokens_json, category, source, created_at) VALUES (?, ?, ?, ?, ?)'
    ).run(s.text, JSON.stringify(norm), s.category, 'seed', now);
    recordNgrams(db, norm);
    const cIdx = ensureCategoryNeuron(mlp, s.category);
    mlp.classSamples[cIdx] = (mlp.classSamples[cIdx] ?? 0) + 1;
  }

  const allSents = loadSentences(db);
  // Başlangıç Skip-Gram + MLP geri yayılım eğitimi (sıfırdan gerçek eğitim)
  for (let epoch = 0; epoch < 14; epoch++) {
    const lr = 0.08 * (1 - epoch / 22);
    for (const s of allSents) {
      trainSkipGramOnTokens(vocab, s.tokens, lr);
    }
  }
  let lastLoss = 0;
  let lastAcc = 0;
  for (let epoch = 0; epoch < 22; epoch++) {
    const lr = 0.14 * (1 - epoch / 30);
    let lossSum = 0;
    let correct = 0;
    for (const s of allSents) {
      const r = mlpTrainStep(mlp, vocab, s.tokens, s.category, lr);
      lossSum += r.loss;
      if (r.correct) correct++;
    }
    lastLoss = lossSum / Math.max(1, allSents.length);
    lastAcc = correct / Math.max(1, allSents.length);
  }

  for (const entry of vocab.values()) {
    saveVocabEntry(db, entry);
  }
  mlp.trainLoss = Number(lastLoss.toFixed(4));
  mlp.accuracy = Number(lastAcc.toFixed(4));
  mlp.epochsCompleted = 22;
  mlp.lastTrainedAt = now;
  saveMlp(db, mlp);
  setLmMeta(db, 'lm_boot_v1', 'true');
  setLmMeta(db, 'pending_concept', '');
}

// --- 5. PCA 2B Embedding Projeksiyonu (Gerçek Güç İterasyonu Yöntemi) ---

function computePca2D(entries: VocabEntry[]): Array<{ word: string; x: number; y: number; category: string; count: number }> {
  if (entries.length === 0) return [];
  const sample = [...entries].sort((a, b) => b.count - a.count).slice(0, 48);
  const n = sample.length;
  const mean = new Float64Array(EMBED_DIM);
  for (const e of sample) {
    for (let i = 0; i < EMBED_DIM; i++) mean[i] += e.emb[i];
  }
  for (let i = 0; i < EMBED_DIM; i++) mean[i] /= n;

  const centered: Float64Array[] = sample.map((e) => {
    const v = new Float64Array(EMBED_DIM);
    for (let i = 0; i < EMBED_DIM; i++) v[i] = e.emb[i] - mean[i];
    return v;
  });

  const powerIteration = (deflate?: Float64Array): Float64Array => {
    const vec = new Float64Array(EMBED_DIM);
    for (let i = 0; i < EMBED_DIM; i++) vec[i] = Math.sin(i * 1.7 + (deflate ? 2.1 : 0.3));
    for (let it = 0; it < 18; it++) {
      const next = new Float64Array(EMBED_DIM);
      for (const row of centered) {
        let dot = 0;
        for (let i = 0; i < EMBED_DIM; i++) dot += row[i] * vec[i];
        for (let i = 0; i < EMBED_DIM; i++) next[i] += dot * row[i];
      }
      if (deflate) {
        let proj = 0;
        for (let i = 0; i < EMBED_DIM; i++) proj += next[i] * deflate[i];
        for (let i = 0; i < EMBED_DIM; i++) next[i] -= proj * deflate[i];
      }
      let normSq = 0;
      for (let i = 0; i < EMBED_DIM; i++) normSq += next[i] * next[i];
      const norm = Math.sqrt(normSq) || 1;
      for (let i = 0; i < EMBED_DIM; i++) vec[i] = next[i] / norm;
    }
    return vec;
  };

  const pc1 = powerIteration();
  const pc2 = powerIteration(pc1);

  const rawPts = sample.map((e, idx) => {
    const row = centered[idx];
    let x = 0;
    let y = 0;
    for (let i = 0; i < EMBED_DIM; i++) {
      x += row[i] * pc1[i];
      y += row[i] * pc2[i];
    }
    return { word: e.display || e.word, x, y, category: e.category, count: e.count };
  });

  const maxAbs = Math.max(
    1e-4,
    ...rawPts.map((p) => Math.max(Math.abs(p.x), Math.abs(p.y)))
  );
  return rawPts.map((p) => ({
    ...p,
    x: Number((p.x / maxAbs).toFixed(4)),
    y: Number((p.y / maxAbs).toFixed(4)),
  }));
}

export function findSimilarWords(wordRaw: string, topK = 6): LmNeighbor[] {
  const db = ensureLmDb();
  const vocab = loadVocab(db);
  const w = normalizeWord(wordRaw);
  const target = vocab.get(w) ?? vocab.get(canonicalConcept(wordRaw));
  if (!target) return [];

  const list: LmNeighbor[] = [];
  for (const other of vocab.values()) {
    if (other.word === target.word || other.word.length < 2) continue;
    list.push({
      word: other.display || other.word,
      similarity: Number(cosineFloat(target.emb, other.emb).toFixed(4)),
      category: other.category,
      count: other.count,
    });
  }
  list.sort((a, b) => b.similarity - a.similarity);
  return list.slice(0, Math.max(1, topK));
}

export function measureWordRelation(wordA: string, wordB: string): {
  wordA: string;
  wordB: string;
  foundA: boolean;
  foundB: boolean;
  cosineSimilarity: number;
  sharedConcepts: string[];
  directEdges: GraphEdge[];
  explanation: string;
} {
  const db = ensureLmDb();
  const vocab = loadVocab(db);
  const na = canonicalConcept(wordA);
  const nb = canonicalConcept(wordB);
  const ea = vocab.get(normalizeWord(wordA)) ?? vocab.get(na);
  const eb = vocab.get(normalizeWord(wordB)) ?? vocab.get(nb);

  const sim = ea && eb ? Number(cosineFloat(ea.emb, eb.emb).toFixed(4)) : 0;
  const edgesA = getEdgesForConcept(db, na);
  const edgesB = getEdgesForConcept(db, nb);
  const objsA = new Set(edgesA.map((e) => normalizeWord(e.object)));
  const sharedConcepts = edgesB
    .filter((e) => objsA.has(normalizeWord(e.object)))
    .map((e) => e.object);
  const directEdges = edgesA.filter(
    (e) => canonicalConcept(e.object) === nb || canonicalConcept(e.subject) === nb
  );

  let explanation = '';
  if (!ea || !eb) {
    explanation = `Henüz "${!ea ? wordA : wordB}" kelimesi vektör uzayında yok; sohbetten öğretirseniz hemen ilişkilendirebilirim.`;
  } else if (sharedConcepts.length > 0) {
    explanation = `"${wordA}" ve "${wordB}" aynı üst kavram(lar)a bağlı: ${sharedConcepts.join(', ')}. 64B kosinüs benzerliği: %${Math.round(sim * 100)}.`;
  } else if (directEdges.length > 0) {
    explanation = `"${wordA}" ile "${wordB}" arasında doğrudan bilgi bağı bulundu (${directEdges[0].predicate}). 64B benzerlik: %${Math.round(sim * 100)}.`;
  } else {
    explanation = `64B embedding uzayındaki kosinüs benzerliği: %${Math.round(sim * 100)}. Birlikte cümle içinde kullandıkça vektörleri birbirine daha da yaklaşır.`;
  }

  return {
    wordA,
    wordB,
    foundA: Boolean(ea),
    foundB: Boolean(eb),
    cosineSimilarity: sim,
    sharedConcepts,
    directEdges,
    explanation,
  };
}

// --- 6. Toplu Metin Öğretici ve Pekiştirme (Uyku) Döngüsü ---

export function teachTextCorpus(params: {
  text: string;
  category?: string;
  epochs?: number;
}): {
  sentencesAdded: number;
  newWords: number;
  factsLearned: number;
  mlpLoss: number;
  mlpAccuracy: number;
  perplexity: number;
  status: LmStatusSnapshot;
} {
  const db = ensureLmDb();
  const vocab = loadVocab(db);
  const mlp = loadMlp(db);
  const now = new Date().toISOString();

  const lines = params.text
    .split(/\r?\n|[.!?]+/)
    .map((l) => l.trim())
    .filter((l) => l.length >= 2);

  let sentencesAdded = 0;
  let newWords = 0;
  let factsLearned = 0;

  for (const line of lines.slice(0, 60)) {
    const { raw, norm } = tokenizeSentence(line);
    if (norm.length === 0) continue;

    const extracted = extractNaturalFacts(line);
    const chosenCat = params.category || extracted[0]?.inferredCat || inferQuickCategory(norm);

    for (let i = 0; i < norm.length; i++) {
      const res = ensureWordEntry(db, vocab, norm[i], raw[i], chosenCat);
      if (res.isNew) newWords++;
    }
    for (const f of extracted) {
      upsertConcept(db, f.subject, f.inferredCat, line);
      upsertEdge(db, f.subject, f.predicate, f.object, 'corpus', 1);
      const res = ensureWordEntry(db, vocab, f.subject, f.subject, f.inferredCat);
      res.entry.category = f.inferredCat;
      saveVocabEntry(db, res.entry);
      factsLearned++;
    }

    db.prepare(
      'INSERT INTO lm_sentences (text, tokens_json, category, source, created_at) VALUES (?, ?, ?, ?, ?)'
    ).run(line, JSON.stringify(norm), chosenCat, 'corpus', now);
    recordNgrams(db, norm);
    const cIdx = ensureCategoryNeuron(mlp, chosenCat);
    mlp.classSamples[cIdx] = (mlp.classSamples[cIdx] ?? 0) + 1;
    sentencesAdded++;
  }

  const allSents = loadSentences(db);
  const epCount = Math.max(1, Math.min(20, params.epochs ?? 6));
  let lastLoss = 0;
  let lastAcc = 0;

  for (let epoch = 0; epoch < epCount; epoch++) {
    const lr = 0.065 * (1 - epoch / (epCount + 4));
    for (const s of allSents) {
      trainSkipGramOnTokens(vocab, s.tokens, lr);
    }
    let lossSum = 0;
    let correct = 0;
    for (const s of allSents) {
      const r = mlpTrainStep(mlp, vocab, s.tokens, s.category, 0.11 * (1 - epoch / (epCount + 6)));
      lossSum += r.loss;
      if (r.correct) correct++;
    }
    lastLoss = lossSum / Math.max(1, allSents.length);
    lastAcc = correct / Math.max(1, allSents.length);
  }

  for (const e of vocab.values()) saveVocabEntry(db, e);
  mlp.trainLoss = Number(lastLoss.toFixed(4));
  mlp.accuracy = Number(lastAcc.toFixed(4));
  mlp.epochsCompleted += epCount;
  mlp.lastTrainedAt = now;
  saveMlp(db, mlp);

  const pp = computePerplexity(db, allSents);
  setLmMeta(db, 'perplexity', String(pp));

  return {
    sentencesAdded,
    newWords,
    factsLearned,
    mlpLoss: mlp.trainLoss,
    mlpAccuracy: mlp.accuracy,
    perplexity: pp,
    status: getNeuralLmStatus(),
  };
}

export function consolidateNeuralLm(epochs = 10): {
  epochsRun: number;
  lossBefore: number;
  lossAfter: number;
  accuracyAfter: number;
  perplexity: number;
  embeddingSteps: number;
  status: LmStatusSnapshot;
} {
  const db = ensureLmDb();
  const vocab = loadVocab(db);
  const mlp = loadMlp(db);
  const sents = loadSentences(db);
  const lossBefore = mlp.trainLoss;

  const epCount = Math.max(1, Math.min(25, epochs));
  let embeddingSteps = 0;
  let lastLoss = lossBefore;
  let lastAcc = mlp.accuracy;

  for (let epoch = 0; epoch < epCount; epoch++) {
    const embLr = 0.06 * (1 - epoch / (epCount + 4));
    for (const s of sents) {
      embeddingSteps += trainSkipGramOnTokens(vocab, s.tokens, embLr);
    }
    let lossSum = 0;
    let correct = 0;
    for (const s of sents) {
      const r = mlpTrainStep(mlp, vocab, s.tokens, s.category, 0.1 * (1 - epoch / (epCount + 5)));
      lossSum += r.loss;
      if (r.correct) correct++;
    }
    lastLoss = lossSum / Math.max(1, sents.length);
    lastAcc = correct / Math.max(1, sents.length);
  }

  for (const e of vocab.values()) saveVocabEntry(db, e);
  const now = new Date().toISOString();
  mlp.trainLoss = Number(lastLoss.toFixed(4));
  mlp.accuracy = Number(lastAcc.toFixed(4));
  mlp.epochsCompleted += epCount;
  mlp.lastTrainedAt = now;
  saveMlp(db, mlp);

  const pp = computePerplexity(db, sents);
  setLmMeta(db, 'perplexity', String(pp));

  return {
    epochsRun: epCount,
    lossBefore,
    lossAfter: mlp.trainLoss,
    accuracyAfter: mlp.accuracy,
    perplexity: pp,
    embeddingSteps,
    status: getNeuralLmStatus(),
  };
}

function inferQuickCategory(normTokens: string[]): string {
  if (normTokens.some((t) => CONVERSATION_ROLE_HINTS.has(t))) return 'sohbet_selamlasma';
  if (normTokens.some((t) => /nedir|kimdir|nasil|neden|nerede|ne\b|acikla/.test(t))) return 'soru_bilgi';
  if (normTokens.some((t) => /javascript|python|typescript|kod|algoritma|sql|api/.test(t))) return 'yazilim_kod';
  if (normTokens.some((t) => /matematik|fizik|dalga|frekans|enerji|denklem/.test(t))) return 'matematik_bilim';
  return 'genel_sohbet';
}

function classifyWithMlp(
  state: MlpState,
  vocab: Map<string, VocabEntry>,
  tokens: string[]
): Array<{ category: string; label: string; probability: number }> {
  const input = poolSentenceEmbeddings(vocab, tokens);
  const { probs } = mlpForward(state, input);
  const out: Array<{ category: string; label: string; probability: number }> = [];
  for (let c = 0; c < state.categories.length; c++) {
    const cat = state.categories[c];
    out.push({
      category: cat,
      label: DISPLAY_CATEGORY_LABELS[cat] ?? cat,
      probability: Number(probs[c].toFixed(4)),
    });
  }
  out.sort((a, b) => b.probability - a.probability);
  return out;
}

// --- 7. Ana Canlı Sohbet & Öğrenme Motoru (`chatAndLearn`) ---

export function chatAndLearn(messageRaw: string, explicitCategory?: string): LmChatResponse {
  const db = ensureLmDb();
  const vocab = loadVocab(db);
  const mlp = loadMlp(db);
  const message = messageRaw.trim();
  const { raw, norm } = tokenizeSentence(message);
  const now = new Date().toISOString();

  const learnedUpdate: LmLearnedUpdate = {
    newWords: [],
    extractedFacts: [],
    embeddingUpdates: 0,
    mlpUpdated: false,
    lmUpdated: false,
  };

  // Giriş öncesi MLP tahmini (bilinmeyenleri tespit etmek için)
  const knownMask = norm.map((tok) => vocab.has(tok) || vocab.has(canonicalConcept(tok)));
  const beforeProbs = classifyWithMlp(mlp, vocab, norm);
  learnedUpdate.categoryBefore = beforeProbs[0]?.category;
  learnedUpdate.confidenceBefore = beforeProbs[0]?.probability;

  let pendingConcept = getLmMeta(db, 'pending_concept', '');

  // A. Soru mu?
  const lowerMsg = message.toLocaleLowerCase('tr-TR');
  const isQuestion =
    /\?$/.test(message) ||
    /\b(nedir|ne\s+demek|kimdir|ne\s+işe\s+yarar|ne\s+ise\s+yarar|neler\s+biliyorsun|arasındaki\s+ilişki|arasindaki\s+iliski|benzer\s+mi|açıkla|acikla|anlat)\b/i.test(
      lowerMsg
    );

  // B. Doğrudan öğretme ifadesi mi?
  const directFacts = !isQuestion ? extractNaturalFacts(message) : [];

  // C. Bekleyen bilinmeyen kavram varsa ve kullanıcı şimdi tanımını yazıyorsa otomatik bağla!
  let boundPending = false;
  if (
    pendingConcept &&
    !isQuestion &&
    directFacts.length === 0 &&
    norm.length >= 1 &&
    !norm.every((t) => CONVERSATION_ROLE_HINTS.has(t))
  ) {
    const normalizedObj = message
      .replace(/^(?:bir)\s+/i, '')
      .replace(/(?:dir|dır|dur|dür|tir|tır|tur|tür)\.?$/i, '')
      .replace(/\.$/, '')
      .trim() || message.slice(0, 80);
    const inferredCat = explicitCategory || inferCategoryFromObject(normalizedObj);
    upsertConcept(db, pendingConcept, inferredCat, message);
    upsertEdge(db, pendingConcept, 'is_a', normalizedObj.slice(0, 80), 'dialog', 2);
    const entryRes = ensureWordEntry(db, vocab, pendingConcept, pendingConcept, inferredCat);
    entryRes.entry.category = inferredCat;
    saveVocabEntry(db, entryRes.entry);

    learnedUpdate.extractedFacts.push({
      subject: pendingConcept,
      predicate: 'is_a',
      object: normalizedObj.slice(0, 80),
    });
    const combinedTokens = [pendingConcept, ...norm];
    for (let i = 0; i < norm.length; i++) {
      const r = ensureWordEntry(db, vocab, norm[i], raw[i], inferredCat);
      if (r.isNew) learnedUpdate.newWords.push(raw[i]);
    }
    learnedUpdate.embeddingUpdates += trainSkipGramOnTokens(vocab, combinedTokens, 0.11);
    for (let k = 0; k < 5; k++) {
      mlpTrainStep(mlp, vocab, combinedTokens, inferredCat, 0.18);
    }
    learnedUpdate.mlpUpdated = true;
    db.prepare(
      'INSERT INTO lm_sentences (text, tokens_json, category, source, created_at) VALUES (?, ?, ?, ?, ?)'
    ).run(`${pendingConcept} ${message}`, JSON.stringify(combinedTokens), inferredCat, 'dialog', now);
    recordNgrams(db, combinedTokens);
    learnedUpdate.lmUpdated = true;
    boundPending = true;
  }

  // D. İki kelime arası ilişki sorusu ("elma ile armut benzer mi?")
  const relMatch = lowerMsg.match(
    /([a-zçğıöşü0-9]+)\s+(?:ile|ve)\s+([a-zçğıöşü0-9]+)\s+(?:benzer|ilişki|iliski|fark|bağlantı|baglanti)/i
  );

  // E. Yeni olguları kaydet + Skip-Gram & MLP canlı güncelle
  if (directFacts.length > 0) {
    for (const f of directFacts) {
      const cat = explicitCategory || f.inferredCat;
      upsertConcept(db, f.subject, cat, message);
      upsertEdge(db, f.subject, f.predicate, f.object, 'chat', 2);
      const subRes = ensureWordEntry(db, vocab, f.subject, f.subject, cat);
      subRes.entry.category = cat;
      saveVocabEntry(db, subRes.entry);
      if (subRes.isNew) learnedUpdate.newWords.push(f.subject);
      learnedUpdate.extractedFacts.push({
        subject: f.subject,
        predicate: f.predicate,
        object: f.object,
      });
    }
    for (let i = 0; i < norm.length; i++) {
      const res = ensureWordEntry(
        db,
        vocab,
        norm[i],
        raw[i],
        explicitCategory || directFacts[0].inferredCat
      );
      if (res.isNew && !learnedUpdate.newWords.includes(raw[i])) {
        learnedUpdate.newWords.push(raw[i]);
      }
    }
    for (let k = 0; k < 4; k++) {
      learnedUpdate.embeddingUpdates += trainSkipGramOnTokens(vocab, norm, 0.1);
    }
    const targetCat = explicitCategory || directFacts[0].inferredCat;
    for (let k = 0; k < 6; k++) {
      mlpTrainStep(mlp, vocab, norm, targetCat, 0.18);
    }
    ensureCategoryNeuron(mlp, targetCat);
    const ci = mlp.categories.indexOf(targetCat);
    mlp.classSamples[ci] = (mlp.classSamples[ci] ?? 0) + 1;
    learnedUpdate.mlpUpdated = true;
    db.prepare(
      'INSERT INTO lm_sentences (text, tokens_json, category, source, created_at) VALUES (?, ?, ?, ?, ?)'
    ).run(message, JSON.stringify(norm), targetCat, 'chat', now);
    recordNgrams(db, norm);
    learnedUpdate.lmUpdated = true;
    pendingConcept = '';
    setLmMeta(db, 'pending_concept', '');
  }

  // F. Selamlaşma / konuşma kelimeleri veya bilinmeyen kelimeler
  const convWords = norm.filter((t) => CONVERSATION_ROLE_HINTS.has(t));
  const unknownList: string[] = [];
  for (let i = 0; i < norm.length; i++) {
    if (!knownMask[i] && !LIGHT_STOP.has(norm[i]) && norm[i].length >= 2) {
      unknownList.push(raw[i]);
    }
  }

  // Tüm kelimeleri dağarcığa işle (gerçek öğrenme: ilk kez görülen kelime bile vektör alır!)
  if (directFacts.length === 0 && !boundPending) {
    const inferredCat = explicitCategory || (convWords.length > 0 ? 'sohbet_selamlasma' : beforeProbs[0]?.category || 'genel_sohbet');
    for (let i = 0; i < norm.length; i++) {
      const res = ensureWordEntry(db, vocab, norm[i], raw[i], inferredCat);
      if (res.isNew && !learnedUpdate.newWords.includes(raw[i])) {
        learnedUpdate.newWords.push(raw[i]);
      }
    }
    if (norm.length >= 2) {
      learnedUpdate.embeddingUpdates += trainSkipGramOnTokens(vocab, norm, 0.065);
      recordNgrams(db, norm);
      learnedUpdate.lmUpdated = true;
    }
    // Açık kategori verildiyse MLP'yi doğrudan eğit
    if (explicitCategory) {
      for (let k = 0; k < 5; k++) {
        mlpTrainStep(mlp, vocab, norm, explicitCategory, 0.16);
      }
      learnedUpdate.mlpUpdated = true;
      db.prepare(
        'INSERT INTO lm_sentences (text, tokens_json, category, source, created_at) VALUES (?, ?, ?, ?, ?)'
      ).run(message, JSON.stringify(norm), explicitCategory, 'chat', now);
    }
  }

  // Kaydet
  for (const e of vocab.values()) saveVocabEntry(db, e);
  saveMlp(db, mlp);

  const afterProbs = classifyWithMlp(mlp, vocab, norm);
  learnedUpdate.categoryAfter = afterProbs[0]?.category;
  learnedUpdate.confidenceAfter = afterProbs[0]?.probability;

  // İlgili bilgi grafiği kayıtlarını topla
  let relatedFacts: GraphEdge[] = [];
  for (const tok of norm) {
    if (LIGHT_STOP.has(tok)) continue;
    const hops = getConceptMultiHopFacts(db, tok);
    for (const h of hops) {
      if (!relatedFacts.some((x) => x.subject === h.subject && x.predicate === h.predicate && x.object === h.object)) {
        relatedFacts.push(h);
      }
    }
  }
  relatedFacts = relatedFacts.slice(0, 10);

  // G. Akıllı Türkçe Yanıt Üretimi (tamamen yerel sinir ağı + grafik + embedding!)
  let reply = '';
  if (boundPending) {
    const oldPending = pendingConcept;
    pendingConcept = '';
    setLmMeta(db, 'pending_concept', '');
    const sims = findSimilarWords(oldPending, 3);
    reply = `Teşekkürler, öğrendim! "${oldPending}" kavramını bilgi grafiğime ve 64B vektör uzayıma kaydettim ("${message}").${
      sims.length > 0 ? ` En yakın vektör komşuları: ${sims.map((s) => `${s.word} (%${Math.round(s.similarity * 100)})`).join(', ')}.` : ''
    } Artık "${oldPending}" yazdığında ne olduğunu bileceğim.`;
  } else if (relMatch) {
    const rel = measureWordRelation(relMatch[1], relMatch[2]);
    reply = rel.explanation;
  } else if (directFacts.length > 0) {
    const summaryParts = directFacts.map((f) => `"${f.subject}" → ${f.object}`);
    const firstSub = directFacts[0].subject;
    const sims = findSimilarWords(firstSub, 3);
    reply = `Bunu gerçekten öğrendim ve sinir ağımı güncelledim: ${summaryParts.join(', ')}.${
      sims.length > 0
        ? ` 64B embedding uzayında "${firstSub}" kelimesine en yakın kavramlar: ${sims.map((s) => `${s.word} (%${Math.round(s.similarity * 100)})`).join(', ')}.`
        : ''
    }`;
  } else if (/neler\s+biliyorsun|hafızan\s+ne|kaç\s+kelime|kac\s+kelime/i.test(lowerMsg)) {
    const st = getNeuralLmStatus();
    reply = `Şu anda hiçbir harici API olmadan ${st.vocabSize} kelimeyi 64B vektör uzayında, ${st.conceptCount} kavramı ve ${st.edgeCount} bağlantıyı bilgi grafiğimde tutuyorum. MLP sınıflandırma doğruluğum %${Math.round(st.mlpAccuracy * 100)}, dil modeli belirsizliğim (perplexity) ${st.perplexity}.`;
  } else if (isQuestion) {
    const queryWords = norm.filter((t) => !LIGHT_STOP.has(t) && !/^(nedir|ne|demek|kimdir|nasil|neden|acikla|anlat|bu|kelime|ise|yarar)$/.test(t));
    const focus = queryWords[0] || norm[0];
    const conceptRow = focus
      ? (db.prepare('SELECT name, category, summary FROM lm_concepts WHERE name = ?').get(canonicalConcept(focus)) as ConceptNode | undefined)
      : undefined;
    if (conceptRow && (conceptRow.summary || relatedFacts.length > 0)) {
      const factLine = relatedFacts
        .slice(0, 4)
        .map((f) => `${f.subject} ${f.predicate === 'used_for' ? '→ kullanım:' : f.predicate === 'related_to' ? '↔' : '→'} ${f.object}`)
        .join(' · ');
      const sims = findSimilarWords(focus, 3);
      reply = `${conceptRow.summary || `"${focus}" hakkında bildiklerim:`}${factLine ? ` (${factLine})` : ''}.${
        sims.length > 0 ? ` Vektör uzayında yakın kelimeler: ${sims.map((s) => `${s.word} (%${Math.round(s.similarity * 100)})`).join(', ')}.` : ''
      }`;
    } else if (focus) {
      pendingConcept = canonicalConcept(focus);
      setLmMeta(db, 'pending_concept', pendingConcept);
      reply = `"${focus}" kelimesini henüz yeterince tanımıyorum. Bana ne olduğunu tek cümleyle yazar mısın? (Örn: "${focus} bir meyvedir" veya "konuşma için kullanılır") — hemen öğreneyim!`;
    } else {
      reply = 'Hangi kelime veya kavramı merak ettiğini yazarsan bilgi grafiğim ve vektör uzayımdan yanıtlayabilirim.';
    }
  } else if (convWords.length > 0 && convWords.length >= Math.ceil(norm.length / 2)) {
    const uniqueRaw = Array.from(new Set(raw.filter((_, i) => CONVERSATION_ROLE_HINTS.has(norm[i]))));
    const labels = uniqueRaw.join(', ');
    reply = `Merhaba! ${labels} — bunların günlük konuşma, selamlaşma ve hal-hatır sormak için kullanılan kelimeler olduğunu anlıyorum (MLP güveni: %${Math.round((afterProbs[0]?.probability ?? 0.5) * 100)}). İyiyim ve öğrenmeye hazırım! Bana istediğin herhangi bir kelimeyi ya da bilgiyi öğretebilirsin.`;
  } else if (unknownList.length > 0) {
    const targetWord = canonicalConcept(unknownList[0]);
    pendingConcept = targetWord;
    setLmMeta(db, 'pending_concept', pendingConcept);
    reply = `"${unknownList[0]}" kelimesini ilk kez görüyorum ve 64B vektör uzayıma ekledim! Ama anlamını henüz bilmiyorum — bana tek cümleyle "${unknownList[0]} nedir?" diye yazar mısın? (Örn: "bir meyvedir", "bir hayvandır" veya "konuşma kelimesidir")`;
  } else if (relatedFacts.length > 0) {
    const primary = raw[0];
    const conceptSummary = db
      .prepare('SELECT summary FROM lm_concepts WHERE name = ?')
      .get(canonicalConcept(norm[0])) as { summary: string } | undefined;
    const sims = findSimilarWords(norm[0], 3);
    reply = `"${primary}" kavramını tanıyorum: ${conceptSummary?.summary || relatedFacts.map((f) => `${f.subject} → ${f.object}`).join(' · ')}.${
      sims.length > 0 ? ` Yakın vektör komşuları: ${sims.map((s) => `${s.word} (%${Math.round(s.similarity * 100)})`).join(', ')}.` : ''
    }`;
  } else {
    const topCat = afterProbs[0];
    reply = `Yazdıklarını kelime dağarcığıma ve 64B vektör uzayıma işledim (tahmin: ${topCat?.label ?? 'Genel'} %${Math.round((topCat?.probability ?? 0) * 100)}). Daha net öğrenmem için "${raw[0] || 'kelime'} bir ...dır" şeklinde tanımlayabilirsin.`;
  }

  // Tüm kelimeler için detaylı çözümleme
  const recognizedWords = norm.map((tok, i) => {
    const entry = vocab.get(tok);
    const known = knownMask[i];
    const role = CONVERSATION_ROLE_HINTS.has(tok)
      ? 'Konuşma / Selamlaşma'
      : entry && entry.category !== 'genel_sohbet'
        ? DISPLAY_CATEGORY_LABELS[entry.category] ?? entry.category
        : known
          ? 'Tanınan Kelime'
          : 'Yeni Öğrenilen';
    return {
      word: tok,
      raw: raw[i],
      known,
      role,
      category: entry?.category ?? 'genel_sohbet',
      neighbors: findSimilarWords(tok, 3),
    };
  });

  const nextWordPredictions = predictNextWords(message, 5);
  const topCat = afterProbs[0] ?? {
    category: 'genel_sohbet',
    label: 'Genel Kavram / İfade',
    probability: 0,
  };

  return {
    reply,
    detectedCategory: topCat.category,
    detectedCategoryLabel: topCat.label,
    confidence: topCat.probability,
    categoryProbs: afterProbs.slice(0, 6),
    recognizedWords,
    unknownWords: unknownList,
    relatedFacts: relatedFacts.map((f) => ({
      subject: f.subject,
      predicate: f.predicate,
      object: f.object,
      weight: f.weight,
    })),
    nextWordPredictions,
    learnedUpdate,
    pendingConcept: pendingConcept || null,
    status: getNeuralLmStatus(),
  };
}

// --- 8. Durum ve Sıfırlama ---

export function getNeuralLmStatus(): LmStatusSnapshot {
  const db = ensureLmDb();
  const vocab = loadVocab(db);
  const mlp = loadMlp(db);

  const tokenSum = Array.from(vocab.values()).reduce((s, e) => s + e.count, 0);
  const conceptCountRow = db.prepare('SELECT COUNT(*) AS cnt FROM lm_concepts').get() as { cnt: number };
  const edgeCountRow = db.prepare('SELECT COUNT(*) AS cnt FROM lm_edges').get() as { cnt: number };
  const sentCountRow = db.prepare('SELECT COUNT(*) AS cnt FROM lm_sentences').get() as { cnt: number };

  const storedPp = Number(getLmMeta(db, 'perplexity', '0'));
  const perplexity = storedPp > 0 ? storedPp : computePerplexity(db, loadSentences(db));

  const topConceptsRaw = db
    .prepare(`
      SELECT c.name, c.category, c.summary,
             (SELECT COUNT(*) FROM lm_edges e WHERE e.subject = c.name OR e.object = c.name) AS edgeCount
      FROM lm_concepts c
      ORDER BY edgeCount DESC, c.updated_at DESC
      LIMIT 18
    `)
    .all() as unknown as Array<{ name: string; category: string; summary: string; edgeCount: number }>;

  const recentEdges = db
    .prepare(
      'SELECT subject, predicate, object, weight, source FROM lm_edges ORDER BY updated_at DESC LIMIT 20'
    )
    .all() as unknown as GraphEdge[];

  return {
    apiDependency: 'none',
    embeddingDim: EMBED_DIM,
    hiddenDim: HIDDEN_DIM,
    vocabSize: vocab.size,
    totalTokensSeen: tokenSum,
    categoryCount: mlp.categories.length,
    conceptCount: Number(conceptCountRow.cnt || 0),
    edgeCount: Number(edgeCountRow.cnt || 0),
    sentenceCount: Number(sentCountRow.cnt || 0),
    mlpTrainLoss: mlp.trainLoss,
    mlpAccuracy: mlp.accuracy,
    perplexity,
    epochsCompleted: mlp.epochsCompleted,
    lastTrainedAt: mlp.lastTrainedAt,
    categories: mlp.categories.map((id, idx) => ({
      id,
      label: DISPLAY_CATEGORY_LABELS[id] ?? id,
      sampleCount: mlp.classSamples[idx] ?? 0,
    })),
    embeddingMap2D: computePca2D(Array.from(vocab.values())),
    topConcepts: topConceptsRaw.map((c) => ({
      name: c.name,
      category: c.category,
      label: DISPLAY_CATEGORY_LABELS[c.category] ?? c.category,
      summary: c.summary,
      edgeCount: Number(c.edgeCount || 0),
    })),
    recentEdges: recentEdges.map((e) => ({ ...e, weight: Number(e.weight || 1) })),
    pendingConcept: getLmMeta(db, 'pending_concept', '') || null,
  };
}

export function resetNeuralLmToScratch(): LmStatusSnapshot {
  const db = ensureLmDb();
  db.exec(`
    DELETE FROM lm_meta;
    DELETE FROM lm_vocab;
    DELETE FROM lm_mlp;
    DELETE FROM lm_concepts;
    DELETE FROM lm_edges;
    DELETE FROM lm_sentences;
    DELETE FROM lm_ngrams;
  `);
  cachedVocab = null;
  cachedMlp = null;
  rngState = 133742;
  ensureBootstrappedLm(db);
  return getNeuralLmStatus();
}
