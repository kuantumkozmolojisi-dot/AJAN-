/**
 * Çok Alanlı Veri Kürasyon, MinHash-LSH Yinelenen Kayıt Eleme,
 * Packed Binary Shard Akışı & Chinchilla / WSD Zamanlama Motoru
 */

import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';

export type CorpusDomain =
  | 'knowledge_tr'
  | 'math_calculus'
  | 'code_algorithms'
  | 'reasoning_cot'
  | 'bilingual_translation'
  | 'dialogue_chatml'
  | 'structured_json';

export interface DomainCorpusEntry {
  domain: CorpusDomain;
  text: string;
  qualityScore: number;
}

export interface DeduplicationResult {
  inputCount: number;
  uniqueCount: number;
  duplicatesRemoved: number;
  dedupRatioPct: number;
  sampleRemovedPairs: Array<{ kept: string; dropped: string; estimatedJaccard: number }>;
  entries: DomainCorpusEntry[];
  domainHistogram: Record<CorpusDomain, number>;
}

export interface ChinchillaPlan {
  totalParameters: number;
  activeParameters: number;
  chinchillaOptimalTokens: number;
  targetTokenBudget: number;
  estimatedFlops6ND: number;
  h100ClusterDaysEstimate: number;
  localCpuDaysEstimate: number;
  honestHardwareNote: string;
}

export interface PackedShardReport {
  shardDir: string;
  shardFiles: string[];
  totalSequencesPacked: number;
  totalTokensPacked: number;
  paddingWastePct: number;
  diskBytes: number;
  packingEfficiencyPct: number;
  sampleShardHeader: { seqLen: number; docCount: number };
}

const DOMAIN_TEMPLATES: Record<CorpusDomain, string[]> = {
  knowledge_tr: [
    "Türkiye'nin başkenti Ankara'dır ve Cumhuriyet 29 Ekim 1923 tarihinde ilan edilmiştir.",
    "Atmosferdeki azot oranı yüzde 78, oksijen oranı ise yaklaşık yüzde 21 düzeyindedir.",
    "Fotosentez sürecinde kloroplastlar güneş enerjisini kimyasal bağ enerjisine dönüştürür.",
    "Güneş sisteminin en büyük gezegeni Jüpiter büyük oranda hidrojen ve helyumdan oluşur.",
    "DNA çift sarmal yapısındaki adenin bazları timin ile, guanin bazları sitozin ile eşleşir.",
    "İstanbul Boğazı Karadeniz ile Marmara Denizi arasında doğal bir su yolu oluşturur.",
    "Termodinamiğin ikinci yasası izole bir sistemin toplam entropisinin azalmayacağını belirtir.",
    "Işık boşlukta saniyede yaklaşık 299.792.458 metre sabit hızla yayılır.",
    "Nöronlar arasındaki bilgi aktarımı sinaptik aralıktaki nörotransmitter moleküllerle sağlanır.",
    "Piri Reis 1513 tarihli dünya haritasında Amerika kıtasının kıyı şeridini çizmiştir.",
    "Evrenin yaklaşık 13.8 milyar yıl önce Büyük Patlama ile genişlemeye başladığı gözlemlenir.",
    "Türkiye'nin en uzun akarsuyu Kızılırmak, en yüksek dağı ise Ağrı Dağı'dır.",
    "Elektromanyetik indüksiyon yasasını Michael Faraday 1831 yılında deneysel olarak kanıtlamıştır.",
    "Okyanus akıntıları küresel iklim dengesini ve ısı taşınımını düzenleyen başlıca etkenlerdir.",
    "Kuantum mekaniğinde Belirsizlik İlkesi konum ile momentumun aynı anda kesin ölçülemeyeceğini söyler.",
    "İyonik bağ elektron alışverişiyle, kovalent bağ ise elektronların ortaklaşa kullanılmasıyla oluşur.",
  ],
  math_calculus: [
    "Soru: f(x) = 3x^2 + 4x türevi nedir? Yanıt: Güç kuralıyla f'(x) = 6x + 4 olur.",
    "Matris çarpımı A(m×k) ve B(k×n) boyutları uyumlu olduğunda C(m×n) sonucunu verir.",
    "Softmax ile Cross-Entropy bileşkesinin gradyanı dL/dz_i = p_i - y_i biçiminde sadeleşir.",
    "Öklid uzayında u=[3,4] vektörünün normu ||u|| = sqrt(3^2 + 4^2) = 5 olarak hesaplanır.",
    "Euler özdeşliği e^(i*pi) + 1 = 0 ile beş temel matematik sabitini tek denklemde birleştirir.",
    "Zincir kuralına göre y = f(g(x)) fonksiyonunun türevi dy/dx = f'(g(x)) * g'(x) eşitliğidir.",
    "Bir kare matrisin determinanti sıfırdan farklıysa matris terslenebilir ve rankı tamdır.",
    "Bayes teoremi P(A|B) = P(B|A) * P(A) / P(B) biçiminde koşullu olasılığı günceller.",
    "RMSNorm vektörü x / sqrt(mean(x^2) + eps) formülüyle ölçekleyerek varyans kaymasını önler.",
    "Logaritmik kayıp L = -log(p) hedef olasılık sıfıra yaklaştıkça sonsuza doğru büyür.",
    "Newton-Schulz iterasyonu X_{k+1} = 1.5 X_k - 0.5 X_k^3 ile ters karekök matrisini hesaplar.",
    "SwiGLU aktivasyonu Swish(x W_gate) * (x W_up) formülüyle doğrusal olmayan kapılama uygular.",
    "RoPE döndürme matrisi konum bilgisini [cos(m*theta), -sin(m*theta)] açısal dönüşümüyle kodlar.",
    "Gradyan iniş güncellemesi w_yeni = w_eski - eta * dL/dw ile yerel minimuma yönelir.",
    "Kosinüs benzerliği iki vektörün iç çarpımının normlar çarpımına bölünmesiyle elde edilir.",
    "İkinci dereceden ax^2+bx+c=0 denkleminin diskriminantı delta = b^2 - 4ac ile incelenir.",
  ],
  code_algorithms: [
    "function binarySearch(arr: number[], target: number): number { let l=0, r=arr.length-1; while(l<=r){ const m=(l+r)>>1; if(arr[m]===target) return m; if(arr[m]<target) l=m+1; else r=m-1; } return -1; }",
    "SELECT department, AVG(salary) AS avg_sal FROM employees GROUP BY department HAVING COUNT(*) > 5 ORDER BY avg_sal DESC;",
    "def quicksort(xs): if len(xs)<=1: return xs; p=xs[len(xs)//2]; return quicksort([x for x in xs if x<p]) + [x for x in xs if x==p] + quicksort([x for x in xs if x>p])",
    "const memoFib = (n: number, m = new Map<number, number>()): number => n <= 1 ? n : (m.get(n) ?? (m.set(n, memoFib(n-1,m)+memoFib(n-2,m)).get(n)!));",
    "SQL enjeksiyonunu önlemek için kullanıcı girdilerini sorguya string birleştirmeyle değil parametreli bağlamayla gönderin.",
    "TypeScript'te Float32Array kullanmak bellek tüketimini Float64Array'e kıyasla yarı yarıya azaltır.",
    "Dijkstra algoritması negatif olmayan ağırlıklı çizgede en kısa yolu O((V + E) log V) sürede bulur.",
    "Worker threads arasında zero-copy veri transferi için postMessage(msg, [buffer]) ile ArrayBuffer devredilir.",
    "Topological sort yalnızca yönlü çevrimsiz çizgelerde (DAG) bağımlılık sırasını deterministik çözer.",
    "async function fetchSafe(url: string) { const res = await fetch(url); if (!res.ok) throw new Error('HTTP ' + res.status); return res.json(); }",
    "LRU önbelleği Map yapısının ekleme sırasını korumasından yararlanarak O(1) sürede getir ve güncelle sunar.",
    "Online Softmax algoritması tek geçişte maksimumu ve üstel toplamı güncelleyerek T×T matris tahsisini ortadan kaldırır.",
  ],
  reasoning_cot: [
    "Soru: Bir tren 90 km/sa hızla 2.5 saat giderse kaç km yol alır? <think>Mesafe = Hız * Zaman. 90 * 2.5 = 225 km.</think> Yanıt: 225 kilometre yol alır.",
    "Soru: Tüm A'lar B ise ve bazı B'ler C ise her A zorunlu olarak C midir? <think>A ⊆ B olduğu kesin ancak C ∩ B yalnızca kısmi kesişebilir; A dışarıda kalabilir.</think> Yanıt: Hayır, zorunlu değildir.",
    "Soru: 2, 6, 12, 20, 30 dizisinin sıradaki terimi kaçtır? <think>Farklar sırasıyla +4, +6, +8, +10 artıyor. Sonraki fark +12 olmalı: 30 + 12 = 42.</think> Yanıt: 42.",
    "Soru: Bir sunucu dakikada 1200 istek işliyorsa saniyede kaç istek işler? <think>1 dakika 60 saniyedir. 1200 / 60 = 20 istek/sn.</think> Yanıt: Saniyede 20 istek.",
    "Soru: 8 bit ile en fazla kaç farklı işaretsiz tam sayı gösterilir? <think>Her bit 2 durum alır: 2^8 = 256 farklı değer (0 ile 255 arası).</think> Yanıt: 256 farklı sayı.",
    "Soru: İki işçi bir işi birlikte 6 günde bitiriyor, biri tek başına 10 günde bitirirse diğeri kaç günde bitirir? <think>1/10 + 1/x = 1/6 => 1/x = (5-3)/30 = 1/15 => x = 15.</think> Yanıt: 15 günde.",
    "Soru: n=1024 token için attention matrisi float64 ile kaç MB yer kaplar? <think>1024*1024 = 1.048.576 eleman. 8 byte çarpımı = 8 MB per head.</think> Yanıt: Başlık başına 8 MB.",
    "Soru: Bir dik üçgenin hipotenüsü 13, bir kenarı 5 ise diğer kenarı kaçtır? <think>13^2 - 5^2 = 169 - 25 = 144, karekökü 12.</think> Yanıt: 12 birimdir.",
  ],
  bilingual_translation: [
    "TR: Yapay zeka modelleri metinleri token dizilerine ayırır. | EN: AI models split text into token sequences.",
    "TR: Başkent Ankara Türkiye'nin kalbindedir. | EN: The capital Ankara lies in the heart of Turkey.",
    "TR: Geri yayılım hatayı katmanlar boyunca dağıtır. | EN: Backpropagation distributes error across layers.",
    "TR: Grup göreli politika optimizasyonu ödülleri normalize eder. | EN: Group relative policy optimization normalizes rewards.",
    "TR: Bellek bant genişliği çıkarım hızını doğrudan belirler. | EN: Memory bandwidth directly determines inference speed.",
    "TR: Seyrek uzman ağları aktif hesaplama maliyetini düşürür. | EN: Sparse expert networks reduce active compute cost.",
    "TR: Doğrulama kümesi genelleme performansını ölçer. | EN: The validation split measures generalization performance.",
    "TR: Kayan pencere uzun metinlerde bağlam sürekliliği sağlar. | EN: Sliding windows preserve context continuity in long texts.",
  ],
  dialogue_chatml: [
    "<|user|> Merhaba, nasılsın? <|assistant|> Merhaba, iyiyim teşekkür ederim! Matematik, kodlama veya model eğitimi konusunda yardımcı olabilirim.",
    "<|user|> Türkiye'nin başkenti neresidir? <|assistant|> Türkiye'nin başkenti Ankara'dır.",
    "<|user|> Fransa'nın başkenti neresidir? <|assistant|> Fransa'nın başkenti Paris'tir.",
    "<|user|> RMSNorm neden LayerNorm'dan hızlıdır? <|assistant|> Ortalama çıkarma adımını atlayıp yalnızca karekök ortalama kare ile ölçekleme yaptığı için bellek ve işlem tasarrufu sağlar.",
    "<|user|> FlashAttention neden O(T) bellek kullanır? <|assistant|> Online Softmax ile skor matrisini küçük bloklar halinde işleyip tam T×T matrisi bellekte saklamadığı için.",
    "<|user|> GRPO yönteminde neden critic ağı yoktur? <|assistant|> Aynı istem için üretilen grup yanıtlarının kendi içindeki ortalama ve standart sapması referans taban çizgisi olarak kullanıldığı için.",
    "<|user|> Elma ve armut hangi gruptadır? <|assistant|> Elma ve armut meyve kategorisindedir ve lif açısından zengin besinlerdir.",
    "<|user|> AdamW ile SGD arasındaki fark nedir? <|assistant|> AdamW birinci ve ikinci moment tahminleriyle adaptif adım atar ve ağırlık sönümlemesini gradyandan ayrıştırır.",
  ],
  structured_json: [
    '{"ulke":"Türkiye","baskent":"Ankara","kita":"Asya-Avrupa","dil":"Türkçe"}',
    '{"ulke":"Almanya","baskent":"Berlin","kita":"Avrupa","dil":"Almanca"}',
    '{"ulke":"Japonya","baskent":"Tokyo","kita":"Asya","dil":"Japonca"}',
    '{"model":"MoE-45x","attention":"FlashAttention2-GQA","norm":"RMSNorm","ffn":"SwiGLU-MoE"}',
    '{"algoritma":"GRPO","baseline":"group_mean","kl_estimator":"schulman_unbiased","clip_eps":0.2}',
    '{"optimizer":"Adafactor+Muon","memory":"O(m+n)","precision":"float32","orthogonalization":"newton_schulz_5"}',
    '{"veri":"MinHash-LSH","shingle_k":4,"benzerlik_esigi":0.75,"packing":"zero_waste"}',
    '{"paralellik":"RingAllReduce+ZeRO2","bant_genisligi":"2*(W-1)/W","hardware":"cpu_worker_threads"}',
  ],
};

function tokenizeShingles(text: string, k = 4): Set<string> {
  const clean = text.toLowerCase().replace(/\s+/g, ' ').trim();
  const shingles = new Set<string>();
  if (clean.length <= k) {
    shingles.add(clean);
    return shingles;
  }
  for (let i = 0; i <= clean.length - k; i++) {
    shingles.add(clean.slice(i, i + k));
  }
  return shingles;
}

function hashStr32(str: string, seed: number): number {
  let h = 2166136261 ^ seed;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

function minHashSignature(shingles: Set<string>, numPerm = 24): Uint32Array {
  const sig = new Uint32Array(numPerm);
  sig.fill(0xffffffff);
  for (const sh of shingles) {
    for (let p = 0; p < numPerm; p++) {
      const hv = hashStr32(sh, 1009 * (p + 1) + 7919);
      if (hv < sig[p]) sig[p] = hv;
    }
  }
  return sig;
}

function exactJaccard(a: Set<string>, b: Set<string>): number {
  if (a.size === 0 || b.size === 0) return 0;
  let inter = 0;
  for (const x of a) if (b.has(x)) inter += 1;
  return inter / (a.size + b.size - inter);
}

/**
 * 7 farklı alandan yüksek kaliteli ve çeşitlendirilmiş eğitim külliyatı üretir.
 * İsteğe bağlı olarak sentetik varyasyonlar ve sayısal problemler ekler.
 */
export function generateDiverseMultiDomainCorpus(options?: {
  includeSyntheticVariations?: boolean;
  maxEntriesPerDomain?: number;
}): DomainCorpusEntry[] {
  const maxPer = Math.max(4, Math.min(80, options?.maxEntriesPerDomain ?? 32));
  const includeSyn = options?.includeSyntheticVariations !== false;
  const entries: DomainCorpusEntry[] = [];

  for (const [domKey, list] of Object.entries(DOMAIN_TEMPLATES) as Array<[CorpusDomain, string[]]>) {
    for (const text of list.slice(0, maxPer)) {
      entries.push({ domain: domKey, text, qualityScore: 0.96 });
    }
  }

  if (includeSyn) {
    // Deterministik matematik + mantık + kod + Türkçe veri örnekleri
    const cities: Array<[string, string]> = [
      ['Mısır', 'Kahire'],
      ['İspanya', 'Madrid'],
      ['Portekiz', 'Lizbon'],
      ['Norveç', 'Oslo'],
      ['İsveç', 'Stokholm'],
      ['Polonya', 'Varşova'],
      ['Güney Kore', 'Seul'],
      ['Kanada', 'Ottawa'],
      ['Avustralya', 'Kanberra'],
      ['Brezilya', 'Brasilia'],
    ];
    for (const [c, cap] of cities) {
      entries.push({
        domain: 'knowledge_tr',
        text: `${c}'ın başkenti ${cap} şehridir ve önemli bir kültür merkezidir.`,
        qualityScore: 0.91,
      });
    }
    for (let a = 3; a <= 14; a += 2) {
      const b = a + 3;
      entries.push({
        domain: 'math_calculus',
        text: `Soru: ${a}x + ${b} = 0 denkleminin kökü nedir? <think>x = -${b}/${a}</think> Yanıt: -${b}/${a} olarak bulunur.`,
        qualityScore: 0.93,
      });
    }
  }

  return entries;
}

/**
 * MinHash-LSH (Locality-Sensitive Hashing) ile yaklaşık yinelenen belgeleri
 * O(N) band indeksleme + gerçek Jaccard doğrulamasıyla ayıklar.
 */
export function deduplicateCorpusMinHash(
  entries: DomainCorpusEntry[],
  jaccardThreshold = 0.72
): DeduplicationResult {
  const numPerm = 24;
  const bands = 6;
  const rowsPerBand = 4; // 6 * 4 = 24
  const buckets = new Map<string, number[]>();

  const unique: DomainCorpusEntry[] = [];
  const uniqueShingles: Set<string>[] = [];
  const removedSamples: Array<{ kept: string; dropped: string; estimatedJaccard: number }> = [];
  const domainHistogram: Record<CorpusDomain, number> = {
    knowledge_tr: 0,
    math_calculus: 0,
    code_algorithms: 0,
    reasoning_cot: 0,
    bilingual_translation: 0,
    dialogue_chatml: 0,
    structured_json: 0,
  };

  for (const item of entries) {
    const cleanText = item.text.trim();
    if (cleanText.length < 8) continue;
    const sh = tokenizeShingles(cleanText, 4);
    const sig = minHashSignature(sh, numPerm);

    const candidateIndices = new Set<number>();
    const bandKeys: string[] = [];
    for (let b = 0; b < bands; b++) {
      let key = `${b}:`;
      for (let r = 0; r < rowsPerBand; r++) {
        key += sig[b * rowsPerBand + r].toString(36) + (r + 1 < rowsPerBand ? ',' : '');
      }
      bandKeys.push(key);
      const list = buckets.get(key);
      if (list) {
        for (const idx of list) candidateIndices.add(idx);
      }
    }

    let dupOf = -1;
    let maxJaccard = 0;
    for (const cIdx of candidateIndices) {
      const j = exactJaccard(sh, uniqueShingles[cIdx]);
      if (j >= jaccardThreshold && j > maxJaccard) {
        maxJaccard = j;
        dupOf = cIdx;
      }
    }

    if (dupOf >= 0) {
      if (removedSamples.length < 6) {
        removedSamples.push({
          kept: unique[dupOf].text.slice(0, 72),
          dropped: cleanText.slice(0, 72),
          estimatedJaccard: Number(maxJaccard.toFixed(3)),
        });
      }
      continue;
    }

    const newIdx = unique.length;
    unique.push({ ...item, text: cleanText });
    uniqueShingles.push(sh);
    domainHistogram[item.domain] = (domainHistogram[item.domain] ?? 0) + 1;
    for (const key of bandKeys) {
      let list = buckets.get(key);
      if (!list) {
        list = [];
        buckets.set(key, list);
      }
      list.push(newIdx);
    }
  }

  const dupRemoved = Math.max(0, entries.length - unique.length);
  return {
    inputCount: entries.length,
    uniqueCount: unique.length,
    duplicatesRemoved: dupRemoved,
    dedupRatioPct: entries.length > 0 ? Number(((dupRemoved / entries.length) * 100).toFixed(2)) : 0,
    sampleRemovedPairs: removedSamples,
    entries: unique,
    domainHistogram,
  };
}

/**
 * Sıfır-atıklı Paketli Token Shard (Zero-Waste Packed Binary Shards) diske yazar.
 * Her blok maxSeqLen uzunluğundadır; belgeler ardışık EOS ile ayrılır, RAM'de tüm
 * veri setini tutmak yerine disk shard'ından streaming okunabilir.
 */
export function buildPackedTokenShards(
  sequences: number[][],
  maxSeqLen: number,
  eosId: number,
  shardSizeSeqs = 16,
  customDir?: string
): PackedShardReport {
  const shardDir =
    customDir ??
    path.join(os.tmpdir(), 'gpt-packed-shards');
  fs.mkdirSync(shardDir, { recursive: true });
  for (const old of fs.readdirSync(shardDir)) {
    if (old.endsWith('.bin')) fs.unlinkSync(path.join(shardDir, old));
  }

  const blockLen = Math.max(16, Math.min(11520, maxSeqLen));
  // Belgeleri düz akışa paketle (sıfır padding atığı!)
  const packedBlocks: Uint32Array[] = [];
  let cur = new Uint32Array(blockLen);
  let cursor = 0;
  let totalRawTokens = 0;
  let docsPacked = 0;

  for (const seq of sequences) {
    if (seq.length < 2) continue;
    docsPacked += 1;
    for (let i = 0; i < seq.length; i++) {
      cur[cursor++] = seq[i];
      totalRawTokens += 1;
      if (cursor === blockLen) {
        packedBlocks.push(cur);
        cur = new Uint32Array(blockLen);
        cursor = 0;
      }
    }
    if (cur[cursor - 1] !== eosId) {
      cur[cursor++] = eosId;
      totalRawTokens += 1;
      if (cursor === blockLen) {
        packedBlocks.push(cur);
        cur = new Uint32Array(blockLen);
        cursor = 0;
      }
    }
  }
  if (cursor > 1) {
    packedBlocks.push(cur.subarray(0, cursor));
  }

  const shardFiles: string[] = [];
  let totalDiskBytes = 0;
  for (let start = 0, sIdx = 0; start < packedBlocks.length; start += shardSizeSeqs, sIdx++) {
    const slice = packedBlocks.slice(start, start + shardSizeSeqs);
    const filename = `shard_${String(sIdx).padStart(4, '0')}.bin`;
    const fullPath = path.join(shardDir, filename);
    // Header: [magic=0x53484152, seqCount, blockLen] + concat blocks
    const bodyU32 = slice.reduce((acc, b) => acc + 1 + b.length, 2);
    const outBuf = new Uint32Array(bodyU32);
    outBuf[0] = 0x53484152;
    outBuf[1] = slice.length;
    let p = 2;
    for (const blk of slice) {
      outBuf[p++] = blk.length;
      outBuf.set(blk, p);
      p += blk.length;
    }
    const bytes = Buffer.from(outBuf.buffer);
    fs.writeFileSync(fullPath, bytes);
    shardFiles.push(filename);
    totalDiskBytes += bytes.byteLength;
  }

  const totalCapacitySlots = packedBlocks.reduce((s, b) => s + b.length, 0);
  const paddingWastePct = 0; // Packed akışta dolgu atığı %0'dır!
  return {
    shardDir,
    shardFiles,
    totalSequencesPacked: packedBlocks.length,
    totalTokensPacked: totalRawTokens,
    paddingWastePct,
    diskBytes: totalDiskBytes,
    packingEfficiencyPct: totalCapacitySlots > 0 ? Number(((totalRawTokens / totalCapacitySlots) * 100).toFixed(2)) : 100,
    sampleShardHeader: { seqLen: packedBlocks[0]?.length ?? 0, docCount: docsPacked },
  };
}

export function readPackedShardBlock(shardDir: string, shardFilename: string): number[][] {
  const fullPath = path.join(shardDir, path.basename(shardFilename));
  const buf = fs.readFileSync(fullPath);
  const u32 = new Uint32Array(buf.buffer, buf.byteOffset, Math.floor(buf.byteLength / 4));
  if (u32.length < 2 || u32[0] !== 0x53484152) {
    throw new Error('Geçersiz token shard başlığı.');
  }
  const count = u32[1];
  const out: number[][] = [];
  let p = 2;
  for (let i = 0; i < count && p < u32.length; i++) {
    const len = u32[p++];
    const seq: number[] = [];
    for (let k = 0; k < len && p < u32.length; k++) seq.push(u32[p++]);
    out.push(seq);
  }
  return out;
}

/**
 * Chinchilla Hesaplama-Optimal Ölçekleme Yasası (C ≈ 6 * N_active * D, D_opt ≈ 20 * N)
 * ve WSD (Warmup-Stable-Decay) Öğrenme Oranı Zamanlayıcısı
 */
export function computeChinchillaPlan(params: {
  totalParameters: number;
  activeParameters: number;
  observedCpuTokensPerSec: number;
  targetTokenBudget?: number;
}): ChinchillaPlan {
  const optTokens = Math.round(20 * params.activeParameters);
  const budget = Math.max(optTokens, params.targetTokenBudget ?? 1_000_000_000);
  const flops6ND = 6 * params.activeParameters * budget;
  // Tek 8×H100 FP16/BF16 düğümü ~3.9e15 FLOP/sn gerçekçi MFU=%45 ile
  const h100EffectiveFlopsPerSec = 8 * 989e12 * 0.45;
  const h100Days = flops6ND / h100EffectiveFlopsPerSec / 86400;
  const cpuTokSec = Math.max(10, params.observedCpuTokensPerSec);
  const cpuDays = budget / cpuTokSec / 86400;

  return {
    totalParameters: params.totalParameters,
    activeParameters: params.activeParameters,
    chinchillaOptimalTokens: optTokens,
    targetTokenBudget: budget,
    estimatedFlops6ND: flops6ND,
    h100ClusterDaysEstimate: Number(h100Days.toFixed(4)),
    localCpuDaysEstimate: Number(cpuDays.toFixed(1)),
    honestHardwareNote:
      `Bu konteynerde ${os.cpus().length} CPU vardır (GPU yoktur). ${budget.toLocaleString('tr-TR')} token yerel CPU hızında (~${Math.round(cpuTokSec)} tok/s) yaklaşık ${cpuDays.toFixed(1)} gün sürerken, 8×H100 GPU düğümünde yaklaşık ${(h100Days * 24).toFixed(2)} saat sürer.`,
  };
}

export function computeWsdLr(
  step: number,
  totalSteps: number,
  peakLr: number,
  warmupRatio = 0.1,
  decayRatio = 0.2,
  minLrFactor = 0.05
): number {
  const T = Math.max(1, Math.floor(totalSteps));
  const s = Math.max(0, Math.min(T - 1, Math.floor(step)));
  const peak = Math.max(0, peakLr);
  const minFactor = Math.max(0, Math.min(1, minLrFactor));

  if (T === 1) return peak;
  if (T === 2) return s === 0 ? peak : peak * minFactor;

  // En az bir warmup ve iki decay örneği bırak; son örnek minLrFactor'a tam ulaşır.
  const warmupSteps = Math.max(1, Math.min(T - 2, Math.round(T * Math.max(0, Math.min(0.5, warmupRatio)))));
  const decaySteps = Math.max(2, Math.min(T - warmupSteps, Math.round(T * Math.max(0, Math.min(0.9, decayRatio)))));
  const stableEnd = T - decaySteps;

  if (s < warmupSteps) {
    return peak * ((s + 1) / warmupSteps);
  }
  if (s < stableEnd) {
    return peak;
  }

  const denominator = Math.max(1, T - 1 - stableEnd);
  const progress = Math.max(0, Math.min(1, (s - stableEnd) / denominator));
  const cosine = 0.5 * (1 + Math.cos(Math.PI * progress));
  return peak * (minFactor + (1 - minFactor) * cosine);
}
