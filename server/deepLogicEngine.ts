/**
 * Deep Bilingual Logical Reasoning Engine (TR + EN, Pure TypeScript, Zero Deps, Vercel-Safe)
 *
 * Implements:
 * 1. Turkish-diacritic-folded logic & syllogism extraction (conditionals, Barbara universal
 *    statements, causation, signed polarity increase/decrease, requirement, taxonomy).
 * 2. Complete 4-quadrant signed causal algebra:
 *      (+1)∘(+1)=+1, (+1)∘(-1)=-1, (-1)∘(+1)=-1, (-1)∘(-1)=+1 (double negation!),
 *      plus taxonomy inheritance (IS_A ∘ P = P) and implication propagation (IMPLIES ∘ P = P).
 * 3. Best-first (Dijkstra on -log(p)) multi-hop proof search (up to 5 hops) with competing-path
 *    causal tension detection (detects when both a positive and negative path exist from A to B).
 * 4. Valid Modus Tollens / Contrapositive inference (A -> B, ¬B ⊢ ¬A; A requires B, ¬B ⊢ ¬A)
 *    with Turkish & English negation detection.
 * 5. Counterfactual & hypothesis polarity checking ("A B'yi artırır mı?" / "A olmasaydı ne olurdu?").
 * 6. Bilingual logical fallacy & validity checker (7 classic fallacy classes in TR & EN).
 */

import { clamp, roundN } from './mathCore.ts';

export type LogicPredicate =
  | 'IMPLIES'
  | 'CAUSES'
  | 'IS_A'
  | 'PART_OF'
  | 'REQUIRES'
  | 'INCREASES'
  | 'DECREASES'
  | 'CONTRASTS';

export interface SimpleLogicRule {
  id: string;
  antecedent: string;
  predicate: LogicPredicate;
  consequent: string;
  confidence: number;
  derived: boolean;
  derivationDepth: number;
  evidence: string;
}

export interface DeepProofEdge {
  antecedent: string;
  predicate: LogicPredicate;
  consequent: string;
  confidence: number;
  derived: boolean;
}

export interface MultiHopProof {
  from: string;
  to: string;
  edges: DeepProofEdge[];
  combinedPredicate: LogicPredicate;
  netPolarity: 1 | -1 | 0;
  confidence: number;
  hops: number;
  ruleKind: 'modus_ponens' | 'transitivity' | 'signed_causal' | 'syllogism';
  explanation: string;
}

export interface ModusTollensResult {
  negatedConsequent: string;
  inferredNegatedAntecedent: string;
  viaRule: DeepProofEdge;
  confidence: number;
  explanation: string;
}

export interface CompetingPathTension {
  from: string;
  to: string;
  positiveProof: MultiHopProof;
  negativeProof: MultiHopProof;
  explanation: string;
}

export interface DeepFallacyFinding {
  code: string;
  label: string;
  note: string;
}

export interface ExtractedDeepRule {
  antecedent: string;
  predicate: LogicPredicate;
  consequent: string;
  evidence: string;
}

export interface DeepReasoningSummary {
  bestProof: MultiHopProof | null;
  competingTension: CompetingPathTension | null;
  modusTollens: ModusTollensResult | null;
  hypothesisStatus: 'supported' | 'refuted' | 'tension' | 'not_applicable' | 'insufficient_evidence';
  hypothesisExplanation: string | null;
  fallacies: DeepFallacyFinding[];
  isCounterfactual: boolean;
  counterfactualNote: string | null;
  reasoningMode:
    | 'modus_tollens'
    | 'signed_causal_chain'
    | 'syllogism'
    | 'multi_hop_deduction'
    | 'causal_tension'
    | 'counterfactual'
    | 'none';
}

// --- Turkish Folding & Lightweight Morphological Stemming ---

export function foldDiacritics(input: string): string {
  return input
    .toLowerCase()
    .replace(/ğ/g, 'g')
    .replace(/ü/g, 'u')
    .replace(/ş/g, 's')
    .replace(/ı/g, 'i')
    .replace(/İ/g, 'i')
    .replace(/ö/g, 'o')
    .replace(/ç/g, 'c')
    .replace(/â/g, 'a')
    .replace(/î/g, 'i')
    .replace(/û/g, 'u')
    .replace(/['’‘`]/g, ' ')
    .trim();
}

const STOP_WORDS_BI = new Set([
  'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
  'this', 'that', 'these', 'those', 'and', 'or', 'but', 'if', 'then',
  'of', 'to', 'in', 'on', 'at', 'by', 'for', 'with', 'from', 'as', 'it',
  'its', 'they', 'their', 'what', 'which', 'who', 'whom', 'does', 'do',
  'did', 'can', 'will', 'would', 'should', 'could', 'not', 'no', 'yes',
  've', 'veya', 'ya', 'da', 'de', 'bir', 'bu', 'su', 'o', 'ise', 'eger',
  'ama', 'fakat', 'ancak', 'ile', 'icin', 'gibi', 'kadar', 'mi', 'mu',
  'ne', 'nasil', 'neden', 'nicin', 'kim', 'hangi', 'peki', 'olan', 'olarak',
  'olur', 'olsa', 'olmasaydi', 'yoksa', 'degilse', 'olmazsa', 'var', 'yok',
  'bunun', 'onun', 'sunun', 'daha', 'cok', 'en', 'her', 'tum', 'butun',
]);

/**
 * Lightweight Turkish/English stem normalizer for linking inflected nouns
 * (e.g., "hafizayi" -> "hafiza", "stresi" -> "stres", "bagisikligi" -> "bagisiklik",
 *  "biases" -> "bias", "systems" -> "system").
 */
export function normalizeLogicWord(raw: string): string {
  let w = foldDiacritics(raw).replace(/[^a-z0-9]/g, '');
  if (w.length <= 3) return w;

  // Turkish common accusative/dative/locative/ablative/genitive/plural endings
  const trSuffixes: Array<[RegExp, string]> = [
    [/lari$|leri$/, ''],
    [/lar$|ler$/, ''],
    [/ndan$|nden$/, ''],
    [/dan$|den$|tan$|ten$/, ''],
    [/inin$|unun$|nin$|nun$/, ''],
    [/igi$|igu$|ugu$|egi$/, 'ik'],
    [/yi$|yu$|ya$|ye$/, ''],
    [/^(?=.{7,})(.*)(?:si|su)$/, '$1'],
    [/in$|un$/, ''],
    [/da$|de$|ta$|te$/, ''],
    [/na$|ne$/, ''],
    [/i$|u$|a$|e$/, ''],
  ];

  // English plural stripping: guard Turkish -res/-fes/-ses/-tes/-nes/-is/-us/-os/-as endings (e.g. stres, nefes)
  if (
    w.length >= 5 &&
    /[^s]s$/.test(w) &&
    !/(is|us|os|as|res|fes|ses|tes|nes|les)$/.test(w)
  ) {
    const enStem = w.replace(/ies$/, 'y').replace(/s$/, '');
    if (enStem.length >= 4) return enStem;
  }

  for (const [re, rep] of trSuffixes) {
    if (w.length >= 5 && re.test(w)) {
      const candidate = w.replace(re, rep);
      if (candidate.length >= 3) {
        w = candidate;
        break;
      }
    }
  }
  return w;
}

export function cleanLogicPhrase(raw: string): string {
  const folded = foldDiacritics(raw)
    .replace(/^(?:the|a|an|this|that|these|those|all|every|each|tum|butun|her|bir|bu|su)\s+/i, '')
    .replace(/\b(?:dir|dur|tir|tur|idir|udur)$/i, '')
    .replace(/[^a-z0-9\s-]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();

  const words = folded
    .split(/\s+/)
    .filter((w) => w.length >= 2 && !['the', 'a', 'an', 'bir', 've', 'ile', 'icin', 'ise', 'de', 'da'].includes(w))
    .slice(0, 4);

  return words.join(' ').trim();
}

function phraseTokens(phrase: string): string[] {
  return foldDiacritics(phrase)
    .split(/[^a-z0-9]+/)
    .filter((w) => w.length >= 3 && !STOP_WORDS_BI.has(w))
    .map(normalizeLogicWord);
}

/**
 * Checks whether two logic phrases refer to the same concept using
 * exact match, Turkish/English stem overlap, or substring fallback.
 */
export function phrasesMatch(a: string, b: string): boolean {
  const fa = foldDiacritics(a).trim();
  const fb = foldDiacritics(b).trim();
  if (!fa || !fb) return false;
  if (fa === fb) return true;

  const ta = phraseTokens(fa);
  const tb = phraseTokens(fb);
  if (ta.length === 0 || tb.length === 0) return false;

  // For single-token concepts, require strong stem match or shared >= 5 char prefix
  if (ta.length === 1 && tb.length === 1) {
    if (ta[0] === tb[0]) return true;
    const minLen = Math.min(ta[0].length, tb[0].length);
    if (minLen >= 5 && (ta[0].startsWith(tb[0].slice(0, minLen)) || tb[0].startsWith(ta[0].slice(0, minLen)))) {
      return true;
    }
    return false;
  }

  const setB = new Set(tb);
  let overlap = 0;
  for (const x of ta) {
    if (setB.has(x)) overlap++;
    else if (x.length >= 5 && tb.some((y) => y.length >= 5 && (x.startsWith(y.slice(0, 5)) || y.startsWith(x.slice(0, 5))))) {
      overlap++;
    }
  }
  const minSize = Math.min(ta.length, tb.length);
  return overlap >= Math.max(1, Math.ceil(minSize * 0.6));
}

// --- Complete 4-Quadrant Signed Causal Algebra ---

export function predicatePolarity(pred: LogicPredicate): 1 | -1 | 0 {
  if (pred === 'INCREASES') return 1;
  if (pred === 'DECREASES') return -1;
  return 0;
}

/**
 * Exact compositional algebra for chaining rule r1 (A -> B) and rule r2 (B -> C).
 * Includes double negation: DECREASES(-1) ∘ DECREASES(-1) = INCREASES(+1).
 */
export function combineLogicPredicates(p1: LogicPredicate, p2: LogicPredicate): LogicPredicate | null {
  if (p1 === 'CONTRASTS' || p2 === 'CONTRASTS') return null;
  if (p1 === 'IS_A') return p2;
  if (p1 === 'IMPLIES') return p2;
  if (p1 === 'PART_OF' && (p2 === 'PART_OF' || p2 === 'REQUIRES' || p2 === 'IS_A')) return p2 === 'IS_A' ? 'PART_OF' : p2;

  const s1 = predicatePolarity(p1);
  const s2 = predicatePolarity(p2);

  // Full 4-quadrant signed causal multiplication
  if (s1 !== 0 && s2 !== 0) {
    return (s1 * s2) === 1 ? 'INCREASES' : 'DECREASES';
  }

  if (p1 === 'CAUSES') {
    if (p2 === 'CAUSES') return 'CAUSES';
    if (p2 === 'INCREASES') return 'INCREASES';
    if (p2 === 'DECREASES') return 'DECREASES';
    if (p2 === 'IMPLIES') return 'CAUSES';
    if (p2 === 'REQUIRES') return 'REQUIRES';
  }

  if (p1 === 'REQUIRES' && (p2 === 'REQUIRES' || p2 === 'IMPLIES' || p2 === 'IS_A')) {
    return 'REQUIRES';
  }

  if ((p1 === 'INCREASES' || p1 === 'DECREASES') && p2 === 'CAUSES') {
    return p1;
  }

  if ((p1 === 'INCREASES' || p1 === 'DECREASES') && p2 === 'IMPLIES') {
    return p1;
  }

  return null;
}

// --- Bilingual Logic & Syllogism Rule Extractor (TR + EN) ---

const DEEP_RULE_PATTERNS: Array<{ re: RegExp; pred: LogicPredicate; flip?: boolean }> = [
  // English conditionals & universal syllogisms
  { re: /^if\s+([a-z0-9\s-]{2,40}?),?\s+then\s+([a-z0-9\s-]{2,44})$/i, pred: 'IMPLIES' },
  { re: /^all\s+([a-z0-9\s-]{2,36}?)\s+are\s+([a-z0-9\s-]{2,40})$/i, pred: 'IS_A' },
  { re: /^every\s+([a-z0-9\s-]{2,36}?)\s+is\s+(?:an?|the)?\s*([a-z0-9\s-]{2,40})$/i, pred: 'IS_A' },
  { re: /^([a-z0-9][a-z0-9\s-]{2,36}?)\s+is\s+(?:an?|the)\s+([a-z0-9][a-z0-9\s-]{2,42})$/i, pred: 'IS_A' },
  { re: /^([a-z0-9][a-z0-9\s-]{2,36}?)\s+(?:causes|leads to|produces|triggers|creates|results in)\s+([a-z0-9][a-z0-9\s-]{2,42})$/i, pred: 'CAUSES' },
  { re: /^([a-z0-9][a-z0-9\s-]{2,36}?)\s+(?:requires|depends on|needs|relies on)\s+([a-z0-9][a-z0-9\s-]{2,42})$/i, pred: 'REQUIRES' },
  { re: /^([a-z0-9][a-z0-9\s-]{2,36}?)\s+(?:increases|strengthens|improves|amplifies|enhances|supports|boosts)\s+([a-z0-9][a-z0-9\s-]{2,42})$/i, pred: 'INCREASES' },
  { re: /^([a-z0-9][a-z0-9\s-]{2,36}?)\s+(?:decreases|reduces|prevents|lowers|minimizes|weakens|harms|blocks)\s+([a-z0-9][a-z0-9\s-]{2,42})$/i, pred: 'DECREASES' },
  { re: /^([a-z0-9][a-z0-9\s-]{2,36}?)\s+(?:implies|guarantees|ensures)\s+(?:that\s+)?([a-z0-9][a-z0-9\s-]{2,42})$/i, pred: 'IMPLIES' },
  { re: /^([a-z0-9][a-z0-9\s-]{2,36}?)\s+(?:is part of|belongs to|forms part of)\s+([a-z0-9][a-z0-9\s-]{2,42})$/i, pred: 'PART_OF' },

  // Turkish conditionals & universal syllogisms (matched on folded text!)
  { re: /^eger\s+([a-z0-9\s-]{2,40}?)\s+(?:ise|se|sa),?\s+([a-z0-9\s-]{2,44})$/i, pred: 'IMPLIES' },
  { re: /^([a-z0-9\s-]{2,36}?)\s+ise,?\s+([a-z0-9\s-]{2,40})$/i, pred: 'IMPLIES' },
  { re: /^(?:tum|butun|her)\s+([a-z0-9\s-]{2,32}?)\s+([a-z0-9\s-]{2,36}?)(?:dir|dur|tir|tur)$/i, pred: 'IS_A' },
  { re: /^([a-z0-9\s-]{2,32}?)\s+bir\s+([a-z0-9\s-]{2,36}?)(?:dir|dur|tir|tur)$/i, pred: 'IS_A' },
  { re: /^([a-z0-9\s-]{2,32}?)\s+([a-z0-9\s-]{2,34}?)\s+(?:parcasidir|bir parcasidir|icindedir)$/i, pred: 'PART_OF' },
  { re: /^([a-z0-9\s-]{2,32}?)\s+([a-z0-9\s-]{2,34}?)\s+(?:neden olur|yol acar|saglar|olusturur|tetikler|uretir|dogurur)$/i, pred: 'CAUSES' },
  { re: /^([a-z0-9\s-]{2,32}?)\s+([a-z0-9\s-]{2,34}?)\s+(?:gerektirir|bagimlidir|ihtiyac duyar|sart kosar|gereklidir)$/i, pred: 'REQUIRES' },
  { re: /^([a-z0-9\s-]{2,32}?)\s+([a-z0-9\s-]{2,34}?)\s+(?:artirir|arttirir|guclendirir|gelistirir|hizlandirir|yukseltir|iyilestirir|destekler|cogaltir)$/i, pred: 'INCREASES' },
  { re: /^([a-z0-9\s-]{2,32}?)\s+([a-z0-9\s-]{2,34}?)\s+(?:azaltir|onler|dusurur|zayiflatir|yavaslatir|engeller|zarar verir|bozar|durdurur|kisitlar)$/i, pred: 'DECREASES' },
  { re: /^([a-z0-9\s-]{2,32}?)\s+([a-z0-9\s-]{2,34}?)\s+(?:anlamina gelir|garanti eder|gosterir|gerektirir|sonucunu dogurur)$/i, pred: 'IMPLIES' },
];

export function extractDeepLogicRules(text: string): ExtractedDeepRule[] {
  const results: ExtractedDeepRule[] = [];
  const seen = new Set<string>();
  const sentences = text
    .split(/[.!?;]+/)
    .map((s) => s.trim())
    .filter((s) => s.length >= 10 && s.length <= 260);

  const pushRule = (ant: string, pred: LogicPredicate, cons: string, evidence: string) => {
    const a = cleanLogicPhrase(ant);
    const c = cleanLogicPhrase(cons);
    if (a.length < 3 || c.length < 3 || a === c) return;
    if (STOP_WORDS_BI.has(a) || STOP_WORDS_BI.has(c)) return;
    const key = `${a}|${pred}|${c}`;
    if (seen.has(key)) return;
    seen.add(key);
    results.push({ antecedent: a, predicate: pred, consequent: c, evidence: evidence.slice(0, 220) });
  };

  for (const rawSent of sentences) {
    const folded = foldDiacritics(rawSent).replace(/,/g, ' ').replace(/\s+/g, ' ').trim();

    // 1. Direct full-sentence patterns (TR + EN, folded!)
    for (const pat of DEEP_RULE_PATTERNS) {
      const m = folded.match(pat.re);
      if (m && m[1] && m[2]) {
        const a = pat.flip ? m[2] : m[1];
        const c = pat.flip ? m[1] : m[2];
        pushRule(a, pat.pred, c, rawSent);
        break;
      }
    }

    // 2. Turkish SOV clause split on "ve" (e.g. "Uyku stresi azaltir ve hafizayi guclendirir")
    const trParts = folded.split(/\s+ve\s+/);
    if (trParts.length >= 2) {
      const firstSubj = trParts[0].split(/\s+/)[0];
      for (let i = 1; i < trParts.length; i++) {
        const rebuilt = `${firstSubj} ${trParts[i]}`.trim();
        for (const pat of DEEP_RULE_PATTERNS) {
          const m = rebuilt.match(pat.re);
          if (m && m[1] && m[2]) {
            pushRule(pat.flip ? m[2] : m[1], pat.pred, pat.flip ? m[1] : m[2], rawSent);
            break;
          }
        }
      }
    }

    // 3. Embedded English causal clauses
    const enClauseRe =
      /\b([a-z]{3,}(?:\s+[a-z]{3,}){0,2})\s+(causes|requires|increases|decreases|reduces|strengthens|improves|prevents|implies|supports|boosts|harms|blocks|leads to)\s+([a-z]{3,}(?:\s+[a-z]{3,}){0,2})\b/gi;
    let cm: RegExpExecArray | null;
    while ((cm = enClauseRe.exec(folded)) !== null) {
      const verb = cm[2].toLowerCase();
      const pred: LogicPredicate =
        verb === 'causes' || verb === 'leads to'
          ? 'CAUSES'
          : verb === 'requires'
            ? 'REQUIRES'
            : verb === 'increases' || verb === 'strengthens' || verb === 'improves' || verb === 'supports' || verb === 'boosts'
              ? 'INCREASES'
              : verb === 'decreases' || verb === 'reduces' || verb === 'prevents' || verb === 'harms' || verb === 'blocks'
                ? 'DECREASES'
                : 'IMPLIES';
      pushRule(cm[1], pred, cm[3], rawSent);
    }

    // 4. Embedded Turkish simple triple fallback: "<subj> <obj> <verb>"
    const trClauseRe =
      /\b([a-z]{3,}(?:\s+[a-z]{3,}){0,1})\s+([a-z]{3,}(?:\s+[a-z]{3,}){0,1})\s+(artirir|arttirir|guclendirir|gelistirir|hizlandirir|yukseltir|iyilestirir|destekler|azaltir|onler|dusurur|zayiflatir|yavaslatir|engeller|bozar|gerektirir|saglar|olusturur|tetikler|uretir)\b/gi;
    let tm: RegExpExecArray | null;
    while ((tm = trClauseRe.exec(folded)) !== null) {
      const verb = tm[3].toLowerCase();
      const pred: LogicPredicate =
        ['artirir', 'arttirir', 'guclendirir', 'gelistirir', 'hizlandirir', 'yukseltir', 'iyilestirir', 'destekler'].includes(verb)
          ? 'INCREASES'
          : ['azaltir', 'onler', 'dusurur', 'zayiflatir', 'yavaslatir', 'engeller', 'bozar'].includes(verb)
            ? 'DECREASES'
            : verb === 'gerektirir'
              ? 'REQUIRES'
              : 'CAUSES';
      pushRule(tm[1], pred, tm[2], rawSent);
    }
  }

  return results;
}

// --- Bilingual Logical Fallacy Verifier ---

const DEEP_FALLACY_PATTERNS: Array<{ code: string; label: string; regex: RegExp; note: string }> = [
  {
    code: 'hasty_generalization',
    label: 'Aşırı Genelleme',
    regex: /\b(all|everyone|always|never|herkes|asla|her zaman|hic kimse|tum)\b.*\b(must|clearly|proves|kesin|kesinlikle|mutlaka|kanitlar)\b/i,
    note: 'Mutlak niceleyici tespit edildi ("herkes/asla/her zaman/all/always"). Karşı örneklerle sınanmalıdır.',
  },
  {
    code: 'post_hoc',
    label: 'Post Hoc (Yanlış Nedensellik)',
    regex: /\b(after|since|sonra|ardindan)\b.*\b(therefore|caused|bu yuzden|neden oldu|sebep oldu|demek ki)\b/i,
    note: 'Zaman sırası tek başına nedensellik kanıtlamaz (post hoc ergo propter hoc kontrolü).',
  },
  {
    code: 'false_dilemma',
    label: 'Sahte İkilem',
    regex: /\b(either\s+.+\s+or\s+.+\s+no other|ya\s+.+\s+ya\s+da\s+.+\s+baska\s+(?:secenek|yol|care)\s+yok)\b/i,
    note: 'Yalnızca iki uç seçenek sunulmuş; ara olasılıklar veya üçüncü yollar kontrol edilmelidir.',
  },
  {
    code: 'circular_reasoning',
    label: 'Döngüsel Akıl Yürütme',
    regex: /\b(because it is true|because it just is|cunku oyle|cunku zaten oyle|kendisi oyle oldugu icin)\b/i,
    note: 'Sonuç kendi öncülünü kanıt olarak kullanıyor (petitio principii / döngüsellik riski).',
  },
  {
    code: 'ad_hominem',
    label: 'Kişiye Saldırı (Ad Hominem)',
    regex: /\b(you are\s+(?:stupid|ignorant|wrong|biased)\s+so|sen\s+(?:cahil|aptal|yanlis|tarafli)\s+oldugun\s+icin)\b/i,
    note: 'Argümanın içeriği yerine kişiye odaklanılıyor; önermenin doğruluğu bağımsız değerlendirilmelidir.',
  },
  {
    code: 'slippery_slope',
    label: 'Kaygan Zemin',
    regex: /\b(if\s+.+\s+then\s+.+\s+(?:disaster|collapse|ruined)|olursa\s+.+\s+(?:felaket|yikilir|biter|coker))\b/i,
    note: 'Ara adımların olasılığı kanıtlanmadan aşırı sonuç varsayılıyor (kaygan zemin riski).',
  },
  {
    code: 'conditional_direction',
    label: 'Koşul Yönü Kontrolü',
    regex: /\b(if\s+.+\s+then\s+.+|eger\s+.+\s+ise\s+.+)\b/i,
    note: 'Koşullu önerme tespit edildi: yön doğrulanmalı (A→B iken B’den A çıkarmak geçersizdir; Modus Ponens veya Modus Tollens geçerlidir).',
  },
];

export function detectDeepFallacies(text: string): DeepFallacyFinding[] {
  const folded = foldDiacritics(text);
  const hits: DeepFallacyFinding[] = [];
  for (const fp of DEEP_FALLACY_PATTERNS) {
    if (fp.regex.test(folded)) {
      hits.push({ code: fp.code, label: fp.label, note: fp.note });
    }
  }
  return hits;
}

// --- Multi-Hop Signed Proof Search (Dijkstra on -log(p), up to 5 hops) ---

function formatPredReadable(pred: LogicPredicate): string {
  switch (pred) {
    case 'INCREASES':
      return 'artırır (+)';
    case 'DECREASES':
      return 'azaltır (−)';
    case 'CAUSES':
      return 'neden olur';
    case 'REQUIRES':
      return 'gerektirir';
    case 'IMPLIES':
      return 'gerektirir/ima eder';
    case 'IS_A':
      return 'bir türüdür';
    case 'PART_OF':
      return 'parçasıdır';
    case 'CONTRASTS':
      return 'karşıttır';
  }
}

function classifyRuleKind(edges: DeepProofEdge[], combined: LogicPredicate): MultiHopProof['ruleKind'] {
  if (edges.some((e) => e.predicate === 'IS_A') && edges.length >= 2) return 'syllogism';
  if (predicatePolarity(combined) !== 0 && edges.some((e) => e.predicate === 'DECREASES')) return 'signed_causal';
  if (edges.some((e) => e.predicate === 'IMPLIES')) return 'modus_ponens';
  return 'transitivity';
}

function buildProofExplanation(edges: DeepProofEdge[], combined: LogicPredicate, netPolarity: 1 | -1 | 0): string {
  if (edges.length === 0) return '';
  const from = edges[0].antecedent;
  const to = edges[edges.length - 1].consequent;
  const chainStr = edges.map((e) => `${e.antecedent} →[${formatPredReadable(e.predicate)}] ${e.consequent}`).join(' ⇒ ');
  const doubleNegNote =
    edges.filter((e) => e.predicate === 'DECREASES').length >= 2 && edges.filter((e) => e.predicate === 'DECREASES').length % 2 === 0
      ? ' (çift negatif = pozitif etki)'
      : '';
  const polLabel = netPolarity === 1 ? 'pozitif (+)' : netPolarity === -1 ? 'negatif (−)' : 'yapısal';
  return `${chainStr} ⊢ ${from} ${formatPredReadable(combined)} ${to} [${polLabel}${doubleNegNote}]`;
}

/**
 * Finds highest-confidence multi-hop deductive paths (up to `maxHops`) starting from `sourceNode`.
 * Can track both positive and negative polarity arrivals separately so competing paths are detected!
 */
export function findMultiHopProofs(
  rules: SimpleLogicRule[],
  startQuery: string,
  targetQuery: string | null,
  maxHops = 5
): { proofs: MultiHopProof[]; tension: CompetingPathTension | null } {
  if (rules.length === 0) return { proofs: [], tension: null };

  // Build adjacency list grouped by folded antecedent
  const adj = new Map<string, SimpleLogicRule[]>();
  const allAntecedents = new Set<string>();
  for (const r of rules) {
    const key = foldDiacritics(r.antecedent);
    const list = adj.get(key) ?? [];
    list.push(r);
    adj.set(key, list);
    allAntecedents.add(r.antecedent);
  }

  // Find starting rules whose antecedent matches the query
  const startKeys = new Set<string>();
  for (const ant of allAntecedents) {
    if (phrasesMatch(ant, startQuery) || phraseTokens(startQuery).some((t) => phraseTokens(ant).includes(t))) {
      startKeys.add(foldDiacritics(ant));
    }
  }
  if (startKeys.size === 0) return { proofs: [], tension: null };

  interface State {
    node: string;
    combined: LogicPredicate;
    cost: number; // -log(confidence)
    edges: DeepProofEdge[];
    visited: Set<string>;
  }

  const queue: State[] = [];
  for (const sk of startKeys) {
    for (const r of adj.get(sk) ?? []) {
      const conf = clamp(r.confidence * (r.derived ? 0.9 : 1), 0.12, 0.98);
      queue.push({
        node: foldDiacritics(r.consequent),
        combined: r.predicate,
        cost: -Math.log(conf),
        edges: [
          {
            antecedent: r.antecedent,
            predicate: r.predicate,
            consequent: r.consequent,
            confidence: conf,
            derived: r.derived,
          },
        ],
        visited: new Set([foldDiacritics(r.antecedent), foldDiacritics(r.consequent)]),
      });
    }
  }

  const bestByTargetPolarity = new Map<string, MultiHopProof>();
  let expansions = 0;

  while (queue.length > 0 && expansions < 600) {
    // Pick lowest cost (highest probability) state
    let bestIdx = 0;
    for (let i = 1; i < queue.length; i++) {
      if (queue[i].cost < queue[bestIdx].cost) bestIdx = i;
    }
    const cur = queue.splice(bestIdx, 1)[0];
    expansions++;

    const netPol = predicatePolarity(cur.combined);
    const conf = roundN(clamp(Math.exp(-cur.cost), 0.08, 0.97), 4);
    const proofKey = `${foldDiacritics(cur.edges[0].antecedent)}|${cur.node}|${netPol}`;
    const existing = bestByTargetPolarity.get(proofKey);

    if (!existing || conf > existing.confidence) {
      bestByTargetPolarity.set(proofKey, {
        from: cur.edges[0].antecedent,
        to: cur.edges[cur.edges.length - 1].consequent,
        edges: cur.edges,
        combinedPredicate: cur.combined,
        netPolarity: netPol,
        confidence: conf,
        hops: cur.edges.length,
        ruleKind: classifyRuleKind(cur.edges, cur.combined),
        explanation: buildProofExplanation(cur.edges, cur.combined, netPol),
      });
    }

    if (cur.edges.length >= maxHops) continue;

    // Expand outgoing edges matching exact key AND stem-matched antecedents (e.g. stresi -> stres)
    const outgoing: SimpleLogicRule[] = [...(adj.get(cur.node) ?? [])];
    const seenEdgeIds = new Set(outgoing.map((o) => o.id));
    for (const [antKey, list] of adj.entries()) {
      if (antKey === cur.node || cur.visited.has(antKey)) continue;
      if (phrasesMatch(cur.node, antKey)) {
        for (const cand of list) {
          if (!seenEdgeIds.has(cand.id)) {
            seenEdgeIds.add(cand.id);
            outgoing.push(cand);
          }
        }
      }
    }

    for (const nextRule of outgoing) {
      const nextNode = foldDiacritics(nextRule.consequent);
      if (cur.visited.has(nextNode)) continue;
      const combined = combineLogicPredicates(cur.combined, nextRule.predicate);
      if (!combined) continue;
      const nextConf = clamp(nextRule.confidence * (nextRule.derived ? 0.9 : 1), 0.12, 0.98);
      const nextVisited = new Set(cur.visited);
      nextVisited.add(nextNode);
      queue.push({
        node: nextNode,
        combined,
        cost: cur.cost - Math.log(nextConf),
        edges: [
          ...cur.edges,
          {
            antecedent: nextRule.antecedent,
            predicate: nextRule.predicate,
            consequent: nextRule.consequent,
            confidence: nextConf,
            derived: nextRule.derived,
          },
        ],
        visited: nextVisited,
      });
    }
  }

  let proofs = Array.from(bestByTargetPolarity.values());

  // If a target concept is specified, filter to proofs reaching that target
  if (targetQuery) {
    const matchedTarget = proofs.filter((p) => phrasesMatch(p.to, targetQuery));
    if (matchedTarget.length > 0) proofs = matchedTarget;
  }

  // Prefer multi-hop causal/syllogistic proofs when confidence is close
  proofs.sort((a, b) => {
    const scoreA = a.confidence * (1 + Math.min(a.hops - 1, 3) * 0.12);
    const scoreB = b.confidence * (1 + Math.min(b.hops - 1, 3) * 0.12);
    return scoreB - scoreA;
  });

  // Detect competing positive (+1) and negative (-1) paths between the same endpoints!
  let tension: CompetingPathTension | null = null;
  for (const pPos of proofs) {
    if (pPos.netPolarity !== 1) continue;
    const pNeg = proofs.find(
      (p) => p.netPolarity === -1 && phrasesMatch(p.from, pPos.from) && phrasesMatch(p.to, pPos.to)
    );
    if (pNeg) {
      tension = {
        from: pPos.from,
        to: pPos.to,
        positiveProof: pPos,
        negativeProof: pNeg,
        explanation: `Nedensel gerilim tespit edildi: "${pPos.from}" bir yoldan "${pPos.to}" değerini artırırken (+, %${Math.round(pPos.confidence * 100)}), başka bir yoldan azaltıyor (−, %${Math.round(pNeg.confidence * 100)}).`,
      };
      break;
    }
  }

  return { proofs: proofs.slice(0, 6), tension };
}

// --- Modus Tollens / Contrapositive Detection ---

function detectNegatedConcept(query: string): string | null {
  const f = foldDiacritics(query).replace(/[?.!,]/g, ' ').replace(/\s+/g, ' ').trim();
  const patterns = [
    /(?:eger\s+)?([a-z0-9\s-]{3,32}?)\s+(?:olmazsa|yoksa|degilse|gerceklesmezse|calismazsa|olmadiginda|bulunmazsa)\b/i,
    /\b(?:without|no|not|lack of|if not|if there is no)\s+([a-z0-9\s-]{3,32})\b/i,
    /([a-z0-9\s-]{3,32}?)\s+(?:olmasaydi|olmasa)\b/i,
  ];
  for (const re of patterns) {
    const m = f.match(re);
    if (m && m[1]) {
      const cleaned = cleanLogicPhrase(m[1]);
      if (cleaned.length >= 3) return cleaned;
    }
  }
  return null;
}

export function tryModusTollens(rules: SimpleLogicRule[], query: string): ModusTollensResult | null {
  const negConcept = detectNegatedConcept(query);
  if (!negConcept) return null;

  // For A IMPLIES B or A REQUIRES B: ¬B ⊢ ¬A
  const validPreds = new Set<LogicPredicate>(['IMPLIES', 'REQUIRES', 'CAUSES']);
  const candidates = rules
    .filter((r) => validPreds.has(r.predicate) && phrasesMatch(r.consequent, negConcept))
    .sort((a, b) => b.confidence - a.confidence);

  const hit = candidates[0];
  if (!hit) return null;

  const conf = roundN(clamp(hit.confidence * 0.94, 0.2, 0.95), 4);
  return {
    negatedConsequent: hit.consequent,
    inferredNegatedAntecedent: hit.antecedent,
    viaRule: {
      antecedent: hit.antecedent,
      predicate: hit.predicate,
      consequent: hit.consequent,
      confidence: hit.confidence,
      derived: hit.derived,
    },
    confidence: conf,
    explanation: `Modus Tollens: "${hit.antecedent}" →[${formatPredReadable(hit.predicate)}] "${hit.consequent}" biliniyor. "${hit.consequent}" yoksa/gerçekleşmezse, mantıksal olarak "${hit.antecedent}" da gerçekleşemez (¬${hit.consequent} ⊢ ¬${hit.antecedent}).`,
  };
}

// --- Hypothesis & Counterfactual Evaluator ---

function parseHypothesisPair(query: string): { source: string; target: string; expectedPolarity: 1 | -1 | 0 } | null {
  const f = foldDiacritics(query).replace(/[?.!,]/g, ' ').replace(/\s+/g, ' ').trim();

  // Turkish: "A B yi artirir mi" / "A B yi azaltir mi" / "A B yi etkiler mi"
  const trM = f.match(
    /^([a-z0-9\s-]{2,28}?)\s+([a-z0-9\s-]{2,28}?)\s+(artirir|arttirir|guclendirir|azaltir|dusurur|onler|engeller|etkiler|neden olur|yol acar)\s*mi$/i
  );
  if (trM) {
    const v = trM[3].toLowerCase();
    const pol: 1 | -1 | 0 =
      ['artirir', 'arttirir', 'guclendirir'].includes(v) ? 1 : ['azaltir', 'dusurur', 'onler', 'engeller'].includes(v) ? -1 : 0;
    return { source: cleanLogicPhrase(trM[1]), target: cleanLogicPhrase(trM[2]), expectedPolarity: pol };
  }

  // English: "does A increase B" / "does A reduce B" / "does A affect B"
  const enM = f.match(
    /^(?:does|can|will)\s+([a-z0-9\s-]{2,28}?)\s+(increase|improve|strengthen|boost|decrease|reduce|prevent|lower|affect|cause|lead to)\s+([a-z0-9\s-]{2,28})$/i
  );
  if (enM) {
    const v = enM[2].toLowerCase();
    const pol: 1 | -1 | 0 =
      ['increase', 'improve', 'strengthen', 'boost'].includes(v) ? 1 : ['decrease', 'reduce', 'prevent', 'lower'].includes(v) ? -1 : 0;
    return { source: cleanLogicPhrase(enM[1]), target: cleanLogicPhrase(enM[3]), expectedPolarity: pol };
  }

  return null;
}

// --- Main Entry Point for Deep Logical Analysis ---

export function runDeepLogicalReasoning(rules: SimpleLogicRule[], rawQuery: string): DeepReasoningSummary {
  const f = foldDiacritics(rawQuery);
  const fallacies = detectDeepFallacies(rawQuery);
  const isCounterfactual = /\b(olmasaydi|olmasa|what if|suppose|if .+ did not|if .+ were absent)\b/i.test(f);

  // 1. Check Modus Tollens (negated consequent)
  const modusTollens = tryModusTollens(rules, rawQuery);

  // 2. Check explicit causal hypothesis ("Does A increase B?" / "A B'yi artırır mı?")
  const hyp = parseHypothesisPair(rawQuery);
  let bestProof: MultiHopProof | null = null;
  let competingTension: CompetingPathTension | null = null;
  let hypothesisStatus: DeepReasoningSummary['hypothesisStatus'] = 'not_applicable';
  let hypothesisExplanation: string | null = null;

  if (hyp) {
    const searched = findMultiHopProofs(rules, hyp.source, hyp.target, 5);
    competingTension = searched.tension;
    bestProof = searched.proofs[0] ?? null;

    if (competingTension) {
      hypothesisStatus = 'tension';
      hypothesisExplanation = competingTension.explanation;
    } else if (bestProof && phrasesMatch(bestProof.to, hyp.target)) {
      if (hyp.expectedPolarity !== 0 && bestProof.netPolarity !== 0) {
        if (hyp.expectedPolarity === bestProof.netPolarity) {
          hypothesisStatus = 'supported';
          hypothesisExplanation = `Destekleniyor: ${bestProof.explanation} (%${Math.round(bestProof.confidence * 100)} güven).`;
        } else {
          hypothesisStatus = 'refuted';
          hypothesisExplanation = `Tersi yönde kanıt var: "${hyp.source}" beklenen etkinin tersini üretiyor — ${bestProof.explanation}.`;
        }
      } else {
        hypothesisStatus = 'supported';
        hypothesisExplanation = `Zincir doğrulandı: ${bestProof.explanation}.`;
      }
    } else {
      hypothesisStatus = 'insufficient_evidence';
      hypothesisExplanation = `"${hyp.source}" ile "${hyp.target}" arasında henüz doğrudan veya çok adımlı kanıtlanmış bir mantık zinciri bulunamadı.`;
    }
  } else {
    // 3. Open-ended multi-hop search starting from query concepts
    const searched = findMultiHopProofs(rules, rawQuery, null, 5);
    competingTension = searched.tension;
    // Prefer multi-hop proof (>= 2 hops) if reasonably confident, else highest single proof
    bestProof =
      searched.proofs.find((p) => p.hops >= 2 && p.confidence >= 0.25) ?? searched.proofs[0] ?? null;
  }

  let counterfactualNote: string | null = null;
  if (isCounterfactual) {
    if (modusTollens) {
      counterfactualNote = `Karşı-olgusal sonuç: ${modusTollens.explanation}`;
    } else if (bestProof && bestProof.hops >= 1) {
      const target = bestProof.to;
      const oppLabel =
        bestProof.netPolarity === 1
          ? `daha düşük/zayıf olurdu`
          : bestProof.netPolarity === -1
            ? `daha yüksek/belirgin olurdu`
            : `etkilenir veya desteklenmezdi`;
      counterfactualNote = `Karşı-olgusal analiz: "${bestProof.from}" devreden çıkarılsaydı, (${bestProof.hops} adımlı zincire göre) "${target}" ${oppLabel}.`;
    }
  }

  let reasoningMode: DeepReasoningSummary['reasoningMode'] = 'none';
  if (modusTollens) reasoningMode = 'modus_tollens';
  else if (competingTension) reasoningMode = 'causal_tension';
  else if (isCounterfactual && counterfactualNote) reasoningMode = 'counterfactual';
  else if (bestProof?.ruleKind === 'syllogism') reasoningMode = 'syllogism';
  else if (bestProof?.ruleKind === 'signed_causal') reasoningMode = 'signed_causal_chain';
  else if (bestProof && bestProof.hops >= 2) reasoningMode = 'multi_hop_deduction';

  return {
    bestProof,
    competingTension,
    modusTollens,
    hypothesisStatus,
    hypothesisExplanation,
    fallacies,
    isCounterfactual,
    counterfactualNote,
    reasoningMode,
  };
}
