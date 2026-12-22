import { useEffect, useRef, useState } from 'react';
import {
  Check,
  CheckCircle2,
  Code2,
  Copy,
  Download,
  Eye,
  Loader2,
  Mic,
  MicOff,
  RotateCcw,
  Send,
  ShieldCheck,
  Sparkles,
  Terminal,
  AlertTriangle,
} from 'lucide-react';
import type {
  AnalysisEngineMode,
  BuildResult,
  BuilderTargetLanguage,
} from '../../shared/contracts';

interface VoiceBuilderPanelProps {
  backendAvailable: boolean;
  deepAvailable: boolean;
  defaultEngineMode: AnalysisEngineMode;
  onSendToAuditor: (code: string, language: string) => void;
  onSendToTerminal?: (code: string, language: string, filename: string) => void;
}

interface SpeechRecognitionAlternativeLike {
  transcript: string;
}
interface SpeechRecognitionResultLike {
  isFinal: boolean;
  0: SpeechRecognitionAlternativeLike;
}
interface SpeechRecognitionEventLike {
  resultIndex: number;
  results: ArrayLike<SpeechRecognitionResultLike>;
}
interface SpeechRecognitionLike {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  onresult: ((ev: SpeechRecognitionEventLike) => void) | null;
  onerror: ((ev: { error?: string }) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
}

type WindowWithSpeech = Window & {
  SpeechRecognition?: new () => SpeechRecognitionLike;
  webkitSpeechRecognition?: new () => SpeechRecognitionLike;
};

interface BuildHistoryItem {
  id: string;
  prompt: string;
  language: string;
  isModification: boolean;
  summary: string;
  timestamp: string;
}

const QUICK_PROMPTS: Array<{ label: string; prompt: string }> = [
  {
    label: 'Kanban Panosu (Web)',
    prompt: 'Koyu temalı 3 sütunlu Kanban görev panosu yap, arama ve JSON indirme olsun.',
  },
  {
    label: 'Bilgi Testi / Quiz (Web)',
    prompt: 'İlerleme çubuklu ve açıklamalı quiz bilgi testi uygulaması yap.',
  },
  {
    label: 'Birim Dönüştürücü (Web)',
    prompt: 'Uzunluk, ağırlık, sıcaklık ve örnek kur birim dönüştürücü uygulaması yap.',
  },
  {
    label: 'Doğrulamalı Form (Web)',
    prompt: 'E-posta, telefon ve şifre gücü göstergeli doğrulamalı kayıt formu yap.',
  },
  {
    label: 'Kitaplık Paneli (CRUD)',
    prompt: 'Kitaplık takip paneli yap; alanları: Kitap Adı, Yazar, Sayfa, Durum. Koyu tema ve CSV olsun.',
  },
  {
    label: 'Güvenli Parola / Auth (JS)',
    prompt: 'Node.js ile scrypt ve rastgele tuz kullanarak parola hash ve token üretme modülü yaz.',
  },
  {
    label: 'CSV ↔ JSON Dönüştürücü',
    prompt: 'TypeScript ile CSV ve JSON dönüştürücü fonksiyonları yaz.',
  },
  {
    label: 'Veri Gruplama Pipeline',
    prompt: 'JavaScript ile anahtara göre gruplama, tekilleştirme ve sayfalama pipeline modülü yaz.',
  },
  {
    label: 'İlişkili SQL Şeması',
    prompt: 'SQL ile müşteri ve sipariş tablolarını Foreign Key ve JOIN ile oluştur.',
  },
  {
    label: 'Sepet + KDV + İndirim (JS)',
    prompt: 'JavaScript ile sepet hesaplama fonksiyonu yaz: %20 KDV, %15 indirim ve 750 TL üzeri ücretsiz kargo olsun.',
  },
  {
    label: 'Stok & Envanter (Web)',
    prompt: 'Depo stok ve envanter takip paneli yap; alanları otomatik çıkar, arama ve CSV dışa aktarma olsun.',
  },
  {
    label: 'LRU Cache (TypeScript)',
    prompt: 'TypeScript ile O(1) çalışan kapasite sınırlı LRU Cache veri yapısı modülü yaz.',
  },
  {
    label: 'Algoritma Paketi (Python)',
    prompt: 'Python ile ikili arama, merge sort ve asal sayı üretici algoritmaları yaz.',
  },
  {
    label: 'Kredi Ödeme Planı (JS)',
    prompt: 'JavaScript ile aylık taksit, toplam faiz ve amortisman tablosu çıkaran kredi hesaplayıcı yaz.',
  },
];

const FOLLOWUP_SUGGESTIONS = [
  'Koyu tema yap',
  'Açık tema yap',
  'Buna arama kutusu ekle',
  'CSV indirme ekle',
  'JSON indirme ekle',
  'KDV oranını %10 yap',
  'Şifre min 12 karakter yap',
  "TypeScript'e çevir",
  "Python'a çevir",
];

function getSpeechCtor(): (new () => SpeechRecognitionLike) | null {
  if (typeof window === 'undefined') return null;
  const w = window as WindowWithSpeech;
  return w.SpeechRecognition || w.webkitSpeechRecognition || null;
}

export function VoiceBuilderPanel({
  backendAvailable,
  deepAvailable,
  defaultEngineMode,
  onSendToAuditor,
  onSendToTerminal,
}: VoiceBuilderPanelProps) {
  const [prompt, setPrompt] = useState('');
  const [interimText, setInterimText] = useState('');
  const [targetLanguage, setTargetLanguage] = useState<BuilderTargetLanguage>('auto');
  const [engineMode, setEngineMode] = useState<AnalysisEngineMode>(defaultEngineMode);
  const [speechLang, setSpeechLang] = useState<'tr-TR' | 'en-US'>('tr-TR');
  const [isListening, setIsListening] = useState(false);
  const [micError, setMicError] = useState<string | null>(null);
  const [speechSupported, setSpeechSupported] = useState<boolean>(true);

  const [isBuilding, setIsBuilding] = useState(false);
  const [buildError, setBuildError] = useState<string | null>(null);
  const [result, setResult] = useState<BuildResult | null>(null);
  const [iterateOnExisting, setIterateOnExisting] = useState(true);
  const [outputTab, setOutputTab] = useState<'code' | 'preview' | 'plan'>('code');
  const [copied, setCopied] = useState(false);
  const [history, setHistory] = useState<BuildHistoryItem[]>([]);

  const recognitionRef = useRef<SpeechRecognitionLike | null>(null);

  useEffect(() => {
    setSpeechSupported(Boolean(getSpeechCtor()));
    return () => {
      try {
        recognitionRef.current?.stop();
      } catch {
        // yoksay
      }
    };
  }, []);

  const toggleListening = () => {
    setMicError(null);
    if (isListening) {
      try {
        recognitionRef.current?.stop();
      } catch {
        // yoksay
      }
      setIsListening(false);
      setInterimText('');
      return;
    }

    const Ctor = getSpeechCtor();
    if (!Ctor) {
      setSpeechSupported(false);
      setMicError('Tarayıcınız sesli dikte (Web Speech API) desteklemiyor. Komutunuzu yazarak da kullanabilirsiniz.');
      return;
    }

    try {
      const rec = new Ctor();
      rec.lang = speechLang;
      rec.continuous = true;
      rec.interimResults = true;

      rec.onresult = (event) => {
        let finalChunk = '';
        let interimChunk = '';
        for (let i = event.resultIndex; i < event.results.length; i++) {
          const res = event.results[i];
          const text = res[0]?.transcript || '';
          if (res.isFinal) finalChunk += text;
          else interimChunk += text;
        }
        if (finalChunk.trim()) {
          setPrompt((prev) => {
            const sep = prev.trim() ? ' ' : '';
            return `${prev.trim()}${sep}${finalChunk.trim()}`;
          });
        }
        setInterimText(interimChunk);
      };

      rec.onerror = (ev) => {
        const code = ev.error || '';
        if (code === 'not-allowed' || code === 'service-not-allowed') {
          setMicError('Mikrofon izni reddedildi. Tarayıcı izinlerinden mikrofonu etkinleştirin veya yazılı girin.');
        } else if (code === 'no-speech') {
          setMicError('Ses algılanamadı; mikrofonu kontrol edip tekrar deneyin.');
        } else if (code !== 'aborted') {
          setMicError(`Ses tanıma hatası: ${code || 'bilinmiyor'}`);
        }
        setIsListening(false);
        setInterimText('');
      };

      rec.onend = () => {
        setIsListening(false);
        setInterimText('');
      };

      recognitionRef.current = rec;
      rec.start();
      setIsListening(true);
    } catch {
      setMicError('Mikrofon başlatılamadı. Lütfen tekrar deneyin veya yazılı komut girin.');
      setIsListening(false);
    }
  };

  const handleBuild = async (overridePrompt?: string) => {
    const textToBuild = (overridePrompt ?? prompt).trim();
    if (!textToBuild || isBuilding) return;

    if (isListening) {
      try {
        recognitionRef.current?.stop();
      } catch {
        // yoksay
      }
      setIsListening(false);
      setInterimText('');
    }

    if (!backendAvailable) {
      setBuildError('Sunucu bağlantısı yok. İnşa motoru ve doğrulama hattı sunucu tarafında çalışır.');
      return;
    }

    setIsBuilding(true);
    setBuildError(null);

    try {
      const shouldModify = Boolean(result && iterateOnExisting);
      const resp = await fetch('/api/build', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          prompt: textToBuild,
          targetLanguage,
          engineMode,
          existingCode: shouldModify ? result?.code : undefined,
          existingLanguage: shouldModify ? result?.language : undefined,
          verifyWithPipeline: true,
        }),
      });

      const data = (await resp.json()) as BuildResult & { error?: string };
      if (!resp.ok) throw new Error(data.error || 'Kod inşa edilemedi.');

      setResult(data);
      setOutputTab(data.previewable ? 'preview' : 'code');
      setHistory((prev) => [
        {
          id: data.buildId,
          prompt: textToBuild,
          language: data.language,
          isModification: data.plan.isModification,
          summary: data.plan.summary,
          timestamp: new Date().toLocaleTimeString('tr-TR', { hour12: false }),
        },
        ...prev.slice(0, 11),
      ]);
      if (!overridePrompt) setPrompt('');
    } catch (err) {
      setBuildError(err instanceof Error ? err.message : 'Sunucuyla iletişim kurulamadı.');
    } finally {
      setIsBuilding(false);
    }
  };

  const handleCopy = async () => {
    if (!result?.code) return;
    try {
      await navigator.clipboard.writeText(result.code);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  const handleDownload = () => {
    if (!result?.code) return;
    const blob = new Blob([result.code], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = result.filename || 'uygulama.txt';
    a.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const handleResetSession = () => {
    setResult(null);
    setBuildError(null);
    setPrompt('');
    setOutputTab('code');
  };

  const vr = result?.verificationReport ?? null;
  const auditApproved = vr?.auditorReview?.approved ?? null;
  const lineCount = result ? result.code.split('\n').length : 0;

  return (
    <div className="flex flex-col gap-5">
      {/* Başlık */}
      <div className="border-b border-[#E2E5EA] pb-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="font-display text-xl font-semibold tracking-tight text-[#111827]">
              Sözle Kod İnşa Et
            </h2>
            <p className="mt-1 text-sm text-[#4B5563]">
              Türkçe konuşun veya yazın; yerel inşa motoru çalışan koda dönüştürüp Seviye 2 ajan
              hattıyla otomatik doğrulasın.
            </p>
          </div>
          {result && (
            <button
              type="button"
              onClick={handleResetSession}
              className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-[#CBD5E1] bg-white px-3 py-1.5 text-xs font-medium text-[#374151] hover:bg-[#F8FAFC]"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              <span>Yeni Proje Başlat</span>
            </button>
          )}
        </div>
      </div>

      <div className="grid grid-cols-1 gap-5 xl:grid-cols-[minmax(0,0.92fr)_minmax(0,1.08fr)] items-start">
        {/* SOL: Konuşma ve Komut Paneli */}
        <div className="flex flex-col gap-4 min-w-0">
          <section className="rounded-xl border border-[#E2E5EA] bg-white p-5">
            <div className="flex flex-wrap items-center gap-2 mb-3">
              <select
                aria-label="İnşa motoru"
                value={engineMode}
                onChange={(e) => setEngineMode(e.target.value as AnalysisEngineMode)}
                className="rounded-lg border border-[#CBD5E1] bg-white px-2.5 py-1.5 text-xs font-medium text-[#111827] focus:border-[#1D4ED8] focus:outline-none"
              >
                <option value="local">Yerel İnşa Motoru (API Gerekmez)</option>
                <option value="hybrid" disabled={!deepAvailable}>
                  {deepAvailable ? 'Hibrit (Gemini + Yerel Doğrulama)' : 'Hibrit (API anahtarı yok)'}
                </option>
              </select>

              <select
                aria-label="Hedef dil"
                value={targetLanguage}
                onChange={(e) => setTargetLanguage(e.target.value as BuilderTargetLanguage)}
                className="rounded-lg border border-[#CBD5E1] bg-white px-2.5 py-1.5 text-xs font-medium text-[#111827] focus:border-[#1D4ED8] focus:outline-none"
              >
                <option value="auto">Otomatik Dil Seç</option>
                <option value="HTML">Web Uygulaması (HTML/CSS/JS)</option>
                <option value="JavaScript">JavaScript</option>
                <option value="TypeScript">TypeScript</option>
                <option value="Python">Python</option>
                <option value="SQL">SQL</option>
              </select>

              <select
                aria-label="Konuşma dili"
                value={speechLang}
                onChange={(e) => setSpeechLang(e.target.value as 'tr-TR' | 'en-US')}
                className="rounded-lg border border-[#CBD5E1] bg-white px-2.5 py-1.5 text-xs font-medium text-[#475569] focus:border-[#1D4ED8] focus:outline-none"
              >
                <option value="tr-TR">Mikrofon: Türkçe</option>
                <option value="en-US">Mikrofon: English</option>
              </select>
            </div>

            <textarea
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              onKeyDown={(e) => {
                if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
                  e.preventDefault();
                  void handleBuild();
                }
              }}
              rows={5}
              placeholder={
                result
                  ? 'Mevcut kodu geliştirmek için konuşun veya yazın (ör. "Koyu tema yap", "Arama kutusu ekle", "KDV oranını %10 yap")...'
                  : 'İnşa etmek istediğiniz yazılımı doğal dille anlatın (ör. "Kitaplık takip paneli yap; alanları: Kitap Adı, Yazar, Sayfa. Arama kutusu ve koyu tema olsun.")...'
              }
              className="w-full resize-y rounded-lg border border-[#CBD5E1] bg-[#FAFBFD] p-3 text-sm leading-relaxed text-[#111827] placeholder:text-[#94A3B8] focus:border-[#1D4ED8] focus:bg-white focus:outline-none"
            />

            {interimText && (
              <p className="mt-2 text-xs italic text-[#1D4ED8]">
                Dinleniyor: {interimText}
              </p>
            )}

            {micError && (
              <p className="mt-2 text-xs text-[#B91C1C]">{micError}</p>
            )}

            {buildError && (
              <div className="mt-3 rounded-lg border border-[#FECACA] bg-[#FEF2F2] px-3 py-2 text-xs text-[#991B1B]">
                {buildError}
              </div>
            )}

            <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={toggleListening}
                  disabled={!speechSupported && !isListening}
                  className={`inline-flex items-center gap-2 whitespace-nowrap shrink-0 rounded-lg border px-3.5 py-2 text-xs font-semibold transition-colors ${
                    isListening
                      ? 'border-[#DC2626] bg-[#FEF2F2] text-[#B91C1C]'
                      : 'border-[#CBD5E1] bg-white text-[#111827] hover:bg-[#F8FAFC]'
                  } disabled:opacity-50`}
                >
                  {isListening ? (
                    <>
                      <MicOff className="h-3.5 w-3.5" />
                      <span>Dinlemeyi Durdur</span>
                    </>
                  ) : (
                    <>
                      <Mic className="h-3.5 w-3.5" />
                      <span>Konuşarak Yaz</span>
                    </>
                  )}
                </button>

                {result && (
                  <label className="inline-flex items-center gap-1.5 text-xs text-[#475569] cursor-pointer">
                    <input
                      type="checkbox"
                      checked={iterateOnExisting}
                      onChange={(e) => setIterateOnExisting(e.target.checked)}
                      className="h-3.5 w-3.5 accent-[#1D4ED8]"
                    />
                    <span>Mevcut kodun üzerine inşa et</span>
                  </label>
                )}
              </div>

              <button
                type="button"
                disabled={isBuilding || !prompt.trim()}
                onClick={() => void handleBuild()}
                className="inline-flex items-center gap-2 whitespace-nowrap shrink-0 rounded-lg bg-[#1D4ED8] px-4 py-2 text-xs font-semibold text-white hover:bg-[#1E40AF] disabled:opacity-50"
              >
                {isBuilding ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Send className="h-3.5 w-3.5" />
                )}
                <span>{isBuilding ? 'İnşa Ediliyor...' : 'Kodu İnşa Et'}</span>
              </button>
            </div>

            {result?.fallbackNotice && (
              <p className="mt-3 rounded-lg border border-[#FDE68A] bg-[#FFFBEB] px-3 py-2 text-xs text-[#92400E]">
                {result.fallbackNotice}
              </p>
            )}
          </section>

          {/* Örnek Komutlar veya Hızlı Geliştirme */}
          <section className="rounded-xl border border-[#E2E5EA] bg-white p-5">
            <h3 className="text-xs font-semibold text-[#374151] mb-2.5">
              {result ? 'Hızlı Geliştirme Komutları' : 'Hazır Sözlü Komut Örnekleri'}
            </h3>
            <div className="flex flex-wrap gap-2">
              {result
                ? FOLLOWUP_SUGGESTIONS.map((cmd) => (
                    <button
                      key={cmd}
                      type="button"
                      disabled={isBuilding}
                      onClick={() => void handleBuild(cmd)}
                      className="rounded-lg border border-[#E2E5EA] bg-[#FAFBFD] px-3 py-1.5 text-xs font-medium text-[#374151] hover:border-[#CBD5E1] hover:bg-[#F1F5F9] disabled:opacity-50"
                    >
                      {cmd}
                    </button>
                  ))
                : QUICK_PROMPTS.map((sample) => (
                    <button
                      key={sample.label}
                      type="button"
                      disabled={isBuilding}
                      onClick={() => {
                        setPrompt(sample.prompt);
                      }}
                      className="rounded-lg border border-[#E2E5EA] bg-[#FAFBFD] px-3 py-1.5 text-xs font-medium text-[#374151] hover:border-[#CBD5E1] hover:bg-[#F1F5F9] disabled:opacity-50"
                    >
                      {sample.label}
                    </button>
                  ))}
            </div>
          </section>

          {/* Oturum Akışı */}
          {history.length > 0 && (
            <section className="rounded-xl border border-[#E2E5EA] bg-white overflow-hidden">
              <div className="border-b border-[#E2E5EA] px-5 py-3 text-xs font-semibold text-[#374151]">
                İnşa Geçmişi ({history.length})
              </div>
              <ul className="divide-y divide-[#F1F5F9] max-h-[260px] overflow-y-auto lab-scroll">
                {history.map((item) => (
                  <li key={item.id} className="px-5 py-3 text-xs">
                    <div className="flex items-center justify-between gap-2 text-[#64748B]">
                      <span className="font-mono">
                        {item.language} · {item.isModification ? 'Güncelleme' : 'Yeni İnşa'}
                      </span>
                      <span className="font-mono tabular-nums">{item.timestamp}</span>
                    </div>
                    <p className="mt-1 font-medium text-[#111827]">&ldquo;{item.prompt}&rdquo;</p>
                    <p className="mt-0.5 text-[#4B5563]">{item.summary}</p>
                  </li>
                ))}
              </ul>
            </section>
          )}
        </div>

        {/* SAĞ: Üretilen Kod, Canlı Önizleme ve Doğrulama */}
        <section className="rounded-xl border border-[#E2E5EA] bg-white overflow-hidden min-w-0">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#E2E5EA] px-4 py-3">
            <div className="inline-flex items-center gap-1 rounded-lg bg-[#F1F5F9] p-1">
              <button
                type="button"
                onClick={() => setOutputTab('code')}
                className={`inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
                  outputTab === 'code'
                    ? 'bg-white text-[#111827] shadow-xs'
                    : 'text-[#475569] hover:text-[#111827]'
                }`}
              >
                <Code2 className="h-3.5 w-3.5" />
                <span>Kod</span>
              </button>
              <button
                type="button"
                disabled={!result?.previewable}
                onClick={() => setOutputTab('preview')}
                className={`inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
                  outputTab === 'preview'
                    ? 'bg-white text-[#111827] shadow-xs'
                    : 'text-[#475569] hover:text-[#111827]'
                } disabled:opacity-40`}
              >
                <Eye className="h-3.5 w-3.5" />
                <span>Canlı Önizleme</span>
              </button>
              <button
                type="button"
                onClick={() => setOutputTab('plan')}
                className={`inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
                  outputTab === 'plan'
                    ? 'bg-white text-[#111827] shadow-xs'
                    : 'text-[#475569] hover:text-[#111827]'
                }`}
              >
                <ShieldCheck className="h-3.5 w-3.5" />
                <span>Plan &amp; Doğrulama</span>
              </button>
            </div>

            {result && (
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={() => void handleCopy()}
                  className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-[#CBD5E1] bg-white px-2.5 py-1.5 text-xs font-medium text-[#374151] hover:bg-[#F8FAFC]"
                >
                  {copied ? (
                    <Check className="h-3.5 w-3.5 text-[#15803D]" />
                  ) : (
                    <Copy className="h-3.5 w-3.5" />
                  )}
                  <span>{copied ? 'Kopyalandı' : 'Kopyala'}</span>
                </button>
                <button
                  type="button"
                  onClick={handleDownload}
                  className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-[#CBD5E1] bg-white px-2.5 py-1.5 text-xs font-medium text-[#374151] hover:bg-[#F8FAFC]"
                >
                  <Download className="h-3.5 w-3.5" />
                  <span>{result.filename}</span>
                </button>
                {onSendToTerminal && (
                  <button
                    type="button"
                    onClick={() => onSendToTerminal(result.code, result.language, result.filename)}
                    className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-[#CBD5E1] bg-white px-3 py-1.5 text-xs font-semibold text-[#111827] hover:bg-[#F8FAFC]"
                  >
                    <Terminal className="h-3.5 w-3.5 text-[#1D4ED8]" />
                    <span>Terminale Aktar</span>
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => onSendToAuditor(result.code, result.language)}
                  className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg bg-[#0F172A] px-3 py-1.5 text-xs font-semibold text-white hover:bg-[#1E293B]"
                >
                  <Sparkles className="h-3.5 w-3.5" />
                  <span>Denetime Gönder</span>
                </button>
              </div>
            )}
          </div>

          {!result ? (
            <div className="px-6 py-16 text-center">
              <p className="text-sm font-medium text-[#111827]">Henüz bir kod inşa edilmedi.</p>
              <p className="mt-1.5 text-xs text-[#64748B] max-w-md mx-auto">
                Soldan mikrofonla konuşarak veya yazarak istediğiniz uygulamayı, fonksiyonu ya da
                SQL şemasını tarif edin. Yerel motor saniyeler içinde üretip doğrulayacaktır.
              </p>
            </div>
          ) : outputTab === 'code' ? (
            <div className="bg-[#0F172A]">
              <div className="flex items-center justify-between border-b border-[#1E293B] px-4 py-2 text-xs text-[#94A3B8] font-mono">
                <span>
                  {result.filename} · {result.language} · {lineCount} satır
                </span>
                <span>
                  {result.engineUsed === 'local' ? 'Yerel (API yok)' : 'Hibrit (Gemini)'} ·{' '}
                  {result.durationMs} ms
                </span>
              </div>
              <pre className="max-h-[540px] overflow-auto p-4 font-mono text-xs leading-6 text-[#E2E8F0] lab-scroll-dark">
                {result.code}
              </pre>
            </div>
          ) : outputTab === 'preview' && result.previewable ? (
            <div className="bg-[#F8FAFC]">
              <div className="flex items-center justify-between border-b border-[#E2E5EA] px-4 py-2 text-xs text-[#64748B]">
                <span>İzole iframe önizlemesi (üst uygulamadan yalıtılmış)</span>
                <span className="font-mono">{result.filename}</span>
              </div>
              <iframe
                title={result.plan.title}
                sandbox="allow-scripts"
                srcDoc={result.code}
                className="h-[540px] w-full border-0 bg-white"
              />
            </div>
          ) : (
            <div className="p-5 space-y-4 text-xs text-[#374151]">
              <div>
                <h3 className="text-sm font-semibold text-[#111827]">{result.plan.title}</h3>
                <p className="mt-1 text-[#4B5563] leading-relaxed">{result.plan.summary}</p>
                {result.usageHint && (
                  <p className="mt-1.5 text-[#1D4ED8]">{result.usageHint}</p>
                )}
              </div>

              {vr && (
                <div
                  className={`rounded-lg border px-4 py-3 ${
                    auditApproved
                      ? 'border-[#BBF7D0] bg-[#F0FDF4] text-[#166534]'
                      : 'border-[#FDE68A] bg-[#FFFBEB] text-[#92400E]'
                  }`}
                >
                  <div className="flex items-center gap-2 font-semibold">
                    {auditApproved ? (
                      <CheckCircle2 className="h-4 w-4 shrink-0" />
                    ) : (
                      <AlertTriangle className="h-4 w-4 shrink-0" />
                    )}
                    <span>
                      Otomatik Seviye 2 Doğrulaması:{' '}
                      {auditApproved ? 'Onaylandı' : 'İnceleme Önerilir'} ({vr.findings.length}{' '}
                      bulgu · {vr.finalConfidence} güven)
                    </span>
                  </div>
                  <p className="mt-1">{vr.confidenceReason}</p>
                  {vr.auditorReview && (
                    <p className="mt-1 opacity-90">{vr.auditorReview.verdictSummary}</p>
                  )}
                </div>
              )}

              <div>
                <h4 className="font-semibold text-[#111827] mb-1.5">İnşa Adımları</h4>
                <ol className="list-decimal pl-4 space-y-1">
                  {result.plan.steps.map((step, i) => (
                    <li key={i}>{step}</li>
                  ))}
                </ol>
              </div>

              {(result.plan.extractedEntities.length > 0 ||
                result.plan.extractedNumbers.length > 0 ||
                result.plan.extractedFeatures.length > 0) && (
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 border-t border-[#E2E5EA] pt-3">
                  <div>
                    <div className="font-semibold text-[#111827]">Çıkarılan Alanlar</div>
                    <p className="mt-1 text-[#4B5563]">
                      {result.plan.extractedEntities.join(', ') || 'Varsayılan'}
                    </p>
                  </div>
                  <div>
                    <div className="font-semibold text-[#111827]">Sayısal Kurallar</div>
                    <p className="mt-1 text-[#4B5563]">
                      {result.plan.extractedNumbers.join(', ') || 'Yok'}
                    </p>
                  </div>
                  <div>
                    <div className="font-semibold text-[#111827]">Özellikler</div>
                    <p className="mt-1 text-[#4B5563]">
                      {result.plan.extractedFeatures.join(', ') || 'Temel'}
                    </p>
                  </div>
                </div>
              )}

              {result.limitations.length > 0 && (
                <div className="border-t border-[#E2E5EA] pt-3 text-[#64748B]">
                  <div className="font-semibold text-[#374151]">Kapsam Notu</div>
                  <ul className="mt-1 list-disc pl-4 space-y-0.5">
                    {result.limitations.map((lim, i) => (
                      <li key={i}>{lim}</li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
