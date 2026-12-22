import { useRef, type ChangeEvent } from 'react';
import { Upload } from 'lucide-react';
import type { AnalysisEngineMode } from '../../shared/contracts';
import type { AnalysisFocus, CodeMetrics } from '../types';
import { CODE_SAMPLES } from '../engine/codeSamples';

interface CodeEditorPanelProps {
  code: string;
  onChangeCode: (next: string) => void;
  language: string;
  onChangeLanguage: (next: string) => void;
  focus: AnalysisFocus;
  onChangeFocus: (next: AnalysisFocus) => void;
  engineMode: AnalysisEngineMode;
  onChangeEngineMode: (next: AnalysisEngineMode) => void;
  deepAvailable: boolean;
  highlightedLine: number | null;
  metrics: CodeMetrics;
  onSelectSample: (sampleId: string) => void;
  onRunAnalysis: () => void;
  isAnalyzing: boolean;
}

const LANGUAGES = [
  { value: 'auto', label: 'Otomatik Algıla' },
  { value: 'JavaScript', label: 'JavaScript' },
  { value: 'TypeScript', label: 'TypeScript' },
  { value: 'Python', label: 'Python' },
  { value: 'SQL', label: 'SQL' },
  { value: 'C/C++', label: 'C / C++' },
  { value: 'Java', label: 'Java' },
  { value: 'Go', label: 'Go' },
  { value: 'Rust', label: 'Rust' },
  { value: 'PHP', label: 'PHP' },
  { value: 'JSON', label: 'JSON' },
  { value: 'HTML', label: 'HTML' },
];

const FOCUS_OPTIONS: Array<{ value: AnalysisFocus; label: string }> = [
  { value: 'all', label: 'Tam Denetim' },
  { value: 'bugs', label: 'Hata & Mantık' },
  { value: 'security', label: 'Güvenlik' },
  { value: 'performance', label: 'Performans' },
];

export function CodeEditorPanel({
  code,
  onChangeCode,
  language,
  onChangeLanguage,
  focus,
  onChangeFocus,
  engineMode,
  onChangeEngineMode,
  deepAvailable,
  highlightedLine,
  metrics,
  onSelectSample,
  onRunAnalysis,
  isAnalyzing,
}: CodeEditorPanelProps) {
  const gutterRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const lineCount = Math.max(1, code.split('\n').length);
  const lineNumbers = Array.from({ length: lineCount }, (_, i) => i + 1);

  const handleScroll = () => {
    if (gutterRef.current && textareaRef.current) {
      gutterRef.current.scrollTop = textareaRef.current.scrollTop;
    }
  };

  const handleFileUpload = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (file.size > 120_000) return;

    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        onChangeCode(reader.result);
      }
    };
    reader.readAsText(file);
    e.target.value = '';
  };

  return (
    <section className="flex flex-col rounded-xl border border-[#E2E5EA] bg-white min-w-0 overflow-hidden">
      {/* Üst Kontrol Çubuğu */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#E2E5EA] px-4 py-3">
        <div className="flex flex-wrap items-center gap-2">
          <select
            aria-label="Programlama dili"
            value={language}
            onChange={(e) => onChangeLanguage(e.target.value)}
            className="rounded-lg border border-[#CBD5E1] bg-white px-2.5 py-1.5 text-xs font-medium text-[#111827] focus:border-[#1D4ED8] focus:outline-none"
          >
            {LANGUAGES.map((lang) => (
              <option key={lang.value} value={lang.value}>
                {lang.label}
              </option>
            ))}
          </select>

          <select
            aria-label="Denetim odağı"
            value={focus}
            onChange={(e) => onChangeFocus(e.target.value as AnalysisFocus)}
            className="rounded-lg border border-[#CBD5E1] bg-white px-2.5 py-1.5 text-xs font-medium text-[#111827] focus:border-[#1D4ED8] focus:outline-none"
          >
            {FOCUS_OPTIONS.map((opt) => (
              <option key={opt.value} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>

          <select
            aria-label="Analiz motoru"
            value={engineMode}
            onChange={(e) => onChangeEngineMode(e.target.value as AnalysisEngineMode)}
            className="rounded-lg border border-[#CBD5E1] bg-white px-2.5 py-1.5 text-xs font-medium text-[#111827] focus:border-[#1D4ED8] focus:outline-none"
          >
            <option value="local">Yerel Motor (API Gerekmez)</option>
            <option value="hybrid" disabled={!deepAvailable}>
              {deepAvailable ? 'Hibrit (Yerel + Gemini)' : 'Hibrit (API anahtarı yok)'}
            </option>
          </select>

          <select
            aria-label="Örnek kod yükle"
            defaultValue=""
            onChange={(e) => {
              if (e.target.value) {
                onSelectSample(e.target.value);
                e.target.value = '';
              }
            }}
            className="rounded-lg border border-[#CBD5E1] bg-white px-2.5 py-1.5 text-xs font-medium text-[#374151] focus:border-[#1D4ED8] focus:outline-none"
          >
            <option value="" disabled>
              Hatalı Örnek Yükle...
            </option>
            {CODE_SAMPLES.map((sample) => (
              <option key={sample.id} value={sample.id}>
                {sample.title}
              </option>
            ))}
          </select>
        </div>

        <div className="flex items-center gap-2">
          <input
            ref={fileInputRef}
            type="file"
            accept=".js,.jsx,.ts,.tsx,.py,.java,.c,.cpp,.h,.go,.rs,.php,.sql,.json,.html,.css,.txt"
            onChange={handleFileUpload}
            className="hidden"
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-[#CBD5E1] bg-white px-2.5 py-1.5 text-xs font-medium text-[#374151] hover:bg-[#F8FAFC]"
          >
            <Upload className="h-3.5 w-3.5" />
            <span>Dosya Yükle</span>
          </button>

          <button
            type="button"
            onClick={() => onChangeCode('')}
            className="whitespace-nowrap shrink-0 rounded-lg px-2.5 py-1.5 text-xs font-medium text-[#64748B] hover:bg-[#F1F5F9] hover:text-[#111827]"
          >
            Temizle
          </button>
        </div>
      </div>

      {/* Satır Numaralı Kod Editörü */}
      <div className="relative flex h-[480px] bg-[#0F172A] font-mono text-xs leading-6">
        <div
          ref={gutterRef}
          aria-hidden="true"
          className="w-12 shrink-0 select-none overflow-hidden border-r border-[#1E293B] bg-[#0B1220] py-3 pr-2.5 text-right text-[#64748B] tabular-nums"
        >
          {lineNumbers.map((n) => (
            <div
              key={n}
              className={
                highlightedLine === n
                  ? 'bg-[#1D4ED8]/35 text-[#93C5FD] font-semibold -mr-2.5 pr-2.5'
                  : ''
              }
            >
              {n}
            </div>
          ))}
        </div>

        <textarea
          ref={textareaRef}
          value={code}
          onChange={(e) => onChangeCode(e.target.value)}
          onScroll={handleScroll}
          onKeyDown={(e) => {
            if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
              e.preventDefault();
              onRunAnalysis();
            }
          }}
          spellCheck={false}
          placeholder="Analiz edilecek kodu buraya yapıştırın (JavaScript, TypeScript, Python, SQL, C/C++, Java, Go, Rust, PHP, JSON, HTML)..."
          className="flex-1 resize-none overflow-auto bg-transparent p-3 text-[#E2E8F0] placeholder:text-[#475569] focus:outline-none whitespace-pre lab-scroll-dark"
        />
      </div>

      {/* Alt Yapısal Metrik Şeridi */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[#E2E5EA] bg-[#FAFBFD] px-4 py-2.5 text-xs text-[#4B5563]">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 font-mono tabular-nums">
          <span className="font-sans font-medium text-[#111827]">
            {metrics.detectedLanguage}
          </span>
          <span className="text-[#CBD5E1]" aria-hidden="true">
            ·
          </span>
          <span>{metrics.totalLines} satır</span>
          <span className="text-[#CBD5E1]" aria-hidden="true">
            ·
          </span>
          <span>{metrics.estimatedFunctions} fonksiyon</span>
          <span className="text-[#CBD5E1]" aria-hidden="true">
            ·
          </span>
          <span>{metrics.estimatedBranches} dal</span>
          <span className="text-[#CBD5E1]" aria-hidden="true">
            ·
          </span>
          <span>derinlik {metrics.maxNestingDepth}</span>
        </div>

        <button
          type="button"
          disabled={isAnalyzing || !code.trim()}
          onClick={onRunAnalysis}
          className="whitespace-nowrap shrink-0 rounded-lg bg-[#1D4ED8] px-4 py-1.5 text-xs font-semibold text-white hover:bg-[#1E40AF] disabled:opacity-50"
        >
          {isAnalyzing ? 'Analiz Ediliyor...' : 'Kodu Analiz Et (Ctrl+Enter)'}
        </button>
      </div>
    </section>
  );
}
