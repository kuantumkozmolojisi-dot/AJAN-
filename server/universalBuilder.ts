/**
 * Genel Amaçlı Çoklu Ajan İnşa Motoru (Mimar → Canlı Kodlayıcı → A1–A7 Doğrulama → Otomatik Onarım)
 *
 * - Herhangi bir yazılım isteğini (simülasyon, oyun, web uygulaması, analiz paneli, algoritma,
 *   veri görselleştirme, API/CLI aracı, SQL şeması vb.) sıfırdan mimari olarak tasarlar.
 * - Hibrit modda gerçek Gemini Interactions API (stream: true, thinking_level: "high") ile
 *   önce sistem mimarisini çıkarır, ardından kodu token token canlı olarak akıtır.
 * - A1–A7 doğrulamasında gerçek bulgu veya sözdizimi/tip/sandbox hatası çıkarsa bir kez
 *   otomatik Gemini onarım geçişi (Self-Heal) çalıştırıp yeniden doğrular.
 */

import crypto from 'node:crypto';
import {
  ArchitectPlanOutputSchema,
  type BuildPlan,
  type BuildRequest,
  type BuildResult,
  type BuildStreamEvent,
  type FullAnalysisReport,
} from '../shared/contracts.ts';
import {
  callGeminiStructured,
  getGeminiModelName,
  isGeminiConfigured,
  streamGeminiText,
} from './geminiClient.ts';
import { buildCodeLocally } from './localBuilder.ts';
import { runLevel2Pipeline } from './orchestrator.ts';

const ARCHITECT_JSON_SCHEMA: Record<string, unknown> = {
  type: 'object',
  properties: {
    title: { type: 'string' },
    language: { type: 'string', enum: ['HTML', 'JavaScript', 'TypeScript', 'Python', 'SQL'] },
    filename: { type: 'string' },
    summary: { type: 'string' },
    architecture: { type: 'string' },
    features: { type: 'array', items: { type: 'string' } },
    edgeCases: { type: 'array', items: { type: 'string' } },
    steps: { type: 'array', items: { type: 'string' } },
    verificationChecklist: { type: 'array', items: { type: 'string' } },
    usageHint: { type: 'string' },
  },
  required: [
    'title',
    'language',
    'filename',
    'summary',
    'architecture',
    'features',
    'edgeCases',
    'steps',
    'verificationChecklist',
    'usageHint',
  ],
};

/**
 * Model çıktısı markdown kod çiti (```html ... ```) ile geldiyse temiz ham koda çevirir.
 */
export function stripCodeFences(raw: string): string {
  const trimmed = raw.trim();
  const fenced = /^```[a-zA-Z0-9_-]*\r?\n([\s\S]*?)\r?\n?```$/.exec(trimmed);
  if (fenced) {
    return fenced[1].trimEnd();
  }
  const openingOnly = /^```[a-zA-Z0-9_-]*\r?\n([\s\S]*)$/.exec(trimmed);
  if (openingOnly) {
    return openingOnly[1].replace(/\r?\n?```$/, '').trimEnd();
  }
  return trimmed;
}

/**
 * Akış sırasında ilk açılış ```dil satırını ve sonda oluşan kapanış ``` satırını gizler.
 */
class StreamingFenceCleaner {
  private buffer = '';
  private headerHandled = false;

  push(delta: string): string {
    if (!this.headerHandled) {
      this.buffer += delta;
      if (this.buffer.length < 3 && '`'.repeat(this.buffer.length) === this.buffer) {
        return '';
      }
      if (!this.buffer.startsWith('```')) {
        this.headerHandled = true;
        const out = this.buffer;
        this.buffer = '';
        return out;
      }
      const nlIdx = this.buffer.indexOf('\n');
      if (nlIdx === -1) {
        if (this.buffer.length > 48) {
          this.headerHandled = true;
          const out = this.buffer;
          this.buffer = '';
          return out;
        }
        return '';
      }
      this.headerHandled = true;
      const rest = this.buffer.slice(nlIdx + 1);
      this.buffer = '';
      return rest;
    }
    return delta;
  }

  flush(): string {
    if (!this.headerHandled && this.buffer) {
      this.headerHandled = true;
      const out = stripCodeFences(this.buffer);
      this.buffer = '';
      return out;
    }
    return '';
  }
}

function buildArchitectSystemPrompt(): string {
  return `Sen kıdemli bir Baş Sistem Mimarı (Lead Architect) ajansın.
Kullanıcının Türkçe veya İngilizce tarif ettiği HERHANGİ bir yazılım isteğini — basit veya ileri seviye fark etmeksizin (simülasyonlar, 3B/2B görselleştirmeler, oyunlar, veri panelleri, finans/bilim araçları, algoritmalar, editörler, iş akışı uygulamaları, API/CLI araçları, SQL şemaları) — üretim kalitesinde, çalışan ve profesyonel bir mimari plana dönüştür.

Kurallar:
- İstenen dil "auto" ise ve kullanıcı açıkça Python/TS/JS/SQL veya terminal/CLI/backend modül istemediyse mutlaka tek dosyalık tam etkileşimli "HTML" (HTML5 + CSS + JS) seç ki kullanıcı sonucu anında Canlı Önizleme'de çalıştırıp deneyimleyebilsin.
- "architecture" alanında veri yapısını, durum yönetimini, modül/fonksiyon ayrımını ve görselleştirme/etkileşim stratejisini somut ve teknik olarak açıkla (2-4 cümle).
- "features" alanında gerçekten kodlanacak 4-8 somut, ileri seviye özellik listele.
- "edgeCases" alanında güvenlik (XSS, input doğrulama), sınır durumlar, boş durumlar, performans ve duyarlılık (responsive) maddelerini yaz.
- "steps" alanında sıralı mühendislik adımlarını belirt.
- "verificationChecklist" alanında kod tamamlandığında kontrol edilecek 3-5 somut ölçüt yaz.
- "filename" uzantısı seçilen dile uygun olsun (.html, .js, .ts, .py, .sql).
- Mevcut kod verildiyse onu temel alıp yalnızca istenen geliştirme veya değişikliği planla.
- Tüm metin alanlarını açık, profesyonel Türkçe ile yaz.`;
}

function buildCoderSystemPrompt(language: BuildResult['language'], isModification: boolean): string {
  const base = `Sen kıdemli bir Yazılım Mühendisi (Principal Engineer) ajansın. Sana verilen mimari planı eksiksiz, hatasız, güvenli, performanslı ve görsel açıdan profesyonel koda dönüştür.

KRİTİK ÇIKTI KURALI:
- YALNIZCA doğrudan çalıştırılabilir ham ${language} kaynak kodunu döndür.
- Markdown kod çiti (\`\`\`), başlık veya kod dışı açıklama yazma.
- Tüm yorumlar, arayüz metinleri, etiketler ve örnek çıktılar temiz Türkçe olsun.
- Hiçbir özelliği "TODO", "örnek yer tutucu" veya eksik bırakma; her düğme, filtre, hesaplama, grafik, klavye/fare etkileşimi gerçekten çalışsın.`;

  if (language === 'HTML') {
    return `${base}

HTML5 / CSS / JS Üretim Standartları:
- Tek dosya (<!doctype html>, <html>, <head>, <style>, <body>, <script>) olacak; harici CDN, font linki, görsel URL veya fetch() ağ çağrısı KESİNLİKLE kullanma (sandbox içinde tamamen çevrimdışı çalışmalı).
- İleri seviye görsel kalite: tutarlı renk paleti, net tipografik hiyerarşi, ince kenarlıklar (hairline border), okunaklı boşluklar, tabular-nums sayılar, masaüstü + mobil uyumlu (responsive) CSS Grid/Flexbox düzeni.
- Karmaşık görsel/simülasyon/oyun/grafik isteklerinde HTML5 <canvas> (devicePixelRatio ölçekli, akıcı requestAnimationFrame, fare/dokunma etkileşimli) veya keskin <svg> kullan.
- Güvenlik ve temiz kod (A1–A7 denetiminden sıfır hatayla geçmesi için):
  * XSS riski doğuran innerHTML / outerHTML / document.write() KULLANMA; DOM güncellemelerinde yalnızca textContent, createElement, setAttribute ve replaceChildren kullan.
  * eval() ve new Function() KULLANMA.
  * Boş catch {} bloğu bırakma; hatalarda kullanıcıya anlaşılır mesaj göster.
  * Döngü içinde dizi .find()/.filter() yerine Map/Set kullan.
  * İç içe 3+ seviye if/for derinliği oluşturma; küçük ve anlaşılır yardımcı fonksiyonlara böl.
  * Sayısal .sort() çağrılarında mutlaka (a, b) => a - b kullan.
  * Mümkünse ayarları/verileri try/catch korumalı localStorage ile sakla ve sıfırlama/dışa aktarma (CSV/JSON/PNG vb.) gibi kullanışlı kontroller ekle.${
    isModification ? '\n- Mevcut çalışan kodu koruyarak yalnızca istenen iyileştirme/eklemeyi uygula.' : ''
  }`;
  }

  if (language === 'SQL') {
    return `${base}

SQL Standartları:
- CREATE TABLE tanımlarında PRIMARY KEY, FOREIGN KEY, NOT NULL, CHECK ve indeksler kullan.
- GROUP BY kurallarına tam uy, parametreli sorgu örnekleri ($1, $2) göster ve gerçekçi örnek veri INSERT satırları ekle.${
    isModification ? '\n- Mevcut şemayı koruyarak yalnızca istenen değişikliği uygula.' : ''
  }`;
  }

  return `${base}

${language} Standartları:
- Gerçekçi, temiz, tip güvenli (TypeScript için strict uyumlu, any kullanmadan) ve sınır durumlara korumalı modüler kod yaz.
- Dosyanın sonunda örnek girdilerle çalışan kısa bir demo bloğu (JS/TS: console.log, Python: print) bulundur ki izole sandbox çalıştırmasında gerçek sonuç hemen görünsün.
- Güvenlik ve temiz kod: eval/exec/os.system/pickle/yaml.load/md5/sha1/verify=False kullanma; boş catch/except bırakma; iç içe derinlik yerine yardımcı fonksiyonlar kullan.${
    isModification ? '\n- Mevcut kodu koruyarak yalnızca istenen değişikliği uygula.' : ''
  }`;
}

function buildRepairSystemPrompt(language: BuildResult['language']): string {
  return `Sen Kıdemli Hata Düzeltme ve Kod Güvenliği (Self-Heal Repair) ajansın.
Verilen ${language} kodundaki A1–A7 statik analiz, sözdizimi, tip, güvenlik veya sandbox çalıştırma sorunlarının TAMAMINI düzeltirken kullanıcının istediği tüm özellikleri ve görsel kaliteyi eksiksiz koru.

Kurallar:
- YALNIZCA düzeltilmiş ham ${language} kodunu döndür; markdown kod çiti (\`\`\`) veya açıklama yazma.
- innerHTML/outerHTML/eval/new Function/boş catch/deep-nesting/nested-array-lookup-perf gibi bulguları kökünden temizle.
- Tüm çalışan özellikler, arayüz bileşenleri ve etkileşimler bozulmadan kalmalıdır.`;
}

function summarizeReportIssues(report: FullAnalysisReport): string {
  const lines: string[] = [];
  if (report.metrics.hasSyntaxError) {
    lines.push('- Sözdizimi hatası (hasSyntaxError: true)');
  }
  if (report.metrics.hasTypeError) {
    lines.push('- TypeScript tip hatası (hasTypeError: true)');
  }
  for (const f of report.findings.slice(0, 12)) {
    lines.push(`- [${f.severity}] satır ${f.line}: ${f.title} (${f.rootCause || f.evidence})`);
  }
  const failedTests = report.execution.results
    .filter((t) => t.fixedStatus === 'failed' || t.fixedStatus === 'timeout')
    .slice(0, 5);
  for (const t of failedTests) {
    lines.push(`- Test başarısız (${t.name}): ${t.fixedOutput}`);
  }
  if (report.auditorReview && !report.auditorReview.approved) {
    lines.push(`- Denetçi (A6) notu: ${report.auditorReview.verdictSummary}`);
  }
  return lines.join('\n');
}

function needsAutoRepair(report: FullAnalysisReport): boolean {
  if (report.metrics.hasSyntaxError || report.metrics.hasTypeError) return true;
  if (report.findings.some((f) => f.severity === 'critical' || f.severity === 'high' || f.severity === 'medium')) {
    return true;
  }
  if (report.execution.totalTests > 0 && report.execution.fixedPassed < report.execution.totalTests) {
    return true;
  }
  return false;
}

async function emitChunkedLocalCode(
  code: string,
  emit: (ev: BuildStreamEvent) => void,
  shouldAbort: () => boolean
): Promise<void> {
  const targetChunks = Math.min(24, Math.max(8, Math.ceil(code.length / 420)));
  const approxSize = Math.max(120, Math.ceil(code.length / targetChunks));
  let cursor = 0;
  while (cursor < code.length && !shouldAbort()) {
    let nextEnd = Math.min(code.length, cursor + approxSize);
    if (nextEnd < code.length) {
      const nlIdx = code.indexOf('\n', nextEnd);
      if (nlIdx !== -1 && nlIdx - nextEnd < 180) {
        nextEnd = nlIdx + 1;
      }
    }
    const chunk = code.slice(cursor, nextEnd);
    cursor = nextEnd;
    const progress = Math.min(100, Math.round((cursor / Math.max(1, code.length)) * 100));
    emit({
      type: 'code_chunk',
      chunk,
      totalChars: cursor,
      progress,
    });
    await new Promise<void>((resolve) => setTimeout(resolve, 14));
  }
}

export async function runUniversalStreamingBuild(params: {
  request: BuildRequest;
  emit: (ev: BuildStreamEvent) => void;
  shouldAbort: () => boolean;
}): Promise<BuildResult> {
  const { request, emit, shouldAbort } = params;
  const start = Date.now();
  const buildId = `bld-${crypto.randomUUID().slice(0, 8)}`;
  const createdAt = new Date().toISOString();
  const requestedMode = request.engineMode;
  const geminiReady = isGeminiConfigured();
  const modelName = getGeminiModelName();
  const useLocal = requestedMode === 'local' || !geminiReady;

  let fallbackNotice: string | null =
    requestedMode === 'hybrid' && !geminiReady
      ? 'GEMINI_API_KEY tanımlı olmadığı için Hibrit çoklu ajan yerine gelişmiş Yerel İnşa Motoru çalıştırıldı.'
      : null;

  emit({
    type: 'build_started',
    buildId,
    engineUsed: useLocal ? 'local' : 'hybrid',
    modelName: useLocal ? 'Yerel Çoklu Ajan Motoru' : modelName,
    createdAt,
  });

  emit({
    type: 'build_stage',
    stage: 'intent',
    label: 'İstek çözümleniyor',
    detail: useLocal
      ? 'Yerel Baş Mimar Ajanı (API’siz) isteğinizi ve alan yapısını çözümlüyor.'
      : `Genel amaçlı Mimar Ajanı (${modelName}) problemi parçalara ayırıyor.`,
  });

  let code = '';
  let language: BuildResult['language'] = 'HTML';
  let filename = 'uygulama.html';
  let plan: BuildPlan;
  let usageHint = '';
  let limitations: string[] = [];
  let engineUsed: 'local' | 'hybrid' = 'local';

  if (!useLocal) {
    try {
      const architectInput = [
        `Kullanıcı isteği: ${request.prompt.trim()}`,
        `Hedef dil tercihi: ${request.targetLanguage}`,
      ];
      if (request.existingCode) {
        architectInput.push(
          '',
          `Mevcut kod (${request.existingLanguage || 'auto'}) — uzunluk: ${request.existingCode.length} karakter:`,
          request.existingCode.slice(0, 18_000)
        );
      }

      emit({
        type: 'agent_thought',
        agentLabel: 'Baş Mimar Ajanı',
        phase: 'architect',
        text: 'İstek analiz ediliyor; veri modeli, etkileşim katmanı, güvenlik ve sınır durumlar planlanıyor...',
      });

      const archRes = await callGeminiStructured({
        systemInstruction: buildArchitectSystemPrompt(),
        input: architectInput.join('\n'),
        responseJsonSchema: ARCHITECT_JSON_SCHEMA,
        zodSchema: ArchitectPlanOutputSchema,
        store: request.storeData,
        thinkingLevel: request.existingCode ? 'medium' : 'high',
        timeoutMs: 55_000,
      });

      const arch = archRes.data;
      language = arch.language;
      filename = arch.filename;
      usageHint = arch.usageHint;
      engineUsed = 'hybrid';
      plan = {
        archetype: 'general-ai-agent',
        title: arch.title,
        detectedLanguage: language,
        isModification: Boolean(request.existingCode),
        extractedFeatures: arch.features,
        extractedEntities: [],
        extractedNumbers: [],
        steps: arch.steps,
        summary: arch.summary,
        architecture: arch.architecture,
        edgeCases: arch.edgeCases,
        verificationChecklist: arch.verificationChecklist,
      };
      limitations = [
        `Genel amaçlı çoklu ajan modu (${archRes.model}): mimari tasarım, canlı kodlama ve otomatik onarım gerçek yapay zeka ile yürütüldü.`,
      ];

      emit({
        type: 'build_stage',
        stage: 'design',
        label: 'Mimari plan hazır',
        detail: `${filename} (${language}) için ${arch.features.length} özellikli tasarım oluşturuldu.`,
      });
      emit({
        type: 'agent_thought',
        agentLabel: 'Baş Mimar Ajanı',
        phase: 'architect',
        text: `${arch.architecture}${arch.edgeCases.length > 0 ? ` Sınır durumlar: ${arch.edgeCases.slice(0, 3).join('; ')}.` : ''}`,
      });
      emit({
        type: 'plan_ready',
        plan,
        language,
        filename,
        previewable: language === 'HTML',
      });

      emit({
        type: 'build_stage',
        stage: 'coding',
        label: 'Kod canlı üretiliyor',
        detail: `Kıdemli Mühendis Ajanı (${modelName}) kodu gerçek zamanlı yazıyor.`,
      });

      const coderInput = [
        `Kullanıcı isteği: ${request.prompt.trim()}`,
        `Dil: ${language}`,
        `Dosya: ${filename}`,
        `Mimari özet: ${arch.architecture}`,
        `Özellikler:\n- ${arch.features.join('\n- ')}`,
        arch.edgeCases.length > 0 ? `Sınır durumlar ve güvenlik:\n- ${arch.edgeCases.join('\n- ')}` : '',
        arch.verificationChecklist.length > 0
          ? `Doğrulama ölçütleri:\n- ${arch.verificationChecklist.join('\n- ')}`
          : '',
      ]
        .filter(Boolean)
        .join('\n\n');

      const coderFinalInput = request.existingCode
        ? `${coderInput}\n\nMevcut kod (korunarak güncellenecek):\n${request.existingCode}`
        : coderInput;

      const fenceCleaner = new StreamingFenceCleaner();
      let streamedChars = 0;

      const streamRes = await streamGeminiText({
        systemInstruction: buildCoderSystemPrompt(language, Boolean(request.existingCode)),
        input: coderFinalInput,
        thinkingLevel: 'high',
        store: request.storeData,
        timeoutMs: 110_000,
        shouldAbort,
        onThoughtDelta: (thoughtDelta) => {
          emit({
            type: 'agent_thought',
            agentLabel: 'Mühendis Ajanı',
            phase: 'coder',
            text: thoughtDelta,
          });
        },
        onTextDelta: (textDelta) => {
          const cleaned = fenceCleaner.push(textDelta);
          if (!cleaned) return;
          streamedChars += cleaned.length;
          // Akış sırasında gerçekçi ve yumuşak ilerleme göstergesi (asimptotik %94 tavanı)
          const estProgress = Math.min(94, Math.round(100 * (1 - Math.exp(-streamedChars / 7500))));
          emit({
            type: 'code_chunk',
            chunk: cleaned,
            totalChars: streamedChars,
            progress: estProgress,
          });
        },
      });

      const trailing = fenceCleaner.flush();
      if (trailing) {
        streamedChars += trailing.length;
        emit({
          type: 'code_chunk',
          chunk: trailing,
          totalChars: streamedChars,
          progress: 98,
        });
      }

      code = stripCodeFences(streamRes.text);
      if (!code.trim()) {
        throw new Error('Mühendis ajanı boş kod döndürdü.');
      }
    } catch (aiErr) {
      // Kullanıcı bağlantıyı kestiyse tekrar yerel üretim yapma
      if (shouldAbort()) {
        throw aiErr;
      }
      const built = buildCodeLocally({
        prompt: request.prompt,
        targetLanguage: request.targetLanguage,
        existingCode: request.existingCode,
        existingLanguage: request.existingLanguage,
      });
      code = built.code;
      language = built.language;
      filename = built.filename;
      plan = built.plan;
      usageHint = built.usageHint;
      limitations = built.limitations;
      engineUsed = 'local';
      fallbackNotice = `Genel zeka çağrısı tamamlanamadığı için (${aiErr instanceof Error ? aiErr.message : 'hata'}) Yerel İnşa Motoruna geçildi.`;

      emit({
        type: 'build_stage',
        stage: 'design',
        label: 'Yerel yedek plan hazır',
        detail: `${filename} (${language}) yerel çoklu ajan motoruyla oluşturuldu.`,
      });
      emit({
        type: 'agent_thought',
        agentLabel: 'Baş Mimar Ajanı (Yerel)',
        phase: 'architect',
        text: `${plan.architecture || plan.summary}${plan.edgeCases && plan.edgeCases.length > 0 ? ` Sınır durumlar: ${plan.edgeCases.slice(0, 2).join('; ')}.` : ''}`,
      });
      emit({
        type: 'plan_ready',
        plan,
        language,
        filename,
        previewable: language === 'HTML',
      });
      emit({
        type: 'build_stage',
        stage: 'coding',
        label: 'Kod canlı aktarılıyor',
        detail: `${code.split('\n').length} satır kod aktarılıyor.`,
      });
      emit({
        type: 'agent_thought',
        agentLabel: 'Mühendis Ajanı (Yerel)',
        phase: 'coder',
        text: `${filename} için ${code.split('\n').length} satırlık çevrimdışı güvenli kod (${language}, ${plan.archetype}) hazırlandı; canlı akış başlatılıyor.`,
      });
      await emitChunkedLocalCode(code, emit, shouldAbort);
    }
  } else {
    emit({
      type: 'agent_thought',
      agentLabel: 'Baş Mimar Ajanı (Yerel)',
      phase: 'architect',
      text: 'Harici API çağrısı yapmadan dil, arketip, alan modeli, sayısal kurallar ve güvenlik kısıtları analiz ediliyor...',
    });

    const built = buildCodeLocally({
      prompt: request.prompt,
      targetLanguage: request.targetLanguage,
      existingCode: request.existingCode,
      existingLanguage: request.existingLanguage,
    });
    code = built.code;
    language = built.language;
    filename = built.filename;
    plan = built.plan;
    usageHint = built.usageHint;
    limitations = built.limitations;
    engineUsed = 'local';

    const entityNote =
      plan.extractedEntities.length > 0 ? ` Alanlar: ${plan.extractedEntities.join(', ')}.` : '';
    const numberNote =
      plan.extractedNumbers.length > 0 ? ` Kurallar: ${plan.extractedNumbers.join(' · ')}.` : '';
    const edgeNote =
      plan.edgeCases && plan.edgeCases.length > 0
        ? ` Sınır durumlar: ${plan.edgeCases.slice(0, 2).join('; ')}.`
        : '';

    emit({
      type: 'build_stage',
      stage: 'design',
      label: 'Mimari plan hazır',
      detail: `${filename} (${language} / ${plan.archetype}) için çoklu ajan planı oluşturuldu.`,
    });
    emit({
      type: 'agent_thought',
      agentLabel: 'Baş Mimar Ajanı (Yerel)',
      phase: 'architect',
      text: `${plan.architecture || plan.summary}${entityNote}${numberNote}${edgeNote}`,
    });
    emit({
      type: 'plan_ready',
      plan,
      language,
      filename,
      previewable: language === 'HTML',
    });
    emit({
      type: 'build_stage',
      stage: 'coding',
      label: 'Kod canlı yazılıyor',
      detail: `Yerel Mühendis Ajanı ${code.split('\n').length} satır kodu anlık olarak aktarıyor.`,
    });
    emit({
      type: 'agent_thought',
      agentLabel: 'Mühendis Ajanı (Yerel)',
      phase: 'coder',
      text: `${filename} (${language}) için XSS/eval korumalı, çevrimdışı çalışan ${code.split('\n').length} satır üretildi. Canlı önizleme için parça parça aktarılıyor...`,
    });
    await emitChunkedLocalCode(code, emit, shouldAbort);
  }

  emit({
    type: 'code_ready',
    code,
    language,
    filename,
    previewable: language === 'HTML',
  });

  let verificationReport: FullAnalysisReport | null = null;
  if (request.verifyWithPipeline && !shouldAbort()) {
    emit({
      type: 'build_stage',
      stage: 'verify',
      label: 'A1–A7 ajanları kodu doğruluyor',
      detail: 'Canlı önizleme açıldı; statik analiz, güvenlik, sandbox ve bağımsız denetim çalışıyor.',
    });

    verificationReport = await runLevel2Pipeline({
      code,
      languageHint: language,
      focus: 'all',
      engineMode: engineUsed === 'hybrid' ? 'hybrid' : 'local',
      storeData: engineUsed === 'hybrid' ? request.storeData : false,
      onEvent: (ev) => {
        if (ev.type === 'agent_status') {
          emit({
            type: 'agent_status',
            agentId: ev.agentId,
            attempt: ev.attempt,
            status: ev.status,
            summary: ev.summary,
            durationMs: ev.durationMs,
          });
        }
      },
    });

    // Hibrit modda gerçek hata/bulgu kaldıysa 1 otomatik Gemini Self-Heal onarım turu çalıştır
    if (
      engineUsed === 'hybrid' &&
      geminiReady &&
      !shouldAbort() &&
      needsAutoRepair(verificationReport)
    ) {
      const issuesText = summarizeReportIssues(verificationReport);
      emit({
        type: 'agent_thought',
        agentLabel: 'Onarım Ajanı (Self-Heal)',
        phase: 'repair',
        text: `Doğrulamada düzeltilebilir sorunlar bulundu; otomatik onarım turu başlatılıyor:\n${issuesText}`,
      });

      try {
        const repairRes = await streamGeminiText({
          systemInstruction: buildRepairSystemPrompt(language),
          input: [
            `Kullanıcı isteği: ${request.prompt.trim()}`,
            `Tespit edilen sorunlar:\n${issuesText}`,
            `Düzeltilecek mevcut kod:\n${code}`,
          ].join('\n\n'),
          thinkingLevel: 'medium',
          store: request.storeData,
          timeoutMs: 90_000,
          shouldAbort,
          onTextDelta: () => {
            // Onarım kodu bütünlüğü doğrulanınca code_repaired ile tek seferde önizlemeye basılır
          },
        });

        const repairedCode = stripCodeFences(repairRes.text);
        if (repairedCode.trim() && repairedCode !== code && !shouldAbort()) {
          const secondReport = await runLevel2Pipeline({
            code: repairedCode,
            languageHint: language,
            focus: 'all',
            engineMode: 'local',
            storeData: false,
            onEvent: (ev) => {
              if (ev.type === 'agent_status') {
                emit({
                  type: 'agent_status',
                  agentId: ev.agentId,
                  attempt: ev.attempt + 1,
                  status: ev.status,
                  summary: ev.summary,
                  durationMs: ev.durationMs,
                });
              }
            },
          });

          const improved =
            (!secondReport.metrics.hasSyntaxError && verificationReport.metrics.hasSyntaxError) ||
            (!secondReport.metrics.hasTypeError && verificationReport.metrics.hasTypeError) ||
            (!secondReport.metrics.hasSyntaxError &&
              !secondReport.metrics.hasTypeError &&
              secondReport.findings.length < verificationReport.findings.length) ||
            secondReport.execution.fixedPassed > verificationReport.execution.fixedPassed;

          if (improved) {
            code = repairedCode;
            verificationReport = secondReport;
            plan.steps = [
              ...plan.steps,
              `[Otomatik Onarım] AI onarım geçişi sorunları giderdi ve doğrulamayı yükseltti (${secondReport.findings.length} bulgu).`,
            ];
            emit({
              type: 'code_repaired',
              code,
              language,
              filename,
              reason: `A1–A7 geri bildirimiyle otomatik onarım uygulandı (${secondReport.findings.length} bulgu kaldı).`,
              previewable: language === 'HTML',
            });
          }
        }
      } catch (repairErr) {
        emit({
          type: 'agent_thought',
          agentLabel: 'Onarım Ajanı (Self-Heal)',
          phase: 'repair',
          text: `Otomatik onarım atlandı: ${repairErr instanceof Error ? repairErr.message : 'hata'}`,
        });
      }
    }

    if (
      verificationReport.fixedCode &&
      verificationReport.fixedCode !== code &&
      verificationReport.auditorReview?.approved &&
      !verificationReport.metrics.hasSyntaxError
    ) {
      code = verificationReport.fixedCode;
      plan.steps = [
        ...plan.steps,
        `[Orkestratör A3/A6] ${verificationReport.patchChanges.length} iyileştirme otomatik uygulanıp doğrulandı.`,
      ];
      emit({
        type: 'agent_thought',
        agentLabel: 'Yerel Onarım Ajanı (A3/A6)',
        phase: 'repair',
        text: `A3/A6 doğrulama hattı ${verificationReport.patchChanges.length} güvenli düzeltme uyguladı ve yeni sürümü önizlemeye gönderdi.`,
      });
      emit({
        type: 'code_repaired',
        code,
        language,
        filename,
        reason: `A3/A6 hattı ${verificationReport.patchChanges.length} güvenli düzeltme uyguladı.`,
        previewable: language === 'HTML',
      });
    } else {
      plan.steps = [
        ...plan.steps,
        `[Orkestratör A1–A7] ${verificationReport.verdict} (${verificationReport.findings.length} bulgu, güven: ${verificationReport.finalConfidence}).`,
      ];
    }
  }

  return {
    buildId,
    createdAt,
    durationMs: Date.now() - start,
    engineUsed,
    fallbackNotice,
    filename,
    language,
    code,
    previewable: language === 'HTML',
    plan,
    usageHint,
    limitations: fallbackNotice ? [...limitations, fallbackNotice] : limitations,
    verificationReport,
  };
}
