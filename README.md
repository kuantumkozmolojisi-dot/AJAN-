# Kod Denetim Ajanı

Bu depo, yapıştırılan veya yüklenen herhangi bir kodu **4 aşamalı gerçek bir ajan hattından** geçirerek sözdizimi, mantık, güvenlik, performans ve çalışma zamanı hatalarını tespit eden, düzeltilmiş kodu üreten ve doğrulayan bir kod inceleme uygulamasıdır.

## Ajan Mimarisi

1. **A1 — Statik Tarama Ajanı (`src/engine/staticAnalyzer.ts`):**
   - Dil algılama (JavaScript, TypeScript, Python, SQL, C/C++, Java, Go, Rust, PHP, JSON, HTML)
   - Parantez/ayraç dengesi ve iç içe geçme derinliği kontrolü
   - Gerçek JavaScript ve JSON ayrıştırma (parser) doğrulaması
   - 14 adet güvenlik, mantık ve kalite kuralı (SQL enjeksiyonu, XSS, `eval`, sabitlenmiş anahtar, off-by-one döngü, `if (x = y)`, boş `catch`, Python mutable default vb.)
2. **A2 — Derin Akıl Yürütme Ajanı (`server.ts` → `/api/analyze`):**
   - Ön statik sinyalleri doğrular, yanlış alarmları eler
   - Semantik mantık hatalarını, sınır durumlarını, yarış koşullarını ve güvenlik açıklarını satır numaralarıyla raporlar
   - Tüm hataları gideren tam ve çalıştırılabilir `fixedCode` çıktısını üretir
   - Ayrıca `/api/ask-agent` üzerinden analiz edilen kodla ilgili takip sorularını yanıtlar
3. **A3 — Canlı Doğrulama Ajanı (`src/engine/sandboxRuntime.ts`):**
   - JavaScript kodlarını izole konsol ile tarayıcı içinde gerçekten çalıştırır
   - Orijinal kodun ürettiği hatayı ve düzeltilmiş kodun çalışmasını yan yana doğrular
4. **A4 — Rapor ve Çözüm Sentezi (`src/App.tsx` + `src/engine/diffEngine.ts`):**
   - Tüm ajanların bulgularını önem sırasına göre birleştirir ve tekrarları eler
   - LCS algoritmasıyla satır bazlı diff (karşılaştırma) tablosu üretir

## Dosya Yapısı

```text
server.ts                          # Express sunucu ve /api/analyze, /api/ask-agent uç noktaları
src/
├── types.ts                       # Ortak veri tipleri
├── engine/
│   ├── staticAnalyzer.ts          # Çok dilli statik tarama ve karmaşıklık motoru
│   ├── sandboxRuntime.ts          # İzole JavaScript terminal çalıştırıcısı
│   ├── diffEngine.ts              # LCS satır bazlı diff hesaplayıcı
│   └── codeSamples.ts             # Gerçekçi hatalı test örnekleri (JS/Node/Python/TS)
├── components/
│   ├── AgentPipelineBar.tsx       # 4 aşamalı canlı ajan durum şeridi
│   ├── CodeEditorPanel.tsx        # Satır numaralı kod editörü ve dosya yükleyici
│   ├── FindingsPanel.tsx          # Filtrelenebilir rapor ve takip soru formu
│   ├── DiffViewer.tsx             # Satır bazlı karşılaştırma görünümü
│   ├── TerminalPanel.tsx          # Orijinal vs düzeltilmiş canlı doğrulama terminali
│   └── ArchitectureExplorer.tsx   # Gerçek kaynak kod görüntüleyici
└── App.tsx                        # Ana uygulama kabuğu
```

## Çalıştırma

```bash
npm install
npm run dev
```

`.env.example` dosyasındaki `GEMINI_API_KEY` ortam değişkeni sunucu tarafında tanımlandığında derin analiz (`/api/analyze`) ve soru-cevap (`/api/ask-agent`) özellikleri tam kapasite çalışır.

## Güvenlik Notları

- API anahtarı yalnızca sunucu tarafında (`server.ts`) okunur; tarayıcıya gönderilmez.
- `/api/analyze` ve `/api/ask-agent` uç noktaları girdi boyutu ve tür doğrulaması yapar.
- Gönderilen kod içindeki yorum ve metinler komut değil, yalnızca analiz verisi olarak işlenir.
