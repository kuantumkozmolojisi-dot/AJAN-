# Kod Denetim Ajanı — Seviye 2 (API Gerekmez + Opsiyonel Hibrit)

Birbirinden farklı görevlere sahip **7 aşamalı gerçek bir çoklu ajan kod denetim sistemidir** (`A1 → A2 → A3 → A4 → A5 → A6 → A7`). Varsayılan olarak **Yerel Motor (`engineMode: "local"`)** ile **hiçbir harici API anahtarına ihtiyaç duymadan** çalışır; istenirse `GEMINI_API_KEY` tanımlandığında **Hibrit (`engineMode: "hybrid"`)** moda geçirilebilir.

## Ajan Mimarisi (Seviye 2)

1. **A1 — Keşif ve Statik Analiz (`server/astAnalyzer.ts`):**
   - **JavaScript / JSX:** Gerçek Acorn AST ayrıştırma ve 20+ derin kural (`esbuild` JSX dönüşümü destekli).
   - **TypeScript / TSX:** Gerçek `tsc --noEmit` tip denetimi + `esbuild` + Acorn AST.
   - **Python:** Gerçek `python3 -I` `ast.parse()` ve 13 AST kuralı.
   - **SQL:** Yapısal `SELECT / WHERE / GROUP BY / ORDER BY` analizi (`= NULL`, eksik `GROUP BY`, `DELETE`/`UPDATE` `WHERE` eksikliği).
   - **JSON:** Gerçek `JSON.parse()` doğrulaması.
   - **Diğer diller (C/C++, PHP, Java, Go, Rust, HTML):** Hedefli güvenlik kuralları ve dürüst destek kapsamı notu.
2. **A2 — Kök Neden Araştırma (`server/localEngine.ts` / opsiyonel Gemini):**
   - A1 bulgularını kök neden, etki ve güven düzeyiyle zenginleştirir; yanlış pozitifleri (`== null`, `_` önekli değişkenler, odak dışı uyarılar) eler ve neden-sonuç zincirleri kurar.
3. **A3 — Çözüm Geliştirme (`server/localFixer.ts` / opsiyonel Gemini):**
   - JavaScript, TypeScript, Python ve SQL için orijinal amacı koruyan en küçük güvenli yamaları uygular. Yeniden deneme turlarında geri bildirimlere göre konservatif davranır.
4. **A4 — Test Tasarım (`server/localTestDesigner.ts` / opsiyonel Gemini):**
   - Fonksiyon imzalarından JS/TS/Python için gerçekten çalıştırılabilir regresyon, sınır ve güvenlik testleri (gerekli `db`/`document` mock nesneleriyle) sentezler.
5. **A5 — Güvenli Çalıştırma (`server/sandbox.ts`):**
   - Kullanıcı kodunu tarayıcıda değil, **izole sunucu alt sürecinde** çalıştırır (`env: {}`, Node.js `--permission`, Python `-I -B`, bellek ve zaman aşımı sınırları).
   - İzole çalıştırıcısı bulunmayan dilleri açıkça **"çalıştırılamadı"** olarak raporlar.
6. **A6 — Bağımsız Denetçi (`server/localAuditor.ts` / opsiyonel Gemini):**
   - Düzeltilmiş kodu A1 AST/tip/SQL motoruyla **sıfırdan yeniden denetler**, yeni hataları ve başarısız A5 testlerini yakalar. Yetersiz bulursa en fazla **2 yeniden düzeltme döngüsü** başlatır.
7. **A7 — Sonuç Sentez (`server/orchestrator.ts`):**
   - Bulguları, çelişkileri, çözülemeyen sorunları ve nihai güven düzeyini dürüstçe birleştirir.

## Sınırlar (Dürüstlük Notu)

Yerel Motor deterministik ayrıştırıcı, AST, tip kontrolü, kural tabanlı kök neden, otomatik yama ve izole testlerle çalışır; **açık uçlu insan iş mantığı niyetini** (ör. "burada vergi %18 değil %20 olmalıydı") çıkaramaz. Bu tür semantik değerlendirmeler için isteğe bağlı Hibrit mod kullanılabilir.

## Matematiksel Altyapı

Transformer/MoE tarafındaki parametre sayımı, FlashAttention bellek modeli, Muon/Adafactor, WSD öğrenme oranı, Ring All-Reduce, ZeRO-1/2/3 küme belleği ve GRPO formüllerinin denetimi için [Matematiksel Altyapı Denetimi](docs/matematiksel-altyapi-denetimi.md) belgesine bakın.

Önemli sınır: 11.520 token stres testi 256-token kayan pencereli FlashAttention çekirdek testidir; tam MoE modelinin bu bağlamda uçtan uca eğitildiği anlamına gelmez. GPU küme tahminleri analitiktir; yerel eğitim motoru CPU `worker_threads` kullanır.

## Komutlar

```bash
npm install
npm run dev      # Express sunucu + Vite geliştirme ortamı (port 3000)
npm run lint     # TypeScript tür denetimi (tsc --noEmit)
npm test         # Seviye 2 ve matematiksel regresyon testleri
npm run build    # Üretim derlemesi
```

## Ortam Değişkenleri (Opsiyonel)

`.env.example` dosyasını inceleyin:
- `GEMINI_API_KEY`: Opsiyoneldir. Tanımlı olmasa da tüm yerel A1–A7 hattı ve yerel soru-cevap çalışır.
- `GEMINI_MODEL`: Opsiyonel Hibrit model adı (varsayılan: `gemini-helium`).

## API Uç Noktaları

- `GET /api/health` — Sunucu, yerel motor, opsiyonel model ve sandbox yetenekleri
- `POST /api/analyze` — Tam Seviye 2 JSON analiz raporu (`engineMode: "local" | "hybrid"`)
- `POST /api/analyze/stream` — Gerçek zamanlı SSE olay akışı
- `POST /api/execute` — İzole sunucu tarafı çalıştırma
- `POST /api/ask-agent` — Yerel veya Hibrit soru-cevap
