# Kod Denetim Ajanı — Seviye 2

Birbirinden farklı görevlere sahip **7 aşamalı gerçek bir çoklu ajan kod denetim sistemidir** (`A1 → A2 → A3 → A4 → A5 → A6 → A7`). Her ajan doğrulanmış bir veri sözleşmesiyle (`shared/contracts.ts`) çıktı üretir, bir sonraki ajana devreder ve gerektiğinde düzeltmeyi yeniden işler.

## Ajan Mimarisi (Seviye 2)

1. **A1 — Keşif ve Statik Analiz (`server/astAnalyzer.ts`):**
   - **JavaScript / JSX:** Gerçek Acorn AST ayrıştırma ve düğüm yürüyüşü (gerekirse `esbuild` JSX dönüşümü).
   - **TypeScript / TSX:** Gerçek `tsc --noEmit` tip denetimi + `esbuild` dönüşümü + Acorn AST.
   - **Python:** Gerçek `python3 -I` `ast.parse()` ve AST kuralları.
   - **JSON:** Gerçek `JSON.parse()` doğrulaması.
   - **Diğer diller (SQL, Java, Go, Rust, C/C++, PHP, HTML):** Yerel AST aracı bulunmadığını dürüstçe raporlar.
2. **A2 — Kök Neden Araştırma (`server/orchestrator.ts`):**
   - A1 bulgularını doğrular, yanlış pozitifleri eler, neden-sonuç zincirlerini ve güven düzeylerini üretir.
3. **A3 — Çözüm Geliştirme:**
   - Orijinal amacı koruyan en küçük güvenli kod yamasını ve değişiklik özetini üretir.
4. **A4 — Test Tasarım:**
   - Yeniden üretim, normal, sınır, güvenlik ve regresyon testleri tasarlar.
5. **A5 — Güvenli Çalıştırma (`server/sandbox.ts`):**
   - Kullanıcı kodunu tarayıcıda değil, **izole sunucu alt sürecinde** çalıştırır (`env: {}`, Node.js `--permission`, Python `-I -B`, bellek ve zaman aşımı sınırları).
   - Güvenli ortamı bulunmayan dilleri açıkça **"çalıştırılamadı"** olarak işaretler.
6. **A6 — Bağımsız Denetçi:**
   - A3’ün çözümünü A2 bulguları ve A5 gerçek test sonuçlarıyla karşılaştırır. Yetersiz bulursa somut geri bildirimle **en fazla 2 kez yeniden düzeltme döngüsü** (`A3 → A4 → A5 → A6`) başlatır.
7. **A7 — Sonuç Sentez:**
   - Bulguları, çelişkileri, çözülemeyen sorunları ve nihai güven düzeyini şeffaf biçimde birleştirir.

## Komutlar

```bash
npm install
npm run dev      # Express sunucu + Vite geliştirme ortamı (port 3000)
npm run lint     # TypeScript tür denetimi (tsc --noEmit)
npm test         # Seviye 2 otomatik test paketi
npm run build    # Üretim derlemesi
```

## Ortam Değişkenleri

`.env.example` dosyasını inceleyin:
- `GEMINI_API_KEY`: Yalnızca sunucu tarafında okunur; tarayıcıya aktarılmaz.
- `GEMINI_MODEL`: Opsiyonel model adı (varsayılan: `gemini-helium`).

Veri saklama varsayılan olarak kapalıdır (`store: false`).

## API Uç Noktaları

- `GET /api/health` — Sunucu, model ve sandbox yetenekleri
- `POST /api/analyze` — Tam Seviye 2 JSON analiz raporu
- `POST /api/analyze/stream` — Gerçek zamanlı SSE olay akışı
- `POST /api/execute` — İzole sunucu tarafı çalıştırma
- `POST /api/ask-agent` — Analiz edilen kod hakkında takip soruları
