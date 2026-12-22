# Ajan Laboratuvarı

**Canlı uygulama:** https://ajan-laboratuvari.vercel.app

Bu depo, yapay zekâ modeli kullanmadan çalışan; deterministik kurallar, 1-0 (binary) veri paketleri ve tarayıcı içinde JavaScript çalıştırma üzerinden çoklu ajan iletişimini incelemek için hazırlanmış bir eğitim prototipidir.

## Sistem Nasıl Çalışır?

İki ana senaryo ve bir binary inceleme aracı içerir:

### 1. Elma Bilgi Zinciri (Kural ve Denetim Modeli)
- **Ajan A (Soran Ajan):** Tanımlanan soruyu üretir ve 8-bit 1-0 (binary) paketine dönüştürür.
- **Ajan B (Bilgi Ajanı — Elma):** `src/engine/presets.ts` içindeki etkin bilgi kayıtlarını birleştirerek cevap üretir.
- **Ajan C (Denetçi):** Soru ve cevapları yapılandırılmış denetim kuralları ile checksum bütünlüğüne göre kontrol eder.

Bu senaryoda bilgi tabanı önceden tanımlıdır. Ajan kendi kendine araştırma yapmaz veya yeni bilgi öğrenmez.

### 2. Kod → Terminal Zinciri
- **Ajan A (Kod Yazan):** Seçilen görev veya kullanıcı kodunu paketler.
- **Ajan B (Terminal Yazıcı):** Kodu alır, terminale aktarır ve güvenlik desenlerini kontrol eder.
- **Ajan C (Terminal Çalıştırıcı):** JavaScript kodunu tarayıcıda çalıştırır; `console.log` çıktısını, dönüş değerini ve çalışma süresini yakalar.
- **Ajan D (Doğrulayıcı):** Çıktıyı beklenen ifadeler ve denetim kurallarıyla karşılaştırır.

> **Güvenlik notu:** Terminal yürütücüsü eğitim amaçlı bir simülatördür; gerçek bir güvenlik sandbox'ı değildir. Desen tabanlı filtre tüm zararlı JavaScript'i engellemeyi garanti etmez. Güvenilmeyen kodları çalıştırmayın.

### 3. 1-0 (Binary) Tersine Mühendislik İnceleyici
Her mesaj UTF-8 byte dizisine, ardından 8-bit `0`/`1` kodlarına dönüştürülür (`src/engine/binaryCodec.ts`). İnceleyicide bitleri elle değiştirebilir, checksum değişimini ve denetçinin bozulmayı nasıl tespit ettiğini gözlemleyebilirsiniz.

## Dosya Yapısı

```text
src/
├── types.ts                       # Ajan, paket, kural, terminal ve senaryo tipleri
├── engine/
│   ├── binaryCodec.ts             # UTF-8, binary, hex ve checksum işlemleri
│   ├── sandboxRuntime.ts          # Eğitim amaçlı JS çalıştırıcı ve desen filtresi
│   ├── presets.ts                 # Elma bilgi tabanı ve hazır kod görevleri
│   └── agentEngine.ts             # Ajan zincirlerini adım adım çalıştıran motor
├── components/
│   ├── FlowStage.tsx              # Etkileşimli ajan akışı
│   ├── RuleInspector.tsx          # Bilgi, kural ve kod düzenleyicisi
│   ├── BinaryInspector.tsx        # Bit inceleyici ve bit bozma testi
│   ├── TerminalPanel.tsx          # Sanal terminal
│   └── CodeExplorer.tsx           # Kaynak kod rehberi
├── App.tsx                        # Ana uygulama ve localStorage yönetimi
└── index.css                      # Tasarım kuralları
.github/workflows/deploy.yml       # GitHub Actions derleme doğrulaması
```

## Yerel Geliştirme

```bash
npm install
npm run dev
```

Üretim derlemesi:

```bash
npm run build
```

## Yayınlama

Uygulama Vercel üzerinde yayınlanır ve GitHub deposuna bağlıdır. `main` dalına gönderilen yeni commit'ler Vercel tarafından otomatik olarak üretim ortamına dağıtılır.

- **Canlı adres:** https://ajan-laboratuvari.vercel.app
- **Kaynak depo:** https://github.com/kuantumkozmolojisi-dot/AJAN-
- **Üretim dalı:** `main`

GitHub Actions iş akışı derlemeyi doğrular; site dağıtımını Vercel Git entegrasyonu gerçekleştirir.
