# Ajan Laboratuvarı

Bu depo, yapay zeka kullanmadan **tamamen deterministik kurallar, 1-0 (binary) veri paketleri ve gerçek JavaScript çalışma ortamı** ile birbiriyle konuşan çoklu ajan sistemini incelemeniz ve geliştirmeniz için hazırlanmıştır.

## Sistem Nasıl Çalışır?

İki ana senaryo içerir ve ikisinin de kaynak kodları açıkça bu depoda yer alır:

### 1. Elma Bilgi Zinciri (Kural ve Denetim Modeli)
- **Ajan A (Soran Ajan):** Tanımlanan kurala göre soruyu (`elma nedir?`) üretir ve 8-bit 1-0 (binary) paketine dönüştürür.
- **Ajan B (Bilgi Ajanı — Elma):** İçindeki bilgi tablosunu (`src/engine/presets.ts`) tarar ve eşleşen kayıtları cevap olarak döner. Bilgilerden birini sildiğinizde eksik cevap üretir.
- **Ajan C (Denetçi / Hata Bildirici Ajan):** Sorunun ve cevabın beklenen kurallara (`requiredKeywords`) ve bütünlük kontrolüne (`checksum`) uyup uymadığını kontrol eder. Uyumsuzluk varsa hata raporu üretir.

### 2. Kod Üretici → Terminal Yazıcı → Canlı Çalıştırıcı Zinciri
- **Ajan A (Kod Yazan Ajan):** Seçilen göreve göre (veya sizin yazdığınız koda göre) çalıştırılabilir JavaScript kodu üretir ve paketler.
- **Ajan B (Terminal Yazıcı Ajan):** Kodu teslim alır, sözdizimi ve tehlikeli çağrı kontrolünden geçirir, ardından sanal terminale yazar.
- **Ajan C (Çalıştırıcı Terminal Ajanı):** Terminale ulaşan kodu tarayıcı içinde izole bir fonksiyonda (`src/engine/sandboxRuntime.ts`) **gerçekten çalıştırır**, `console.log` çıktılarını ve süresini yakalar.
- **Ajan D (Doğrulayıcı Ajan):** Çıktının beklenen değerle eşleşip eşleşmediğini kontrol eder ve hata durumunda raporlar.

### 3. 1-0 (Binary) Tersine Mühendislik İnceleyici
Her mesajın her karakteri UTF-8 byte dizisine ve 8-bit `0`/`1` kodlarına çevrilir (`src/engine/binaryCodec.ts`). İnceleyici sekmesinden **herhangi bir biti tek tıkla çevirebilir (bit flip)**, doğrulama toplamının (checksum) nasıl bozulduğunu ve denetçi ajanın bu bozulmayı nasıl yakaladığını görebilirsiniz.

## Dosya Yapısı

```text
src/
├── types.ts                       # Ajan, paket, kural, terminal ve senaryo tipleri
├── engine/
│   ├── binaryCodec.ts             # UTF-8 <-> 1-0 binary <-> Hex dönüşümü ve checksum
│   ├── sandboxRuntime.ts          # Güvenli kod tarayıcısı ve canlı JS çalıştırıcı
│   ├── presets.ts                 # Elma bilgi tablosu ve hazır kod görevleri
│   └── agentEngine.ts             # Tüm ajan zincirlerini adım adım çalıştıran motor
├── components/
│   ├── FlowStage.tsx              # Etkileşimli ajan diyagramı ve adım kontrolü
│   ├── RuleInspector.tsx          # Seçili ajanın kural / bilgi / kod düzenleyicisi
│   ├── BinaryInspector.tsx        # Bit bazlı 1-0 inceleyici ve bit bozma testi
│   ├── TerminalPanel.tsx          # Gerçek çalışan sanal terminal ve komut satırı
│   └── CodeExplorer.tsx           # Kaynak kod rehberi ve dosya haritası
├── App.tsx                        # Ana uygulama kabuğu ve localStorage yönetimi
└── index.css                      # Tailwind v4 tasarım kuralları ve yazı tipleri
.github/workflows/deploy.yml       # GitHub Pages otomatik yayın akışı
```

## Kendi Bilgisayarınızda Çalıştırma

```bash
npm install
npm run dev
```

Derlemek için:

```bash
npm run build
```

## GitHub Pages Üzerinde Yayınlama

1. Bu depoyu GitHub'a gönderin (`main` dalına push).
2. GitHub deponuzda **Settings → Pages** bölümüne girin.
3. **Build and deployment → Source** seçeneğini **GitHub Actions** yapın.
4. `main` dalına yapılan her push sonrasında `.github/workflows/deploy.yml` otomatik çalışır ve siteniz yayınlanır.

`vite.config.ts` içinde `base: './'` ayarı yapıldığı için alt klasör URL'lerinde (`kullanici.github.io/depo-adi/`) ek bir ayar gerekmez.
