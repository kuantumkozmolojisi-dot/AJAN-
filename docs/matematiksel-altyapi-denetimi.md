# AJAN Matematiksel Altyapı Denetimi

**Denetim tarihi:** 24 Aralık 2026  
**Hedef dal:** `feature/ajan-modern-ui-20261224`  
**Kapsam:** Sparse MoE, FlashAttention, Muon/Adafactor, WSD öğrenme oranı, Ring All-Reduce/ZeRO, GPU küme belleği ve GRPO.

Bu belge formül ve kod incelemesini, yeni regresyon testlerini ve sınırları birbirinden ayırır. Aşağıdaki bayt hesapları matematiksel modelden türetilmiştir; yerel benchmark çıktısı veya gerçek GPU ölçümü olarak sunulmaz.

## 1. Sparse MoE parametre sayısı

İncelenen `moe-205m-45x` konfigürasyonu:

| Değişken | Değer |
|---|---:|
| Model boyutu (D) | 384 |
| Katman sayısı (L) | 12 |
| Query head / KV head | 8 / 2 |
| Head boyutu | 48 |
| Uzman sayısı (E) | 38 |
| Token başına seçilen uzman (K) | 2 |
| Shared ve expert FFN boyutu | 384 |
| Örnek hesaplama vocab boyutu (V) | 118 |

Bir katmandaki parametre hesabı:

- Dikkat: (2D^2 + 2D(D_{KV})), `D_KV = 2 × 48 = 96` → **368.640**
- RMS norm + router: (2D + DE) → **15.360**
- Shared SwiGLU: (3D F) → **442.368**
- Tek uzman: (3D F) → **442.368**
- 38 uzmanın tamamı: `38 × 442.368` → **16.809.984**

Katman başına toplam: **17.636.352**  
12 katman: **211.636.224**  
Embedding, LM head ve final norm: (2VD + D + V) → **91.126**

**Toplam: 211.727.350 parametre.** Başlatma sonrasında bu formül, gerçekten ayrılan tüm Float32 ağırlık dizilerinin eleman sayısıyla ayrıca karşılaştırılır; uyuşmazlıkta model başlatması hata verir.

Token başına aktif parametre hesabı tüm 38 uzmanı değil, Top-2 uzmanı sayar:

```text
12 × (368.640 + 15.360 + 442.368 + 2 × 442.368) + 91.126
=20.624.374
```

- Aktif / toplam oranı: **%9,74**
- 4.522.360 parametreli karşılaştırma tabanına oran: **46,82×**
- Float32 ağırlıkların teorik boyutu: `211.727.350 × 4` = **846.909.400 bayt ≈ 807,68 MiB**

Bu değer yalnızca ağırlık belleğidir. Çalışma tamponları, aktivasyonlar, süreç ve eğitim geçici tensörleri ayrıca bellek ister. Dolayısıyla 211,7M modelin düşük bellekli her CPU sunucusunda rahatça eğitilebildiği sonucu çıkarılamaz.

**Bağlam sınırı:** Konfigürasyondaki 11.520, 256'nın 45 katıdır. Ancak 11.520 testi tam MoE modelini uçtan uca eğitmez; ayrı FlashAttention çekirdeğinde 256-token kayan pencereyle yapılır. Tam 12 katmanlı MoE modelinin 11.520 tokenlık eğitim belleği ve süresi henüz doğrulanmış değildir.

## 2. FlashAttention: eşdeğer bellek hesabı

Çekirdek online-softmax bloklarıyla çalışır. Her query satırı için bloklar geldikçe maksimum (m), normalizasyon toplamı (l) ve çıktı (O) güncellenir; tam `T × T` dikkat olasılık matrisi tutulmaz.

Forward geçici bellek modeli:

```text
M_flash = 8 × (T×D + H×T + 2×Br×Bc + 2×Br) bayt
```

Burada (T=11.520), (D=384), (H=8), (B_r=32), (B_c=64).

- Çıktı: `T × D × 8`
- LogSumExp: `H × T × 8`
- İki tile tamponu: `2 × 32 × 64 × 8`

Toplam: **36.160.000 bayt ≈ 34,48 MiB**.

Karşılaştırma tarafı aynı çıktı tensörünü ve tek bir yoğun Float64 skor/olasılık matrisini sayar:

```text
M_dense = 8×T×D + 8×H×T²
```

Toplam: **8.528.855.040 bayt ≈ 7,94 GiB**. Q/K/V girdileri her iki tarafta da ortak girdi olduğu için bu karşılaştırmaya dahil değildir.

Bu tanımla teorik çalışma alanı farkı yaklaşık **%99,576** olur. Bu, formül tabanlı bellek hesabıdır; sistem RSS ölçümü değildir.

**Karmaşıklık ayrımı önemlidir:**
- Tam nedensel dikkat: bellek `O(TD + HT + BrBc)`, hesaplama `O(T² × H × d)`.
- 256-token kayan pencere: bellek yine doğrusal, hesaplama yaklaşık `O(T × 256 × H × d)`.

Uzun dizi stres testi açıkça `windowSize: 256` kullanır. Ayrı küçük dizi referans testi tam nedensel forward ve backward sonuçlarını yoğun referansla karşılaştırır. Bu, CPU üzerinde çalışan Float64 TypeScript referans çekirdeğidir; NVIDIA CUDA fused FlashAttention kernel'i değildir. Kodda ileri ve geri yayılım farkları için (10^{-10}) eşiğiyle regresyon testleri vardır; bu ortamda test komutu çalıştırılamadığı için bu eşiklerin CI tarafından geçtiği iddia edilmemektedir.

Girdi şekilleri, pozitif boyutlar, GQA head bölünebilirliği, ölçek ve tile/window parametreleri artık çalıştırma öncesinde doğrulanır.

## 3. Adafactor, Muon ve WSD

### Adafactor

Bir `m × n` matrisin tam ikinci momenti `O(mn)` yerine satır ve sütun istatistikleriyle yaklaşık `O(m+n)` durum belleği kullanılır. Kodun factored state'i `rowV[m]` ve `colV[n]` dizileridir. Ağırlık, gradyan ve state boyutları artık güncellemeden önce eşleştirilir.

### Muon / Newton-Schulz

Normalize gradyan üzerinde polinom iterasyonu uygulanır:

```text
X_{k+1}=aX_k+b(X_kX_k^T)X_k+c(X_kX_k^T)^2X_k
```

Kullanılan katsayılar `a=3,4445`, `b=-4,7750`, `c=2,0315`'tir. Kod ayrıca iki klasik Newton-Schulz düzeltmesi uygular ve ortogonallik/projeksiyon hatasını raporlar.

Sıfır gradyanlı, seçilmemiş uzmanlarda ortogonalizasyon matematiksel olarak tanımsızdır. Bu durumda artık sıfır matris normalize edilmeye çalışılmaz; yalnızca weight decay uygulanır. Sıfır/bozuk matrisler ve yanlış şekiller açık hatayla reddedilir.

### WSD öğrenme oranı

Önceki çizelge kısa eğitimlerde decay'i atlayabiliyor ve son adımda minimum öğrenme oranına ulaşmıyordu. Yeni çizelge:
- 1 adımda tepe oranını korur.
- 2 adımda ikinci adımı minimum orana indirir.
- 3+ adımda warmup, stable ve cosine decay bölümlerini ayırır.
- Son indeks `T-1`'de tam olarak `peakLR × minLrFactor` döndürür.

Örneğin tepe LR (0,01), minimum faktör (0,05) ise 4 adımlı çizelgenin son değeri **0,0005**; 12 adımlı çizelgenin son değeri de **0,0005** olur.

## 4. Ring All-Reduce ve ZeRO bellek hesabı

Ring Reduce-Scatter + All-Gather toplam gönderilen baytı:

```text
B_{ring}=2`W-1`P
```

Burada (W) worker sayısı, (P) her worker'ın Float64 gradyan vektörünün bayt boyutudur.

Karşılaştırma artık açıkça tanımlı bir **all-to-all full-vector** tabanıdır: her worker tam vektörünü diğer `W-1` worker'a gönderir.

```text
B_{all-to-all}=W`W-1`P
```

Bu tanımla Ring'in toplam gönderim tasarrufu (1-2/W)'dir:
- 2 worker: **%0** (iki yöntem aynı toplam gönderim hacminde)
- 4 worker: **%50**
- 8 worker: **%75**

Bu, ağ topolojisi/latency benchmark'ı değildir; yalnızca algoritmaların toplam gönderilen bayt hesabıdır. İki worker testinde iki yöntemin aynı bayt sayısına sahip olması regresyon testiyle sabitlenmiştir.

**ZeRO kapsamı sınırı:** Worker'lar optimizer'ın (m,v) durumlarını 1/W parçaya böler; fakat yerel hesaplama sırasında her worker iki tam boyutlu Float64 gradyan tamponu (yapısal gradyanlar + düz Ring tamponu) tutar. UI bu çalışma belleğini ayrıca gösterir. Bu nedenle raporlanan optimizer-state tasarrufu, toplam tepe RAM tasarrufu olarak yorumlanmamalıdır; uygulama tam gradient-sharding bellek profiline sahip bir ZeRO-2 motoru değildir.

### GPU küme belleği

7B parametre, TP=4, PP=2, DP=8, aktivasyon rezervi 6,5 GB örneği. Model-parallel dilim boyutu `TP × PP = 8`. FP16/BF16 ağırlık ve gradyan 2 bayt; FP32 master ağırlık + Adam (m,v) toplam 12 bayt/parametre varsayılmıştır.

| ZeRO | Ağırlık / GPU | Gradyan / GPU | Optimizer + master / GPU | Aktivasyon rezervi | Toplam / GPU |
|---|---:|---:|---:|---:|---:|
| Stage 1 | 1,750 GB | 1,750 GB | 1,313 GB | 6,500 GB | **11,313 GB** |
| Stage 2 | 1,750 GB | 0,219 GB | 1,313 GB | 6,500 GB | **9,781 GB** |
| Stage 3 | 0,219 GB | 0,219 GB | 1,313 GB | 6,500 GB | **8,250 GB** |

Aktivasyon rezervi sabit bir planlama girdisidir; gerçek model, batch, sequence length ve checkpointing'e göre ayrıca ölçülmelidir. Stage 1/2/3 için ağırlık, gradyan ve optimizer dilimleme formülleri ayrıştırıldı. TP×PP mevcut GPU sayısını aşarsa plan reddedilir; bölünmeyen topolojide kullanılmayan GPU sayısı gösterilir. Roofline hesabı artık istenen GPU sayısı yerine gerçekten kullanılan GPU sayısını temel alır. FSDP2 reduce dtype FP32 olduğundan ring iletişim hesabında gradyan başına 4 bayt kullanılır.

H100 süre tahmini `6ND` FLOP, 989 TFLOP/s tepe ve varsayımsal MFU/pipeline bubble katsayılarına dayanır. Bu dense-model hesabında MoE aktif-parametre FLOP'u ayrıca kullanılmaz; gerçek benchmark değildir. Ring gecikme hesabı DP grubunu kapsar; TP/PP kolektif iletişimi, ağ tıkanıklığı ve eşzamanlı trafik modellenmez. Üretilen PyTorch FSDP2 dosyası bir **başlangıç iskeletidir**; model, optimizer, veri yükleyici ve gerçek `fully_shard` sarmalama adımları tamamlanmış bir eğitim uygulaması değildir.

MoE Chinchilla önerisi `20×` token/aktif-parametre sezgisel kuralını kullanır. Bu, yoğun modeller için yayımlanan ölçekleme kuralının MoE aktif-parametrelerine uyarlanmış bir tahminidir; bu kod tabanında ampirik olarak optimize edilmiş MoE ölçekleme yasası değildir.

## 5. GRPO oran ve KL doğruluğu

Örnekleme dağılımı ile PPO'nun kullandığı eski politika olasılığı aynı olmalıdır. Önceki sürümde sıcaklık ve token maskesi nedeniyle saklanan (p_{old}), eğitim sırasında kullanılan (p_{cur}) ile aynı dağılımdan gelmiyordu.

Düzeltme:
- Adaylar sıcaklık 1 olan, PAD/BOS ve ilk iki adımda EOS maskeli politika dağılımından örneklenir.
- Aynı maskeli dağılımın seçilen token olasılığı (p_{old}) olarak saklanır.
- Güncelleme başlangıcında `p_cur / p_old ≈ 1` olması `maxInitialRatioError` ile ölçülür.
- PPO oranı `r = p_cur / p_old); güncelleme öncesinde `r ≈ 1` olmalıdır.
- Kırpılmış amaç: `L_policy = -min(r×A, clip(r, 1−ε, 1+ε)×A)`.
- KL cezası tam kategorik ileri KL kullanır: `KL(π || π_ref) = Σ_v π_v log(π_v / π_ref,v)`.
- Logit türevi `π_v × (log(π_v / π_ref,v) − KL)` biçimindedir.
- KL ölçümü optimizer adımından sonra yeniden hesaplanır; ödül metriğine keyfi bir olasılık çarpanı uygulanmaz.
- Gerçek kırpılmış GRPO objective loss hem adım öncesi hem sonrası hesaplanır. Bu değerler ayrı `gpt_grpo_history` tablosuna yazılır; GRPO metriği sahte dil-modeli perplexity değerine dönüştürülmez.

Referans politika bu uygulamada her GRPO çağrısının başlangıcında kopyalanır; kalıcı, eğitim boyunca sabit bir ayrı referans model değildir. Ödülün doğrulanabilir kısmı da genel semantik doğrulayıcı değil, basit metin/anahtar ifade sezgisidir. Bu sınırlar nedeniyle sonuçlar tam ölçekli RLHF kanıtı olarak yorumlanmamalıdır.

## 6. Eklenen regresyon kontrolleri

`tests/level2.test.ts` içine şu kontroller eklendi veya genişletildi:

- FlashAttention dense/flash çalışma alanı byte formülleri ve geçersiz GQA bölünebilirliği.
- 11.520 dizi uzunluğu, 256 pencere ve tam tensör boyutlarıyla bellek formülü.
- Newton-Schulz sıfır/yanlış şekil reddi ve sıfır gradyanlı Muon davranışı.
- 4 ve 12 adımlı WSD son LR sınır koşulu.
- MoE parametre sayısı, aktif parametre oranı ve Float32 ağırlık belleği.
- Ring iki-worker all-to-all eşdeğer toplam trafik.
- ZeRO-1/2/3 bellek kırılımı, kullanılmayan GPU ve torchrun topoloji tutarlılığı.
- GRPO başlangıç PPO oran hatasının sıfıra yakın olması.

**Çalıştırma durumu:** GitHub dosyalarına ve testlere commit edildi. Bu çalışma ortamında GitHub deposunu yerel klonlamak için ağ/DNS erişimi bulunmadığından `npm test`, `npm run lint` ve `npm run build` çalıştırılamadı. Bu nedenle testlerin geçtiği veya performansın gerçek donanımda ölçüldüğü iddia edilmez. GitHub Actions'ta doğrulama beklenmektedir.
