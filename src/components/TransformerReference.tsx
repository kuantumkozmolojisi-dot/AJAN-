import { useState } from 'react';
import { BookOpen, ChevronDown, ChevronRight } from 'lucide-react';

interface SectionBlock {
  num: string;
  title: string;
  body: string[];
  formula?: string;
  numeric?: string[];
  note?: string;
}

const SECTIONS: SectionBlock[] = [
  {
    num: '1',
    title: 'Matematiksel Altyapı',
    body: [
      'Skaler tek bir sayıdır (ör: öğrenme oranı η = 0.01 veya kayıp L = 1.42). Vektör sıralı sayı dizisidir (ör: bir token’ın embedding vektörü x ∈ ℝᵈ). Matris ise satır ve sütunlardan oluşan 2B tablodur (ör: ağırlık matrisi W ∈ ℝᵐˣⁿ).',
      'Matris çarpımı C = A·B işleminde C[i,j], A’nın i. satırı ile B’nin j. sütununun iç çarpımıdır. Sinir ağlarında tüm token vektörleri tek bir matris halinde paralel olarak dönüştürülür (GPU’ların yüksek hızının temel nedeni budur).',
      'Doğrusal dönüşüm y = Wx + b oranları korur; yalnızca doğrusal katmanlar üst üste konulursa tek bir doğrusal matrise indirgenir. ReLU veya GELU gibi doğrusal olmayan fonksiyonlar karmaşık ilişkilerin öğrenilmesini sağlar.',
      'Türev f\'(x), girdideki küçük değişimin çıktıyı ne kadar değiştirdiğini ölçer. Kısmi türev ∂L/∂wᵢ diğer tüm parametreler sabitken tek bir ağırlığın kayba etkisidir. Gradyan ∇L tüm kısmi türevlerin vektörüdür. Zincir kuralı ∂L/∂w = (∂L/∂y)·(∂y/∂z)·(∂z/∂w) ise hatanın son katmandan ilk katmana aktarılmasını sağlar.',
    ],
    formula: 'C[i,j] = Σ_k A[i,k] · B[k,j]    |    ∇L = [∂L/∂w₁, ∂L/∂w₂, …, ∂L/∂wₙ]ᵀ',
    numeric: [
      'A = [[2, 3], [1, 4]], B = [[5, 2], [0, 3]] → C[0,0] = 2·5 + 3·0 = 10, C[0,1] = 2·2 + 3·3 = 13, C[1,0] = 5, C[1,1] = 14.',
      'Zincir kuralı: z = 3w, y = z², L = (y − 16)² ve w = 2 ⇒ z = 6, y = 36, ∂L/∂y = 2(36−16) = 40, ∂y/∂z = 2z = 12, ∂z/∂w = 3 ⇒ ∂L/∂w = 40 × 12 × 3 = 1440.',
    ],
  },
  {
    num: '2',
    title: 'Metinlerin Matematiksel Temsile Dönüştürülmesi',
    body: [
      'Modeller ham metni değil tam sayı kimliklerini (Token ID) işler. Byte Pair Encoding (BPE), karakterlerden başlayarak korpusta en sık yan yana gelen çiftleri iteratif olarak birleştirip alt-kelime (subword) sözlüğü kurar. Bu sayede nadir kelimeler bilinmeyen token (<UNK>) yerine anlamlı parçalara ayrılır.',
      'Her token kimliği t, E ∈ ℝ^{|V|×d} şeklindeki Embedding matrisinin t. satırını seçer. Başlangıçta rastgele olan bu vektör değerleri, eğitim boyunca Cross-Entropy kaybının gradyanları doğrudan seçilen satıra geri aktarılarak güncellenir; benzer bağlamlarda geçen kelimeler zamanla uzayda yakınlaşır.',
    ],
    formula: 'x_t = E[id_t] ∈ ℝᵈ    |    E[id_t] ← E[id_t] − η · ∂L/∂x_t',
    numeric: [
      'BPE örneği: ["başkent", "başkenti"] korpusunda "b"+"a"→"ba", "a"+"ş"→"baş", ..., "baş"+"kent"→"başkent" kuralları sözlüğe yeni ID olarak eklenir.',
      'Canlı sekmedeki "Adım Adım Matris İnceleme" bölümünde bu uygulamanın gerçek BPE birleştirme tablosunu ve E[id_t] vektörlerini görebilirsiniz.',
    ],
  },
  {
    num: '3',
    title: 'Yapay Sinir Ağlarının Çalışma Mekanizması',
    body: [
      'Bir yapay nöron, girdilerin ağırlıklı toplamına sapma (bias) ekler: z = Σ wᵢxᵢ + b. Ardından aktivasyon fonksiyonundan geçirilir. ReLU(z) = max(0, z) hızlı ve seyrektir ancak negatif bölgede türevi sıfırdır ("ölen nöron"). GELU(z) = z · Φ(z) ise negatif bölgede yumuşak geçiş sunar ve GPT ailesinin standart tercihidir.',
      'Çok katmanlı ağda (MLP) bir katmanın çıktı vektörü bir sonraki katmanın girdisi olur. Modern Transformer modellerinde FFN katmanı tipik olarak d_model boyutundan d_ff = 4·d_model boyutuna genişletip aktivasyon uygular ve tekrar d_model boyutuna indirger.',
    ],
    formula: 'ReLU(z) = max(0, z)    |    GELU(z) ≈ 0.5·z·(1 + tanh(√(2/π)·(z + 0.044715·z³)))',
    numeric: [
      'x = [1.2, -0.7], W₁ = [[0.8, -0.5], [0.4, 0.9]], b₁ = [0.1, -0.2]:',
      'z₁[0] = 0.8(1.2) + (-0.5)(-0.7) + 0.1 = 1.41, z₁[1] = 0.4(1.2) + 0.9(-0.7) - 0.2 = -0.35.',
      'ReLU(z₁) = [1.41, 0], GELU(z₁) ≈ [1.2983, -0.1271]. Çıkış W₂ = [1.1, -0.6], b₂ = 0.05 ⇒ ŷ(GELU) ≈ 1.5544.',
    ],
  },
  {
    num: '4',
    title: 'Yapay Zekânın Asıl Öğrenme Mekanizması',
    body: [
      'Öğrenme şu kesintisiz zincirdir: (1) Forward Pass ile tahmin üretilir → (2) Loss Function hatayı tek bir skaler sayıya indirger → (3) Türev hatanın eğimini ölçer → (4) Chain Rule hatayı geriye taşır → (5) Backpropagation her parametrenin kısmi türevini hesaplar → (6) Gradient Descent ağırlığı günceller → (7) Optimizasyon (AdamW, learning rate schedule, gradient clipping) adımları kararlı ve hızlı kılar.',
      'Neden çıkarma yapılır? Türev ∂L/∂w pozitifse ağırlığı büyütmek hatayı artırır; küçültmek azaltır. Eksi işareti her zaman hatanın azaldığı (en dik iniş) yönünü seçer. Öğrenme oranı η aşırı büyükse minimum atlanır (salınım/patlama), aşırı küçükse öğrenme çok yavaşlar.',
    ],
    formula: 'w_yeni = w_eski − öğrenme_oranı × (∂L/∂w)',
    numeric: [
      'Tek ağırlıklı örnek: x = 2, y = 10, başlangıç w = 1.5, b = 1.0, η = 0.08.',
      'Forward: ŷ = 1.5×2 + 1.0 = 4.0. Hata = 4.0 − 10 = -6.0. Kayıp L = (-6.0)² = 36.0.',
      'Türevler: ∂L/∂ŷ = 2×(-6.0) = -12.0 ⇒ ∂L/∂w = -12.0 × 2 = -24.0, ∂L/∂b = -12.0.',
      'Güncelleme: w_yeni = 1.5 − 0.08×(-24.0) = 3.42, b_yeni = 1.0 − 0.08×(-12.0) = 1.96.',
      'Kontrol: yeni ŷ = 3.42×2 + 1.96 = 8.80. Yeni L = (8.80 − 10)² = 1.44 (36.0 → 1.44’e düştü!).',
    ],
  },
  {
    num: '5',
    title: 'Büyük Dil Modellerinde Tahmin ve Olasılık Matematiği',
    body: [
      'Model her pozisyonda sözlük boyutunda (|V|) ham puan vektörü üretir; bunlara Logit (z ∈ ℝ^{|V|}) denir. Softmax, sayısal kararlılık için en büyük logit çıkarıldıktan sonra (exp(zᵢ − max)) tüm değerleri pozitife ve toplamı 1’e dönüştürerek olasılık dağılımı pᵢ üretir.',
      'Cross-Entropy Loss yalnızca gerçek hedef token’a verilen olasılığın negatif logaritmasıdır: L = −ln(p_hedef). Model doğru token’a p = 0.90 verirse L = 0.105 (küçük); p = 0.01 verirse L = 4.605 (çok büyük ceza).',
      'Softmax ve Cross-Entropy birlikte türevlendiğinde karmaşık bölüm kuralları sadeleşir ve olağanüstü temiz bir sonuç çıkar: ∂L/∂zᵢ = pᵢ − yᵢ. Gerçek token’da (y=1) gradyan (p−1) negatif olduğundan o logit yükseltilir; diğer tüm token’larda (y=0) gradyan p pozitif olduğundan o logitler bastırılır.',
    ],
    formula: 'pᵢ = e^(zᵢ−m) / Σ_j e^(zⱼ−m)    |    L = −Σ yᵢ ln(pᵢ)    |    ∂L/∂zᵢ = pᵢ − yᵢ',
    numeric: [
      'Logitler z = [2.0, 1.0, 0.0] (hedef: 0. token, y = [1, 0, 0]):',
      'e^z = [7.389, 2.718, 1.000], toplam = 11.107 ⇒ p = [0.6652, 0.2447, 0.0900].',
      'L = −ln(0.6652) = 0.4076. Gradyanlar: ∂L/∂z = [0.6652−1, 0.2447−0, 0.0900−0] = [-0.3348, +0.2447, +0.0900].',
      'Kontrol: gradyanların toplamı her zaman 0’dır (-0.3348 + 0.2447 + 0.0900 = 0).',
    ],
  },
  {
    num: '6',
    title: 'Transformer ve Attention Matematiği',
    body: [
      'Her token embedding’i önce pozisyon bilgisiyle zenginleştirilir. Klasik Transformer sinüzoidal Positional Encoding (PE) eklerken modern LLM’ler (Llama, Mistral, Qwen vb.) Q ve K vektörlerini 2’li boyut çiftlerinde döndüren RoPE (Rotary Position Embedding) kullanır; böylece iç çarpım yalnızca göreli mesafeye (m−n) bağlı olur.',
      'Query (Q) "neyi arıyorum?", Key (K) "bende hangi bilgi var?", Value (V) "seçilirsem hangi içeriği taşıyacağım?" bilgisini temsil eder. QKᵀ iç çarpımı √d_k’ya bölünerek varyansın d_k ile patlaması ve Softmax’ın doygunluğa (türev ≈ 0) girmesi önlenir.',
      'Causal Mask, gelecekteki token’ların (j > i) skorlarını −∞ yaparak Softmax çıktısını kesin 0’a eşitler; model sadece geçmişi görebilir. Multi-Head Attention bu işlemi paralel h başlıkta (her biri d_head = d_model / h) yürütüp çıktıları birleştirir (Concat + W_O). Residual Connection (x + f(x)) gradyanların derin katmanlara sönmeden akmasını, Pre-LayerNorm ise her alt katman girişinin ortalama 0 / varyans 1 ölçeğinde kalmasını sağlar.',
    ],
    formula: 'Attention(Q,K,V) = Softmax(QKᵀ / √d_k + M) V',
    numeric: [
      'Klasik Transformer (2017): Sinüzoidal PE, Post-LayerNorm, ReLU FFN, Multi-Head Attention (MHA).',
      'Modern LLM uygulamaları: RoPE, Pre-RMSNorm, SwiGLU (veya GELU) FFN, Grouped-Query Attention (GQA), FlashAttention.',
      'Not: Ticari modellerin (ChatGPT, Claude, Gemini) açıklanmayan tam mimari ayrıntıları burada varsayılmaz veya uydurulmaz; bu uygulamadaki gerçek motor Decoder-Only GPT + BPE + RoPE + Pre-LayerNorm + GELU FFN kullanır.',
    ],
  },
  {
    num: '7',
    title: 'Milyarlarca Parametre Nasıl Eğitiliyor?',
    body: [
      'Parametre sayısı, tüm embedding, Q/K/V/O, LayerNorm, FFN ve LM Head matrislerindeki toplam skaler ağırlık sayısıdır (ör: 7B model ≈ 7 milyar kayan noktalı sayı). Her bir ağırlığın gradyanı aynı zincir kuralıyla (backpropagation) hesaplanır.',
      'Mini-batch, her eğitim adımında gradyanların ortalamasının alındığı örnek grubudur. Bir Epoch tüm veri setinin bir kez görülmesidir; büyük modellerde ise genellikle tek epoch ve belirli bir Token Bütçesi (ör: trilyonlarca token) hedeflenir.',
      'Adam, her parametre için birinci moment (m: gradyanların üstel ortalaması / momentum) ve ikinci moment (v: gradyan karelerinin ortalaması / adaptif ölçek) tutar. AdamW ise Weight Decay (L2 büzülmesi) terimini gradyanın içine karıştırmak yerine doğrudan ağırlık güncellemesine ayrı uygular (decoupled weight decay) ve çok daha iyi genelleme sağlar.',
      'Büyük GPU kümelerinde Data Parallelism (her GPU farklı batch alır, gradyanlar All-Reduce ile toplanıp ortalanır), Tensor Parallelism (dev matrisler GPU’lara bölünür) ve Pipeline Parallelism (katmanlar GPU’lara dağıtılır) kullanılır.',
    ],
    formula: 'm_t = β₁m_{t-1} + (1−β₁)g_t  |  v_t = β₂v_{t-1} + (1−β₂)g_t²  |  w_t = w_{t-1}(1−ηλ) − η·(m̂_t / (√v̂_t + ε))',
    numeric: [
      'Standart hiperparametreler: β₁ = 0.9, β₂ = 0.999 (LLM’lerde sıkça 0.95), ε = 10⁻⁸, λ (weight decay) = 0.01–0.1.',
      'Öğrenme oranı genelde kısa bir Warmup ardından Cosine Decay ile küçültülür; gradient clipping (‖g‖ ≤ 1.0–5.0) ani patlamaları önler.',
    ],
  },
  {
    num: '8',
    title: 'Eğitim Tamamlandıktan Sonra Model Nasıl Geliştirilir?',
    body: [
      'Pretraining: Ham metin üzerinde bir sonraki token tahmini (self-supervised). Model dil bilgisini, olgusal ilişkileri ve akıl yürütme kalıplarını kazanır.',
      'Supervised Fine-Tuning (SFT): İstem-yanıt çiftleriyle yapılan denetimli eğitim; kayıp genellikle yalnızca asistanın yanıt token’larında hesaplanır (prompt-masked loss).',
      'RLHF / DPO: İnsanların tercih ettiği ("chosen") ve reddettiği ("rejected") yanıt çiftleri toplanır. Klasik RLHF bir Ödül Modeli eğitip PPO uygular; DPO ise doğrudan chosen ile rejected arasındaki log-olasılık farkını büyüterek ağırlıkları günceller.',
      'RLAIF / Constitutional AI: İnsan etiketleyicilerin yanında açık ilkeler (anayasa) kullanan başka bir modelden tercih/eleştiri sinyali üretilir.',
      'Kritik ayrım: Çıkarım (inference) sırasında bir modelin kendi cevabını eleştirip düzeltmesi ağırlıkları değiştirmez (yalnızca geçici bağlam penceresinde çalışır). Temel yeteneklerin kalıcı değişmesi için SFT, DPO veya RL gibi gradyan tabanlı ağırlık güncellemesi şarttır. Kendi kendine üretilen verinin denetimsiz tekrarı ise kalite kaybına (model collapse) yol açabilir.',
    ],
    formula: 'L_DPO = −log σ(β · [log π(y⁺|x) − log π(y⁻|x)])',
    note: 'Bu uygulamadaki "SFT & Tercih (RLHF/DPO)" sekmesi gerçek prompt-maskeli SFT ve gerçek DPO gradyan adımı uygular.',
  },
  {
    num: '9',
    title: "Gerçek Eğitim Döngüsü: \"Türkiye'nin başkenti Ankara'dır.\"",
    body: [
      '1. Tokenleştirme (BPE): "<BOS>" + metin alt-kelime/karakter kurallarıyla bölünür + "<EOS>".',
      '2. Token ID: Her parça sözlükteki tam sayı kimliğine eşlenir (ör: [1, 14, 29, …, 2]).',
      '3. Embedding: Her ID için E[id] ∈ ℝ²⁴ satır vektörü çekilir.',
      '4. Transformer Katmanları: Pre-LayerNorm → Q/K/V projeksiyonları → Q ve K’ya RoPE → Causal Scaled Dot-Product Multi-Head Attention → Residual → Pre-LayerNorm → GELU FFN → Residual (2 katman).',
      '5. Logit ve Olasılık: Final LayerNorm + LM Head ile ℝ^{|V|} logitleri üretilir ve Softmax ile olasılık dağılımına çevrilir.',
      '6. Karşılaştırma & Loss: Her t pozisyonunda bir sonraki gerçek token (t+1) için L_t = −ln(p_{t+1}) hesaplanıp ortalanır.',
      '7. Backpropagation: ∂L/∂zᵢ = pᵢ − yᵢ başlangıcından LM Head, FFN, Attention, Softmax Jacobian’ı, ters RoPE ve Embedding tablosuna kadar zincir kuralıyla gradyanlar biriktirilir.',
      '8. Güncelleme (AdamW / SGD): Tüm ağırlıklar gradyan normu kırpıldıktan sonra güncellenir ve yeni bir checkpoint SQLite’a kaydedilir.',
      '9. Tekrar: Aynı cümle ve külliyat tekrarlandıkça "Ankara" token’ının logit’i yükselir, kayıp L sıfıra yaklaşır ve Perplexity exp(L) düşer.',
    ],
    note: 'Bu 9 adımın tamamı "Adım Adım Matris İnceleme" sekmesinde bu cümle üzerinde canlı olarak hesaplanır ve gösterilir.',
  },
];

export function TransformerReference() {
  const [openNum, setOpenNum] = useState<string>('4');

  return (
    <div className="space-y-3">
      <div className="rounded-lg border border-[#E2E5EA] bg-white p-4">
        <div className="flex items-center gap-2">
          <BookOpen className="h-4 w-4 text-[#1D4ED8]" />
          <h3 className="text-sm font-semibold text-[#111827]">
            Büyük Dil Modelleri Matematiksel Olarak Nasıl Öğrenir? (Bölüm 1–9)
          </h3>
        </div>
        <p className="mt-1 text-xs text-[#64748B]">
          Eğitim, çıkarım (inference) ve eğitim sonrası iyileştirme süreçleri birbirinden ayrı tutularak
          her formül ve sembol sayısal örneklerle açıklanmıştır.
        </p>
      </div>

      <div className="space-y-2">
        {SECTIONS.map((sec) => {
          const isOpen = openNum === sec.num;
          return (
            <div key={sec.num} className="overflow-hidden rounded-lg border border-[#E2E5EA] bg-white">
              <button
                type="button"
                onClick={() => setOpenNum(isOpen ? '' : sec.num)}
                className="flex w-full items-center justify-between px-4 py-3 text-left hover:bg-[#FAFBFD]"
              >
                <span className="flex items-center gap-2.5">
                  <span className="inline-flex h-6 w-6 items-center justify-center rounded border border-[#DBEAFE] bg-[#EFF6FF] font-mono text-xs font-bold text-[#1D4ED8]">
                    {sec.num}
                  </span>
                  <span className="text-sm font-semibold text-[#111827]">{sec.title}</span>
                </span>
                {isOpen ? (
                  <ChevronDown className="h-4 w-4 text-[#64748B]" />
                ) : (
                  <ChevronRight className="h-4 w-4 text-[#64748B]" />
                )}
              </button>

              {isOpen && (
                <div className="space-y-3 border-t border-[#E2E5EA] px-4 py-3.5 text-xs leading-relaxed text-[#334155]">
                  {sec.body.map((p, i) => (
                    <p key={i}>{p}</p>
                  ))}

                  {sec.formula && (
                    <div className="overflow-x-auto rounded-md border border-[#DBEAFE] bg-[#EFF6FF] px-3 py-2 font-mono text-xs font-semibold text-[#1E3A8A]">
                      {sec.formula}
                    </div>
                  )}

                  {sec.numeric && (
                    <div className="space-y-1 rounded-md border border-[#E2E5EA] bg-[#FAFBFD] p-3 font-mono text-[11px] text-[#111827]">
                      <div className="mb-1 font-sans text-[11px] font-semibold text-[#475569]">
                        Sayısal Ara Adımlar / Karşılaştırma
                      </div>
                      {sec.numeric.map((line, idx) => (
                        <div key={idx}>{line}</div>
                      ))}
                    </div>
                  )}

                  {sec.note && (
                    <div className="rounded-md border border-[#BBF7D0] bg-[#F0FDF4] px-3 py-2 text-[11px] text-[#166534]">
                      {sec.note}
                    </div>
                  )}
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
