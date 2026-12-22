/**
 * Yerel A2 — Kök Neden Araştırma Motoru ve Yerel Soru-Cevap Ajanı (API Gerekmez)
 *
 * Sıfır harici API bağımlılığıyla çalışır:
 * - A1 statik/AST/tip/SQL bulgularını derin kök neden bilgisiyle zenginleştirir.
 * - Bağlama bakarak gerçek yanlış pozitifleri (ör. `== null`, `typeof`, test amaçlı console)
 *   eliyip `dismissedStaticFindings` altında şeffafça raporlar.
 * - İlişkili bulgular arasında neden-sonuç zincirleri (causalChains) kurar.
 * - Kullanıcı sorularına satır ve konu bazlı dürüst, deterministik Türkçe yanıtlar üretir.
 */

import type {
  A1Output,
  A2Output,
  AnalysisFocus,
  RootCauseFinding,
  StaticEvidenceItem,
} from '../shared/contracts.ts';

interface RuleKnowledge {
  rootCause: string;
  impact: string;
  fixHint: string;
}

const RULE_KNOWLEDGE: Record<string, RuleKnowledge> = {
  'js-syntax-error': {
    rootCause: 'JavaScript dilbilgisi kurallarına aykırı token, kapanmamış blok/parantez veya geçersiz ifade bulunuyor.',
    impact: 'Kod ayrıştırma aşamasında çöker ve hiçbir satır çalıştırılamaz.',
    fixHint: 'Eksik parantez, süslü parantez, virgül veya tırnak işaretini tamamlayın.',
  },
  'jsx-syntax-error': {
    rootCause: 'JSX etiketi kapatılmamış veya geçersiz bir JSX ifadesi kullanılmış.',
    impact: 'Derleme (build) başarısız olur ve bileşen tarayıcıda hiç çizilmez.',
    fixHint: 'Açılan tüm JSX etiketlerinin kapandığından ve tek kök düğüm döndürüldüğünden emin olun.',
  },
  'ts-syntax-error': {
    rootCause: 'TypeScript sözdizimi veya tip açıklaması kurallarına aykırı yapı içeriyor.',
    impact: 'esbuild/tsc derlemesi durur; uygulama çalıştırılamaz.',
    fixHint: 'Tip tanımındaki eksik iki nokta, noktalı virgül veya kapanmamış bloğu düzeltin.',
  },
  'json-syntax-error': {
    rootCause: 'JSON standardına aykırı sözdizimi (fazladan virgül, tek tırnak, eksik tırnaklı anahtar vb.) mevcut.',
    impact: '`JSON.parse()` çağrıları `SyntaxError` fırlatır ve yapılandırma/veri okunamaz.',
    fixHint: 'Anahtarları çift tırnak içine alın ve son elemandan sonraki gereksiz virgülü kaldırın.',
  },
  'py-syntax-error': {
    rootCause: 'Python girintileme (indentation) veya sözdizimi kurallarına aykırı bir ifade mevcut.',
    impact: 'Betik yorumlayıcı tarafından başlatılmadan `SyntaxError` / `IndentationError` ile durur.',
    fixHint: 'Girintileri 4 boşluk olarak tutarlı hâle getirin ve eksik `:` veya parantezi tamamlayın.',
  },
  'off-by-one-length': {
    rootCause: 'Döngü koşulu `<= .length` kullanıyor; diziler 0 tabanlı olduğu için son geçerli indeks `.length - 1` değeridir.',
    impact: 'Son yinelemede `arr[arr.length]` `undefined` döner; özellik erişiminde `TypeError`, sayısal toplamlarda `NaN` oluşur.',
    fixHint: 'Döngü koşulunu `i < dizi.length` olarak güncelleyin.',
  },
  'assignment-in-condition': {
    rootCause: 'Koşul (`if`/`while`) içinde karşılaştırma (`===`) yerine tek eşittir (`=`) ile atama operatörü yazılmış.',
    impact: 'Koşul her zaman atanan değerin doğruluk (truthy) durumuna göre çalışır; ilgili değişken sessizce ezilir.',
    fixHint: 'Karşılaştırma için `=` yerine `===` kullanın.',
  },
  'loose-equality': {
    rootCause: 'Gevşek eşitlik (`==` / `!=`) karşılaştırmadan önce örtük tip dönüşümü (coercion) yapar.',
    impact: '`0 == ""`, `false == "0"`, `null == undefined` gibi beklenmeyen eşleşmeler sessiz mantık hatalarına yol açar.',
    fixHint: 'Katı eşitlik operatörlerini (`===` / `!==`) tercih edin (yalnızca bilinçli `== null` kontrolü hariç).',
  },
  'nan-equality-check': {
    rootCause: 'IEEE 754 standardına göre `NaN === NaN` ve `x == NaN` her zaman `false` döner.',
    impact: 'Hatalı sayısal hesaplama dallanması hiç tetiklenmez; geçersiz `NaN` değeri sisteme sızar.',
    fixHint: 'Karşılaştırma yerine `Number.isNaN(deger)` fonksiyonunu kullanın.',
  },
  'typeof-typo': {
    rootCause: '`typeof` operatörü yalnızca belirli küçük harfli tip dizelerini döndürür; karşılaştırılan metinde yazım hatası var.',
    impact: 'Koşul her zaman `false` (veya `!==` durumunda `true`) değerlendirilir.',
    fixHint: '`undefined`, `object`, `boolean`, `number`, `bigint`, `string`, `symbol`, `function` değerlerinden doğru olanı kullanın.',
  },
  'duplicate-object-key': {
    rootCause: 'Aynı nesne değişmezi içinde birebir aynı anahtar adı birden fazla kez tanımlanmış.',
    impact: 'Önceki anahtar değeri sessizce ezilir ve çalışma zamanında veri kaybına yol açar.',
    fixHint: 'Tekrarlanan anahtarı silin veya farklı isimlendirin.',
  },
  'unreachable-code': {
    rootCause: '`return`, `throw`, `break` veya `continue` sonrasında gelen ifade aynı blokta yürütülemez.',
    impact: 'Bu satır hiçbir zaman çalışmaz; geliştiricinin beklediği yan etki veya düzeltme devre dışı kalır.',
    fixHint: 'Gereksiz satırı kaldırın veya kontrol akışını `return`/`throw` öncesine taşıyın.',
  },
  'debugger-statement': {
    rootCause: 'Geliştirme sırasında bırakılmış `debugger;` ifadesi kaynak kodda unutulmuş.',
    impact: 'Geliştirici araçları açıkken uygulamanın çalışmasını durdurur.',
    fixHint: 'Üretim kodundan `debugger;` satırını kaldırın.',
  },
  'empty-if-block': {
    rootCause: '`if` koşulu tanımlanmış ancak gövdesi boş bırakılmış.',
    impact: 'Koşulun neden kontrol edildiği belirsizdir; genellikle unutulmuş mantık veya hatalı süslü parantez işaretidir.',
    fixHint: 'Beklenen işlemi ekleyin veya gereksiz `if` bloğunu kaldırın.',
  },
  'self-assignment': {
    rootCause: 'Bir değişken veya özellik doğrudan kendisine atanmış (`x = x`).',
    impact: 'Hiçbir etki üretmez; genellikle yanlış değişken adı (ör. `this.x = x` yerine `x = x`) hatasıdır.',
    fixHint: 'Hedef ve kaynak ifadelerini kontrol ederek doğru atamayı yazın.',
  },
  'async-foreach': {
    rootCause: '`Array.prototype.forEach`, geri çağrının döndürdüğü Promise nesnelerini beklemez (`await` etmez).',
    impact: 'İçerideki asenkron işlemler bitmeden sonraki satır çalışır; yarış durumu ve yakalanmamış Promise hataları doğar.',
    fixHint: 'Sıralı çalışma için `for (const x of dizi) { await ... }`, paralel için `await Promise.all(dizi.map(...))` kullanın.',
  },
  'division-by-zero': {
    rootCause: 'Bölen sabit olarak `0` değerinde.',
    impact: 'JavaScript\'te `Infinity`, `-Infinity` veya `NaN` üretir; sayısal hesaplamaları bozar.',
    fixHint: 'Bölme öncesi bölenin `0` olmadığını doğrulayın.',
  },
  'infinite-while': {
    rootCause: '`while (true)` döngüsü içinde doğrudan çıkış (`break`/`return`/`throw`) bulunamadı.',
    impact: 'Olay döngüsünü tamamen kilitleyerek işlemciyi %100\'e çıkarır ve yanıt vermemeye neden olur.',
    fixHint: 'Döngüye açık bir sonlandırma koşulu veya `break`/`return` ekleyin.',
  },
  'empty-catch': {
    rootCause: '`catch` bloğu hatayı tamamen yutup hiçbir kayıt (log), geri dönüş veya yeniden fırlatma yapmıyor.',
    impact: 'Çalışma zamanı hataları (ağ kesintisi, SQL hatası, `TypeError`) gizlenir ve kök neden teşhisi imkânsızlaşır.',
    fixHint: 'Hatayı en azından kaydedin (`console.error(err)`) ve anlamlı bir fallback veya hata fırlatma uygulayın.',
  },
  'sql-injection-concat': {
    rootCause: 'SQL sorgu metni `+` operatörüyle dinamik/kullanıcı kontrollü değişkenlerle birleştiriliyor.',
    impact: 'Saldırgan `\' OR \'1\'=\'1` gibi girdilerle kimlik doğrulamayı aşabilir, tüm verileri okuyabilir veya silebilir (SQL Injection).',
    fixHint: 'Sorguyu parametreli (prepared statement) biçime çevirin: `WHERE username = $1 AND password = $2` ve parametre dizisini ayrı geçin.',
  },
  'sql-injection-template': {
    rootCause: 'SQL sorgusu şablon dizesi (`` `${degisken}` ``) ile doğrudan değişken enjekte edilerek oluşturuluyor.',
    impact: 'Kaçış karakterleri kontrol edilmediğinden doğrudan SQL enjeksiyonu riski oluşur.',
    fixHint: 'Template interpolasyonu yerine parametreli sorgu yer tutucuları (`$1`, `?`) kullanın.',
  },
  'xss-innerhtml': {
    rootCause: 'Doğrulanmamış/dinamik metin doğrudan `innerHTML` (veya `outerHTML`) özelliğine atanıyor.',
    impact: 'İçerikteki `<script>` veya `onerror=` gibi HTML parçaları tarayıcıda çalışarak oturum çalınmasına (XSS) yol açar.',
    fixHint: 'Düz metin için `textContent` kullanın; HTML gerekiyorsa güvenilir bir temizleyici (DOMPurify vb.) ile sanitize edin.',
  },
  'xss-document-write': {
    rootCause: '`document.write()` doğrudan belge akışına ham HTML yazar.',
    impact: 'DOM XSS saldırı yüzeyini açar ve sayfa yüklemesi sonrasında çağrıldığında tüm belgeyi siler.',
    fixHint: '`document.createElement` ve `textContent` ile güvenli DOM düğümleri oluşturun.',
  },
  'unsafe-eval': {
    rootCause: '`eval()` dinamik metni doğrudan JavaScript kodu olarak yürütür.',
    impact: 'Kullanıcı girdisi ulaşırsa uzaktan kod çalıştırma (RCE/XSS) açığı oluşturur ve JS motor optimizasyonlarını bozar.',
    fixHint: '`eval` yerine `JSON.parse()` veya açık bir lookup nesnesi (`switch` / `Map`) kullanın.',
  },
  'unsafe-new-function': {
    rootCause: '`new Function(...)` çalışma zamanında metinden yeni fonksiyon derler ve çalıştırır.',
    impact: '`eval` ile benzer biçimde kod enjeksiyonu riski taşır ve katı CSP politikaları tarafından engellenir.',
    fixHint: 'Dinamik kod üretimi yerine güvenli veri ayrıştırma veya önceden tanımlanmış işlevler kullanın.',
  },
  'unguarded-json-parse': {
    rootCause: '`JSON.parse()` çağrısı bir `try/catch` bloğuyla korunmuyor.',
    impact: 'Bozuk/beklenmedik bir girdi geldiğinde yakalanmamış `SyntaxError` tüm işlemi veya isteği çökertir.',
    fixHint: '`JSON.parse()` çağrısını `try/catch` içine alın ve hata durumunda güvenli varsayılan değer döndürün.',
  },
  'legacy-var': {
    rootCause: '`var` blok kapsamı yerine fonksiyon kapsamına (hoisting) sahiptir ve yeniden tanımlamaya izin verir.',
    impact: 'Döngü ve `if` bloklarında beklenmeyen değişken sızıntısı ve üzerine yazma hatalarına neden olabilir.',
    fixHint: 'Değişmeyecek değerler için `const`, değişecek değerler için `let` kullanın.',
  },
  'hardcoded-secret': {
    rootCause: 'Parola, API anahtarı veya belirteç doğrudan kaynak koda sabit metin olarak yazılmış.',
    impact: 'Kod deposuna veya sürüm paketine erişen herkes bu kimlik bilgisini ele geçirebilir.',
    fixHint: 'Gizli değeri ortam değişkenine (`process.env.DEGISKEN_ADI` / `os.environ.get(...)`) taşıyın ve sızan anahtarı yenileyin.',
  },
  'unused-variable': {
    rootCause: 'Bildirilen değişken tanımlandıktan sonra hiçbir yerde okunmuyor.',
    impact: 'Kod gürültüsü yaratır; bazen de geliştiricinin yanlış değişkeni kullandığının işaretidir.',
    fixHint: 'Gereksizse kaldırın veya bilinçli olarak kullanılmıyorsa `_` önekiyle belirtin.',
  },
  'deep-nesting': {
    rootCause: 'İç içe kontrol blokları yüksek derinliğe ulaşmış.',
    impact: 'Okunabilirliği, test edilebilirliği ve hata ayıklama hızını belirgin şekilde düşürür.',
    fixHint: 'Erken dönüş (guard clause / early return) veya yardımcı fonksiyonlarla yapıyı düzleştirin.',
  },
  'prototype-pollution': {
    rootCause: '`__proto__` veya `constructor.prototype` üzerinde doğrudan yazma işlemi yapılıyor.',
    impact: 'Uygulamadaki tüm JavaScript nesnelerinin prototip zinciri kirlenebilir; yetki aşımı veya hizmet reddi (DoS) doğar.',
    fixHint: 'Prototip anahtarlarını (`__proto__`, `constructor`, `prototype`) engelleyin veya anahtar-değer eşlemesi için `Map` / `Object.create(null)` kullanın.',
  },
  'command-injection-exec': {
    rootCause: 'Dinamik metin/şablon ifadesi doğrudan işletim sistemi kabuğunu açan `exec`/`execSync` çağrısına veriliyor.',
    impact: 'Saldırgan `; rm -rf` veya `&& cat /etc/passwd` gibi karakterlerle uzaktan keyfi komut çalıştırabilir (RCE).',
    fixHint: 'Kabuk kullanmayan `execFile(cmd, [arg1, arg2])` veya `spawn(cmd, args, { shell: false })` yapısını kullanın.',
  },
  'path-traversal': {
    rootCause: 'İstekten gelen (`req.query` / `req.params` / `req.body`) doğrulanmamış dosya yolu doğrudan `fs` işlemine aktarılıyor.',
    impact: 'Saldırgan `../../etc/passwd` gibi yollarla izin verilen klasör dışındaki hassas dosyaları okuyabilir veya silebilir.',
    fixHint: '`path.basename()` ve `path.resolve()` sonrası yolun izin verilen kök dizinle (`resolved.startsWith(baseDir + path.sep)`) başladığını doğrulayın.',
  },
  'weak-crypto-hash': {
    rootCause: 'Kriptografik olarak kırılmış `md5` veya `sha1` özet algoritması kullanılıyor.',
    impact: 'Çakışma (collision) saldırılarıyla sahte özetler üretilebilir; parola saklamada gökkuşağı tablosu ve kaba kuvvet saldırılarına açıktır.',
    fixHint: 'Veri bütünlüğü için `sha256`, parola saklama için `crypto.scryptSync` + rastgele tuz (salt) veya `argon2` kullanın.',
  },
  'math-random-security': {
    rootCause: 'Token, parola, OTP veya oturum anahtarı gibi güvenlik bağlamında kriptografik olmayan `Math.random()` kullanılmış.',
    impact: 'Sözde rastgele üreteç çıktısı tahmin edilebilir olduğu için oturum veya doğrulama kodları ele geçirilebilir.',
    fixHint: 'Güvenlik amaçlı rastgelelik için `crypto.randomBytes()` veya `crypto.randomUUID()` kullanın.',
  },
  'redos-risk': {
    rootCause: 'Düzenli ifade içinde iç içe niceleyiciler (ör. `(a+)+`, `(.*)*`) bulunuyor.',
    impact: 'Özel hazırlanmış uzun bir girdi düzenli ifade motorunu felç edip tek iş parçacıklı Node.js sürecini kilitleyebilir (ReDoS).',
    fixHint: 'İç içe niceleyicileri düzleştirin, girdi uzunluğunu sınırlayın veya düz string metotlarını tercih edin.',
  },
  'array-sort-lexicographic': {
    rootCause: '`Array.prototype.sort()` argümansız çağrıldığında elemanları UTF-16 metin olarak sıralar.',
    impact: 'Sayı dizilerinde `[10, 2, 1]` sırası `[1, 10, 2]` olur ve ciddi sıralama/medyan hatalarına yol açar.',
    fixHint: 'Sayılar için `.sort((a, b) => a - b)`, metinler için `.sort((a, b) => a.localeCompare(b, "tr"))` geçin.',
  },
  'negative-array-index': {
    rootCause: 'JavaScript dizilerinde `arr[-1]` Python\'daki gibi sondan eleman getirmez; `-1` adlı bir özellik arar.',
    impact: 'Her zaman `undefined` döner ve takip eden işlemlerde `NaN` veya `TypeError` üretir.',
    fixHint: 'Sondan indeksleme için modern `.at(-1)` metodunu veya `arr[arr.length - 1]` ifadesini kullanın.',
  },
  'parseint-missing-radix': {
    rootCause: '`parseInt()` çağrısında ikinci argüman (taban/radix) açıkça belirtilmemiş.',
    impact: 'Kodun niyetini belirsizleştirir ve eski/özel önekli dizilerde (`0x...` vb.) beklenmedik taban yorumlamasına yol açabilir.',
    fixHint: 'Onluk taban için `parseInt(deger, 10)` veya katı sayı dönüşümü için `Number(deger)` kullanın.',
  },
  'constant-condition': {
    rootCause: '`if (true)` veya `if (false)` gibi sonucu çalışma zamanında hiç değişmeyen sabit bir koşul kullanılmış.',
    impact: 'Diğer dal ulaşılamayan ölü koda dönüşür ve genellikle unutulmuş bir hata ayıklama (debug) bayrağını gösterir.',
    fixHint: 'Sabit testi gerçek bir koşul ifadesiyle değiştirin veya ulaşılamayan dalı kaldırın.',
  },
  'duplicate-switch-case': {
    rootCause: 'Aynı `switch` bloğu içinde birebir aynı `case` değeri birden fazla kez yazılmış.',
    impact: 'İkinci `case` dalına yürütme hiçbir zaman ulaşamaz ve iş mantığı sessizce devre dışı kalır.',
    fixHint: 'Tekrarlanan `case` değerini kaldırın veya doğru değerle güncelleyin.',
  },
  'missing-break-switch': {
    rootCause: 'Dolu bir `case` bloğu `break`, `return` veya `throw` ile sonlandırılmamış.',
    impact: 'JavaScript fall-through davranışı nedeniyle yürütme bir sonraki `case` dalına sızarak istenmeyen sonuçlar üretir.',
    fixHint: 'Her `case` dalının sonuna açıkça `break;` (veya `return`) ekleyin.',
  },
  'nested-array-lookup-perf': {
    rootCause: 'Döngü içinde doğrusal dizi araması (`.includes()` / `.indexOf()` / `.find()`) yapılıyor.',
    impact: 'Toplam zaman karmaşıklığı O(n²) olur; büyük veri kümelerinde (10.000+ eleman) uygulama belirgin şekilde yavaşlar veya donar.',
    fixHint: 'Döngü öncesinde arama listesini `new Set(liste)` veya `new Map(...)` yapısına çevirerek O(1) arama elde edin.',
  },
  'async-promise-executor': {
    rootCause: '`new Promise(async (resolve, reject) => ...)` yapısında yürütücü fonksiyonun kendisi `async` işaretlenmiş.',
    impact: 'Yürütücü içinde fırlatılan veya `await` sonrası reddedilen hatalar dış `Promise` zincirine geçmez ve sessiz/yakalanmamış redde yol açar.',
    fixHint: 'Gereksiz `new Promise` sarmalayıcısını kaldırıp doğrudan `async function` kullanın veya hatayı `try/catch` ile `reject` edin.',
  },
  'array-delete-operator': {
    rootCause: 'Dizi indeksi üzerinde `delete dizi[i]` çalıştırılmış.',
    impact: 'Dizi uzunluğu (`.length`) değişmez; silinen indeks `empty`/`undefined` boşluğuna dönüşerek döngü ve hesaplamaları bozar.',
    fixHint: 'Eleman çıkarmak için `dizi.splice(i, 1)` veya immutabilite için `dizi.filter(...)` kullanın.',
  },
  'missing-await': {
    rootCause: '`async` olarak tanımlanmış bir fonksiyon `async` bağlam içinden `await` kullanılmadan çağrılmış.',
    impact: 'Fonksiyon sonucu yerine bekleyen bir `Promise` nesnesi döner; veritabanı veya ağ hatası yakalanamaz ve yarış durumları (race condition) oluşur.',
    fixHint: 'Çağrının önüne `await` ekleyin veya `Promise` döndürmek istiyorsanız açıkça `return` kullanın.',
  },
  'ssrf-unvalidated-fetch': {
    rootCause: 'HTTP isteğinden gelen URL veya hedef adres doğrulama/izin listesi olmadan doğrudan `fetch()` / `axios` çağrısına verilmiş.',
    impact: 'Saldırgan sunucunun iç ağa (`127.0.0.1`, `169.254.169.254` metadata servisleri) istek göndermesini (SSRF) sağlayabilir.',
    fixHint: 'URL\'i `new URL(...)` ile ayrıştırıp yalnızca `https:` protokolüne ve önceden tanımlı izin verilen alan adlarına izin verin.',
  },
  'open-redirect': {
    rootCause: 'Kullanıcıdan alınan yönlendirme hedefi (`req.query` / `req.body`) kontrol edilmeden `res.redirect()` içine verilmiş.',
    impact: 'Saldırgan güvenilir alan adınız üzerinden kullanıcıları sahte kimlik avı (phishing) sitelerine yönlendirebilir.',
    fixHint: 'Yalnızca `/` ile başlayan göreli yollara izin verin veya izin verilen alan adı listesiyle doğrulayın.',
  },
  'jsx-dangerously-set-innerhtml': {
    rootCause: 'React/JSX bileşeninde ham HTML enjekte eden `dangerouslySetInnerHTML` özelliği kullanılmış.',
    impact: 'Girdi temizlenmeden (sanitize) verilirse kalıcı veya yansıtılmış XSS açığına neden olur.',
    fixHint: 'Düz metin olarak JSX `{deger}` render edin ya da DOMPurify gibi güvenilir bir HTML temizleyici kullanın.',
  },
  'off-by-one-array-index': {
    rootCause: 'Dizi `dizi[dizi.length]` biçiminde geçerli son indeks (`length - 1`) yerine dizi uzunluğuyla indekslenmiş.',
    impact: 'Her zaman `undefined` döner ve özellik erişiminde `TypeError` veya hesaplamada `NaN` üretir.',
    fixHint: 'Son eleman için `dizi[dizi.length - 1]` veya `dizi.at(-1)` kullanın.',
  },
  'bitwise-in-condition': {
    rootCause: '`if`/`while` koşulunda kısa devre mantıksal operatör (`&&`/`||`) yerine bitsel operatör (`&`/`|`) kullanılmış.',
    impact: 'Her iki taraf da zorunlu değerlendirilir ve bit düzeyi VE/VEYA işlemi boolean mantığıyla uyuşmayan sonuç verir.',
    fixHint: 'Koşul birleştirmede `&` yerine `&&`, `|` yerine `||` kullanın.',
  },
  'promise-unhandled-then': {
    rootCause: 'Bağımsız `.then()` Promise zincirine `.catch()` eklenmemiş.',
    impact: 'Asenkron işlem reddedildiğinde yakalanmayan red (unhandled rejection) sürecin çökmesine yol açabilir.',
    fixHint: 'Zincirin sonuna `.catch((err) => ...)` ekleyin veya `try { await ... } catch (err) {}` yapısına geçin.',
  },
  'console-log-secret': {
    rootCause: 'Parola, API anahtarı veya token taşıyan değişken doğrudan `console.*()` ile günlüğe yazılıyor.',
    impact: 'Uygulama loglarını gören herkes veya log toplama servisleri hassas kimlik bilgilerine erişebilir.',
    fixHint: 'Hassas alanı maskeleyin (`***`) veya günlükten tamamen çıkarın.',
  },
  'html-noopener-missing': {
    rootCause: 'Yeni sekmede açılan bağlantıda (`target="_blank"`) `rel="noopener noreferrer"` niteliği unutulmuş.',
    impact: 'Açılan dış sayfa `window.opener.location` üzerinden kullanıcıyı oltalama sayfasına yönlendirebilir (Reverse Tabnabbing).',
    fixHint: '`<a ... target="_blank" rel="noopener noreferrer">` niteliğini ekleyin.',
  },
  'html-insecure-script-src': {
    rootCause: 'Harici betik şifresiz `http://` bağlantısı üzerinden yükleniyor.',
    impact: 'Aynı ağdaki saldırgan betik içeriğini değiştirerek sayfada keyfi kod çalıştırabilir (MITM / XSS).',
    fixHint: 'Kaynağı `https://` ile yükleyin ve mümkünse `integrity` (SRI) ekleyin.',
  },
  'py-requests-verify-false': {
    rootCause: '`requests` çağrısında `verify=False` verilerek SSL/TLS sertifika doğrulaması kapatılmış.',
    impact: 'Sahte veya ele geçirilmiş sertifikalarla araya girme (MITM) saldırısı tespit edilmeden başarıya ulaşır.',
    fixHint: '`verify=True` (varsayılan) kullanın veya kurumsal CA sertifika yolunu `verify="/yol/ca.pem"` ile verin.',
  },
  // Python kuralları
  'py-mutable-default': {
    rootCause: 'Python varsayılan argümanları (`sepet=[]`, `veri={}`) fonksiyon tanımlandığında YALNIZCA BİR KEZ oluşturulur ve tüm çağrılar arasında paylaşılır.',
    impact: 'Bir çağrıda eklenen eleman sonraki bağımsız çağrılara sızar; ciddi veri karışıklığına ve durum hatasına yol açar.',
    fixHint: 'Varsayılanı `None` yapıp fonksiyon başında `if sepet is None: sepet = []` ile yeni liste oluşturun.',
  },
  'py-bare-except': {
    rootCause: 'Çıplak `except:` bloğu `KeyboardInterrupt`, `SystemExit` ve tüm programlama hatalarını (`TypeError`, `NameError`) ayrım yapmadan yakalar.',
    impact: 'Gerçek kod hataları gizlenir ve program Ctrl+C ile bile düzgün sonlandırılamaz.',
    fixHint: 'Mümkünse spesifik istisna türünü (`except (ValueError, ZeroDivisionError) as err:`) yakalayın.',
  },
  'py-swallow-except': {
    rootCause: 'İstisna bloğu yalnızca `pass` içeriyor; hata hiçbir şekilde işlenmiyor veya kaydedilmiyor.',
    impact: 'Başarısız işlemler sessizce devam eder ve veri tutarsızlıklarının bulunmasını zorlaştırır.',
    fixHint: 'Hatayı kaydedin (`logging.warning(...)` / `print(...)`) veya anlamlı bir davranış uygulayın.',
  },
  'py-unsafe-exec': {
    rootCause: '`eval()` veya `exec()` dinamik Python metnini doğrudan çalıştırır.',
    impact: 'Kontrolsüz girdi geldiğinde tam sistem erişimi (RCE) açığına yol açar.',
    fixHint: 'Veri ayrıştırma için `ast.literal_eval()` veya `json.loads()` kullanın.',
  },
  'py-command-injection': {
    rootCause: '`os.system` veya `shell=True` ile işletim sistemi kabuğu üzerinden komut çalıştırılıyor.',
    impact: 'Komut metnine kullanıcı girdisi karışırsa işletim sistemi komut enjeksiyonu (RCE) oluşur.',
    fixHint: '`subprocess.run([komut, arg1], shell=False, check=True)` argüman listesi biçimini kullanın.',
  },
  'py-range-len-off-by-one': {
    rootCause: '`range(len(x) + 1)` döngüsü geçerli son indeks olan `len(x) - 1` sınırını bir adım aşar.',
    impact: 'Son yinelemede `IndexError: list index out of range` hatasıyla program çöker.',
    fixHint: '`range(len(x))` veya doğrudan `for item in x:` yapısını kullanın.',
  },
  'py-is-literal': {
    rootCause: 'Python\'da `is` operatörü değer eşitliğini değil bellek kimliğini karşılaştırır.',
    impact: 'Metin veya sayılarda önbellek/interning farkı nedeniyle beklenmedik `False` sonuçları üretir (`SyntaxWarning`).',
    fixHint: 'Değer karşılaştırmalarında `is` yerine `==`, `is not` yerine `!=` kullanın (yalnızca `None` için `is None`).',
  },
  'py-div-zero': {
    rootCause: 'Sayısal bölme işleminde sabit olarak `0` bölen kullanılmış.',
    impact: 'Çalışma zamanında `ZeroDivisionError` fırlatarak fonksiyonu durdurur.',
    fixHint: 'Böleni kontrol edin ve `0` durumunu açıkça ele alın.',
  },
  'py-sql-fstring': {
    rootCause: 'SQL sorgusu Python f-string (`f"SELECT ... {x}"`) ile oluşturuluyor.',
    impact: 'Değişken değeri doğrudan SQL sözdizimine karışır ve SQL enjeksiyonuna açık kapı bırakır.',
    fixHint: 'Cursor parametreleştirmesi kullanın: `cursor.execute("SELECT ... WHERE id = ?", (user_id,))`.',
  },
  'py-sql-concat': {
    rootCause: 'SQL sorgusu `+` ile metin birleştirilerek kuruluyor.',
    impact: 'SQL enjeksiyonu açığına yol açar.',
    fixHint: 'Parametreli sorgu (`?` veya `%s`) kullanın.',
  },
  'py-hardcoded-secret': {
    rootCause: 'Gizli bilgi/parola Python kodunun içinde sabit dize olarak saklanıyor.',
    impact: 'Kaynak kod sızdığında kimlik bilgileri doğrudan açığa çıkar.',
    fixHint: '`os.environ.get("DEGISKEN_ADI")` ile ortam değişkeninden okuyun.',
  },
  'py-nested-loop-perf': {
    rootCause: 'İç içe döngü ve/veya döngü içinde listede `in` / `not in` araması O(n²) veya O(n³) zaman karmaşıklığı üretiyor.',
    impact: 'Büyük listelerde (ör. 10.000+ eleman) işlem süresi katlanarak büyür ve CPU\'yu kilitler.',
    fixHint: 'İkinci listeyi ve görülen elemanları `set()` yapısına dönüştürerek O(n) zamanına indirin.',
  },
  'py-unused-import': {
    rootCause: 'İçe aktarılan modül kod içinde hiç kullanılmıyor.',
    impact: 'Başlangıç yükünü artırır ve kodun bağımlılık haritasını kirletir.',
    fixHint: 'Kullanılmayan `import` satırını kaldırın.',
  },
  'py-weak-hash': {
    rootCause: 'Python `hashlib.md5` veya `hashlib.sha1` gibi kriptografik olarak kırılmış bir özet fonksiyonu çağrılıyor.',
    impact: 'Çakışma ve kaba kuvvet saldırılarına açıktır; parola saklamak için uygun değildir.',
    fixHint: 'Özet için `hashlib.sha256`, parola için `hashlib.pbkdf2_hmac` / `scrypt` kullanın.',
  },
  'py-pickle-unsafe': {
    rootCause: 'Güvensiz deserializasyon (`pickle.load(s)` veya `SafeLoader` olmayan `yaml.load`) kullanılmış.',
    impact: 'Güvenilmeyen veri okunurken saldırgan tarafından rastgele Python kodu çalıştırılabilir (RCE).',
    fixHint: 'Veri aktarımı için `json.loads()` veya YAML için `yaml.safe_load()` kullanın.',
  },
  'py-assert-security': {
    rootCause: 'Yetki, parola veya rol kontrolü `assert` ifadesine bırakılmış.',
    impact: 'Python `-O` (optimize) bayrağıyla çalıştırıldığında tüm `assert` kontrolleri atlanır ve güvenlik bariyeri tamamen kalkar.',
    fixHint: '`assert` yerine açık `if not ...: raise PermissionError(...)` kullanın.',
  },
  'py-open-without-with': {
    rootCause: '`open()` çağrısı bağlam yöneticisi (`with`) olmadan yapılmış.',
    impact: 'Dosya okuma/yazma sırasında istisna çıkarsa `close()` çalışmaz ve dosya tanıtıcısı (resource leak) açık kalır.',
    fixHint: '`with open(yol, "r", encoding="utf-8") as f:` yapısını kullanın.',
  },
  'py-requests-no-timeout': {
    rootCause: '`requests` HTTP çağrısında `timeout` parametresi belirtilmemiş.',
    impact: 'Yanıt vermeyen veya yavaş bir dış sunucu Python iş parçacığını/sürecini süresiz kilitleyerek hizmet aksamasına (DoS) yol açar.',
    fixHint: '`requests.get(url, timeout=10)` biçiminde makul bir zaman aşımı ekleyin.',
  },
  'py-tempfile-mktemp': {
    rootCause: '`tempfile.mktemp()` dosya adını oluşturur ancak dosyayı atomik olarak açmaz.',
    impact: 'Ad üretimi ile dosya açımı arasındaki zaman aralığında saldırgan sembolik bağ (TOCTOU) yarış durumu oluşturabilir.',
    fixHint: '`with tempfile.NamedTemporaryFile(...) as tmp:` veya `tempfile.mkdtemp()` kullanın.',
  },
  // SQL kuralları
  'sql-select-star': {
    rootCause: '`SELECT *` tablodaki tüm sütunları açıkça belirtmeden getirir.',
    impact: 'Gereksiz ağ/bellek maliyeti yaratır ve şema değişikliklerinde istemci kodunu kırabilir.',
    fixHint: 'Yalnızca ihtiyaç duyulan sütun adlarını açıkça yazın.',
  },
  'sql-null-equality': {
    rootCause: 'SQL üç değerli mantığında `NULL = NULL` sonucu `UNKNOWN` döner; hiçbir satır eşleşmez.',
    impact: 'Beklenen `NULL` satırlar sorgudan kaybolur ve rapor/iş mantığı bozulur.',
    fixHint: '`= NULL` yerine `IS NULL`, `!= NULL` / `<> NULL` yerine `IS NOT NULL` yazın.',
  },
  'sql-delete-without-where': {
    rootCause: '`DELETE FROM` ifadesinde `WHERE` koşulu bulunmuyor.',
    impact: 'Çalıştırıldığında tablodaki TÜM kayıtları geri döndürülemez biçimde siler.',
    fixHint: 'Hedef kayıtları sınırlayan açık bir `WHERE` koşulu ekleyin.',
  },
  'sql-update-without-where': {
    rootCause: '`UPDATE ... SET` ifadesinde `WHERE` koşulu bulunmuyor.',
    impact: 'Çalıştırıldığında tablodaki TÜM satırları aynı değerle günceller.',
    fixHint: 'Güvenli bir `WHERE` koşulu ekleyin.',
  },
  'sql-groupby-missing-column': {
    rootCause: 'ANSI SQL (PostgreSQL, MySQL `ONLY_FULL_GROUP_BY`, Oracle) standardında `SELECT` listesindeki tüm toplama dışı sütunlar `GROUP BY` içinde yer almalıdır.',
    impact: 'Sorgu veritabanında `ERROR: column must appear in the GROUP BY clause` hatasıyla reddedilir.',
    fixHint: 'Eksik sütunu `GROUP BY` listesine ekleyin veya uygun bir toplama fonksiyonu (`MAX`, `MIN`, `ANY_VALUE`) kullanın.',
  },
  'sql-orderby-non-grouped': {
    rootCause: '`GROUP BY` kullanan sorguda `ORDER BY` ifadesi gruplanmamış/toplanmamış bir sütuna başvuruyor.',
    impact: 'Hangi satırın tarih/değerinin sıralama ölçütü olacağı belirsizdir; katı SQL motorlarında sorgu hata verir.',
    fixHint: '`ORDER BY MAX(sütun)` gibi toplama ifadesi veya `GROUP BY` içindeki bir sütun/alias kullanın.',
  },
  // Sezgisel kurallar (C / PHP / vb.)
  'heur-c-buffer': {
    rootCause: 'Sınır kontrolü yapmayan güvensiz C bellek/metin fonksiyonu (`gets`, `strcpy`, `strcat`, `sprintf`) kullanılmış.',
    impact: 'Girdi tampon boyutunu aşarsa yığın/bellek taşması (buffer overflow) ve uzaktan kod çalıştırma riski oluşur.',
    fixHint: '`fgets`, `strncpy`, `strncat` veya `snprintf` gibi boyut sınırlı alternatifleri kullanın.',
  },
  'heur-php-sqli': {
    rootCause: 'PHP süper küresel girdisi (`$_GET`/`$_POST`/`$_REQUEST`) doğrudan SQL sorgu metnine yerleştirilmiş.',
    impact: 'Doğrudan SQL enjeksiyonu açığına yol açar.',
    fixHint: 'PDO veya mysqli prepared statements (`$stmt->prepare` + `execute`) kullanın.',
  },
  'heur-sql-concat': {
    rootCause: 'SQL sorgusu dinamik metin birleştirmeyle oluşturuluyor.',
    impact: 'SQL enjeksiyonu riski doğurur.',
    fixHint: 'Parametreli sorgu kullanın.',
  },
  'heur-xss-html': {
    rootCause: 'Ham HTML enjeksiyon riski taşıyan DOM API kullanımı tespit edildi.',
    impact: 'XSS saldırısına zemin hazırlayabilir.',
    fixHint: 'Düz metin için `textContent` veya güvenilir sanitization kullanın.',
  },
  'heur-hardcoded-secret': {
    rootCause: 'Kaynak kodda sabit parola/anahtar dizesi bulundu.',
    impact: 'Kimlik bilgileri sızabilir.',
    fixHint: 'Ortam değişkeni kullanın.',
  },
};

function enrichTypeScriptRule(item: StaticEvidenceItem): RuleKnowledge {
  const code = item.ruleId.toUpperCase();
  if (code === 'TS2322' || code === 'TS2345') {
    if (/undefined|null/i.test(item.evidence)) {
      return {
        rootCause: `Opsiyonel veya null/undefined olabilen değer, katı tip bekleyen yere kontrolsüz atanmış (${item.evidence}).`,
        impact: 'Çalışma zamanında `undefined` ile aritmetik işlem yapılırsa `NaN`, özellik okunursa `TypeError` oluşur.',
        fixHint: 'Nullish coalescing (`?? 0` veya uygun varsayılan) ya da açık `if (x !== undefined)` kontrolü ekleyin.',
      };
    }
    if (/string.*number|number.*string/i.test(item.evidence)) {
      return {
        rootCause: `String döndüren bir ifade (ör. \`.toFixed(2)\`) sayı (\`number\`) bekleyen konuma döndürülmüş veya atanmış.`,
        impact: 'Çağıran kod dönüş değerini `+` ile toplarsa matematiksel toplama yerine metin birleştirme yapar.',
        fixHint: 'Sayısal dönüş gerekiyorsa `Number(...)` ile dönüştürün veya dönüş tipini `string` olarak güncelleyin.',
      };
    }
    return {
      rootCause: `TypeScript tip uyuşmazlığı: ${item.evidence}`,
      impact: 'Derleme başarısız olur ve çalışma zamanında beklenmeyen veri biçimi hatalarına zemin hazırlar.',
      fixHint: 'İfade veya fonksiyon imzasındaki tipleri birbiriyle uyumlu hâle getirin.',
    };
  }
  if (code === 'TS18048' || code === 'TS2532' || code === 'TS2531') {
    return {
      rootCause: `Değer çalışma zamanında \`undefined\` veya \`null\` olabilecekken doğrudan erişilmiş.`,
      impact: 'Eksik veri durumunda `TypeError: Cannot read properties of undefined` veya `NaN` üretir.',
      fixHint: 'Optional chaining (`?.`) ve nullish coalescing (`??`) ile güvenli erişim sağlayın.',
    };
  }
  if (code === 'TS2339') {
    return {
      rootCause: `Nesnenin tip tanımında bulunmayan bir özellik adı kullanılmış.`,
      impact: 'Derleme durur; JavaScript karşılığında bu erişim `undefined` döner.',
      fixHint: 'Özellik adındaki yazım hatasını düzeltin veya interface/type tanımına ekleyin.',
    };
  }
  if (code === 'TS2304') {
    return {
      rootCause: 'Tanımlanmamış veya içe aktarılmamış bir tanımlayıcı kullanılmış.',
      impact: 'Derleme ve çalışma zamanı `ReferenceError` ile çöker.',
      fixHint: 'Eksik değişken/import tanımını ekleyin.',
    };
  }
  return {
    rootCause: `TypeScript derleyicisi (${item.ruleId}) tip güvenliği ihlali tespit etti.`,
    impact: 'Kod katı tip denetiminden geçmez ve çalışma zamanı hatalarına açıktır.',
    fixHint: 'Bildirilen satırdaki tip sözleşmesini doğrulayın ve eksik koruma ekleyin.',
  };
}

function matchesFocus(item: StaticEvidenceItem, focus: AnalysisFocus): boolean {
  if (focus === 'all') return true;
  if (focus === 'security') return item.category === 'security';
  if (focus === 'performance') return item.category === 'performance' || item.ruleId === 'deep-nesting';
  // focus === 'bugs'
  return (
    item.category === 'bug' ||
    item.category === 'syntax' ||
    item.category === 'type' ||
    item.category === 'logic'
  );
}

function buildCausalChains(findings: RootCauseFinding[]): string[] {
  const chains: string[] = [];
  const byRule = (pred: (f: RootCauseFinding) => boolean) => findings.filter(pred);

  const offByOne = byRule((f) => /sınır taşması|off-by-one/i.test(f.title));
  const assignment = byRule((f) => /atama/i.test(f.title));
  const loose = byRule((f) => /gevşek eşitlik/i.test(f.title));
  const sqli = byRule((f) => /sql enjeksiyon/i.test(f.title));
  const secret = byRule((f) => /sabitlenmiş|parola|anahtar/i.test(f.title));
  const emptyCatch = byRule((f) => /boş catch|yutan/i.test(f.title));
  const xss = byRule((f) => /xss|innerhtml/i.test(f.title));
  const tsUndefined = byRule((f) => /undefined|null|TS2322|TS18048/i.test(`${f.title} ${f.evidence}`));
  const tsReturn = byRule((f) => /toFixed|string.*number/i.test(`${f.title} ${f.evidence}`));
  const pyMutable = byRule((f) => /değişken varsayılan/i.test(f.title));
  const pyBareExcept = byRule((f) => /çıplak except/i.test(f.title));
  const sqlGroupBy = byRule((f) => /GROUP BY/i.test(f.title));
  const sqlOrderBy = byRule((f) => /ORDER BY/i.test(f.title));

  if (offByOne.length > 0 && assignment.length > 0) {
    chains.push(
      `${offByOne[0].id} (sınır taşması) → son yinelemede undefined erişimi ve TypeError/NaN riski; buna ek olarak ${assignment[0].id} (koşulda atama) indirim/kontrol dalını her zaman yanlış çalıştırır.`
    );
  } else if (offByOne.length > 0) {
    chains.push(
      `${offByOne[0].id} (Satır ${offByOne[0].line}) → dizi sonunun 1 adım dışına erişim → undefined / TypeError veya NaN sonucu.`
    );
  }

  if (assignment.length > 0 && loose.length > 0) {
    chains.push(
      `${assignment[0].id} değişkeni koşul içinde değiştirir; ardından gelen ${loose[0].id} gevşek eşitlik kontrolü örtük tip dönüşümü nedeniyle hatalı dalı gizleyebilir.`
    );
  }

  if (sqli.length > 0 && emptyCatch.length > 0) {
    chains.push(
      `${sqli[0].id} (SQL enjeksiyonu) + ${emptyCatch[0].id} (boş catch) → sömürü/sözdizimi hataları sessizce yutularak izleme ve alarm sistemlerinden gizlenir.`
    );
  }

  if (secret.length > 0 && sqli.length > 0) {
    chains.push(
      `${secret[0].id} (sabitlenmiş kimlik bilgisi) ve ${sqli[0].id} (SQLi) birlikte hem kaynak kod hem de veritabanı katmanında kritik yetki aşımı riski doğurur.`
    );
  }

  if (xss.length > 0) {
    chains.push(
      `${xss[0].id} (Satır ${xss[0].line}) → güvenilmeyen kullanıcı verisi doğrudan HTML olarak yorumlanır → tarayıcıda rastgele betik yürütme (XSS).`
    );
  }

  if (tsUndefined.length > 0 && tsReturn.length > 0) {
    chains.push(
      `${tsUndefined[0].id} (kontrolsüz undefined) → aritmetik işlemde NaN üretir; ${tsReturn[0].id} (string dönüşü) bu hatayı metin tipine çevirerek çağıran koda taşır.`
    );
  }

  if (pyMutable.length > 0) {
    chains.push(
      `${pyMutable[0].id} (Satır ${pyMutable[0].line}) → fonksiyon tanımında tek liste nesnesi oluşturulur → farklı kullanıcı/çağrı verileri birbirine karışır.`
    );
  }

  if (pyBareExcept.length > 0) {
    chains.push(
      `${pyBareExcept[0].id} (Satır ${pyBareExcept[0].line}) → gerçek tip/bölme hatalarını ve sistem sinyallerini sessizce yakalayarak kök nedeni gizler.`
    );
  }

  if (sqlGroupBy.length > 0 && sqlOrderBy.length > 0) {
    chains.push(
      `${sqlGroupBy[0].id} (eksik GROUP BY) + ${sqlOrderBy[0].id} (gruplanmamış ORDER BY) → sorgu katı SQL motorlarında yürütme öncesi reddedilir.`
    );
  }

  const cmdInj = byRule((f) => /komut enjeksiyon|os\.system/i.test(f.title));
  const protoPol = byRule((f) => /prototip kirliliği/i.test(f.title));
  const weakCrypto = byRule((f) => /zayıf (kriptografik )?özet|math\.random/i.test(f.title));
  const switchBug = byRule((f) => /eksik `break`|tekrarlanan `case`/i.test(f.title));
  const perfLookup = byRule((f) => /O\(n²\)/i.test(f.title));

  if (cmdInj.length > 0) {
    chains.push(
      `${cmdInj[0].id} (Satır ${cmdInj[0].line}) → doğrulanmamış girdi işletim sistemi kabuğuna iletilir → uzaktan kod çalıştırma (RCE) riski.`
    );
  }
  if (protoPol.length > 0) {
    chains.push(
      `${protoPol[0].id} (Satır ${protoPol[0].line}) → Object.prototype bozulur → uygulamadaki tüm nesne özellik kontrolleri aşılabilir.`
    );
  }
  if (weakCrypto.length > 0) {
    chains.push(
      `${weakCrypto[0].id} (Satır ${weakCrypto[0].line}) → zayıf kriptografi/tahmin edilebilir rastgelelik → kimlik doğrulama ve özet bütünlüğü risk altında.`
    );
  }
  if (switchBug.length > 0) {
    chains.push(
      `${switchBug[0].id} (Satır ${switchBug[0].line}) → switch kontrol akışı hatalı dallanır ve yanlış iş kuralı çalışır.`
    );
  }
  if (perfLookup.length > 0) {
    chains.push(
      `${perfLookup[0].id} (Satır ${perfLookup[0].line}) → girdi büyüdükçe O(n²) tarama süresi katlanarak artar.`
    );
  }

  return chains;
}

export function runLocalA2RootCause(
  code: string,
  a1Output: A1Output,
  focus: AnalysisFocus = 'all'
): A2Output {
  const lines = code.split('\n');
  const dismissedStaticFindings: A2Output['dismissedStaticFindings'] = [];
  const findings: RootCauseFinding[] = [];
  const seenKeys = new Set<string>();

  for (const item of a1Output.findings) {
    const lineText = lines[item.line - 1] ?? '';

    // Yanlış pozitif eleme kuralları
    if (item.ruleId === 'legacy-var' && focus !== 'all') {
      dismissedStaticFindings.push({
        staticId: item.id,
        reason: `Seçili odak (${focus}) kapsamında 'var' kullanımı kritik bir hata değil, stil/bakım tercihidir.`,
      });
      continue;
    }

    if (
      item.ruleId === 'unused-variable' &&
      /^\s*(const|let|var)\s+_[a-zA-Z0-9_]*\b/.test(lineText)
    ) {
      dismissedStaticFindings.push({
        staticId: item.id,
        reason: 'Değişken adı "_" önekiyle bilinçli olarak kullanılmıyor işaretlenmiş.',
      });
      continue;
    }

    if (item.ruleId === 'loose-equality' && /[!=]=\s*null\b/.test(lineText)) {
      dismissedStaticFindings.push({
        staticId: item.id,
        reason: 'null ve undefined birlikte kontrol edildiği için bilinçli gevşek eşitlik kabul edildi.',
      });
      continue;
    }

    if (item.ruleId === 'sql-select-star' && focus === 'security') {
      dismissedStaticFindings.push({
        staticId: item.id,
        reason: 'Güvenlik odağında SELECT * tek başına enjeksiyon açığı değildir; performans/veri kapsamı uyarısı olarak ertelendi.',
      });
      continue;
    }

    if (!matchesFocus(item, focus)) {
      dismissedStaticFindings.push({
        staticId: item.id,
        reason: `Kullanıcının seçtiği "${focus}" analiz odağı dışında kaldığı için bu raporda elendi.`,
      });
      continue;
    }

    // Aynı satır + aynı kural tekrarlarını birleştir
    const dedupeKey = `${item.line}:${item.ruleId}`;
    if (seenKeys.has(dedupeKey)) {
      continue;
    }
    seenKeys.add(dedupeKey);

    const knowledge = item.ruleId.startsWith('TS')
      ? enrichTypeScriptRule(item)
      : RULE_KNOWLEDGE[item.ruleId] ?? {
          rootCause: item.evidence,
          impact: 'İlgili kod parçası beklenmeyen çalışma zamanı veya bakım sorununa yol açabilir.',
          fixHint: 'İlgili satırdaki kontrol akışını ve veri doğrulamasını gözden geçirin.',
        };

    const id = `F${findings.length + 1}`;
    findings.push({
      id,
      title: item.title,
      severity: item.severity,
      category: item.category,
      line: item.line,
      endLine: item.endLine,
      evidence: `${item.evidence}${item.snippet ? ` — Kod: \`${item.snippet}\`` : ''}`,
      rootCause: knowledge.rootCause,
      impact: knowledge.impact,
      relatedFindingIds: [],
      confidence: item.isDeterministic ? item.confidence : 'low',
      sourceStaticIds: [item.id],
    });
  }

  // Aynı kategori veya aynı fonksiyon içindeki bulguları birbirine bağla
  for (let i = 0; i < findings.length; i++) {
    for (let j = i + 1; j < findings.length; j++) {
      const a = findings[i];
      const b = findings[j];
      if (a.category === b.category || Math.abs(a.line - b.line) <= 10) {
        if (a.category === 'security' && b.category === 'security') {
          a.relatedFindingIds.push(b.id);
          b.relatedFindingIds.push(a.id);
        } else if (
          (a.category === 'bug' || a.category === 'logic' || a.category === 'type') &&
          (b.category === 'bug' || b.category === 'logic' || b.category === 'type')
        ) {
          a.relatedFindingIds.push(b.id);
          b.relatedFindingIds.push(a.id);
        }
      }
    }
  }

  const causalChains = buildCausalChains(findings);

  const criticalCount = findings.filter((f) => f.severity === 'critical').length;
  const highCount = findings.filter((f) => f.severity === 'high').length;

  let summary: string;
  if (findings.length === 0) {
    summary = `Yerel A1/A2 analizi ${a1Output.metrics.detectedLanguage} kodunda kural tabanlı bir sorun bulmadı${dismissedStaticFindings.length > 0 ? ` (${dismissedStaticFindings.length} düşük öncelikli uyarı elendi)` : ''}. Not: Yerel motor, açık uçlu iş mantığı niyetini değil deterministik AST/tip/kural hatalarını doğrular.`;
  } else {
    const parts: string[] = [];
    if (criticalCount > 0) parts.push(`${criticalCount} kritik`);
    if (highCount > 0) parts.push(`${highCount} yüksek`);
    const detail = parts.length > 0 ? ` (${parts.join(', ')})` : '';
    summary = `Yerel analiz motoru ${a1Output.metrics.detectedLanguage} kodunda ${findings.length} kök neden bulgusu${detail} tespit etti ve ${causalChains.length} neden-sonuç zinciri kurdu${dismissedStaticFindings.length > 0 ? `; ${dismissedStaticFindings.length} uyarı yanlış pozitif/kapsam dışı olarak elendi` : ''}.`;
  }

  return {
    summary,
    findings,
    dismissedStaticFindings,
    causalChains,
  };
}

/**
 * Sıfır API ile çalışan deterministik Türkçe kod soru-cevap yanıtlayıcısı.
 */
export function answerQuestionLocally(params: {
  code: string;
  question: string;
  a1Output: A1Output;
  a2Output: A2Output;
  contextSummary?: string;
}): string {
  const { code, question, a1Output, a2Output } = params;
  const q = question.toLocaleLowerCase('tr-TR');
  const lines = code.split('\n');

  // 1) Belirli bir satır numarası sorulmuş mu? ("satır 12", "12. satır", "line 12")
  const lineMatch = q.match(/(?:satır|satir|line)\s*(\d+)|(\d+)\s*\.\s*(?:satır|satir)/i);
  if (lineMatch) {
    const lineNo = Number(lineMatch[1] || lineMatch[2]);
    if (lineNo >= 1 && lineNo <= lines.length) {
      const codeLine = lines[lineNo - 1].trim();
      const matching = a2Output.findings.filter((f) => f.line === lineNo);
      if (matching.length > 0) {
        return [
          `Satır ${lineNo}: \`${codeLine}\``,
          ...matching.map(
            (f) =>
              `\n• **${f.id} — ${f.title}** (${f.severity}, güven: ${f.confidence})\n  Kök neden: ${f.rootCause}\n  Etki: ${f.impact}`
          ),
          '\n(Yanıt yerel deterministik AST/kural motoruyla üretildi; Gemini API kullanılmadı.)',
        ].join('\n');
      }
      return `Satır ${lineNo} (\`${codeLine}\`) için yerel AST/kural motoru doğrudan bir hata tespit etmedi.\n\nToplam ${a2Output.findings.length} bulgu diğer satırlarda bulunuyor.${a2Output.findings.length > 0 ? ' En önemlileri: ' + a2Output.findings.slice(0, 3).map((f) => `Satır ${f.line} (${f.title})`).join(', ') + '.' : ''}`;
    }
  }

  // 2) Konu bazlı eşleşme
  const topicMatchers: Array<{ re: RegExp; pred: (f: RootCauseFinding) => boolean; fallback?: string }> = [
    {
      re: /\bnan\b|undefined|off-by-one|sınır taş|dizi|for\b|döngü|dongu/,
      pred: (f) => /off-by-one|sınır taş|TS2322|TS18048|undefined|NaN|sıfıra böl/i.test(`${f.title} ${f.rootCause} ${f.impact}`),
    },
    {
      re: /sql|enjek|injection|sorgu|select|group by|order by|null/,
      pred: (f) => /sql|GROUP BY|ORDER BY|NULL|DELETE|UPDATE/i.test(`${f.title} ${f.rootCause}`),
    },
    {
      re: /xss|innerhtml|html|document\.write|güvenlik|guvenlik|açık|acik|parola|secret|şifre|sifre/,
      pred: (f) => f.category === 'security',
    },
    {
      re: /tip|type|typescript|tsc|tofixed/,
      pred: (f) => f.category === 'type' || /toFixed|TS\d+/i.test(`${f.title} ${f.evidence}`),
    },
    {
      re: /mutable|varsayılan|varsayilan|sepet=\[\]|python|except/,
      pred: (f) => /mutable|varsayılan|except|range|is /i.test(`${f.title} ${f.rootCause}`),
    },
    {
      re: /performans|yavaş|yavas|o\(n|karmaşık|karmasik|döngü/,
      pred: (f) => f.category === 'performance',
    },
  ];

  for (const matcher of topicMatchers) {
    if (matcher.re.test(q)) {
      const matched = a2Output.findings.filter(matcher.pred);
      if (matched.length > 0) {
        return [
          `Sorunuzla eşleşen ${matched.length} yerel bulgu (${a1Output.metrics.detectedLanguage}):`,
          ...matched.map((f) => {
            const rule = a1Output.findings.find((s) => f.sourceStaticIds.includes(s.id))?.ruleId ?? '';
            const hint = rule ? (RULE_KNOWLEDGE[rule]?.fixHint ?? '') : '';
            return `\n• **${f.id} (Satır ${f.line}) — ${f.title}**\n  Kök neden: ${f.rootCause}\n  Etki: ${f.impact}${hint ? `\n  Önerilen düzeltme: ${hint}` : ''}`;
          }),
          '\n(Yerel kural/AST motoru yanıtı — API anahtarı kullanılmadı.)',
        ].join('\n');
      }
    }
  }

  // 3) Genel "neden / özet / nasıl düzelt / hata ne" sorusu
  if (a2Output.findings.length === 0) {
    return `Yerel motor ${a1Output.metrics.detectedLanguage} kodunda (${a1Output.metrics.parsersUsed.join(', ')}) bilinen bir sözdizimi, tip, mantık veya güvenlik kuralı ihlali bulmadı.\n\nSınır notu: Yerel mod açık uçlu iş mantığını veya gereksinim hatalarını anlayamaz; yalnızca deterministik kurallar ve izole testlerle doğrulama yapar.`;
  }

  const linesOut = [
    `Yerel analiz özeti (${a1Output.metrics.detectedLanguage} · ${a2Output.findings.length} bulgu):`,
    ...a2Output.findings.slice(0, 6).map((f) => {
      const rule = a1Output.findings.find((s) => f.sourceStaticIds.includes(s.id))?.ruleId ?? '';
      const hint = rule
        ? (RULE_KNOWLEDGE[rule]?.fixHint ?? (rule.startsWith('TS') ? enrichTypeScriptRule({
            id: '', ruleId: rule, analyzer: 'tsc_typecheck', title: f.title, severity: f.severity, category: f.category, line: f.line, snippet: '', evidence: f.evidence, confidence: f.confidence, isDeterministic: true,
          }).fixHint : ''))
        : '';
      return `\n• **${f.id} (Satır ${f.line}) — ${f.title}**\n  Kök neden: ${f.rootCause}${hint ? `\n  Çözüm: ${hint}` : ''}`;
    }),
  ];

  if (a2Output.causalChains.length > 0) {
    linesOut.push('\nNeden-sonuç zinciri:');
    a2Output.causalChains.slice(0, 3).forEach((c) => linesOut.push(`- ${c}`));
  }

  linesOut.push(
    '\nBelirli bir satır hakkında sormak için "Satır 18 neden hatalı?" gibi yazabilirsiniz. (Yerel kural/AST motoru yanıtı — API kullanılmadı.)'
  );
  return linesOut.join('\n');
}
