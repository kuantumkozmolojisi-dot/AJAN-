/**
 * Gerçekçi Hatalı Kod Örnekleri
 *
 * Seviye 2'deki AST, TypeScript tip denetimi, Python AST, güvenlik ve
 * izole çalıştırma yeteneklerini test etmek için hazırlanmıştır.
 */

import type { CodeSample } from '../types';

export const CODE_SAMPLES: CodeSample[] = [
  {
    id: 'js-checkout-bugs',
    title: 'JavaScript Sepet ve İndirim Mantık Hatası',
    language: 'JavaScript',
    summary: 'Sınır taşması (off-by-one), koşulda atama ve gevşek eşitlik içerir.',
    code: `function sepetToplamiHesapla(urunler, indirimKodu) {
  var toplam = 0;
  for (let i = 0; i <= urunler.length; i++) {
    toplam += urunler[i].fiyat * urunler[i].adet;
  }

  if (indirimKodu = "YAZ20") {
    toplam = toplam * 0.8;
  }

  if (toplam == 0) {
    return 0;
  }

  return toplam;
}

const sepet = [
  { ad: "Klavye", fiyat: 1200, adet: 1 },
  { ad: "Fare", fiyat: 450, adet: 2 }
];
console.log("Toplam:", sepetToplamiHesapla(sepet, ""));`,
  },
  {
    id: 'ts-type-errors',
    title: 'TypeScript Tip ve Null Güvenliği Hatası',
    language: 'TypeScript',
    summary: 'Gerçek tsc --noEmit tip hataları ve kontrolsüz undefined erişimi içerir.',
    code: `interface Kullanici {
  id: number;
  ad: string;
  indirimOrani?: number;
}

function fiyatHesapla(fiyat: number, kullanici: Kullanici): number {
  const oran: number = kullanici.indirimOrani;
  const sonuc = fiyat * (1 - oran);
  return sonuc.toFixed(2);
}

const u: Kullanici = { id: 1, ad: "Deniz" };
console.log(fiyatHesapla(200, u));`,
  },
  {
    id: 'node-security-audit',
    title: 'Node.js SQL Enjeksiyonu ve XSS Açığı',
    language: 'JavaScript',
    summary: 'SQL enjeksiyonu, sabitlenmiş parola, boş catch ve innerHTML XSS içerir.',
    code: `const DB_PASSWORD = "SuperSecretPassword123!";

async function kullaniciGetir(db, kullaniciAdi, sifre) {
  try {
    const query = "SELECT id, email, role FROM users WHERE username = '" + kullaniciAdi + "' AND password = '" + sifre + "'";
    const sonuc = await db.query(query);
    return sonuc.rows[0];
  } catch (err) {
  }
}

function htmlProfilOlustur(kullanici) {
  const el = document.getElementById("profil");
  el.innerHTML = "<h2>Hoş geldin, " + kullanici.ad + "</h2>";
}`,
  },
  {
    id: 'python-subtle-bugs',
    title: 'Python AST & Mantık Hatası',
    language: 'Python',
    summary: 'Değişken varsayılan argüman, çıplak except ve O(n²) tekrar kontrolü içerir.',
    code: `def siparis_ekle(urun, sepet=[]):
    sepet.append(urun)
    return sepet

def ortak_elemanlari_bul(liste_a, liste_b):
    sonuc = []
    for a in liste_a:
        for b in liste_b:
            if a == b and a not in sonuc:
                sonuc.append(a)
    return sonuc

def sayiyi_oku(metin):
    try:
        return 100 / int(metin)
    except:
        return None`,
  },
  {
    id: 'sql-only-limitation',
    title: 'SQL (Yerel AST Olmayan Dil Örneği)',
    language: 'SQL',
    summary: 'Destek kapsamının dürüstçe raporlandığını ve derin SQL analizini test eder.',
    code: `SELECT u.id, u.email, SUM(o.total) AS toplam_harcama
FROM users u
JOIN orders o ON o.user_id = u.id
WHERE u.status = 'active'
GROUP BY u.id
HAVING toplam_harcama > 1000
ORDER BY o.created_at DESC;`,
  },
];
