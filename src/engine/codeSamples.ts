/**
 * Gerçekçi Hatalı Kod Örnekleri
 *
 * Kullanıcının analiz ajanının yeteneklerini hemen test edebilmesi için
 * farklı dillerde gerçek güvenlik, mantık ve performans hataları içerir.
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
    id: 'node-security-audit',
    title: 'Node.js SQL Enjeksiyonu ve Güvenlik Açığı',
    language: 'JavaScript',
    summary: 'SQL enjeksiyonu, sabitlenmiş parola ve boş hata yakalama bloğu içerir.',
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
    title: 'Python Değişken Varsayılan Argüman & Performans',
    language: 'Python',
    summary: 'Mutable default argument, çıplak except ve O(n²) tekrar kontrolü içerir.',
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
    id: 'ts-async-race',
    title: 'TypeScript Asenkron ve JSON Hatası',
    language: 'TypeScript',
    summary: 'Eksik hata kontrolü, kontrolsüz JSON.parse ve yarış durumu örneği.',
    code: `interface Kullanici {
  id: number;
  ad: string;
}

const cache: Record<number, Kullanici> = {};

async function kullaniciYukle(id: number): Promise<Kullanici> {
  const yanit = await fetch("/api/users/" + id);
  const ham = await yanit.text();
  const veri = JSON.parse(ham);
  cache[id] = veri;
  return veri;
}

function kullanicilariGuncelle(idListesi: number[]) {
  idListesi.forEach(async (id) => {
    const k = await kullaniciYukle(id);
    console.log(k.ad.toUpperCase());
  });
}`,
  },
];
