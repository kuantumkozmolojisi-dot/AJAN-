# Firestore Güvenlik Spesifikasyonu (Phase 0 TDD)

## 1. Veri Değişmezleri (Invariants)
1. Tüm belge erişimleri doğrulanmış kimlik (`request.auth != null && request.auth.token.email_verified == true`) gerektirir; varsayılan kural her yolu kapatır.
2. Kullanıcı profil verileri (`users/{userId}`) PII içerir; yalnızca `request.auth.uid == userId` tarafından tekil `get`, `create` ve sınırlı `update` yapılabilir (`list` yasaktır).
3. Çalışma alanları (`/users/{userId}/workspaces/{workspaceId}`) yalnızca `request.auth.uid == userId` ve `ownerId == request.auth.uid` eşleşmesiyle oluşturulup yönetilebilir.
4. Dosyalar (`/users/{userId}/workspaces/{workspaceId}/files/{fileId}`) üst çalışma alanının `ownerId == request.auth.uid` olduğunu `get(...)` Master Gate ile doğrulamadan yazılamaz/okunamaz.
5. `ownerId`, `uid`, `id`, `workspaceId`, `path` ve `createdAt` alanları oluşturma sonrasında değiştirilemez (`immutable`); tüm `createdAt`/`updatedAt` zaman damgaları `request.time` olmak zorundadır.

## 2. Reddedilecek Saldırı Yükleri (Dirty Dozen)
1. Kimliksiz okuma/yazma (`request.auth == null`) -> `PERMISSION_DENIED`
2. Doğrulanmamış e-posta ile yazma (`email_verified: false`) -> `PERMISSION_DENIED`
3. Başka kullanıcının profiline `get` veya `list` isteği (`userId != request.auth.uid`) -> `PERMISSION_DENIED`
4. Profilde sahte `role: "admin"` gölge alanı (`hasOnly` dışı alan) -> `PERMISSION_DENIED`
5. `ownerId` alanını başka bir kullanıcı ID'siyle gönderme -> `PERMISSION_DENIED`
6. Çalışma alanı `id` içine 1KB+ geçersiz karakter/slug enjeksiyonu -> `PERMISSION_DENIED`
7. Üst çalışma alanı olmadan yetim dosya oluşturma (`exists == false`) -> `PERMISSION_DENIED`
8. Sahte geçmiş tarihli `createdAt` / `updatedAt` gönderme (`!= request.time`) -> `PERMISSION_DENIED`
9. Güncellemede değişmez `ownerId` veya `createdAt` alanını değiştirme -> `PERMISSION_DENIED`
10. Dosya içeriği boyut sınırını (`> 262144` bayt) aşan yük -> `PERMISSION_DENIED`
11. Dosya güncellemesinde `path` veya `workspaceId` değiştirme -> `PERMISSION_DENIED`
12. Liste sorgusunu sahip filtresi olmadan çalıştırma -> `PERMISSION_DENIED`
