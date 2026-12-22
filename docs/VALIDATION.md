# Güncel doğrulama

[Veri denetimi](DATASET_7200_AUDIT.md) · [Model sonuçları](RESULTS_7200.md)

Eski deneylerin kayıtları Git geçmişinde saklanır.

## Figma arayüz güncellemesi — 11 Aralık 2026

- `npm run build --prefix frontend`: TypeScript kontrolü ve Vite üretim derlemesi geçti.
- Masaüstü (1440 px) ve mobil (390 px) yerleşimleri tarayıcıda incelendi; yatay taşma görülmedi. Figma simgeleri yerel dosyalardan, özgün boyutlarıyla yükleniyor. Temsili sınıf görüntüleri doğru kartlarda ve `object-fit: contain` ile gösteriliyor.
- Yerel API ile temsili görüntü seçimi, dosya boyutları, analiz bekleme durumu, iki modelin gerçek sonuçları, Grad-CAM sekmesi, model seçimi ve saydamlık kontrolü doğrulandı.
- Rapor önizlemesi, açık kullanıcı eylemiyle IndexedDB kaydı, sayfa yenilenince kaydın korunması, dosya/tarih filtresi ve kaydı yeniden açma doğrulandı. Silme düğmesi uygulandı; bu turda tarayıcıdan silme testi yapılmadı.
- PDF endpointi aynı örnek görüntü için HTTP 200 ve 93.741 bayt yanıt verdi. PDF şablonu bu güncellemede değiştirilmedi.
- Karşılaştırmadaki test/doğrulama sekmeleri ve eksik ölçümlerin boş gösterilmesi doğrulandı. Eğitim arşivi ve grafikler korundu; kapalı bölümde grafiklerin oluşturulması engellendi. Son tarayıcı kontrolünde konsol hata/uyarı kaydı yok.
- Yerel dosya seçicisi otomasyon testi tamamlanamadı; örnek dosya akışı uçtan uca doğrulandı. Tam Python test paketi bu turda tamamlanmadı; önceki doğrulama kayıtları güncel test sonucu olarak sunulmaz.
