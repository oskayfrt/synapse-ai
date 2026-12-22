# Yeni veri seti denetimi — 11 Aralık 2026

Kaynak: kullanıcının `Downloads/archive.zip` dosyası. Kaynak web sayfası ve hasta kimlikleri henüz sağlanmadı. Orijinal dosya ve eski veri/model klasörleri değiştirilmedi.

Ham veri 7.200 görüntü içeriyor: dört sınıfın her birinde 1.400 Training ve 400 Testing. Görüntü çözme hatası bulunmadı.

## Eğitim–test örtüşmesi

Dosya SHA-256 karşılaştırmasında Training ile Testing arasında aynı dosya yok. Ancak **çözülmüş RGB piksel hashinde 111 ortak grup** var: 115 Training ve 114 Testing görüntüsü bu gruplarda yer alıyor. Farklı dosya içeriği, farklı görüntü içeriği anlamına gelmiyor.

Yakın benzerlik dahil tüm bileşenlerde 462 grup iki kaynak bölümüne uzanıyor. Bu gruplarda 993 Training ve 606 Testing görüntüsü var. Bunlar benzersiz hasta sayısı değildir. Yakın benzerlik ölçütü 64-bit dHash uzaklığı ≤4 ve 32×32 gri görüntü MAE ≤0,025; bileşenler geçişli olarak birleştiriliyor. Benzer görünüşlü farklı görüntüler de gruplanabileceğinden yöntem muhafazakâr bir sezgiseldir.

Tüm arşivde 187 dosya tekrarı fazlası, 322 piksel tekrarı fazlası ve 3.739 yakın çift saptandı. Yakın çift sayısı birebir tekrarları da içerir; ayrı görüntü sayısı değildir.

## Yeni deneyde kullanılacak bölmeler

Test grubuyla örtüşen Training üyeleri çıkarıldı. Etiket çelişkili bileşenlerdeki örnekler hiçbir sınıfa yeniden atanmadı. Toplam **1.009 görüntü dışlandı**:

- 953 Training görüntüsü: test ile aynı benzerlik bileşeninde.
- 45 Training ve 11 Testing görüntüsü: etiket çelişkili bileşende.

| Bölüm | Glioma | Meningioma | Tümör yok | Hipofiz | Toplam |
|---|---:|---:|---:|---:|---:|
| Eğitim | 939 | 941 | 619 | 952 | 3.451 |
| Model seçimi | 125 | 126 | 83 | 127 | 461 |
| Kalibrasyon için ayrılan | 94 | 94 | 62 | 95 | 345 |
| Eşik belirleme | 94 | 94 | 62 | 95 | 345 |
| Son test | 395 | 394 | 400 | 400 | 1.589 |
| **Toplam** | **1.647** | **1.649** | **1.226** | **1.669** | **6.191** |

Bu temizlenmiş sürüm tam dengeli değildir. Eğitimde kullanılacak sınıf dağılımı açıkça raporlanır; eşit sayıya ulaşmak için örnek çoğaltılmaz veya test görüntüsü eğitime taşınmaz. Bir benzerlik bileşeni iki manifest bölümünde yer almaz. Test içindeki tekrarlar korunur ve aynı grupta raporlanır; bootstrap grup düzeyinde yapılır.

1.589 test görüntüsü, kaynağın 1.600 Testing görüntüsünden 11 çelişkili örnek çıkarılarak elde edildi. Bu, değiştirilmemiş 1.600 görüntülük test ayrımı olarak sunulmamalıdır. Özgün/resmî veya hasta düzeyinde bağımsız test olduğu doğrulanmış değildir.

## Paket ve eğitim

`output/colab/synapse-7200-data.zip` ham 7.200 görüntüyü denetim izini korumak için içerir. Model yalnız sabit manifestteki 6.191 uygun görüntüyü, belirtilen görevlerde kullanır. Yeni deney `synapse-balanced7200-v1`, eski deneyden ayrıdır.

İlk eğitim iki ImageNet ön eğitimli mimari, seed42, baseline, 15 epoch, batch16 ile planlandı. Eğitim hücresi `--validation-only` kullanır; test DataLoader’ı oluşturmaz ve test skorları üretmez. Dosya bütünlüğü denetimi test dosyalarının hashlerini okuyabilir. Baseline sıcaklığı 1’dir; ayrılmış kalibrasyon bölümü bu baseline’ın kalibre edildiği anlamına gelmez.

Son test hücresi `RUN_FINAL_TEST=False` ile kapalıdır. Eğitim çıktıları incelenip plan kesinleşmeden açılmamalıdır. Test skorlarıyla yeni ayar/model seçilmemelidir.

Ayrıntılı denetim: `datasets/balanced7200/artifacts/audit.json`. Bölmeler: aynı klasörde `manifest.json`. Sayısal özet: `summary.json`. Görüntüler, model ağırlıkları ve yerel çıktılar Git dışında kalır.

## Doğrulama

- ZIP içindeki tüm 7.200 görüntü okunabildi; bozuk dosya yok.
- Colab notebook’unun 8 kod hücresi Python sözdizimi kontrolünden geçti.
- Hazırlanan ZIP’in CRC kontrolü ve manifestteki 6.191 dosyanın SHA-256 değerleri doğrulandı.
- Manifestte tekrar eden dosya yolu veya bölmeler arası ortak benzerlik grubu yok.
- Yeni hazırlama akışı için 5 otomatik kontrol geçti: kaynak testin ayrılması, tekrar grupları, çelişkili örnekler, güvenli arşiv açma, üzerine yazma engeli ve kapalı final test hücresi.
- İki mimaride sınıf başına iki görüntüyle 1 epoch CPU smoke akışı geçti. Rastgele başlangıç ve dondurulmuş backbone yalnız bu akış kontrolünde kullanıldı; geçici checkpointler silindi ve test değerlendirilmedi. Bu koşu başarı ölçümü değildir.
- Hazırlama sırasında Colab GPU eğitimi yapılmamıştı. 14 Aralık 2026'da tamamlanan paket doğrulanıp içe alındı; [ayrı sonuç kaydı](RESULTS_7200.md) yeni test metriklerini içerir.
