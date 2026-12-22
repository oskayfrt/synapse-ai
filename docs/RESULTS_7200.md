# Yeni veri seti sonuçları — 14 Aralık 2026

Kullanıcının Colab'dan indirdiği `synapse-7200-trained-models.zip` doğrulanarak `datasets/balanced7200/artifacts` içine alındı. Eski `artifacts` altındaki modeller korunur. Yeni paket, yerel temiz manifestle bayt düzeyinde aynıdır.

## Son test

İki ImageNet ön eğitimli baseline, seed42, 15 epoch; seçim kaybıyla checkpoint seçimi. Son test 1.589 görüntü içerir. Eşikler yalnız ayrılmış eşik belirleme kümesinde seçilmiştir.

| Model | Dört sınıflı doğruluk | Makro-F1 | Tümör duyarlılığı | Yanlış pozitif oranı |
|---|---:|---:|---:|---:|
| ResNet18 | %91,88 | 0,9183 | %80,82 | %0 |
| DenseNet121 | %93,39 | 0,9328 | %82,42 | %0 |

İkili ölçümler, doğrulamada %95 duyarlılık hedefiyle seçilmiş eşiklerdeki **gerçek test** sonuçlarıdır. %95 hedefi testte sağlanmamıştır; test sonucuna bakılarak eşikler değiştirilmedi. Eşikler ResNet18 için 0,9972704053, DenseNet121 için 0,9988861680'dır. Dört sınıflı doğruluk, ham sınıf argmax kararına aittir; eşik tabanlı var/yok kararıyla aynı ölçüm değildir.

Bu tek seed ve tek görüntü grubu kohortudur. Sonuçlar klinik veya hasta düzeyinde doğrulanmış performans değildir. Testte %0 yanlış pozitif gözlenmesi genel kullanımda yanlış pozitif olmayacağı anlamına gelmez. Test sonuçlarıyla yeni ayar seçilmemelidir.

## İçe aktarma ve yerel doğrulama

- Checkpoint SHA-256 değerleri, güvenli `weights_only=True` okuma, mimari/state_dict uyumu, eğitim metadata'sı ve eşikler doğrulandı.
- Veri dosyası hashleri yeniden kontrol edildi; test tahminlerinin yol/grup/etiket sırası manifestle eşleşiyor.
- Tahmin dizilerinden doğruluk, makro-F1, duyarlılık ve FPR yeniden hesaplandı; paket raporlarıyla eşleşiyor.
- Yeni veri bağlamında API sağlık ve panel endpointleri doğrulandı: 7.200 ham görüntü, 3.451 eğitim görüntüsü, 1.589 test görüntüsü, iki eğitim kaydı.
- Yeni veriden tek bir örnekle yerel `/api/analyze` HTTP 200 verdi; iki model kullanılabilir ve Grad-CAM çıktıları dolu.
- `scripts/start.ps1` sözdizimi kontrolünden geçti. GPU eğitimi yeniden yapılmadı.

Dosya hashleri ve doğrulanan sayısal özet yerel `datasets/balanced7200/artifacts/import_verified_summary.json` içinde tutulur. Checkpointler ve veri seti Git dışında kalır.

## Yeniden başlatma

```powershell
.\scripts\start.ps1 -Dataset balanced7200 -Port 8001
```

Varsayılan `-Dataset auto`, yeni iki model işaretçisi mevcutsa yeni bağlamı seçer. Eski sonuçları açmak için `-Dataset legacy` kullanılabilir. Açık sunucuyu kapatmadan aynı portta ikinci sunucu başlatmayın.

## V2 deney sonuçları

Colab deneyinde ResNet18, DenseNet121 ve EfficientNet-B3 mimarilerinin her biri için 42, 123 ve 2026 başlangıç değerleri kullanıldı. Dokuz modelin kalibre edilmiş sınıf skorları eşit ağırlıkla birleştirildi. Web uygulaması ilk iki modeli kullanmaya devam ediyor.

- Seçim doğruluğu (461 görüntü) %98,26.
- Aynı sabit test kümesinde dört sınıflı doğruluk %94,27 (1.498/1.589), makro F1 0,9425.
- 345 ayrı görüntüde %95 duyarlılık hedefiyle seçilen ikili eşikte (0,992008) test duyarlılığı %78,30, yanlış pozitif oranı %0 oldu. DenseNet121 başlangıç modeline göre doğruluk 0,88 puan arttı, ikili duyarlılık 4,12 puan düştü.

Dört sınıflı tahminlerde satırlar veri kümesi etiketini, sütunlar en yüksek skorlu sınıfı gösterir.

| Etiket | Glioma | Meningioma | Tümör yok | Hipofiz tümörü |
|---|---:|---:|---:|---:|
| Glioma | 343 | 14 | 36 | 2 |
| Meningioma | 6 | 358 | 27 | 3 |
| Tümör yok | 1 | 0 | 399 | 0 |
| Hipofiz tümörü | 0 | 2 | 0 | 398 |

Test kümesi önceki deneyde de kullanıldı. Hasta düzeyinde ayrım doğrulanmadı. Bağımsız dış doğrulama yapılmadı. Sonuçlar klinik tanı amacıyla kullanılamaz.
