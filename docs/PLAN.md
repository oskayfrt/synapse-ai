# Synapse AI uygulama planı

1. Eski Flask uygulaması, modelleri ve defterleri iç klasörde değiştirmeden koru.
2. Tüm dosyaların format, SHA-256, çözülmüş piksel ve dHash denetimini gerçekleştir. Yakın benzerliği 32×32 gri görüntü MAE ≤0.025 ile doğrula. Bu sezgisel yöntem hasta sızıntısını garanti edemez.
3. Aynı/benzer görüntülerin bağlı bileşenlerini tek bölmede tut. Çelişkili etiketli bileşenleri dışla. Sabit manifest: eğitim %60, model seçimi %10, kalibrasyon %7.5, eşik %7.5, test %15; grup büyüklükleri nedeniyle oranlar yaklaşık.
4. ImageNet ön eğitimli ResNet18 ve DenseNet121, aynı hiperparametreler ve 42/123/2026 seedleri. Yalnız selection loss ile en iyi epoch. Ayrı kalibrasyon ve eşik alt kümeleri.
5. Birincil ölçüt doğrulamada %95 duyarlılıkla seçilmiş eşikte test FPR. %90/%99 ikincil. Sabit 0.5 karşılaştırması, dört sınıf performansı, ECE/Brier, küme bootstrap ve eşleştirilmiş testler.
6. FastAPI, bellek içi güvenli yükleme, ağırlık yükleme, Grad-CAM, rapor ve React dashboard.
7. Veri/API/metrik/Grad-CAM testleri, iki modelle gerçek görüntülerden smoke; tam deney sonuçları yalnız tam eğitimden sonra.
