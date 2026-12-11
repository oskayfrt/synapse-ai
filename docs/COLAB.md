# Google Colab ile gerçek eğitim

Şu an veri seti seçilmiş ve hazırdır; eksik olan tam eğitilmiş yeni model ağırlıklarıdır. Yerel CNN dosyaları yeni ResNet18/DenseNet121 eğitiminin yerini almaz.

## 1. Hazır dosyalar

Dış proje klasöründeki `output/colab` içinde:

- `Synapse_AI_Colab.ipynb`: adım adım Türkçe notebook.
- `synapse-colab-data.zip`: 7.700 görüntü, denetlenmiş sabit manifest ve eğitim kodu. Yaklaşık 175 MB. Eski ağırlıklar/kişisel dosyalar/kurulu bağımlılıklar dahil değildir.

Veri veya eğitim kodu değişirse paketi `python -m synapse.colab prepare` ile yeniden oluşturun.

## 2. Colab'da açın

1. https://colab.research.google.com adresini açın.
2. **Dosya → Notebook yükle** ile `Synapse_AI_Colab.ipynb` dosyasını seçin.
3. **Çalışma zamanı → Çalışma zamanı türünü değiştir → GPU** seçin (uygunsa T4).
4. Hücreleri yukarıdan aşağıya çalıştırın. Dosya seçme hücresinde yalnız `synapse-colab-data.zip` yükleyin.
5. Google Drive bağlantısını kendi hesabınızla onaylayın. Kod ve veri Colab ortamına, eğitim çıktıları Drive'ınızdaki `SynapseAI/synapse-v1/artifacts` klasörüne gider.
6. İlk eğitim ayarlarını koruyun: iki mimari, seed 42, 15 epoch, batch 16. GPU bellek hatası alırsanız yeni deney adıyla batch 8 kullanın.

Colab GPU tahsisi/süresi garanti değildir; süre vaat edilmez. Kredi satın almanız gerekmez; ücretsiz GPU mevcutsa ilk denemede onu kullanabilirsiniz. Resmi bilgi: https://research.google.com/colaboratory/faq.html

## 3. Kesintiden sonra devam

Her epoch sonunda model/optimizer, en iyi ağırlıklar, RNG durumu ve geçmiş Drive'a kaydedilir. Notebook'u tekrar açıp aynı paket, deney adı ve ayarlarla aynı hücreleri çalıştırın. `--resume` son tamamlanmış epoch'tan devam eder. Aynı ayarlarda tamamlanmış koşular atlanır. Epoch ortasındaki kesinti o epoch'u yeniden çalıştırır. Yeni GPU/torch sürümünde bit düzeyinde aynı sonucu garanti etmeyiz; paket sürümleri deney metadata'sında kaydedilir.

İlk eğitim gerçek bir kullanım modeli üretir, üç seed bilimsel tekrarının yerini almaz. Sonraki aşamada `SEEDS=[42,123,2026]` yapın. Ayrı DenseNet ablation deneyleri için MODELS ve VARIANTS hücresindeki açıklamaları izleyin. Test FPR tablosuna göre model seçmeyin; başlangıç modeli ResNet18/seed42 önceden belirlenmiştir.

## 4. Bilgisayara geri aktarın

Son hücre `synapse-trained-models.zip` indirir. Bu ZIP'i açmanız gerekmez. PowerShell'de:

```powershell
cd "C:\Users\oskay\OneDrive\Desktop\MRI-Brain-Tumor-Detection-main"
.\scripts\import-colab.ps1 -Archive "$env:USERPROFILE\Downloads\synapse-trained-models.zip"
```

Komut manifest, dosya hashleri, mimari/ağırlık uyumu, eğitim durumu ve %95 doğrulama eşiğini denetler. Tüm tamamlanmış koşular panel için alınır; yalnız önceden belirlenmiş `resnet18-baseline-42` ve `densenet121-baseline-42` aktive edilir. Eski farklı koşular sessizce üzerine yazılmaz. Yalnız kendi güvenilir notebook çıktınızı içe aktarın.

Sunucu açık olan terminalde Ctrl+C, sonra ` .\scripts\start.ps1 ` ile yeniden başlatın. Tarayıcıyı yenileyin ve MR yükleyin. 8000 portu doluysa ikinci sunucu başlatmayın; mevcut Synapse sunucusunu açtığınız terminalden kapatın.

## 5. Analiz sırası

1. Modelin tümör skoru `1 - P(notumor)` hesaplanır.
2. Doğrulama verisinde %95 duyarlılık hedefiyle belirlenmiş eşikle **tümör bulgusu var/yok (model tahmini)** gösterilir. Bu hedef test/klinik duyarlılık garantisi değildir.
3. Pozitifse glioma, meningioma, hipofiz olasılıklarından en büyüğü **tahmini kategori** olarak gösterilir.
4. Dört sınıfın orijinal olasılıkları ayrıca gösterilir; dört sınıflı argmax ile var/yok eşiği farklı karar verebilir. Arayüzdeki ana karar eşik temellidir. Grad-CAM de gösterilen sınıfı açıklamaya çalışır.

Bu, aynı dört sınıflı modelin iki aşamada yorumlanmasıdır; birbirinden bağımsız iki model eğitildiği anlamına gelmez. Girdi görüntüsünün gerçekten beyin MR olduğu doğrulanamaz, dağılım dışı performans bilinmez ve sonuçlar klinik tanı değildir.

## NumPy karışıklığı için Colab kurtarma

`output/colab/COLAB_NUMPY_DUZELT.py` içeriği mevcut Colab'a yeni hücre olarak eklenebilir. Veri/Drive silmez; uyumlu bilimsel paketleri `/content/synapse_clean_packages` içine kurar ve yalnız eğitim alt süreçlerinin PYTHONPATH'ine ekler. Notebook belleğindeki bozuk NumPy'yi tekrar içe aktarmaz. Doğrulama ayrı Python sürecinde yapılır; sonraki eğitim hücresinin alt süreçleri aynı temiz paket yolunu miras alır. Bu kurtarma hücresinden sonra eski Drive hücresini tekrar çalıştırmayın; eğitim ayarları ve eğitim hücresiyle devam edin. Sonuçları gösteren eski pandas hücresi yerine gerekirse `result.json` dosyalarını standart `json` modülüyle okuyun. Bu yöntem mevcut Colab hesabında henüz çalıştırılarak doğrulanmadı; hücre sözdizimi yerelde doğrulandı.

## Kontrollü veri artırma denemesi

`output/colab/DenseNet_Veriyi_Artir.py` mevcut Colab oturumuna tek yeni kod hücresi olarak kopyalanabilir. DenseNet121, seed 42, 15 epoch, batch 16, lr 1e-4 ve aynı manifest korunur; yalnız eğitim artırması açılır. Eski eğitim modülüne dokunmadan `train_selection.py` üretilir ve `--validation-only` ile test DataLoader'ı ve test değerlendirmesi kapatılır. İlk model ile yeni modelin en düşük selection loss epoch'ları karşılaştırılır; test sonuçlarına göre seçim yapılmaz. Uygulamadaki model otomatik değiştirilmez. Bu deney Colab'da henüz başlatılmadı.

## Öğrenme hızı + erken durdurma denemesi

`output/colab/DenseNet_LR_Deneme.py`, mevcut Colab ortamına tek hücre olarak eklenir. DenseNet121, seed 42, batch 16, başlangıç lr 1e-4 ve en fazla 15 epoch korunur; veri artırma kapalıdır. ReduceLROnPlateau doğrulama kaybı 2 ardışık epoch iyileşmediğinde lr'yi yarıya indirir (patience=1, min_lr=1e-6); 4 ardışık iyileşmeyen epoch sonunda eğitim durur. En düşük selection loss checkpointi kullanılır. Scheduler ve bekleme sayacı ilerleme dosyasında saklanıp resume sırasında geri yüklenir. İki müdahalenin ortak etkisi ölçülür; sonuçtan tek başına scheduler veya erken durdurma etkisi çıkarılamaz. Test değerlendirilmez ve uygulamadaki model otomatik değiştirilmez. Colab'daki gerçek deneme henüz başlatılmadı.

## Üç seed doğrulama karşılaştırması

`output/colab/DenseNet_Uc_Seed.py`: mevcut Colab oturumunda `train_selection.py` ve `train_lr_selection.py` üzerinden seed 123/2026 için baseline ve LR+early-stop koşularını çalıştırır. Seed 42 sonuçlarını tekrar eğitmez. Model/seed/variant/bütçe/manifest ve validation_only metadata'sı denetlenir; mevcut farklı sonuçların üzerine yazılmaz. Sonunda 6 koşunun selection-loss ile seçilen epoch'larının doğruluk/kayıp değerleri, ortalama ve seed standart sapması gösterilir. Bunlar bağımsız hasta kohortları veya genel popülasyon güven aralığı değildir. Test metriklerine başvurulmaz. Karşılaştırma çıktısı `validation_seed_summary.json` olarak Drive'a kaydedilir. Bu dört yeni GPU deneyi kullanıcı Colab'da hücreyi çalıştırmayı bekliyor.

## Doğrulama sonuçları ve sabit son değerlendirme

Kullanıcının 18 Ekim Colab çıktısında DenseNet baseline ortalama selection doğruluğu %98.211 (seed standart sapması 0.529 yüzde puan), LR+early-stop %98.822 (0.262 yüzde puan) olarak bildirildi. Ortalama selection loss sırasıyla 0.05040 ve 0.04385. Bunlar üç başlangıcın aynı 764 görüntülük seçim kümesindeki sonuçlarıdır; bağımsız kohort güven aralıkları veya test/klinik başarı oranları değildir.

`output/colab/Synapse_Son_Degerlendirme.py` tüm eğitim ayarları sabitlendikten sonra 6 kaydedilmiş DenseNet checkpointini yükleyerek aynı testte FPR, duyarlılık, dört sınıf metrikleri, bootstrap ve eşleştirilmiş karşılaştırma üretir. Yeniden eğitim, eşik ayarı veya testten model seçimi yapmaz. Dağıtım adayı seed42 LR+early-stop olarak testten önce kayda alınır; sonuçlara göre en iyi seed seçilmez. Orijinal seçim raporları `pre_final_result.json` olarak korunur. Değerlendirme planı `final_evaluation_plan.json`, sonuç özeti `dense_method_test_comparison.json` olarak Drive'a yazılır. Son paket `synapse-final-models.zip`; uygulama modelini otomatik değiştirmez. Bu gerçek son değerlendirme kullanıcı tarafından Colab'da çalıştırılmayı bekliyor; önceki baseline seed42 test sonuçları daha önce görülmüştür. Güçlü genelleme iddiası için yeni bağımsız dış veri gerekir.
