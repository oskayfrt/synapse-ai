# Synapse AI — Beyin MR Analiz ve Araştırma Platformu

Synapse AI, tek bir beyin MR kesitini ResNet18 ve DenseNet121 ile analiz eder. İki modelin dört sınıfa verdiği skorları karşılaştırabilir, Grad-CAM ile tahmine katkıda bulunan bölgeleri inceleyebilir ve sonuçları PDF olarak indirebilirsiniz.

> **Araştırma ve eğitim amaçlıdır.** Skorlar kişide tümör bulunma olasılığını göstermez. Uygulama klinik tanı için kullanılamaz.

[Kurulum](#hızlı-başlangıç--windows) · [Colab rehberi](docs/COLAB_7200.md) · [Deney sonuçları](docs/RESULTS_7200.md)

## Uygulama ekranları

Aşağıdaki ekran görüntüleri yerelde çalışan Synapse AI uygulamasından alındı. Analizde uygulamanın kendi temsili MR örneği kullanıldı.

### 1. Görüntü yükleme

JPG veya PNG dosyasını yükleme alanına sürükleyin ya da **Dosya seç** ile temsili örneği açın.

![Synapse AI görüntü analizi ekranında dosya yükleme alanı ve sonuç paneli](docs/images/upload.png)

### 2. Model sonuçları

**Analizi başlat** düğmesine bastığınızda ResNet18 ve DenseNet121 aynı kesiti değerlendirir. Sağdaki kartlarda her modelin dört sınıfa verdiği skorları karşılaştırabilirsiniz. Yüzdeler bu tek görüntüye ait model skorlarıdır.

![Solda temsili MR kesiti, sağda ResNet18 ve DenseNet121 sınıf skorları](docs/images/analysis.png)

### 3. Grad-CAM ile inceleme

**Grad-CAM** sekmesinde model seçip haritanın saydamlığını ayarlayabilirsiniz. Bu örnekte DenseNet121 için seçilen sınıfın skoruna katkıda bulunan bölgeler renklendirildi. Renkler tümör sınırlarını göstermez.

![Aynı MR kesiti üzerinde DenseNet121 Grad-CAM haritası ve yüzde 60 saydamlık ayarı](docs/images/gradcam.png)

## V2 deneyinde hangi sınıflar karıştı?

Colab’da üç mimariyi üçer farklı başlangıçla eğittik. Dokuz modelin skorlarını eşit ağırlıkla birleştirdiğimizde **dört sınıflı test doğruluğu %94,27** oldu. Web uygulaması ResNet18 ve DenseNet121 sonuçlarını ayrı ayrı gösteriyor.

![V2 karışıklık matrisi. Doğru tahminler glioma için 343, meningioma için 358, tümör yok için 399 ve hipofiz tümörü için 398.](docs/images/v2-matrix.svg)

En sık hata, glioma etiketli 395 görüntünün 36’sının “tümör yok” olarak sınıflandırılmasıydı. Ayrı bir karar eşiğiyle ölçülen tümör duyarlılığı DenseNet121’de %82,42 iken V2’de %78,30 oldu. [Değerlendirme yöntemi ve sınırlamalar](docs/RESULTS_7200.md)

## Özellikler

- Figma tasarımına dayalı, Türkçe ve mobil uyumlu analiz arayüzü
- Orijinal / Grad-CAM sekmeleri, model seçimi ve saydamlık kontrolü
- Rapor önizlemesi, isteğe bağlı tarayıcı geçmişi, dosya adı ve tarih filtresi
- FastAPI ile görüntü doğrulama, model çıkarımı ve PDF raporu
- ResNet18 / DenseNet121, Grad-CAM ve olasılık kalibrasyonu
- Tekrar görüntü denetimi, sabit grup bölmeleri ve karşılaştırmalı deneyler
- Google Colab eğitimi ve yerel modele aktarma araçları

## Hızlı başlangıç — Windows

Bu README'nin olduğu **dış proje klasöründe** PowerShell açın. Python 3.12 ve Node.js 22+ gerekir.

```powershell
.\scripts\setup.ps1 -Device cpu
.\scripts\start.ps1
```

Uygulama: http://127.0.0.1:8000 · API belgeleri: http://127.0.0.1:8000/docs

Bu çalışma sırasında bağımlılıklar `.runtime` içine ve frontend paketleri `frontend/node_modules` içine kuruldu. Mevcut bilgisayarda kurulum tekrarı olmadan `.\scripts\start.ps1` bu yerel paketlere geri döner. Yeni kurulumda `.venv` tercih edilir. PowerShell yürütme ilkesi scripti engelliyorsa aşağıdaki doğrudan komutları kullanabilirsiniz; güvenlik ayarlarını değiştirmek gerekmez.

```powershell
$env:PYTHONPATH="$PWD\.runtime"
python -m uvicorn synapse.api:app --host 127.0.0.1 --port 8000
```

Geliştirme: backend açıkken ikinci terminalde `npm run dev --prefix frontend`; http://127.0.0.1:5173 üzerinden API proxy bağlantısı hazırdır. Üretim derlemesi `npm run build --prefix frontend`; derleme klasörü backend başlarken bulunursa aynı porttan sunulur. Varsayılan adres yalnız localhost'tur. Veritabanı ve giriş sistemi yoktur.

## Veri seti · 7.200 MR görüntüsü

Kaynak arşivde dört sınıfın her birinde 1.400 eğitim ve 400 test görüntüsü bulunuyor.

| Sınıf | Kaynak eğitim | Kaynak test | Ham toplam | Denetim sonrası tüm bölümler |
|---|---:|---:|---:|---:|
| Glioma | 1.400 | 400 | 1.800 | 1.647 |
| Meningioma | 1.400 | 400 | 1.800 | 1.649 |
| Tümör yok | 1.400 | 400 | 1.800 | 1.226 |
| Hipofiz tümörü | 1.400 | 400 | 1.800 | 1.669 |
| **Toplam** | **5.600** | **1.600** | **7.200** | **6.191** |

Test görüntüleriyle aynı benzerlik grubundaki 953 eğitim görüntüsünü ve etiketleri çelişen 56 görüntüyü dışarıda bıraktık. Bu nedenle denetimden sonra sınıf sayıları farklılaştı. Hasta düzeyinde ayrım doğrulanmadı.

Kalan **6.191** görüntünün **3.451** tanesini eğitim, **461** tanesini model seçimi, **345** tanesini kalibrasyon, **345** tanesini eşik belirleme ve **1.589** tanesini son test için kullandık.

[Denetim yöntemi ve sınıf dağılımları](docs/DATASET_7200_AUDIT.md) · [7.200 görüntülük deneyin Colab rehberi](docs/COLAB_7200.md)

## Eğitim ve karşılaştırma

ImageNet ön eğitimli ResNet18 ve DenseNet121 kullanılır. İlk eğitimde resmi PyTorch sunucusundan ağırlık indirilir; başarısız indirme rastgele ağırlıklara sessizce geçmez. 224×224, düşük yoğunluklu kenar kırpma, ImageNet normalizasyonu; artırma yalnız eğitimde. AdamW, aynı bütçe ve 42/123/2026 seedleri varsayılandır.

```powershell
.venv\Scripts\python -m synapse.train --device cpu --epochs 15
.venv\Scripts\python -m synapse.train --models densenet121 --variants class_weights augmentation temperature --epochs 15
.venv\Scripts\python -m synapse.compare artifacts/runs/resnet18-baseline-42 artifacts/runs/densenet121-baseline-42
```

Tüm seed ve ablation koşuları: `.\scripts\experiments.ps1 -Device cpu -Epochs 15`.
GPU: `.\scripts\setup.ps1 -Device cuda`, sonra `.\scripts\experiments.ps1 -Device cuda`. Uyumlu NVIDIA sürücüsü gerekir. GPU yoksa `--freeze --batch-size 8` ile iki mimarinin de backbone'u dondurulabilir; BatchNorm istatistikleri de sabittir. İki modele aynı koşulu uygulayın. Süre ve performans varsayımı yapılmaz.

```powershell
.venv\Scripts\python -m synapse.train --smoke --no-pretrained --epochs 1 --seeds 42 --batch-size 4 --freeze
```

Smoke, her sınıftan yalnız iki gerçek görüntüyle akışı doğrular; final test kullanılmaz. `artifacts/smoke` altına çıkar; API ve araştırma paneli bunları gerçek deney saymaz. ImageNet yüklemesini de doğrulamak için `--no-pretrained` seçeneğini kaldırın. Seed 42 için iki mimarinin 15 epoch Colab koşusu tamamlandı; üç seed karşılaştırması ve ablation koşuları henüz tamamlanmadı.

Selection loss yalnız epoch seçer. Ayrı calibration alt kümesi sıcaklık öğrenir; ayrı threshold kümesi %90/%95/%99 duyarlılık eşiklerini seçer. Test bunların hiçbirinde kullanılmaz. Ana soru testte %95 doğrulama duyarlılığına göre FPR'dir; test duyarlılığı ayrıca raporlanır. `fixed_threshold` aynı modelin 0.5 eşik kontrolüdür. Ağırlıklandırma, artırma ve sıcaklık ayrı müdahalelerdir. Hiçbir mimarinin üstünlüğü varsayılmaz.

Sonuç dosyaları dört sınıflı accuracy/precision/recall/macro-F1, ikili FPR/sensitivity/specificity/ROC-AUC/PR-AUC, confusion matrix, ECE/Brier, ROC/PR/kalibrasyon noktaları, grup bootstrap %95 aralıkları, eğitim ve çıkarım süreleri içerir. Eşleştirilmiş karşılaştırma aynı test yollarını ve manifest hashini zorunlu tutar; McNemar ve küme bootstrap FPR farkını üretir. Üç seed sonuçları panelde ayrı gösterilir; bunlar bağımsız hasta kohortları değildir.

## Eğitilmiş modeli seçmek

Tam eğitim sonrası, yerel ve güvenilir checkpointi açıkça seçin:

```powershell
.venv\Scripts\python -m synapse.activate resnet18-baseline-42 --version resnet18-v1
.venv\Scripts\python -m synapse.activate densenet121-baseline-42 --version densenet121-v1
```

Checkpoint state_dict ve yapılandırma içerir; API `weights_only=True` ile okur. Model seçiminde test skoruna bakmayın; önceden belirlenmiş seçim protokolünü veya selection sonuçlarını kullanın. Smoke checkpointi aktive edilemez. API bellekte yalnız seçilmiş model artefaktlarını kullanır. Yükleme hatasında tahmin uydurulmaz.

## MR analizi ve güvenlik

JPG/JPEG/PNG, 10 MB ve 16 milyon piksel üst sınırı; gerçek dosya formatı ve çözme doğrulaması vardır. Sunucu dosya adını kalıcı kayda yazmaz; görüntü/EXIF arşivlemez. Multipart ayrıştırıcısı büyük yüklemelerde geçici dosya kullanabilir; yükleme okunduktan sonra kapatılır. İstekler yerel bilgisayarda bellekte işlenir. **Analizi kaydet** seçilirse görüntü, dosya adı ve model sonuçları yalnızca kullanılan tarayıcının IndexedDB alanında tutulur; sunucuya arşivlenmez. Geçmişteki çöp kutusu düğmesi bu kaydı siler. Geçmiş cihazlar, tarayıcılar ve farklı localhost portları arasında paylaşılmaz. Görüntünün gerçekten beyin MR olup olmadığı otomatik doğrulanmaz. DICOM/NIfTI veya PDF girişi yoktur. PDF **çıktısı** analiz ekranından indirilebilir; modeller yoksa rapor bunu belirtir.

Model olasılıkları tıbbi kesinlik değildir. Grad-CAM ön işlenmiş görüntüyle hizalanmış atıf görselidir; doğrulanmış tümör segmentasyonu değildir. Dağılım dışı performans bilinmez. `.env.example` değişkenleri PowerShell ortamında ayarlanabilir; otomatik `.env` yüklemesi yoktur. `SYNAPSE_DEVICE`, `SYNAPSE_MAX_UPLOAD_MB` desteklenir.

## Testler

```powershell
.venv\Scripts\python -m pytest -q
npm run build --prefix frontend
```

Testler: geçersiz/büyük dosya reddi, model yokken sahte tahmin engeli, tekrar/etiket çakışması ve bölme sızıntısı, eşik/kalibrasyon/metrik hesabı, iki mimaride forward ve Grad-CAM. Doğrulama durumu `docs/VALIDATION.md` içinde kaydedilir.

## Kaynak ve atıf

Bu çalışma, Tristan Pedro tarafından hazırlanmış **MRI-Brain-Tumor-Detection** projesini başlangıç olarak kullanır. Özgün yazarın README dosyası ve legacy uygulaması [iç proje klasöründe](MRI-Brain-Tumor-Detection-main/README.md) korunmuştur. Synapse AI katmanı React/TypeScript arayüzü, FastAPI servisi ve PyTorch araştırma akışını ekler.

Veri kaynağı: [Brain Tumor MRI Dataset — Masoud Nickparvar / Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset). Veri seti ve model ağırlıkları bu depoya dahil değildir. Veri setini kullanmadan veya yeniden dağıtmadan önce kaynak kullanım koşullarını kontrol edin.

Yerel raporlar, deney çıktıları ve bağımlılıklar da depoya dahil edilmez. README içindeki eğitim ve veri denetimi sonuçları yerel çalışmaya aittir; yeni kurulumda veri denetimi ve eğitim adımları ayrıca çalıştırılmalıdır. Eğitim tamamlanıp bir model aktive edilene kadar uygulama tahmin üretmez.

## Eski proje

Orijinal Flask uygulaması, CNN ağırlıkları, notebook ve README **içteki `MRI-Brain-Tumor-Detection-main` klasöründe korunmuştur**. Yeni kök requirements dosyası PyTorch uygulamasına aittir; eski bağımlılık listesi `docs/requirements-legacy.txt` içinde de saklıdır. Legacy uygulama TensorFlow gerektirir, güvenilir pickle okur ve yükleme hatasını yalnız loglayabilir; bu ortamda TensorFlow bulunmadığından eski modelin çalışma başarısı doğrulanmamıştır. Eski sonuçlar yeni bilimsel karşılaştırmada kullanılmaz. Bilinmeyen pickle/Keras dosyalarını yüklemeyin.

## Yapı

- `synapse/audit.py`: denetim ve manifest
- `synapse/train.py`, `evaluation.py`, `compare.py`: eğitim ve istatistik
- `synapse/models.py`: mimariler, dönüşümler, Grad-CAM
- `synapse/api.py`: API ve PDF raporu
- `frontend/`: React + TypeScript + Vite + Recharts; responsive CSS, Figma tasarımı
- `scripts/`: Windows kurulum, başlatma ve deney komutları
- `docs/`: plan, bilimsel protokol, doğrulama

Veri seti, eski/yeni büyük ağırlıklar, sanal ortam ve bağımlılık klasörleri `.gitignore` ile dışlanır. Önceden Git'e izlenmiş büyük dosyalar varsa `.gitignore` bunları geçmişten kaldırmaz.

Mimari API referansları: [ResNet18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html), [DenseNet121](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.densenet121.html).


## Önceki deneyin Colab kurulumu

Notebook dosyaları `output/colab` klasöründedir. Veri paketleri yerel olarak oluşturulur. Adım adım yol: [Colab rehberi](docs/COLAB.md). Yerel koddan paket üretmek için `python -m synapse.colab prepare`; eğitim çıktısını almak için `scripts/import-colab.ps1` kullanın. Analiz ekranı her model için dört sınıfın skorlarını gösterir. Drive üzerinde epoch sonu kayıtlarıyla eğitim sürdürülebilir.

## Arayüz tasarımı

Yeni arayüz [Figma tasarımından](https://www.figma.com/design/mvhIrhzMr6VvcQrtH2QEjL/Untitled?node-id=2-2) React ve yerel CSS ile uygulanmıştır. Masaüstünde lacivert sol menü ve iki sütunlu analiz alanı; mobilde açılır menü ve alt alta sonuç panelleri kullanılır. Tasarımın temsili MR görselleri `frontend/public/design` içinde bulunur. Bunlar veri seti örnek kartları ve isteğe bağlı örnek dosya seçimi içindir; analiz sonuçları gerçek API çıktılarından hesaplanır. Karşılaştırmadaki eksik deney ölçümleri boş gösterilir. Eğitim grafikleri ve ayrıntılı deney kayıtları karşılaştırma ekranındaki açılır bölümde korunur.

## Dengeli veri setiyle Colab eğitimi

Yeni Training/Testing arşivi için [adım adım Colab rehberi](docs/COLAB_7200.md) ve [denetim bulguları](docs/DATASET_7200_AUDIT.md) hazırlanmıştır. Ham veri dengeli olsa da eğitim–test piksel ve yakın tekrarları bulunmuştur; temiz manifestte 6.191 görüntü kullanılır. İki baseline/seed42 modeli Colab üzerinde eğitilmiş, son test tamamlanmış ve 14 Aralık 2026 tarihinde yerel uygulamaya ayrı veri bağlamıyla alınmıştır. [Sonuçlar ve başlatma komutu](docs/RESULTS_7200.md). Yeni notebook `output/colab/Synapse_AI_7200.ipynb`, yükleme paketi `output/colab/synapse-7200-data.zip` dosyasıdır.
