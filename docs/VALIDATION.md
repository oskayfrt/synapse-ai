# Doğrulama kaydı — 17 Ekim 2026

## Geçen kontroller

- Python 3.12.10, PyTorch 2.6.0+cpu ve torchvision 0.21.0+cpu; GPU mevcut değil.
- Temiz `.runtime` ortamında `python -m pytest -q`: **8 passed**, 11.96 saniye. AnyIO/Starlette tarafında bir kullanımdan kaldırma uyarısı var; test başarısızlığı değil.
- Test kapsamı: eşik hedefi ve özgüllük, metrikler/temperature scaling, birebir tekrar ve çelişkili etiket, sentetik gruplarda sızıntısız bölme, gerçek manifestte grup/yol ayrılığı, bozuk/desteklenmeyen/büyük yüklemelerin reddi, model yokken sahte tahmin engeli, her iki mimaride forward/Grad-CAM, PDF üretimi ve frontend sunumu, izole sentetik test checkpointiyle inference ve smoke checkpointinin reddi.
- React/TypeScript üretim derlemesi geçti. Recharts ayrı parça halinde paketleniyor.
- npm kurulum güvenlik denetimi: Vite 6.4.4 / Recharts 3.8.0 ile 0 bildirilen açık.
- ResNet18 ve DenseNet121: resmi PyTorch ImageNet ağırlıkları proje içi önbelleğe indirildi; her modelde 1 epoch, seed 42, batch 4, dondurulmuş backbone, sınıf başına 2 gerçek eğitim görüntüsüyle smoke tamamlandı. Selection/calibration/threshold için de sınıf başına 2 görüntü kullanıldı; nihai test okunup değerlendirilmedi. Smoke artefaktları gerçek bilimsel sonuç olarak gösterilmez.
- Rastgele başlangıçla aynı smoke yolu da çalıştırıldı; son smoke dosyaları ImageNet koşusuna aittir.
- Tarayıcıda API bağlantısı, gerçek MR dosyasının önizlemesi, analiz isteği ve iki model için dürüst 'eğitilmiş model henüz seçilmedi' sonucu doğrulandı. Açık/koyu tema dar görünümde görsel olarak kontrol edildi.
- PDF çıktısı tekrar açılarak metin çıkarıldı ve PNG olarak görsel incelendi: Türkçe karakterler okunaklı, sayfa taşması yok, modeller yoksa sonuç üretilmediği açık.
- 7.700 gerçek görüntü tarandı; sınıf sayıları kullanıcı verisiyle aynı. Bozuk dosya 0; byte fazla kopyası 1.106; piksel fazla kopyası 1.207; yakın çift 2.666. 6 çelişkili grup/59 görüntü dışlandı; 7.641 görüntü manifestte. Yakın çift sayısı benzersiz görüntü sayısı değildir.

## Çalıştırılmayanlar ve sınırlar

- 15 epoch × 3 seed tam mimari karşılaştırması, sınıf ağırlığı/artırma/sıcaklık ablation eğitimleri ve tam test bootstrap/McNemar sonuçları henüz üretilmedi. Araştırma paneli bu nedenle boş sonuç durumu gösteriyor.
- CUDA kurulumu ve GPU eğitimi bu CPU ortamında denenmedi.
- Hasta kimliği, kaynak etiketi veya özgün test manifesti yok; hasta düzeyi ve kaynak ayrılığı doğrulanamadı. Benzerlik denetimi bu garantileri vermez.
- Kaynak lisansı ve PDF literatüründeki iddialar bu kod çalışmasında yeniden doğrulanmadı.
- Gürültü/parlaklık dayanıklılığı ve kaynak kısayolu analizi henüz ölçülmedi.
- Legacy CNN dosyaları korundu; TensorFlow bulunmadığı için legacy inference çalıştırılmadı. Eski sonuçlar yeni kıyaslamaya alınmadı.

## Ortam notu

İlk yeni SciPy sürümünün bir DLL'i Windows Uygulama Denetimi tarafından engellendi. Çalışan süreçler de ilk bağımlılık klasörünü kilitledi. Güvenlik ayarları değiştirilmedi; requirements ile sabitlenmiş uyumlu sürümler temiz `.runtime` klasörüne kuruldu ve yukarıdaki testler bu ortamda geçti. `scripts/start.ps1` bu ortamı kullanabilir. Yeni kurulum için `scripts/setup.ps1` ayrı `.venv` oluşturur.

## Colab güncellemesi

- İki aşamalı API kararı: önce 1-P(notumor) ve doğrulama eşiği; pozitifse yalnız üç tümör kategorisi içinde argmax. Negatifte kategori gösterilmez. Ham dört sınıflı argmax ayrıca korunur; Grad-CAM gösterilen sınıf için hesaplanır.
- Son test paketi: **12 passed**, 19.68 saniye. Colab hücreleri derlendi; güvenli arşiv reddi ve izole sentetik checkpoint ile içe aktarma/aktivasyon doğrulandı.
- CPU smoke üzerinde 1 epoch + kayıttan 1 epoch, kesintisiz 2 epoch ile bit düzeyinde aynı model ağırlıklarını üretti. Bu CUDA/Colab ortamında bit düzeyinde özdeşlik garantisi değildir.
- Türkçe Colab notebook'u ve 175.4 MB veri/kod/manifest paketi `output/colab` altında üretildi. Google hesabında GPU seçimi ve gerçek Colab eğitimi kullanıcı tarafından başlatılmayı bekliyor; yeni gerçek model sonuçları henüz yok.

## Gerçek Colab modellerinin aktarılması — 17 Ekim 2026

`Downloads/synapse-trained-models.zip` içindeki iki gerçek koşu, yerel manifestin birebir eşleşmesi, checkpoint SHA-256, trusted weights_only yükleme ve mimari state_dict uyumu doğrulanarak içe aktarıldı. `resnet18-baseline-42` ve `densenet121-baseline-42` aktive edildi. Eğitim metadata'sı PyTorch 2.11.0+cu130; her iki model yerel PyTorch 2.6.0+cpu üzerinde yüklendi.

API sağlık kontrolü iki modeli available=true bildirdi. Eğitim bölmesinden bir görüntüyle uçtan uca kontrol HTTP 200 döndü; iki modelde de var/yok kararı, kategori, dört olasılık ve Grad-CAM çıktı. Bu tek görüntü testi bir performans ölçümü değildir.

İçe aktarılan 1.146 görüntülük özel test sonuçları (tek seed): ResNet18 dört sınıf accuracy 0.965095986, macro-F1 0.965883037; DenseNet121 accuracy 0.978184991, macro-F1 0.978291521. %95 doğrulama duyarlılığıyla seçilen eşikte test duyarlılığı sırasıyla 0.961154273 ve 0.960044395; iki modelde gözlenen test FPR 0.0. Bu bulgu genel popülasyonda sıfır yanlış pozitif garantisi değildir. Üç seed ve ablation sonuçları tamamlanmadı; klinik doğrulama yapılmadı.


## Figma arayüz güncellemesi — 11 Aralık 2026

- `npm run build --prefix frontend`: TypeScript kontrolü ve Vite üretim derlemesi geçti.
- Masaüstü (1440 px) ve mobil (390 px) yerleşimleri tarayıcıda incelendi; yatay taşma görülmedi. Figma simgeleri yerel dosyalardan, özgün boyutlarıyla yükleniyor. Temsili sınıf görüntüleri doğru kartlarda ve `object-fit: contain` ile gösteriliyor.
- Yerel API ile temsili görüntü seçimi, dosya boyutları, analiz bekleme durumu, iki modelin gerçek sonuçları, Grad-CAM sekmesi, model seçimi ve saydamlık kontrolü doğrulandı.
- Rapor önizlemesi, açık kullanıcı eylemiyle IndexedDB kaydı, sayfa yenilenince kaydın korunması, dosya/tarih filtresi ve kaydı yeniden açma doğrulandı. Silme düğmesi uygulandı; bu turda tarayıcıdan silme testi yapılmadı.
- PDF endpointi aynı örnek görüntü için HTTP 200 ve 93.741 bayt yanıt verdi. PDF şablonu bu güncellemede değiştirilmedi.
- Karşılaştırmadaki test/doğrulama sekmeleri ve eksik ölçümlerin boş gösterilmesi doğrulandı. Eğitim arşivi ve grafikler korundu; kapalı bölümde grafiklerin oluşturulması engellendi. Son tarayıcı kontrolünde konsol hata/uyarı kaydı yok.
- Yerel dosya seçicisi otomasyon testi tamamlanamadı; örnek dosya akışı uçtan uca doğrulandı. Tam Python test paketi bu turda tamamlanmadı; önceki doğrulama kayıtları güncel test sonucu olarak sunulmaz.
