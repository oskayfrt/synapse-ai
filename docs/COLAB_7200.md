# Yeni 7.200 görüntülük veri setiyle Colab eğitimi

14 Aralık 2026: İlk iki baseline/seed42 eğitimi ve son test tamamlandı; sonuç paketi yerelde doğrulanıp ayrı veri bağlamına alındı. [Sonuçlar ve yeniden başlatma](RESULTS_7200.md).

Tüm eğitimler aynı denetlenmiş 7.200 görüntülük veri setini kullanır.

## Hazır dosyalar

Proje kökündeki `output/colab` klasöründen şu iki dosyayı kullanın:

- `Synapse_AI_7200.ipynb`: yeni Colab notebook’u.
- `synapse-7200-data.zip`: yeni görüntüler, denetim, sabit bölmeler ve eğitim kodu.

Ham `Downloads/archive.zip` bu notebook’a yüklenmemelidir.

Paketi yeniden oluşturmak için Python bağımlılıkları kurulmuş ortamda:

```powershell
python -m synapse.balanced prepare "$env:USERPROFILE\Downloads\archive.zip"
```

Bu komut görüntüleri `datasets/balanced7200/images`, denetim ve manifesti `datasets/balanced7200/artifacts` altında hazırlar. Bu yerel veri dosyaları Git dışında tutulur. Kaynağı değişmiş mevcut bir görüntünün üzerine yazılmaz.

## Colab adımları

1. Colab’da **Dosya → Notebook yükle** ile `Synapse_AI_7200.ipynb` açın. Eski notebook’u kullanmayın.
2. **Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU → Kaydet** seçin ve bağlanın.
3. İlk kod hücresini çalıştırın. Çıktıda GPU adı ve PyTorch sürümü görünmelidir. Hücre durursa sonraki hücrelere geçmeyin; hatayı paylaşın.
4. Paket yükleme hücresini çalıştırıp yalnız `synapse-7200-data.zip` seçin.
5. Drive hücresini çalıştırın; Google Drive yetkisini kendiniz onaylayın. Yeni çıktı yolu `MyDrive/SynapseAI/synapse-balanced7200-v1/artifacts` olur.
6. Ayarları ilk çalışmada değiştirmeyin: **ResNet18 + DenseNet121, seed 42, 15 epoch, batch 16, baseline, tam ince ayar**.
7. Eğitim döngüsü hücresini çalıştırın. Modeller sırayla eğitilir. Her epoch sonunda ilerleme Drive’a kaydedilir. Bilgisayarı veya Colab sekmesini kapatmak oturumun süreceği garantisini vermez.
8. Eğitim bitince doğrulama özeti hücresini çalıştırın ve çıktısını paylaşın.
9. **`RUN_FINAL_TEST=False` olarak bırakın.** Eğitim ayarları ve değerlendirme planı kesinleşmeden testi açmayın. Son test ve indirme daha sonra yapılacak.

GPU süresi garanti edilmez. Bellek hatası alırsanız ayarları rastgele değiştirerek devam etmeyin; hatayı paylaşın. Yeni batch boyutu veya farklı eğitim protokolü yeni deney adı ve güncellenmiş son değerlendirme planı gerektirir.

## Bölmelerin anlamı

- Kaynağın **Testing** görüntüleri eğitim havuzuna taşınmaz. Bu ayrımın hasta düzeyinde veya özgün/resmî test ayrımı olduğu doğrulanmamıştır.
- SHA-256, çözülmüş RGB piksel hashleri ve dHash/MAE ile tekrar grupları çıkarılır. Benzerlik denetimi hasta kimliği tespiti değildir.
- Testle aynı benzerlik grubunda kalan **Training** görüntüleri eğitimden dışlanır. Etiket çelişkili gruplar dışlanır; hiçbir örnek yeniden etiketlenmez.
- Kalan Training grupları sınıflar gözetilerek yaklaşık %75 eğitim, %10 model seçimi, %7,5 kalibrasyon ve %7,5 eşik belirleme şeklinde ayrılır. Bir grup iki bölmeye dağıtılmaz.
- Bu nedenle 5.600 görüntünün tamamı ağırlık güncellemede kullanılmaz. Kesin sayılar denetim özetinde bulunur; denge için yapay çoğaltma yapılmaz.
- Baseline sıcaklığı 1’dir. Ayrı kalibrasyon kümesi ileride kontrollü kalibrasyon varyantı için ayrılmıştır; baseline’ın kalibre edildiği iddia edilmez.
- Test içindeki tekrarlar aynı grupta raporlanır ve bootstrap grup düzeyinde yapılır. Görüntü sayısı bağımsız hasta sayısı değildir.

## Bağlantı koparsa

Aynı notebook’u aynı paket ve deney adıyla tekrar çalıştırın. Aynı eğitim ayarlarını koruyun. `--resume` son tamamlanmış epoch’tan devam eder; epoch ortasındaki kesinti o epoch’un yeniden çalışmasına yol açar. Tamamlanan aynı koşu korunur. Farklı veri veya ayarla eski ilerleme dosyası kullanılmaz.

## Eğitimden sonra

Son test için iki baseline/seed42 checkpointi, eğitim bitmeden tanımlanmış plana göre değerlendirilir. Testten model veya eşik seçilmez. Sonuç paketi `synapse-7200-trained-models.zip` adını alır. İçe aktarmak için `.\scripts\import-colab.ps1 -Archive "paket-yolu.zip"` çalıştırın.

## V2

Önce temel paketi oluşturun. Ardından `python output/colab/build_v2.py` çalıştırıp `Synapse_AI_V2.ipynb` ile `synapse-v2-data.zip` dosyalarını eşleştirin. V2 aynı görüntüleri ve sabit bölmeleri kullanır. Eğitim sonuçları Drive’da ayrı tutulur.
