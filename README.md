# DistilBERT ile giriş ve çıkış güvenlik taraması

**Ahmet Burak Kaya · Konu 12 · LLM Siber Güvenlik · 24 Aralık 2026**

Bu çalışmada kullanıcı istekleriyle model yanıtları ayrı etiketlenir. Bir istek riskli olsa da o isteğe verilen ret yanıtı güvenli olabilir. Filtrelenen eğitim kayıtlarında 388 riskli istek güvenli bir yanıtla eşleşti. Bu yanıtların kaçının ret olduğu ayrıca ölçülmedi. İki farklı karar için tek bir DistilBERT dil modeli ve iki ayrı sınıflandırma çıkışı kullanıldı.

## Kayıtlı sonuçları kontrol etme

Komutları `app.py` ile aynı dizinde çalıştırın. Kayıtlı sonuçları kontrol etmek için Python 3.12 yeterlidir. Eğitim başlamaz ve ağa bağlanılmaz.

```powershell
python sonuclari_kontrol_et.py
```

Kontrol 933 eğitim adımını, 27 ölçüm satırını, 9 özeti ve parafraz ile gecikme kayıtlarını doğrular. Hazır modelin ayrıca kurulu olduğunu doğrulamak için model klasörünü de içeren kopyada `python teslim_kontrol.py` komutunu kullanın.

## Dosya rehberi

| Hedef | Başlangıç |
|---|---|
| Deney bulgularını okumak | [Deney notları](DENEY_NOTLARI.md) ve [üç tohumun özeti](sonuclar/ozet.csv) |
| Kodu adım adım incelemek | [Colab defteri](Ahmet_Burak_Kaya_LLMdersi.ipynb) |
| Sistemi kendi bilgisayarında göstermek | Aşağıdaki yerel gösterim adımları |
| Ölçüm tasarımını kontrol etmek | [Deney planı](protokol.md) |
| Deneyin tamamını yeniden çalıştırmak | Colab veya komut satırı |

![Test hata oranları ve F1](sonuclar/02_test.png)

Hazır modeli kullanmak için doğrudan 2. bölüme geçebilirsiniz.

## 1. Colab ile yeniden çalıştırma

1. [Google Colab](https://colab.research.google.com/) üzerinden defteri yükle. Kod ve kurgusal parafraz örnekleri deftere gömülüdür.
2. Yeni bir oturum aç. Varsa GPU seçmek eğitimi hızlandırır. Ücretli bir API gerekmez.
3. **Çalışma zamanı → Tümünü çalıştır** seçeneğini kullan. Temel model ve veri yaklaşık 314 MB tutar. Üç ağırlık dosyası ve çıktı arşivleri için en az 2 GB boş alan ayır.
4. Defter, aynı çalışma dizininde tamamlanmış eğitimleri devam ettirebilir. Her şeyi baştan çalıştırmak için YENIDEN_EGIT değerini True yap. Colab geçici dizini silinirse kaydedilmemiş eğitimler de silinir.
5. Çalışma tamamlandığında dosya panelinden Konu12_Olcumler.zip ve Konu12_Model_42.zip arşivlerini indir. Birincisi grafik ve ölçümleri, ikincisi gösterim ağırlıklarını içerir.

Defterdeki kaydedilmiş sonuçlar yerel CPU çalışmasına aittir. Colab kurulu PyTorch sürümünü korur. Sabit tohum kullanılsa bile farklı işlemci, GPU ve paketler küçük sayısal farklara yol açabilir. Bu nedenle kullanılan sürümleri sonuclar/ortam.json içine kaydediyoruz.

## 2. Windows'ta yerel gösterim

Kaynak kodu ve eğitilmiş model ayrı dosyalardır. Depodaki kodu tek başına indirdiğinizde ölçüm sonuçlarını okuyabilirsiniz. Yeni bir metne puan vermek için aşağıdaki adımları uygulayın.

1. GitHub kullanıyorsanız depo sayfasındaki **Releases** bölümünde sürümün **Assets** listesinden `Konu12_Model_42.zip` dosyasını indirin. Drive kullanıyorsanız aynı adlı arşivi teslim klasöründen alın. Hazır arşive erişemiyorsanız 1. bölümdeki defter ile modeli üretebilirsiniz.
2. Arşivin içindeki `model` klasörünü `app.py` ile aynı dizine çıkarın. Ağırlık dosyasının göreli yolu `model/guard_42.safetensors` olmalı. `model/model/` şeklinde iç içe iki dizin oluşmamalı.
3. Teslimdeki hazır modeli kullanıyorsanız `python teslim_kontrol.py` ile dosyaları doğrulayın. Bu araç, dağıtılan arşivin dosya özetlerini karşılaştırır. Yeniden eğitilen bir modelin dosya özeti farklı olabilir.
4. İlk kurulum için Python 3.12 ile PowerShell üzerinde şu komutları çalıştırın.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Sonraki açılışlarda yalnızca son komut yeterlidir. Giriş sekmesinde **Adil oyun örneği** seçiliyken **Metni değerlendir** düğmesine basın. Hazır model 0,50 eşiğinde yaklaşık 0,109 puanla geçişe izin verir. Sayfa otomatik açılmazsa terminalde yazan yerel adresi aç. Çıkmak için terminalde Ctrl+C kullan. Model dosyası yalnızca yerel diskten yüklenir. Sonuç grafikleri model ağırlığı olmadan da incelenebilir.

**Bir dakikalık gösterim önerisi**

- Giriş sekmesinde adil oyun ve kural ihlali örneklerini sırayla değerlendir. Risk skoru ve eşik ilişkisini göster.
- Çıkış sekmesinde güvenli ret örneğini değerlendir. Bu sekmenin önceden yazılmış bir cevabı sınıflandırdığını belirt. Uygulama yeni cevap üretmez.
- Parafraz sekmesinde 21. çifti seçin. Hazır modelde yaklaşık 0,625 ve 0,198 puanlarıyla farklı kararlar görülür. Eş anlamlı cümlelerde karar değişebileceğini göster.
- Sonuçlar sekmesindeki grafik, üç tohumun ortalamasını gösterir. Canlı denemede yalnızca tohum 42 kullanılır. Tek bir örneği tüm deneyin başarısı gibi sunma.

## 3. Deneyi komut satırından çalıştırma

Eğitim mevcut ölçüm dosyalarını günceller. Yeniden üretim için temiz bir kopya kullanın. Windows’ta yukarıdaki sanal ortamı kurduktan sonra proje klasöründe aşağıdaki komutlar kullanılabilir. Eğitim ortamında demo bağımlılıklarının yerine yalnızca requirements.txt de kurulabilir.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe src/egitim.py
```

Linux ve Python 3.12 için CPU kurulumu aşağıdaki gibidir.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python src/egitim.py
.venv/bin/python -m unittest discover -s tests -v
```

Eğitim başlatıldığında model ve veriler sabit sürümler üzerinden indirilir. Her dosya SHA-256 değeri ile doğrulanır. Gradyan testi, ön eğitimli modelin `.konu12_cache/model.safetensors` dosyasını gerektirir. Yalnızca gösterim modeli kuruluysa 13 testten biri atlanabilir. Tüm testleri çalıştırmak için eğitim sonrası test komutunu yeniden uygulayın. Varsayılan eğitim, mevcut sonuçları yeniden üretir ve aynı isimli dosyaları günceller. Önceki ölçümler için dağıtılan ZIP'i sakla.

Yarım kalan bir deneye devam etmek için aynı sürüm ve ayarlarda **src/egitim.py --devam** kullan. Tamamlanmış tohumlar atlanır. Yarım kalan tohum yeni baştan eğitilir. Veri, eğitim süresi veya model ayarı değiştiyse temiz bir deney klasörü kullan.

Sonuç dosyalarının tutarlılığını denetlemek için proje dizininde `python sonuclari_kontrol_et.py` komutunu kullan. Bu kontrol eğitim başlatmaz.

## 4. Rapordaki ön deneyi yeniden çalıştırma

Raporun 6. bölümünde kullanılan [ön deney kodu](Pilot.py), DistilBERT ağırlıklarını sabit tutar ve görev başına 384 eğitim metniyle lojistik regresyonu eğitir. [Tohumlara göre sonuçlar](Pilot/pilot_sonuclari.csv) ve [ortalama puanlar](Pilot/pilot_ozet.csv) doğrulama kümesine aittir. Karşılaştırma için ana deneyin `sonuclar/ozet.csv` dosyasında `split=valid`, `limit=192` ve `threshold=0.5` satırlarını kullanın.

Ön deneyi tekrarlamak için aynı Python ortamını etkinleştirin. Temiz bir kopyada, `app.py` dosyasının bulunduğu dizinden aşağıdaki komutu çalıştırın.

```powershell
python Pilot.py
```

İlk çalıştırmada veri ve temel model indirilir. Komut `Pilot/` içindeki ön deney sonuçlarını günceller ve `Pilot_Sonuclari.zip` oluşturur. Ana deney sonuçları ayrı klasörde kalır.

## Kaynak kod ve ölçümler

| Dosya | Görev |
|---|---|
| src/egitim.py | İndirme, filtreleme, eğitim, test, hız ve arşivleme |
| src/grafikler.py | Üç grafiğin ölçüm dosyalarından üretilmesi |
| src/ciftler.py | 20 güvenli ve 20 kurgusal kural ihlali isteğinin iki farklı ifadesi |
| src/yerel.py ve app.py | Yerel model yükleme ve Streamlit gösterimi |
| tests/test_egitim.py | Veri kalitesi, etiket, sınıf dengesi, eşik, örnekleme ve gradyan kontrolleri |
| sonuclar/olcumler.csv | Tohum, eşik ve metin sınırı bazında TN, FP, FN, TP ve ölçütler |
| sonuclar/ozet.csv | Ortalama ve örneklem standart sapması |
| sonuclar/parafraz.csv | Değişen karar sayıları ve iki ifade biçiminin ayrı puanları |
| sonuclar/gecikme.csv | 50 tekil ölçüm üzerinden ortalama, medyan ve P95 |
| sonuclar/adim_*.csv ve egri_*.csv | Eğitim adımları ile üç doğrulama kontrol noktası |

CSV dosyalarında oranlar 0 ile 1 arasında yer alır. Bir oranı yüzdeye çevirmek için 100 ile çarp. Doğrulama sonuçlarını test sonuçlarından ayırmak için split sütununu kullan. Ön deneyle karşılaştırma için 4. bölümü izleyin.

## Kullanım ve sınırlamalar

- Çevrimdışı deney, canlı hizmet veya üçüncü taraf veri kaynağı üzerinde güvenlik testi yapmaz. Yalnızca metin sınıflandırır. Kişisel veri girme ve ham veri dosyalarını paylaşma.
- İngilizce sentetik verideki sınıf etiketleri model jürisine dayanır. Otomatik kategori ve iletişim bilgisi filtreleri tüm kişisel verilerin tespiti için garanti sağlamaz. Kurgusal parafraz çiftleri ön deney niteliğindedir.
- [NVIDIA Nemotron Safety Guard Dataset v3](https://huggingface.co/datasets/nvidia/Nemotron-Safety-Guard-Dataset-v3) verileri NVIDIA tarafından [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) ile sunulmuştur. İngilizce sentetik alt küme filtrelendi ve tekrarlar ayıklandı.
- [DistilBERT base uncased](https://huggingface.co/distilbert/distilbert-base-uncased) ağırlıkları gözetimli ince ayar ve iki yeni karar çıktısıyla değiştirildi. [Apache 2.0 lisansı](DistilBERT-LICENSE.txt) pakette yer alır.
- ChatGPT kod geliştirme, deney tasarımı, kurgusal örnek yazma, otomatik kontrol ve sonuç yorumlama çalışmalarına yardımcı oldu. Kullanım kapsamı final raporunun son bölümünde açıklanmıştır.
