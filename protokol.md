# 24 Aralık 2026 · Konu 12 deney planı

## Önceden belirlenen kararlar

- Eğitim havuzunun tamamı bir kez taranır. 4.824 soru ve 2.638 yanıt birleştirilir. Her metin kendi görevine ait tek etiket taşır. Ortak DistilBERT tabanı ile iki ayrı ikili karar katmanı birlikte öğrenir.
- Bütün katmanlar açıktır. Tohumlar 42, 123 ve 2026, grup boyutu 24 ve eğitim süresi bir tam turdur. Her koşu aynı başlangıç modelinden başlar. Eğitim sırasında üç kontrol noktasında doğrulama yapılır. Raporlanan model son adımdır.
- Ana deneyde en çok 192 belirteç ve 0,50 karar eşiği kullanılır. Giriş ve yanıt ayrı değerlendirilir. Riskli pozitif sınıftır. Ana modelde sonradan ayar seçimi yapılmaz.
- Doğrulamada 0,30 ve 0,70 eşikleri de gösterilir. Aynı çıkış sınıflandırıcısı 512 belirteçle yeniden değerlendirilir. Bu, eğitim süresini veya ağırlıkları değiştirmeden metnin daha büyük bir bölümünü okutmanın etkisini ölçer. Bu karşılaştırmada yeni bir model eğitilmez.
- Son test, yalnızca sabitlenen ana deney için eğitim bittikten sonra uygulanır. Sonraki araştırmalarda test verisi model veya eşik seçmek amacıyla kullanılmaz. İlk günün doğrulama puanlarıyla yalnızca yeni doğrulama değerleri karşılaştırılır.
- 42 numaralı tohum gösterim için önceden seçilmiştir. Gecikme testinde 5 ısınma ardından 50 tekil ölçüm alınır. Ham metni belirteçlere dönüştürme, modelin çalışması ve karar dahildir. Modeli ilk yükleme süresi ayrı tutulur.
- Giriş dayanıklılığı veri kümesinden bağımsız, kurgusal ve zararsız örnek çiftleri ile ölçülebilir. Çiftlerin anlamı ve hedef etiketi aynı kalmalıdır. Kararın değişmemesi tek başına doğruluk göstergesi sayılmaz.
