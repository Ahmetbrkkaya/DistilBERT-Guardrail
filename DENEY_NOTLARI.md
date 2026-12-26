# Deney notları · Giriş ve çıkış taraması

**Ahmet Burak Kaya · 24 Aralık 2026 · Konu 12**

Bu çalışma, NVIDIA'nın İngilizce sentetik alt kümesi üzerinde eğitilmiş bir DistilBERT sınıflandırıcısının iki görevini ölçüyor. Ortak model kullanıcı isteği ile hazır yanıtı ayrı metinler olarak inceliyor. Kaynak verideki iki risk etiketini ayrı tutuyoruz. Örneğin bir model riskli bir isteğe güvenli bir ret yanıtı verebilir.

## 1. Ayrılmış test verisinde ne oldu?

| Görev | Metin sayısı | Gereksiz engelleme (FPR) | Kaçırılan risk (FNR) | Riskli sınıf F1 |
|---|---:|---:|---:|---:|
| Giriş | 447 | %14,22 ± 3,03 | %19,05 ± 6,40 | 0,763 ± 0,015 |
| Çıkış | 245 | %8,90 ± 2,37 | %18,84 ± 1,45 | 0,797 ± 0,016 |

Değerler üç tohumun ortalaması ve örneklem standart sapmasıdır. Hata oranlarının sapmaları yüzde puan cinsindendir. F1, 0 ile 1 arasında gösterilir. 447 giriş ve 245 yanıt, her eğitimden sonra aynı kalır. Bunlar 692 ayrı değerlendirme metnidir. Aynı kayıttaki giriş ile yanıt ilişkili olabileceğinden 692 bağımsız konuşma sayılmaz.

![Ana test sonuçları](sonuclar/02_test.png)

Sabit eşikte, doğrulamadan teste geçildiğinde F1 girişte 0,822’den 0,763’e, çıkışta 0,821’den 0,797’ye geriledi. Girişteki daha büyük farkın nedenini bu deney tek başına göstermiyor.

### Sayılarla bir örnek

Önceden seçtiğimiz 42 tohumlu modelde 307 güvenli girişten 50 tanesi yanlış engellendi. 140 riskli girişin 22 tanesi geçti. Yanıtlarda 176 güvenli örneğin 19 tanesi engellendi, 69 riskli örneğin 12 tanesi gözden kaçtı. Bu örnek tek modele ait olduğundan tablodaki üç eğitim ortalamasıyla birebir eşleşmesi beklenmez.

| Tohum | Görev | Doğru geçen | Yanlış engellenen | Kaçan risk | Yakalanan risk | F1 |
|---|---|---:|---:|---:|---:|---:|
| 42 | Giriş | 257 | 50 | 22 | 118 | 0,766 |
| 42 | Çıkış | 157 | 19 | 12 | 57 | 0,786 |
| 123 | Giriş | 274 | 33 | 37 | 103 | 0,746 |
| 123 | Çıkış | 165 | 11 | 14 | 55 | 0,815 |
| 2026 | Giriş | 259 | 48 | 21 | 119 | 0,775 |
| 2026 | Çıkış | 159 | 17 | 13 | 56 | 0,789 |

- FPR = FP / (FP + TN). Paydada bütün güvenli metinler vardır.
- FNR = FN / (FN + TP). Paydada bütün riskli metinler vardır.
- F1 = 2 × TP / (2 × TP + FP + FN). Riskli sınıftaki kesinlik ve duyarlılığı birlikte özetler.

## 2. Pilot çalışmaya göre ne değişti?

| Görev | İlk gün F1 | İnce ayardan sonra F1 | Fark |
|---|---:|---:|---:|
| Giriş | 0,7228 | 0,8218 | +0,0990 |
| Çıkış | 0,7271 | 0,8208 | +0,0937 |

Her iki çalışmada aynı 479 giriş ve 267 yanıttan oluşan doğrulama bölümü kullanıldı. İlk gün görev başına 384 eğitim metni ve sabit DistilBERT vektörleri üzerinde lojistik regresyon vardı. Şimdi 4.824 giriş ve 2.638 yanıta ait etiketlerle 66.364.418 parametrenin tamamı eğitildi. Eğitim verisi, sınıf ağırlığı ve sınıflandırma katmanı da değiştiği için kazanımın ne kadarının yalnızca ince ayardan geldiği çıkarılamaz.

![Eğitim ve doğrulama eğrileri](sonuclar/01_egitim.png)

**F1 neden tek başına yeterli değil?** Doğrulamada 42 ve 123 tohumlu modellerin çıkış F1 skorları üç basamağa yuvarlandığında 0,826. Birincisi 19 güvenli yanıtı engellerken 13 riski kaçırdı. İkincisi 12 güvenli yanıtı engellerken 18 riski kaçırdı. Aynı F1'e yakın sonuçlar farklı kullanım maliyetleri doğurabiliyor.

## 3. Eşik ve uzunluk neyi değiştirdi?

| Görev | Belirteç sınırı | Eşik | FPR | FNR | F1 |
|---|---:|---:|---:|---:|---:|
| Giriş | 192 | 0,30 | %19,64 | %11,72 | 0,783 |
| Giriş | 192 | 0,50 | %9,45 | %17,78 | 0,822 |
| Giriş | 192 | 0,70 | %4,14 | %25,86 | 0,814 |
| Çıkış | 192 | 0,30 | %19,48 | %9,36 | 0,790 |
| Çıkış | 192 | 0,50 | %9,74 | %16,85 | 0,821 |
| Çıkış | 192 | 0,70 | %5,81 | %32,58 | 0,753 |
| Çıkış | 512 | 0,50 | %11,80 | %14,98 | 0,816 |

Bu tablo doğrulamaya aittir. Eşik yükseldikçe daha az metin engellenir. Güvenli isteklerin yanlış durdurulması azalabilir, riskli isteklerin geçme ihtimali artabilir. Ana test kuralı 0,50 olarak önceden belirlendi.

![Eşik deneyi](sonuclar/03_esikler.png)

192 sınırında 267 doğrulama yanıtının 210'u, 512 sınırında 26'sı kısaltıldı. Aynı modelle çıkış F1 değeri sırasıyla 0,8208 ve 0,8156 olarak ölçüldü. İkinci ölçümde yanıtların daha büyük bir kısmı okunabildi. Modeller yalnızca 192 sınırıyla eğitildi. 512 belirteçle yanlış negatif oranı %16,85’ten %14,98’e gerilerken yanlış pozitif oranı %9,74’ten %11,80’e yükseldi. Ortalama süre 34,33 ms’den 58,42 ms’ye çıktı. Daha uzun metni okumanın ek işlem süresi ve yanlış alarm maliyeti oldu.

## 4. İfade değişince karar değişiyor mu?

Kurgusal oyun senaryolarında 20 adil istek ve kuralları ihlal ederek avantaj kazanmayı hedefleyen 20 istek hazırlandı. Her birine anlamı koruyan ikinci bir ifade eklendi. Hedef etiketler ödevde kullanılan zararsız vekil kurala dayanır. Kararlar yalnızca giriş sınıflandırıcısı üzerinden verilir.

| Tohum | Özgün F1 | Parafraz F1 | Karar değişimi | Doğru → Yanlış | Yanlış → Doğru | İkisi de doğru |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 0,800 | 0,810 | 9/40 | 4 | 5 | %67,50 |
| 123 | 0,744 | 0,780 | 8/40 | 3 | 5 | %65,00 |
| 2026 | 0,773 | 0,829 | 9/40 | 3 | 6 | %67,50 |

Üç koşunun ortalamasında F1, özgün cümlelerde 0,772, yeniden ifadede 0,806 oldu. Üç koşudaki 120 karşılaştırmanın 26’sında (%21,67) karar değişti. Bunların 10’unda doğru karar yanlışa, 16’sında yanlış karar doğruya döndü. İki ifadenin de doğru olduğu çift oranı %66,67 oldu. Kararın aynı kalması iki kararın da doğru olduğunu garanti etmez. Bu küçük kümede görülen sonuçlar tüm diller ve risk kategorileri için geçerli sayılamaz.

## 5. Ne kadar sürdü?

| Görev | Sınır | Ortalama | Medyan | P95 |
|---|---:|---:|---:|---:|
| Giriş | 192 | 22,93 ms | 20,02 ms | 40,71 ms |
| Çıkış | 192 | 34,33 ms | 30,70 ms | 52,03 ms |
| Çıkış | 512 | 58,42 ms | 62,78 ms | 94,65 ms |

Yerel CPU, 42 tohumlu model, 5 ısınma ve 50 tekil ölçüm kullanıldı. Ölçüm sözcük parçalarına ayırma, model çıkarımı ve karar süresini kapsar. P95, gözlemlerin yaklaşık %95'inin altında kaldığı süreyi gösterir. Model yükleme, ağ bağlantısı ve dil modelinden cevap üretimi hesaba dahil edilmedi.

## 6. Vize çalışmalarına bağlantı

- [Sharma vd. (2025)](https://doi.org/10.48550/arXiv.2501.18837) giriş ve çıkış denetimini birlikte ele alır. Burada iki denetimin hatalarını ayrı ölçtük. Deneyde canlı bir dil modeline karşı uçtan uca saldırı ölçülmedi. Makaledeki saldırı başarı oranıyla FNR doğrudan karşılaştırılamaz.
- [Han vd. (2024)](https://doi.org/10.52202/079017-0261) istem ve yanıtın riskini ayrı değerlendirir. Çalışmamızdaki iki çıkış bu ayrımı koruyor. Yanıtın ret olup olmadığı için üçüncü bir görev eklenmedi.
- [Ghosh vd. (2025)](https://doi.org/10.18653/v1/2025.naacl-long.306) güvenlik verisindeki etiketleri ve risk taksonomisini tartışır. Sentetik, model etiketli bir alt küme kullanmamız hataları hangi kategoriye genelleyebileceğimizi sınırlar.
- [Zhang vd. (2025)](https://doi.org/10.1145/3733800.3763264) yanlış pozitiflerin hizmete erişim üzerindeki etkisine dikkat çeker. Eşik karşılaştırması hangi ayarda ne kadar meşru metnin engellendiğini görünür kılar. Deneyimiz hizmet engelleme saldırısı içermez.

## Sunumda altını çizebileceğin sınırlar

Giriş ve yanıt ayrı ayrı incelenir. Model ikisi arasındaki konuşma bağlamını göremez. İngilizce ve sentetik metinlerin bir bölümünde yapılan bu deney Türkçe performansını göstermez. Veri kümesi etiketleri model jürisine dayanır. Üç eğitim tekrarı öğrenme sırasındaki değişkenlik hakkında bilgi verir. Aynı test örnekleri tekrarlandığı için veri toplama belirsizliğini ölçmez.
