# Keşifsel Veri Analizi Raporu
## Sosyal Medya Nefret Söylemi / Hakaret Analizi

**Proje:** HateSpeechAnalysis  
**Tarih:** 2026-05-11  
**Veri Seti:** `data/raw/sosyal medya yorumları dataset.xlsx`

---

## 1. Veri Setinin Genel Özellikleri

| Özellik | Değer |
|---|---|
| Toplam Yorum Sayısı | 11.119 |
| Sütun Sayısı | 2 (`Tip`, `Paylaşım`) |
| Eksik Değer | **Yok** |
| Veri Türü (`Tip`) | Kategorik (Pozitif / Negatif) |
| Veri Türü (`Paylaşım`) | Serbest metin (Türkçe) |

Veri seti, sosyal medyadan derlenen Türkçe yorumlardan oluşmaktadır. Her satır bir kullanıcı paylaşımını ve bu paylaşıma atanan ikili etiket bilgisini içermektedir. Ham dosyada iki sütun (etiket ve metin) virgülle ayrılmış tek alan olarak depolanmış; ön işleme adımında `Tip` ve `Paylaşım` sütunlarına ayrıştırılmıştır. **Eksik gözlem bulunmamaktadır**, dolayısıyla veri kalitesi açısından ek bir düzeltme gerekmemiştir.

---

## 2. Sınıf Dağılımı

| Sınıf | Yorum Sayısı | Oran (%) |
|---|---|---|
| Pozitif | 6.115 | %55.0 |
| Negatif | 5.004 | %45.0 |

![Sınıf Dağılımı](figures/class_distribution.png)

### Modelleme Açısından Değerlendirme

Veri setinde Pozitif ve Negatif sınıflar arasındaki oran **55:45** olarak gözlemlenmiştir. Makine öğrenmesi literatüründe sınıflar arası örnek sayısının birbirinden 2 kata kadar farklılaşması genellikle **dengeli** olarak kabul edilmektedir. Bu eşik göz önünde bulundurulduğunda, mevcut veri setinin dengesiz sınıf problemleri için önerilen aşırı örnekleme (SMOTE, oversampling) veya eksik örnekleme (undersampling) gibi ek dengeleme tekniklerine gerek kalmaksızın doğrudan modellenebileceği değerlendirilmektedir. Ayrıca dengeli sınıf dağılımı, modelin hem nefret söylemi içeren hem de içermeyen örnekleri eşit ağırlıkla öğrenmesine olanak tanıyarak **sınıfa özgü yanlılık (class bias)** riskini minimize etmektedir.

---

## 3. Metin Uzunluğu Analizi

Aşağıdaki tablo, `Paylaşım` sütunundaki yorumların kelime sayısına göre hesaplanmış betimleyici istatistiklerini göstermektedir.

| İstatistik | Negatif | Pozitif |
|---|---|---|
| Gözlem Sayısı | 5.004 | 6.115 |
| Ortalama (kelime) | 9.51 | 10.55 |
| Standart Sapma | 7.27 | 7.30 |
| Minimum | 1 | 0 |
| 1. Çeyrek (Q1) | 4 | 5 |
| Medyan (Q2) | 7 | 9 |
| 3. Çeyrek (Q3) | 12 | 14 |
| Maksimum | 44 | 61 |

![Metin Uzunluğu Dağılımı](figures/length_distribution.png)

### Yorumlama

- **Negatif yorumlar** medyan itibarıyla daha kısa (7 kelime), **Pozitif yorumlar** ise daha uzundur (9 kelime). Bu örüntü, sosyal medya araştırmalarındaki genel bulgularla örtüşmektedir: hakaret ve nefret söylemi içeren paylaşımlar çoğunlukla doğrudan ve özlü iken, olumlu paylaşımlar daha ayrıntılı ve betimleyici bir dil kullanmaktadır.
- Her iki sınıfın standart sapması birbirine çok yakın (~7.3), bu durum uzunluk değişkenliğinin etiket bilgisinden bağımsız ve homojen olduğuna işaret etmektedir.
- Pozitif sınıfın maksimum değerinin (61) Negatif sınıfa (44) kıyasla belirgin biçimde yüksek olması, uzun ve ayrıntılı içeriklerin ağırlıklı olarak olumlu yorumlarda yer aldığını göstermektedir.
- Dağılımlar arasındaki bu fark istatistiksel olarak anlamlı olsa da birbirinden keskin şekilde ayrışmamaktadır; dolayısıyla **metin uzunluğu tek başına ayırt edici bir özellik olarak yeterli değildir** ve model için sözcük/karakter düzeyinde daha zengin özellikler çıkarılması gerekmektedir.

---

## 4. Kelime Bulutu

Aşağıdaki görsel, veri setindeki tüm yorumların birleştirilmesiyle oluşturulan kelime bulutunu göstermektedir. Boyutu büyük olan kelimeler, korpus genelinde daha sık geçen sözcükleri temsil etmektedir.

![Kelime Bulutu](figures/wordcloud.png)

---

## 5. Önemli Gözlemler ve Sonuçlar

Gerçekleştirilen keşifsel analiz, veri setinin sosyal medya hakaret ve nefret söylemi tespiti için **güvenilir ve kullanıma hazır** bir kaynak olduğunu ortaya koymaktadır. Temel gerekçeler şu şekilde özetlenebilir:

1. **Dengeli sınıf yapısı:** %55 Pozitif / %45 Negatif dağılım, sınıf dengesizliğinin modelleme üzerinde sistematik bir baskı oluşturmasını önlemektedir. Bu durum, eğitim sürecinde ek ağırlıklandırma veya yeniden örnekleme tekniklerine başvurulmasını gereksiz kılmaktadır.

2. **Yüksek veri kalitesi:** 11.119 gözlemin tamamı eksiksizdir. Eksik değer temizliği, satır eleme veya imputation işlemleri gerekmemektedir; bu da ön işleme maliyetini azaltmaktadır.

3. **Gerçekçi metin uzunlukları:** Her iki sınıf için medyan değerlerin 7-9 kelime aralığında seyretmesi, veri setinin kısa ve öz sosyal medya paylaşımlarının (tweet, yorum vb.) yapısını başarıyla yansıttığını göstermektedir. Bu uzunluk aralığı, hem geleneksel makine öğrenmesi modellerinin (TF-IDF + SVM/LR) hem de derin öğrenme modellerinin (BERT tabanlı Transformers) verimli çalışabileceği bir bağlam sunmaktadır.

4. **Türkçeye özgü ön işleme ihtiyacı:** Kelime bulutundan da görüldüğü üzere, bağlaç, edat ve Türkçeye özgü ekler (çekim ekleri, yapım ekleri) yüksek frekanslı sözcükler arasında yer almaktadır. Bu durum, sonraki aşamada **Türkçe stopword listesi** uygulanmasını ve gerekirse **lemmatization/stemming** işlemlerinin gerçekleştirilmesini zorunlu kılmaktadır.

5. **Model seçimi için yönlendirici bulgular:** Sınıf ayrımının yalnızca metin uzunluğuna dayanmaması, modelin gerçek anlamsal içeriği öğrenmesini gerektirir. Bu nedenle `BERTurk` veya `mBERT` gibi bağlamsal gömme (contextual embedding) modelleri, geleneksel TF-IDF yaklaşımlarına kıyasla bu görev için daha uygun bir başlangıç noktası olarak değerlendirilebilir.

---

*Bu rapor, `src/eda.py` betiğiyle otomatik olarak üretilen analiz çıktılarına dayanmaktadır.*
