# Türkçe Sosyal Medya Metinlerinde Nefret Söylemi ve Hakaret Tespiti

Bu proje, Türkçe sosyal medya platformlarında paylaşılan metinlerin içerdiği nefret söylemi, hakaret ve siber zorbalık unsurlarını otomatik olarak tespit edebilen bir Doğal Dil İşleme (NLP) tabanlı makine öğrenmesi modelinin geliştirilmesini amaçlamaktadır.

## 🎯 Proje Amacı
Proje, metinleri iki farklı sınıfa ayıran bir **İkili Sınıflandırma (Binary Classification)** problemi olarak kurgulanmıştır:
* **Sınıf 0 (Negatif):** Temiz, zararlı içerik barındırmayan normal paylaşımlar.
* **Sınıf 1 (Pozitif):** Hakaret, küfür veya nefret söylemi barındıran paylaşımlar.

## 📁 Proje Yapısı

```text
Proje_1/
│
├── data/
│   ├── raw/                 # İşlenmemiş ham veri seti
│   └── processed/           # Temizlenmiş ve modele hazır veri (cleaned_dataset.csv)
│
├── src/                     # Kaynak kodlar (Python betikleri)
│   ├── preprocess.py        # Veri temizleme ve EDA işlemleri
│   ├── optimize_models.py   # GridSearchCV ile hiperparametre optimizasyonu
│   └── evaluate_rich_metrics.py # Zengin metrikler ve grafik görselleştirme betiği
│
├── models/                  # Eğitilmiş nihai modeller ve vektörizer
│   ├── tfidf_vectorizer.pkl
│   ├── logreg_optimized.pkl
│   └── svm_optimized.pkl
│
├── reports/
│   └── figures/             # Akademik kullanıma uygun yüksek çözünürlüklü grafikler
│       ├── cm_logreg.png
│       ├── cm_svm.png
│       ├── roc_curve_comparison.png
│       └── pr_curve_comparison.png
│
├── requirements.txt         # Proje bağımlılıkları
└── README.md                # Proje dokümantasyonu
```

## 🛠️ Metodoloji ve Teknik Adımlar

### 1. Veri Ön İşleme (Data Preprocessing)
Metinlerdeki gürültüler (URL'ler, mention'lar, özel karakterler, noktalama işaretleri) temizlenmiş, tüm karakterler küçük harfe dönüştürülmüştür. Veri seti, **%80 Eğitim** ve **%20 Test** olarak ayrılmıştır (`random_state=42`).

### 2. Özellik Çıkarımı (Feature Extraction)
Metin verileri, **TF-IDF (Term Frequency-Inverse Document Frequency)** yöntemi kullanılarak sayısal vektörlere dönüştürülmüştür. Gürültüyü azaltmak ve bellek optimizasyonu sağlamak amacıyla `max_features=5000` ve `min_df=2` parametreleri tercih edilmiştir.

### 3. Model Seçimi ve Hiperparametre Optimizasyonu
Derin öğrenme modellerinin yüksek hesaplama maliyetlerinden kaçınılarak, yüksek boyutlu metin verilerinde etkili olan **Lojistik Regresyon** ve **LinearSVC (SVM)** kullanılmıştır. Modellerin performansı **GridSearchCV** ile optimize edilmiştir.

## 📊 Sonuçlar ve Performans Metrikleri

2.224 örneklemden oluşan ayrılmış test seti üzerinde, Şampiyon Hiperparametrelerle elde edilen detaylı sonuçlar şöyledir:

| Model | Accuracy | Macro F1 | ROC-AUC | Avg. Precision | Pozitif Sınıf Recall (Duyarlılık) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** (`C=10`, `solver='liblinear'`) | **%85.97** | **0.8569** | **0.9288** | **0.9316** | **0.91** |
| **LinearSVC (SVM)** (`C=1`, `max_iter=2000`) | %85.61 | 0.8533 | 0.9266 | 0.9284 | 0.90 |

**💡 Temel Çıkarımlar:**
* **Yüksek Ayırma Gücü:** Her iki model de ~0.93 gibi çok yüksek bir ROC-AUC skoruna ulaşarak, nefret söylemini temiz metinlerden ayırmada akademik standartların üstünde bir performans sergilemiştir.
* **Hakaret Yakalama Başarısı:** Lojistik Regresyon modeli, sistemdeki gerçek hakaret/küfür içeren metinlerin **%91'ini (Recall: 0.91)** başarıyla tespit edebilmiştir. Siber zorbalık tespiti sistemlerinde tehlikeli içeriklerin gözden kaçmaması en kritik faktör olduğundan, bu metrik projenin pratik başarısını kanıtlamaktadır.
* **Maliyet/Performans:** Devasa donanım gücü gerektiren derin öğrenme mimarilerine ihtiyaç duyulmadan, geleneksel modellerle son derece rekabetçi bir sistem inşa edilmiştir.

## 📈 Görselleştirmeler
Makale ve raporlarda kullanılmak üzere üretilen tüm yüksek çözünürlüklü grafikler `reports/figures/` dizininde bulunmaktadır:
* Karmaşıklık Matrisleri (Confusion Matrices)
* Modeller Arası Karşılaştırmalı ROC Eğrisi (ROC Curve)
* Hassasiyet-Duyarlılık Eğrisi (Precision-Recall Curve)

## 🚀 Kurulum ve Kullanım

Projeyi kendi ortamınızda çalıştırmak için:

1. **Gereksinimleri Yükleyin:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Model Değerlendirmesini ve Grafik Çizimini Çalıştırın:**
   ```bash
   python src/evaluate_rich_metrics.py
   ```
