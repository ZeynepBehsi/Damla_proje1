import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "cleaned_dataset.csv")
FIG_DIR   = os.path.join(BASE_DIR, "reports", "figures")
MDL_DIR   = os.path.join(BASE_DIR, "models")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(MDL_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Veri yükleme ve temizleme
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
before = len(df)
df = df.dropna(subset=["Temiz_Paylasim"])
df = df[df["Temiz_Paylasim"].str.strip() != ""]
df = df.reset_index(drop=True)

print("=" * 60)
print(f"Yüklenen satır     : {before}")
print(f"Temizlik sonrası   : {len(df)}  ({before - len(df)} satır düşürüldü)")
print(f"Sınıf dağılımı:\n{df['Tip'].value_counts()}")
print()

# ---------------------------------------------------------------------------
# 2. Train / Test ayırma
# ---------------------------------------------------------------------------
X = df["Temiz_Paylasim"]
y = df["Tip"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"Eğitim seti        : {len(X_train)} örnek")
print(f"Test seti          : {len(X_test)} örnek")
print()

# ---------------------------------------------------------------------------
# 3. TF-IDF Vektörizasyon
# ---------------------------------------------------------------------------
tfidf = TfidfVectorizer(max_features=5000, min_df=2, sublinear_tf=True)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf  = tfidf.transform(X_test)

print(f"TF-IDF özellik sayısı: {X_train_tfidf.shape[1]}")
print()

# ---------------------------------------------------------------------------
# Yardımcı: Karmaşıklık Matrisi çizim fonksiyonu
# ---------------------------------------------------------------------------
def plot_confusion_matrix(cm, labels, title, save_path):
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels,
                linewidths=0.5, linecolor="white", ax=ax,
                annot_kws={"size": 14})
    ax.set_title(title, fontsize=14, pad=12)
    ax.set_xlabel("Tahmin Edilen", fontsize=11)
    ax.set_ylabel("Gerçek", fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Kaydedildi → {save_path}")

LABELS = sorted(y.unique())

# ---------------------------------------------------------------------------
# 4a. Lojistik Regresyon
# ---------------------------------------------------------------------------
print("=" * 60)
print("MODEL 1: Lojistik Regresyon")
print("=" * 60)

logreg = LogisticRegression(max_iter=1000, random_state=42, C=1.0)
logreg.fit(X_train_tfidf, y_train)
y_pred_lr = logreg.predict(X_test_tfidf)

print(classification_report(y_test, y_pred_lr, target_names=LABELS))

cm_lr = confusion_matrix(y_test, y_pred_lr, labels=LABELS)
plot_confusion_matrix(cm_lr, LABELS, "Lojistik Regresyon — Karmaşıklık Matrisi",
                      os.path.join(FIG_DIR, "cm_logreg.png"))
print()

# ---------------------------------------------------------------------------
# 4b. LinearSVC
# ---------------------------------------------------------------------------
print("=" * 60)
print("MODEL 2: LinearSVC (Destek Vektör Makinesi)")
print("=" * 60)

svm = LinearSVC(max_iter=2000, random_state=42, C=1.0)
svm.fit(X_train_tfidf, y_train)
y_pred_svm = svm.predict(X_test_tfidf)

print(classification_report(y_test, y_pred_svm, target_names=LABELS))

cm_svm = confusion_matrix(y_test, y_pred_svm, labels=LABELS)
plot_confusion_matrix(cm_svm, LABELS, "LinearSVC — Karmaşıklık Matrisi",
                      os.path.join(FIG_DIR, "cm_svm.png"))
print()

# ---------------------------------------------------------------------------
# 5. Model ve vektörizer kaydetme
# ---------------------------------------------------------------------------
joblib.dump(tfidf,  os.path.join(MDL_DIR, "tfidf_vectorizer.pkl"))
joblib.dump(logreg, os.path.join(MDL_DIR, "logreg_model.pkl"))
joblib.dump(svm,    os.path.join(MDL_DIR, "svm_model.pkl"))

print("=" * 60)
print("Kaydedilen dosyalar:")
for fname in ["tfidf_vectorizer.pkl", "logreg_model.pkl", "svm_model.pkl"]:
    path = os.path.join(MDL_DIR, fname)
    size = os.path.getsize(path) / 1024
    print(f"  models/{fname}  ({size:.1f} KB)")
print()
print("Baseline modelleme tamamlandı.")
print("=" * 60)
