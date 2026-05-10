import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, confusion_matrix

# ── Paths ──────────────────────────────────────────────────────────────────
DATA_PATH    = "data/processed/cleaned_dataset.csv"
FIGURES_DIR  = "reports/figures"
MODELS_DIR   = "models"

os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# ── 1. Veri Yükleme ────────────────────────────────────────────────────────
print("=" * 60)
print("VERİ YÜKLENİYOR...")
print("=" * 60)

df = pd.read_csv(DATA_PATH)
df.dropna(subset=["Temiz_Paylasim", "Tip"], inplace=True)
df = df[df["Temiz_Paylasim"].str.strip() != ""]

print(f"Toplam örnek sayısı : {len(df)}")
print(f"Sınıf dağılımı:\n{df['Tip'].value_counts()}\n")

X = df["Temiz_Paylasim"].astype(str)
y = df["Tip"]

# ── 2. Train / Test Bölünmesi ──────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"Eğitim seti : {len(X_train)} örnek")
print(f"Test seti   : {len(X_test)} örnek\n")

# ── 3. TF-IDF Vektörizasyon ────────────────────────────────────────────────
print("TF-IDF vektörizasyonu yapılıyor...")
tfidf = TfidfVectorizer(max_features=5000, min_df=2)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf  = tfidf.transform(X_test)
print(f"TF-IDF matrisi boyutu (train): {X_train_tfidf.shape}\n")

# ── 4. Lojistik Regresyon – GridSearchCV ───────────────────────────────────
print("=" * 60)
print("LOJİSTİK REGRESYON – GridSearchCV (cv=5)")
print("=" * 60)

lr_param_grid = {
    "C":      [0.1, 1, 10, 100],
    "solver": ["liblinear", "lbfgs"],
}

lr_grid = GridSearchCV(
    LogisticRegression(max_iter=2000, random_state=42),
    lr_param_grid,
    cv=5,
    scoring="f1_macro",
    n_jobs=-1,
    verbose=1,
)
lr_grid.fit(X_train_tfidf, y_train)

print(f"\n✔  En İyi Parametreler (Logistic Regression) : {lr_grid.best_params_}")
print(f"✔  En İyi CV F1-macro Skoru                  : {lr_grid.best_score_:.4f}\n")

best_lr   = lr_grid.best_estimator_
y_pred_lr = best_lr.predict(X_test_tfidf)

print("── Lojistik Regresyon – Test Seti Classification Report ──")
print(classification_report(y_test, y_pred_lr))

# ── 5. LinearSVC (SVM) – GridSearchCV ─────────────────────────────────────
print("=" * 60)
print("LinearSVC (SVM) – GridSearchCV (cv=5)")
print("=" * 60)

svm_param_grid = {
    "C":        [0.1, 1, 10, 100],
    "max_iter": [2000, 5000],
}

svm_grid = GridSearchCV(
    LinearSVC(random_state=42),
    svm_param_grid,
    cv=5,
    scoring="f1_macro",
    n_jobs=-1,
    verbose=1,
)
svm_grid.fit(X_train_tfidf, y_train)

print(f"\n✔  En İyi Parametreler (LinearSVC)           : {svm_grid.best_params_}")
print(f"✔  En İyi CV F1-macro Skoru                  : {svm_grid.best_score_:.4f}\n")

best_svm   = svm_grid.best_estimator_
y_pred_svm = best_svm.predict(X_test_tfidf)

print("── LinearSVC (SVM) – Test Seti Classification Report ──")
print(classification_report(y_test, y_pred_svm))

# ── 6. Özet Karşılaştırma ─────────────────────────────────────────────────
print("=" * 60)
print("ÖZET – EN İYİ HİPERPARAMETRELER VE SONUÇLAR")
print("=" * 60)

from sklearn.metrics import f1_score, accuracy_score

acc_lr  = accuracy_score(y_test, y_pred_lr)
f1_lr   = f1_score(y_test, y_pred_lr, average="macro")
acc_svm = accuracy_score(y_test, y_pred_svm)
f1_svm  = f1_score(y_test, y_pred_svm, average="macro")

print(f"{'Model':<25} {'Best Params':<40} {'Accuracy':>9} {'F1-macro':>9}")
print("-" * 90)
print(f"{'Logistic Regression':<25} {str(lr_grid.best_params_):<40} {acc_lr:>9.4f} {f1_lr:>9.4f}")
print(f"{'LinearSVC (SVM)':<25} {str(svm_grid.best_params_):<40} {acc_svm:>9.4f} {f1_svm:>9.4f}")
print()

# ── 7. Confusion Matrix – SVM ──────────────────────────────────────────────
def plot_cm(y_true, y_pred, title, filepath):
    labels = sorted(y_true.unique())
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=labels, yticklabels=labels, ax=ax,
    )
    ax.set_xlabel("Tahmin Edilen")
    ax.set_ylabel("Gerçek")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(filepath, dpi=150)
    plt.close()
    print(f"Confusion matrix kaydedildi → {filepath}")

plot_cm(
    y_test, y_pred_svm,
    "LinearSVC (Optimize) – Confusion Matrix",
    os.path.join(FIGURES_DIR, "cm_svm_optimized.png"),
)

plot_cm(
    y_test, y_pred_lr,
    "Logistic Regression (Optimize) – Confusion Matrix",
    os.path.join(FIGURES_DIR, "cm_logreg_optimized.png"),
)

# ── 8. Model & Vektörizer Kaydetme ────────────────────────────────────────
joblib.dump(tfidf,    os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl"))
joblib.dump(best_lr,  os.path.join(MODELS_DIR, "logreg_optimized.pkl"))
joblib.dump(best_svm, os.path.join(MODELS_DIR, "svm_optimized.pkl"))

print(f"\nModeller kaydedildi:")
print(f"  {MODELS_DIR}/tfidf_vectorizer.pkl")
print(f"  {MODELS_DIR}/logreg_optimized.pkl")
print(f"  {MODELS_DIR}/svm_optimized.pkl")
print("\nTüm işlemler tamamlandı.")
