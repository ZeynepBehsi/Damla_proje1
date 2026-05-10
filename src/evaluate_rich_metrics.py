import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.preprocessing import LabelBinarizer
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
)

# ── Paths ──────────────────────────────────────────────────────────────────
DATA_PATH   = "data/processed/cleaned_dataset.csv"
FIGURES_DIR = "reports/figures"
MODELS_DIR  = "models"

os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(MODELS_DIR,  exist_ok=True)

DPI = 300

# ── 1. Veri Yükleme ────────────────────────────────────────────────────────
print("=" * 65)
print("VERİ YÜKLENİYOR...")
print("=" * 65)

df = pd.read_csv(DATA_PATH)
df.dropna(subset=["Temiz_Paylasim", "Tip"], inplace=True)
df = df[df["Temiz_Paylasim"].str.strip() != ""]

print(f"Toplam örnek    : {len(df)}")
print(f"Sınıf dağılımı :\n{df['Tip'].value_counts()}\n")

X = df["Temiz_Paylasim"].astype(str)
y = df["Tip"]

# ── 2. Train / Test ────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"Eğitim : {len(X_train)} | Test : {len(X_test)}\n")

# ── 3. TF-IDF ─────────────────────────────────────────────────────────────
tfidf = TfidfVectorizer(max_features=5000, min_df=2)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf  = tfidf.transform(X_test)

# Pozitif sınıf için binary label (ROC/PR hesabı)
lb = LabelBinarizer()
lb.fit(y_train)
y_test_bin = lb.transform(y_test).ravel()   # 1 → Pozitif
pos_label   = lb.classes_[1]                # 'Pozitif'

# ── 4. Modelleri En İyi Parametrelerle Tanımla & Eğit ─────────────────────
models = {
    "Logistic Regression": LogisticRegression(C=10, solver="liblinear",
                                               max_iter=2000, random_state=42),
    "LinearSVC (SVM)":     LinearSVC(C=1, max_iter=2000, random_state=42),
}

results = {}

for name, model in models.items():
    print("=" * 65)
    print(f"MODEL: {name}")
    print("=" * 65)

    model.fit(X_train_tfidf, y_train)
    y_pred = model.predict(X_test_tfidf)

    # Karar skoru (ROC için)
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X_test_tfidf)[:, list(model.classes_).index(pos_label)]
    else:
        scores = model.decision_function(X_test_tfidf)

    roc_auc = roc_auc_score(y_test_bin, scores)
    avg_prec = average_precision_score(y_test_bin, scores)

    print(f"ROC-AUC Skoru      : {roc_auc:.4f}")
    print(f"Avg Precision (AP) : {avg_prec:.4f}\n")
    print("── Classification Report ──────────────────────────────────")
    print(classification_report(y_test, y_pred))

    results[name] = {
        "model":   model,
        "y_pred":  y_pred,
        "scores":  scores,
        "roc_auc": roc_auc,
        "avg_prec": avg_prec,
    }

# ── 5. Özet Tablo ─────────────────────────────────────────────────────────
from sklearn.metrics import accuracy_score, f1_score

print("=" * 65)
print("ÖZET KARŞILAŞTIRMA TABLOSU")
print("=" * 65)
header = f"{'Model':<25} {'Accuracy':>10} {'F1-macro':>10} {'ROC-AUC':>10} {'Avg-Prec':>10}"
print(header)
print("-" * 65)
for name, r in results.items():
    acc = accuracy_score(y_test, r["y_pred"])
    f1  = f1_score(y_test, r["y_pred"], average="macro")
    print(f"{name:<25} {acc:>10.4f} {f1:>10.4f} {r['roc_auc']:>10.4f} {r['avg_prec']:>10.4f}")
print()

# ── 6. Grafik Yardımcı Fonksiyonu ─────────────────────────────────────────
COLORS = {"Logistic Regression": "#2196F3", "LinearSVC (SVM)": "#FF5722"}

def save_cm(y_true, y_pred, title, filepath):
    labels = sorted(y_true.unique())
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=labels, yticklabels=labels, ax=ax,
        linewidths=0.5, linecolor="gray",
    )
    ax.set_xlabel("Tahmin Edilen Sınıf", fontsize=12)
    ax.set_ylabel("Gerçek Sınıf", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(filepath, dpi=DPI)
    plt.close()
    print(f"Kaydedildi → {filepath}")

# ── 7. Confusion Matrix Grafikleri ────────────────────────────────────────
save_cm(
    y_test, results["Logistic Regression"]["y_pred"],
    "Logistic Regression – Confusion Matrix",
    os.path.join(FIGURES_DIR, "cm_logreg.png"),
)
save_cm(
    y_test, results["LinearSVC (SVM)"]["y_pred"],
    "LinearSVC (SVM) – Confusion Matrix",
    os.path.join(FIGURES_DIR, "cm_svm.png"),
)

# ── 8. Karşılaştırmalı ROC Eğrisi ─────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 6))
ax.plot([0, 1], [0, 1], "k--", lw=1, label="Rastgele Tahmin (AUC = 0.50)")

for name, r in results.items():
    fpr, tpr, _ = roc_curve(y_test_bin, r["scores"])
    ax.plot(fpr, tpr, color=COLORS[name], lw=2,
            label=f"{name} (AUC = {r['roc_auc']:.4f})")

ax.set_xlabel("False Positive Rate (FPR)", fontsize=12)
ax.set_ylabel("True Positive Rate (TPR)", fontsize=12)
ax.set_title("ROC Eğrisi Karşılaştırması", fontsize=13, fontweight="bold")
ax.legend(loc="lower right", fontsize=10)
ax.grid(alpha=0.3)
plt.tight_layout()
roc_path = os.path.join(FIGURES_DIR, "roc_curve_comparison.png")
plt.savefig(roc_path, dpi=DPI)
plt.close()
print(f"Kaydedildi → {roc_path}")

# ── 9. Karşılaştırmalı Precision-Recall Eğrisi ────────────────────────────
fig, ax = plt.subplots(figsize=(7, 6))

baseline = y_test_bin.sum() / len(y_test_bin)
ax.axhline(y=baseline, color="k", linestyle="--", lw=1,
           label=f"Baseline (AP = {baseline:.2f})")

for name, r in results.items():
    prec, rec, _ = precision_recall_curve(y_test_bin, r["scores"])
    ax.plot(rec, prec, color=COLORS[name], lw=2,
            label=f"{name} (AP = {r['avg_prec']:.4f})")

ax.set_xlabel("Recall", fontsize=12)
ax.set_ylabel("Precision", fontsize=12)
ax.set_title("Precision-Recall Eğrisi Karşılaştırması", fontsize=13, fontweight="bold")
ax.legend(loc="lower left", fontsize=10)
ax.grid(alpha=0.3)
plt.tight_layout()
pr_path = os.path.join(FIGURES_DIR, "pr_curve_comparison.png")
plt.savefig(pr_path, dpi=DPI)
plt.close()
print(f"Kaydedildi → {pr_path}")

# ── 10. Model & Vektörizer Kaydetme ───────────────────────────────────────
joblib.dump(tfidf,
            os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl"))
joblib.dump(results["Logistic Regression"]["model"],
            os.path.join(MODELS_DIR, "logreg_best.pkl"))
joblib.dump(results["LinearSVC (SVM)"]["model"],
            os.path.join(MODELS_DIR, "svm_best.pkl"))

print(f"\nModeller kaydedildi → {MODELS_DIR}/")
print("Tüm işlemler tamamlandı.")
