import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "sosyal medya yorumları dataset.xlsx")
FIG_DIR = os.path.join(BASE_DIR, "reports", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Veri okuma ve ayrıştırma
# ---------------------------------------------------------------------------
raw = pd.read_excel(DATA_PATH)

# Tek sütun "Tip,Paylaşım" formatında — ilk virgülden ikiye böl
split = raw.iloc[:, 0].str.split(",", n=1, expand=True)
split.columns = ["Tip", "Paylaşım"]
split["Tip"] = split["Tip"].str.strip()
split["Paylaşım"] = split["Paylaşım"].str.strip()
df = split.dropna(subset=["Tip", "Paylaşım"])

# ---------------------------------------------------------------------------
# 2. Genel bilgiler
# ---------------------------------------------------------------------------
print("=" * 60)
print("GENEL BİLGİLER")
print("=" * 60)
print(f"Toplam satır sayısı : {len(df)}")
print(f"Sütunlar            : {df.columns.tolist()}")
print()

print("Eksik değer kontrolü:")
print(df.isnull().sum())
print()

print("Sınıf dağılımı (value_counts):")
vc = df["Tip"].value_counts()
print(vc)
print()
print(f"Sınıf oranları (%):")
print(df["Tip"].value_counts(normalize=True).mul(100).round(2))
print()

# ---------------------------------------------------------------------------
# 3. Kelime sayısı özelliği
# ---------------------------------------------------------------------------
df["kelime_sayisi"] = df["Paylaşım"].str.split().str.len()

print("Kelime sayısı istatistikleri (sınıfa göre):")
print(df.groupby("Tip")["kelime_sayisi"].describe().round(2))
print()

# ---------------------------------------------------------------------------
# 4. Sınıf Dağılımı Bar Grafiği
# ---------------------------------------------------------------------------
palette = {"Pozitif": "#4CAF50", "Negatif": "#F44336"}
fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(vc.index, vc.values,
              color=[palette.get(t, "#888") for t in vc.index],
              edgecolor="white", linewidth=1.2)
for bar, val in zip(bars, vc.values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 80,
            f"{val:,}", ha="center", va="bottom", fontsize=12, fontweight="bold")
ax.set_title("Sınıf Dağılımı", fontsize=15, pad=14)
ax.set_xlabel("Sınıf", fontsize=12)
ax.set_ylabel("Yorum Sayısı", fontsize=12)
ax.set_ylim(0, vc.max() * 1.15)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
out = os.path.join(FIG_DIR, "class_distribution.png")
plt.savefig(out, dpi=150)
plt.close()
print(f"Kaydedildi → {out}")

# ---------------------------------------------------------------------------
# 5. Metin Uzunluğu Dağılımı (KDE)
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 5))
for tip, color in palette.items():
    subset = df[df["Tip"] == tip]["kelime_sayisi"]
    sns.kdeplot(subset, ax=ax, label=tip, color=color, fill=True, alpha=0.35, linewidth=2)
ax.set_title("Sınıfa Göre Metin Uzunluğu Dağılımı (Kelime Sayısı)", fontsize=14, pad=12)
ax.set_xlabel("Kelime Sayısı", fontsize=12)
ax.set_ylabel("Yoğunluk", fontsize=12)
ax.legend(fontsize=11)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
out = os.path.join(FIG_DIR, "length_distribution.png")
plt.savefig(out, dpi=150)
plt.close()
print(f"Kaydedildi → {out}")

# ---------------------------------------------------------------------------
# 6. Kelime Bulutu
# ---------------------------------------------------------------------------
all_text = " ".join(df["Paylaşım"].tolist())
wc = WordCloud(
    width=1200, height=600,
    background_color="white",
    max_words=200,
    collocations=False,
    colormap="RdYlGn",
).generate(all_text)

fig, ax = plt.subplots(figsize=(14, 7))
ax.imshow(wc, interpolation="bilinear")
ax.axis("off")
ax.set_title("Kelime Bulutu — Tüm Yorumlar", fontsize=16, pad=14)
plt.tight_layout()
out = os.path.join(FIG_DIR, "wordcloud.png")
plt.savefig(out, dpi=150)
plt.close()
print(f"Kaydedildi → {out}")

print()
print("=" * 60)
print("EDA tamamlandı. Görseller reports/figures/ altına kaydedildi.")
print("=" * 60)
