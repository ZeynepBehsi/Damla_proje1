import os
import re
import random
import pandas as pd
import nltk

nltk.download("stopwords", quiet=True)
from nltk.corpus import stopwords

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "sosyal medya yorumları dataset.xlsx")
OUT_PATH  = os.path.join(BASE_DIR, "data", "processed", "cleaned_dataset.csv")

# ---------------------------------------------------------------------------
# 1. Veri okuma ve ayrıştırma
# ---------------------------------------------------------------------------
raw = pd.read_excel(DATA_PATH)
split = raw.iloc[:, 0].str.split(",", n=1, expand=True)
split.columns = ["Tip", "Paylaşım"]
split["Tip"]      = split["Tip"].str.strip()
split["Paylaşım"] = split["Paylaşım"].str.strip()
df = split.dropna(subset=["Tip", "Paylaşım"]).reset_index(drop=True)

print("=" * 60)
print(f"Veri yüklendi  → {len(df)} satır, sütunlar: {df.columns.tolist()}")

# ---------------------------------------------------------------------------
# 2. NLTK Türkçe stopword listesi
# ---------------------------------------------------------------------------
TR_STOPWORDS = set(stopwords.words("turkish"))
print(f"NLTK Türkçe stopword sayısı: {len(TR_STOPWORDS)}")

# ---------------------------------------------------------------------------
# 3. Temizlik fonksiyonu
# ---------------------------------------------------------------------------
def clean_text(text: str) -> str:
    text = str(text).lower()                          # a) küçük harf
    text = re.sub(r"http\S+|www\.\S+", " ", text)    # b) URL sil
    text = re.sub(r"@\w+", " ", text)                 # b) @etiket sil
    text = re.sub(r"[^\w\s]", " ", text)              # c) noktalama sil
    text = re.sub(r"\d+", " ", text)                  # c) rakam sil
    tokens = text.split()
    tokens = [t for t in tokens if t not in TR_STOPWORDS]  # d) stopword çıkar
    text = " ".join(tokens)
    text = re.sub(r"\s+", " ", text).strip()          # e) fazla boşluk
    return text

# ---------------------------------------------------------------------------
# 4. Temizlenmiş sütun oluştur
# ---------------------------------------------------------------------------
df["Temiz_Paylasim"] = df["Paylaşım"].apply(clean_text)

print(f"Temizlik tamamlandı → 'Temiz_Paylasim' sütunu eklendi.")
print(f"Boş kalan temiz metin sayısı: {(df['Temiz_Paylasim'].str.strip() == '').sum()}")

# ---------------------------------------------------------------------------
# 5. CSV'ye kaydet
# ---------------------------------------------------------------------------
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
df[["Tip", "Paylaşım", "Temiz_Paylasim"]].to_csv(OUT_PATH, index=False, encoding="utf-8-sig")
print(f"Kaydedildi       → {OUT_PATH}")

# ---------------------------------------------------------------------------
# 6. Rastgele 3 örnek karşılaştırma
# ---------------------------------------------------------------------------
print()
print("=" * 60)
print("ÖRNEK KARŞILAŞTIRMALAR (rastgele 3 yorum)")
print("=" * 60)

random.seed(42)
sample_idx = random.sample(range(len(df)), 3)

for i, idx in enumerate(sample_idx, 1):
    row = df.iloc[idx]
    print(f"\n[Örnek {i}]  Sınıf: {row['Tip']}")
    print(f"  Orijinal   : {row['Paylaşım']}")
    print(f"  Temizlenmiş: {row['Temiz_Paylasim']}")

print()
print("=" * 60)
print("Ön işleme tamamlandı.")
print("=" * 60)
