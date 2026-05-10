import os
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
from torch.utils.data import Dataset

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "cleaned_dataset.csv")
FIG_DIR   = os.path.join(BASE_DIR, "reports", "figures")
MDL_DIR   = os.path.join(BASE_DIR, "models", "bert_model")
CKPT_DIR  = os.path.join(BASE_DIR, "models", "bert_checkpoints")
os.makedirs(FIG_DIR,  exist_ok=True)
os.makedirs(MDL_DIR,  exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Cihaz tespiti  (MPS > CUDA > CPU)
# ---------------------------------------------------------------------------
if torch.backends.mps.is_available():
    DEVICE = "mps"
elif torch.cuda.is_available():
    DEVICE = "cuda"
else:
    DEVICE = "cpu"

print("=" * 60)
print(f"Kullanılan cihaz   : {DEVICE.upper()}")
print(f"PyTorch sürümü     : {torch.__version__}")

# ---------------------------------------------------------------------------
# 2. Veri yükleme
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
df = df.dropna(subset=["Temiz_Paylasim"])
df = df[df["Temiz_Paylasim"].str.strip() != ""].reset_index(drop=True)
print(f"Toplam örnek       : {len(df)}")
print(f"Sınıf dağılımı:\n{df['Tip'].value_counts()}")
print()

# ---------------------------------------------------------------------------
# 3. Etiket kodlama
# ---------------------------------------------------------------------------
label2id = {"Negatif": 0, "Pozitif": 1}
id2label  = {0: "Negatif", 1: "Pozitif"}
df["label"] = df["Tip"].map(label2id)

# ---------------------------------------------------------------------------
# 4. Train / Test ayrımı  (%80 / %20, stratified)
# ---------------------------------------------------------------------------
train_texts, test_texts, train_labels, test_labels = train_test_split(
    df["Temiz_Paylasim"].tolist(),
    df["label"].tolist(),
    test_size=0.20,
    random_state=42,
    stratify=df["label"],
)
print(f"Eğitim seti        : {len(train_texts)} örnek")
print(f"Test seti          : {len(test_texts)} örnek")
print()

# ---------------------------------------------------------------------------
# 5. BERTurk Tokenizer
# ---------------------------------------------------------------------------
MODEL_NAME = "dbmdz/bert-base-turkish-uncased"
print(f"Model indiriliyor  : {MODEL_NAME}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
print("Tokenizer yüklendi.")

# ---------------------------------------------------------------------------
# 6. PyTorch Dataset
# ---------------------------------------------------------------------------
class HateSpeechDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

train_dataset = HateSpeechDataset(train_texts, train_labels, tokenizer)
test_dataset  = HateSpeechDataset(test_texts,  test_labels,  tokenizer)
print(f"Dataset oluşturuldu: train={len(train_dataset)}, test={len(test_dataset)}")
print()

# ---------------------------------------------------------------------------
# 7. Model yükleme
# ---------------------------------------------------------------------------
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
    id2label=id2label,
    label2id=label2id,
)
print("Model yüklendi.\n")

# ---------------------------------------------------------------------------
# 8. Hiperparametreler & TrainingArguments
# ---------------------------------------------------------------------------
# Hiperparametreler (makalede raporlanacak):
#   num_train_epochs         = 3
#   learning_rate            = 2e-5
#   per_device_train_batch_size = 16
#   weight_decay             = 0.01

training_args = TrainingArguments(
    output_dir=CKPT_DIR,
    num_train_epochs=3,
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    logging_steps=50,
    report_to="none",
)

# ---------------------------------------------------------------------------
# 9. Trainer & Eğitim
# ---------------------------------------------------------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
)

print("=" * 60)
print("EĞİTİM BAŞLIYOR  (3 epoch × ~556 adım)")
print("=" * 60)
trainer.train()
print()

# ---------------------------------------------------------------------------
# 10. Test seti tahminleri
# ---------------------------------------------------------------------------
print("Tahminleme yapılıyor...")
preds_output = trainer.predict(test_dataset)
y_pred = np.argmax(preds_output.predictions, axis=1)
y_true = np.array(test_labels)

# ---------------------------------------------------------------------------
# 11. Classification Report
# ---------------------------------------------------------------------------
print()
print("=" * 60)
print("BERTurk — Classification Report")
print("=" * 60)
print(classification_report(y_true, y_pred, target_names=["Negatif", "Pozitif"]))

# ---------------------------------------------------------------------------
# 12. Confusion Matrix
# ---------------------------------------------------------------------------
def plot_cm(cm, labels, title, save_path):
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

cm = confusion_matrix(y_true, y_pred)
plot_cm(cm, ["Negatif", "Pozitif"],
        "BERTurk — Karmaşıklık Matrisi",
        os.path.join(FIG_DIR, "cm_bert.png"))

# ---------------------------------------------------------------------------
# 13. Model & Tokenizer kaydet
# ---------------------------------------------------------------------------
trainer.save_model(MDL_DIR)
tokenizer.save_pretrained(MDL_DIR)
print(f"Model kaydedildi  → {MDL_DIR}")

print()
print("=" * 60)
print("Gelişmiş model aşaması tamamlandı.")
print("=" * 60)
