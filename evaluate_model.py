import pandas as pd
import torch
from transformers import BertTokenizer, BertForSequenceClassification
from sklearn.metrics import classification_report

# =============================
# กำหนด path
# =============================
MODEL_DIR = r"D:\codecyberbullying\results\checkpoint-8049"
DATA_FILE = r"D:\codecyberbullying\data\cyberbullying_tweets.csv"  # dataset เดิมที่เทรนใช้ได้เลย

# =============================
# โหลดโมเดลและ Tokenizer
# =============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🔹 ใช้อุปกรณ์: {device}")

tokenizer = BertTokenizer.from_pretrained(MODEL_DIR)
model = BertForSequenceClassification.from_pretrained(MODEL_DIR)
model.to(device)
model.eval()

# =============================
# โหลด dataset
# =============================
df = pd.read_csv(DATA_FILE)
df = df.dropna(subset=['tweet_text', 'cyberbullying_type'])

# เลือกบางส่วนมาทดสอบ (เช่น 1000 แถว)
df_sample = df.sample(n=min(1000, len(df)), random_state=42)

texts = df_sample['tweet_text'].tolist()
labels = df_sample['cyberbullying_type'].tolist()

label2id = {label: i for i, label in enumerate(sorted(df['cyberbullying_type'].unique()))}
id2label = {v: k for k, v in label2id.items()}

true_labels = [label2id[l] for l in labels]
pred_labels = []

# =============================
# ทำการทำนาย
# =============================
for text in texts:
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
    with torch.no_grad():
        outputs = model(**inputs)
        pred = torch.argmax(outputs.logits, dim=1).cpu().numpy()[0]
        pred_labels.append(pred)

# =============================
# แสดงผลลัพธ์ Accuracy / F1 / Precision / Recall
# =============================
report = classification_report(true_labels, pred_labels, target_names=[id2label[i] for i in range(len(id2label))])
print("\n===== 📊 Evaluation Report =====\n")
print(report)