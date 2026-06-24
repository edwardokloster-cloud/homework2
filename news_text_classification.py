import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# =========================
# 1. 固定随机种子
# =========================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(42)


# =========================
# 2. 参数配置
# =========================
DATA_PATH = "train_set.csv"

SAVE_DIR = "output"
os.makedirs(SAVE_DIR, exist_ok=True)

MAX_LEN = 512
BATCH_SIZE = 16
EPOCHS = 10
LR = 1e-3
EMBED_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 2
DROPOUT = 0.2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================
# 3. 读取数据
# =========================
def load_data(path):
    """
    train1.csv 为制表符分隔文件：
    label\ttext
    """
    df = pd.read_csv(path, sep="\t")

    df = df.dropna()
    df["label"] = df["label"].astype(int)
    df["text"] = df["text"].astype(str)

    return df


df = load_data(DATA_PATH)

print("数据集大小：", df.shape)
print("前5行数据：")
print(df.head())

print("\n类别分布：")
print(df["label"].value_counts().sort_index())


# =========================
# 4. 数据分析与可视化
# =========================
def data_analysis(df):
    # 文本长度统计
    df["text_len"] = df["text"].apply(lambda x: len(x.split()))

    print("\n文本长度统计：")
    print(df["text_len"].describe())

    # 类别分布图
    plt.figure(figsize=(8, 5))
    df["label"].value_counts().sort_index().plot(kind="bar")
    plt.xlabel("类别标签")
    plt.ylabel("样本数量")
    plt.title("新闻文本类别分布")
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "label_distribution.png"), dpi=300)
    plt.close()

    # 文本长度分布图
    plt.figure(figsize=(8, 5))
    plt.hist(df["text_len"], bins=30)
    plt.xlabel("文本长度")
    plt.ylabel("样本数量")
    plt.title("新闻文本长度分布")
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "text_length_distribution.png"), dpi=300)
    plt.close()


data_analysis(df)


# =========================
# 5. 构建词表
# =========================
def build_vocab(texts):
    """
    由于文本已经是数字 ID 序列，
    这里直接统计最大 token id，并设置词表大小。
    """
    max_token_id = 0

    for text in texts:
        ids = [int(x) for x in text.split()]
        if len(ids) > 0:
            max_token_id = max(max_token_id, max(ids))

    vocab_size = max_token_id + 2

    return vocab_size


vocab_size = build_vocab(df["text"].tolist())
num_classes = df["label"].nunique()

print("\n词表大小：", vocab_size)
print("类别数量：", num_classes)


# =========================
# 6. 划分训练集和测试集 8:2
# =========================
train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

train_df.to_csv(os.path.join(SAVE_DIR, "TrainSet.csv"), index=False, encoding="utf-8-sig")
test_df.to_csv(os.path.join(SAVE_DIR, "TestSet.csv"), index=False, encoding="utf-8-sig")

print("\n训练集大小：", train_df.shape)
print("测试集大小：", test_df.shape)


# =========================
# 7. Dataset 定义
# =========================
class NewsDataset(Dataset):
    def __init__(self, dataframe, max_len=512):
        self.labels = dataframe["label"].tolist()
        self.texts = dataframe["text"].tolist()
        self.max_len = max_len

    def __len__(self):
        return len(self.labels)

    def encode_text(self, text):
        ids = [int(x) for x in text.split()]

        # 截断
        ids = ids[:self.max_len]

        # padding
        pad_len = self.max_len - len(ids)
        attention_mask = [1] * len(ids) + [0] * pad_len
        ids = ids + [0] * pad_len

        return torch.tensor(ids, dtype=torch.long), torch.tensor(attention_mask, dtype=torch.bool)

    def __getitem__(self, idx):
        input_ids, attention_mask = self.encode_text(self.texts[idx])
        label = torch.tensor(self.labels[idx], dtype=torch.long)

        return input_ids, attention_mask, label


train_dataset = NewsDataset(train_df, MAX_LEN)
test_dataset = NewsDataset(test_df, MAX_LEN)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)


# =========================
# 8. Transformer 新闻分类模型
# =========================
class TransformerTextClassifier(nn.Module):
    def __init__(
        self,
        vocab_size,
        num_classes,
        embed_dim=128,
        num_heads=4,
        num_layers=2,
        dropout=0.2,
        max_len=512
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embed_dim,
            padding_idx=0
        )

        self.position_embedding = nn.Embedding(max_len, embed_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            batch_first=True
        )

        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, input_ids, attention_mask):
        batch_size, seq_len = input_ids.size()

        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(batch_size, seq_len)

        x = self.embedding(input_ids) + self.position_embedding(positions)

        # Transformer 中 True 表示需要被 mask 的位置
        src_key_padding_mask = ~attention_mask

        x = self.transformer_encoder(
            x,
            src_key_padding_mask=src_key_padding_mask
        )

        # 对非 padding 位置做平均池化
        attention_mask = attention_mask.unsqueeze(-1).float()
        x = x * attention_mask
        x = x.sum(dim=1) / attention_mask.sum(dim=1).clamp(min=1e-9)

        x = self.dropout(x)
        logits = self.classifier(x)

        return logits


model = TransformerTextClassifier(
    vocab_size=vocab_size,
    num_classes=num_classes,
    embed_dim=EMBED_DIM,
    num_heads=NUM_HEADS,
    num_layers=NUM_LAYERS,
    dropout=DROPOUT,
    max_len=MAX_LEN
).to(DEVICE)


# =========================
# 9. 损失函数与优化器
# =========================
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)


# =========================
# 10. 训练函数
# =========================
def train_one_epoch(model, loader, criterion, optimizer):
    model.train()

    total_loss = 0
    all_preds = []
    all_labels = []

    for input_ids, attention_mask, labels in loader:
        input_ids = input_ids.to(DEVICE)
        attention_mask = attention_mask.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        logits = model(input_ids, attention_mask)
        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        preds = torch.argmax(logits, dim=1)

        all_preds.extend(preds.detach().cpu().numpy())
        all_labels.extend(labels.detach().cpu().numpy())

    avg_loss = total_loss / len(loader)
    acc = accuracy_score(all_labels, all_preds)

    return avg_loss, acc


# =========================
# 11. 测试函数
# =========================
def evaluate(model, loader, criterion):
    model.eval()

    total_loss = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for input_ids, attention_mask, labels in loader:
            input_ids = input_ids.to(DEVICE)
            attention_mask = attention_mask.to(DEVICE)
            labels = labels.to(DEVICE)

            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)

            total_loss += loss.item()

            preds = torch.argmax(logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader)
    acc = accuracy_score(all_labels, all_preds)

    return avg_loss, acc, all_labels, all_preds


# =========================
# 12. 模型训练
# =========================
train_losses = []
test_losses = []
train_accs = []
test_accs = []

best_acc = 0.0
best_model_path = os.path.join(SAVE_DIR, "best_transformer_text_classifier.pt")

for epoch in range(1, EPOCHS + 1):
    train_loss, train_acc = train_one_epoch(
        model,
        train_loader,
        criterion,
        optimizer
    )

    test_loss, test_acc, y_true, y_pred = evaluate(
        model,
        test_loader,
        criterion
    )

    train_losses.append(train_loss)
    test_losses.append(test_loss)
    train_accs.append(train_acc)
    test_accs.append(test_acc)

    print(
        f"Epoch [{epoch}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} "
        f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}"
    )

    if test_acc > best_acc:
        best_acc = test_acc
        torch.save(model.state_dict(), best_model_path)


print("\n最佳测试集准确率：", best_acc)
print("最佳模型已保存到：", best_model_path)


# =========================
# 13. 绘制训练曲线
# =========================
def plot_training_curves():
    epochs = range(1, EPOCHS + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, marker="o", label="Train Loss")
    plt.plot(epochs, test_losses, marker="o", label="Test Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("训练集与测试集损失变化曲线")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "loss_curve.png"), dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_accs, marker="o", label="Train Accuracy")
    plt.plot(epochs, test_accs, marker="o", label="Test Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("训练集与测试集准确率变化曲线")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "accuracy_curve.png"), dpi=300)
    plt.close()


plot_training_curves()


# =========================
# 14. 加载最佳模型并输出最终结果
# =========================
model.load_state_dict(torch.load(best_model_path, map_location=DEVICE))

test_loss, test_acc, y_true, y_pred = evaluate(
    model,
    test_loader,
    criterion
)

print("\n最终测试集结果")
print("Test Loss:", round(test_loss, 4))
print("Test Accuracy:", round(test_acc, 4))

print("\n分类报告：")
report = classification_report(y_true, y_pred, digits=4)
print(report)

with open(os.path.join(SAVE_DIR, "classification_report.txt"), "w", encoding="utf-8") as f:
    f.write(report)

# 混淆矩阵
cm = confusion_matrix(y_true, y_pred)
cm_df = pd.DataFrame(cm)
cm_df.to_csv(os.path.join(SAVE_DIR, "confusion_matrix.csv"), index=False, encoding="utf-8-sig")

print("\n混淆矩阵已保存到 output/confusion_matrix.csv")
print("训练曲线、类别分布图、文本长度分布图均已保存到 output 文件夹。")