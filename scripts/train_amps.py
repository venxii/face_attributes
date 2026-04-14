# ===============================
# TRAIN_AMPS.PY — FINAL VERSION
# ===============================

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from transformers import BertTokenizer, BertModel

# =====================
# CONFIG
# =====================
CSV_PATH = "data/youtube_with_thumbnails.csv"
FACE_EMB_PATH = "outputs/face_crop_embeddings.csv"

BATCH_SIZE = 16
EPOCHS = 10
LR = 2e-4
MAX_LEN = 64

# ABLATION MODE: "combined" | "metadata_only" | "face_only"
ABLATION_MODE = "metadata_only"

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

# =====================
# LOAD MAIN DATA
# =====================
df = pd.read_csv(CSV_PATH)
print(f"Total rows: {len(df)}")

# =====================
# TARGET (LOG VIEWS)
# =====================
df["log_views"] = np.log1p(df["views"])
SIGMA_THRESHOLD = df["log_views"].std()

print("\nTARGET CHECK")
print(df["log_views"].describe())
print(f"Pseudo-accuracy threshold (1 sigma): {SIGMA_THRESHOLD:.4f}")

# =====================
# LOAD FACE EMBEDDINGS
# =====================
face_df = pd.read_csv(FACE_EMB_PATH)

face_feat_cols = [c for c in face_df.columns if c.startswith("feat_")]

face_df[face_feat_cols] = face_df[face_feat_cols].apply(
    pd.to_numeric, errors="coerce"
)

face_df["fname"] = face_df["thumbnail"].apply(os.path.basename)
df["fname"] = df["thumbnail_path"].apply(os.path.basename)

face_df["face_vec"] = face_df[face_feat_cols].values.tolist()
face_df = face_df[["fname", "face_vec"]]

df = df.merge(face_df, on="fname", how="left")
df["has_face"] = df["face_vec"].notna().astype(int)

print("Rows with face embeddings:", df["has_face"].sum())
print("Rows without face embeddings:", (df["has_face"] == 0).sum())

# =====================
# TEXT FIELD
# =====================
df["title"] = df["title"].fillna("")
df["tags"] = df["tags"].fillna("")
df["text"] = df["title"] + " [SEP] " + df["tags"]

# =====================
# TOKENIZER
# =====================
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

# =====================
# DATASET
# =====================
class YouTubeDataset(Dataset):
    def __init__(self, dataframe):
        self.df = dataframe.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        enc = tokenizer(
            row["text"],
            padding="max_length",
            truncation=True,
            max_length=MAX_LEN,
            return_tensors="pt",
        )

        if isinstance(row["face_vec"], list):
            face = np.array(row["face_vec"], dtype=np.float32)
        else:
            face = np.zeros(len(face_feat_cols), dtype=np.float32)

        # =====================
        # ABLATION LOGIC
        # =====================
        if ABLATION_MODE == "metadata_only":
            face = np.zeros_like(face)

        if ABLATION_MODE == "face_only":
            enc["input_ids"] = torch.zeros_like(enc["input_ids"])
            enc["attention_mask"] = torch.zeros_like(enc["attention_mask"])

        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "face": torch.tensor(face),
            "has_face": torch.tensor(row["has_face"], dtype=torch.float),
            "y": torch.tensor(row["log_views"], dtype=torch.float),
        }

# =====================
# MODEL
# =====================
class AMPS(nn.Module):
    def __init__(self):
        super().__init__()

        self.bert = BertModel.from_pretrained("bert-base-uncased")

        self.text_proj = nn.Linear(768, 256)
        self.face_proj = nn.Linear(len(face_feat_cols), 256)

        self.head = nn.Sequential(
            nn.Linear(256 + 256 + 1, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
        )

    def forward(self, batch):
        text_out = self.bert(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
        ).last_hidden_state[:, 0, :]

        text_feat = self.text_proj(text_out)
        face_feat = self.face_proj(batch["face"])

        fused = torch.cat(
            [text_feat, face_feat, batch["has_face"].unsqueeze(1)],
            dim=1,
        )

        return self.head(fused).squeeze(1)

# =====================
# SPLIT
# =====================
train_df, val_df = train_test_split(
    df, test_size=0.2, random_state=42
)

train_loader = DataLoader(
    YouTubeDataset(train_df),
    batch_size=BATCH_SIZE,
    shuffle=True,
)

val_loader = DataLoader(
    YouTubeDataset(val_df),
    batch_size=BATCH_SIZE,
)

full_loader = DataLoader(
    YouTubeDataset(df),
    batch_size=BATCH_SIZE,
)


def compute_pseudo_accuracy(model, loader, threshold, device):
    model.eval()
    total = 0
    correct = 0
    with torch.no_grad():
        for batch in loader:
            for k in batch:
                batch[k] = batch[k].to(device)
            preds = model(batch)
            abs_err = torch.abs(batch["y"] - preds)
            correct += (abs_err < threshold).sum().item()
            total += abs_err.numel()
    return correct / total if total > 0 else 0.0

# =====================
# TRAINING
# =====================
model = AMPS().to(DEVICE)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
criterion = nn.MSELoss()

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0

    for batch_idx, batch in enumerate(train_loader):
        for k in batch:
            batch[k] = batch[k].to(DEVICE)

        optimizer.zero_grad()
        preds = model(batch)
        loss = criterion(preds, batch["y"])
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

        if epoch == 0 and batch_idx == 0:
            print("\nDEBUG FIRST BATCH")
            print("y:", batch["y"].min().item(), batch["y"].max().item())
            print("pred:", preds.min().item(), preds.max().item())

    train_loss /= len(train_loader)

    model.eval()
    val_loss = 0.0
    val_total = 0
    val_correct = 0
    with torch.no_grad():
        for batch in val_loader:
            for k in batch:
                batch[k] = batch[k].to(DEVICE)

            preds = model(batch)
            loss = criterion(preds, batch["y"])
            val_loss += loss.item()
            abs_err = torch.abs(batch["y"] - preds)
            val_correct += (abs_err < SIGMA_THRESHOLD).sum().item()
            val_total += abs_err.numel()

    val_loss /= len(val_loader)
    val_pseudo_acc = val_correct / val_total if val_total > 0 else 0.0

    print(
        f"Epoch {epoch+1}/{EPOCHS} | "
        f"Train MSE: {train_loss:.4f} | "
        f"Val MSE: {val_loss:.4f} | "
        f"Val Pseudo-Acc (<1σ): {val_pseudo_acc*100:.2f}%"
    )

full_pseudo_acc = compute_pseudo_accuracy(
    model=model,
    loader=full_loader,
    threshold=SIGMA_THRESHOLD,
    device=DEVICE,
)

print("\nFINAL METRIC")
print(f"Full-data Pseudo-Acc (<1σ): {full_pseudo_acc*100:.2f}%")
