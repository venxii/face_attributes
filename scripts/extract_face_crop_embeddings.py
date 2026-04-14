# scripts/extract_face_crop_embeddings.py

import cv2
import torch
import pandas as pd
import numpy as np
from PIL import Image
from torchvision import models, transforms
from tqdm import tqdm
import mediapipe as mp
import os

# ---------------- CONFIG ----------------
CSV_PATH = "data/accepted_faces.csv"
OUT_PATH = "outputs/face_crop_embeddings.csv"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------- FACE DETECTOR ----------------
mp_face = mp.solutions.face_detection.FaceDetection(
    model_selection=1,
    min_detection_confidence=0.6
)

# ---------------- MODEL ----------------
resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
resnet = torch.nn.Sequential(*list(resnet.children())[:-1])
resnet.to(DEVICE)
resnet.eval()

# ---------------- PREPROCESS ----------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ---------------- LOAD CSV ----------------
df = pd.read_csv(CSV_PATH)
records = []

print("\nExtracting face-cropped embeddings...")

for _, row in tqdm(df.iterrows(), total=len(df)):
    img_path = row["path"]

    try:
        img = cv2.imread(img_path)
        if img is None:
            continue

        h, w, _ = img.shape
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = mp_face.process(rgb)

        if not results.detections:
            continue

        # Take largest face
        det = max(
            results.detections,
            key=lambda d: d.location_data.relative_bounding_box.width
        )

        box = det.location_data.relative_bounding_box
        x1 = max(int(box.xmin * w), 0)
        y1 = max(int(box.ymin * h), 0)
        x2 = min(int((box.xmin + box.width) * w), w)
        y2 = min(int((box.ymin + box.height) * h), h)

        face = img[y1:y2, x1:x2]
        if face.size == 0:
            continue

        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face_pil = Image.fromarray(face)
        tensor = transform(face_pil).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            feat = resnet(tensor).cpu().numpy().reshape(-1)

        rec = {
            "thumbnail": os.path.basename(img_path),
            "path": img_path
        }

        for i, v in enumerate(feat):
            rec[f"feat_{i}"] = float(v)

        records.append(rec)

    except Exception as e:
        print(f"⚠️ Error on {img_path}: {e}")

# ---------------- SAVE ----------------
out_df = pd.DataFrame(records)
out_df.to_csv(OUT_PATH, index=False)

print(f"\n✅ Saved face-cropped embeddings to {OUT_PATH}")
print(f"Total samples: {len(out_df)}")
