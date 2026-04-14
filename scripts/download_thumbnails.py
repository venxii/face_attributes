import os
import requests
import pandas as pd
from tqdm import tqdm

CSV_PATH = "data/youtube_sampled.csv"
OUT_DIR = "data/thumbnails"

os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(CSV_PATH)

def get_thumbnail_url(video_id):
    return f"https://img.youtube.com/vi/{video_id}/maxresdefault.jpg"

paths = []

for vid in tqdm(df["video_id"]):
    url = get_thumbnail_url(vid)
    out_path = os.path.join(OUT_DIR, f"{vid}.jpg")

    if os.path.exists(out_path):
        paths.append(out_path)
        continue

    try:
        r = requests.get(url, timeout=5)
        if r.status_code == 200 and len(r.content) > 10_000:
            with open(out_path, "wb") as f:
                f.write(r.content)
            paths.append(out_path)
        else:
            paths.append(None)
    except:
        paths.append(None)

df["thumbnail_path"] = paths
df = df[df["thumbnail_path"].notnull()]

df.to_csv("data/youtube_with_thumbnails.csv", index=False)
print("Thumbnails downloaded & CSV saved")
