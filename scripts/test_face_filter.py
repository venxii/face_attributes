import os
import csv
from collections import Counter
from face_filter import extract_valid_face

THUMB_DIR = "data/thumbnails"
OUTPUT_ACCEPTED = "outputs/accepted_faces.csv"
OUTPUT_REJECTED = "outputs/rejected_faces.csv"

stats = Counter()
accepted_rows = []
rejected_rows = []

for fname in os.listdir(THUMB_DIR):
    if not fname.endswith(".jpg"):
        continue

    img_path = os.path.join(THUMB_DIR, fname)
    face, reason = extract_valid_face(img_path)

    stats[reason] += 1

    if reason == "ACCEPT":
        accepted_rows.append({
            "thumbnail": fname,
            "path": img_path
        })
    else:
        rejected_rows.append({
            "thumbnail": fname,
            "reason": reason
        })

# Save accepted
with open(OUTPUT_ACCEPTED, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["thumbnail", "path"])
    writer.writeheader()
    writer.writerows(accepted_rows)

# Save rejected
with open(OUTPUT_REJECTED, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["thumbnail", "reason"])
    writer.writeheader()
    writer.writerows(rejected_rows)

print("\n=== FACE FILTER SUMMARY ===")
print("Total thumbnails:", sum(stats.values()))
for k, v in stats.items():
    print(f"{k:10s}: {v}")
