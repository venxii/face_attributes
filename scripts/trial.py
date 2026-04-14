import pandas as pd
import numpy as np

# =========================
# CONFIG — CHANGE IF NEEDED
# =========================
CSV_PATH = "data/final_dataset.csv"   # <-- path to your dataset
RAW_VIEWS_COL = "views"               # <-- original views column
TARGET_COL = "log_views"              # <-- what you think you're training on

# =========================
# LOAD DATA
# =========================
df = pd.read_csv(CSV_PATH)

print("\n================ DATASET INFO ================")
print(f"Total rows: {len(df)}")
print("Columns:", df.columns.tolist())

# =========================
# CHECK RAW VIEWS
# =========================
print("\n================ RAW VIEWS ====================")
if RAW_VIEWS_COL in df.columns:
    print(df[RAW_VIEWS_COL].describe())
else:
    print(f"❌ Column '{RAW_VIEWS_COL}' NOT FOUND")

# =========================
# CHECK TARGET
# =========================
print("\n================ TARGET =======================")
if TARGET_COL in df.columns:
    print(df[TARGET_COL].describe())
else:
    print(f"❌ Column '{TARGET_COL}' NOT FOUND")

# =========================
# CHECK IF TARGET IS LOG
# =========================
if TARGET_COL in df.columns:
    max_val = df[TARGET_COL].max()

    print("\n================ DIAGNOSIS ====================")

    if max_val > 50:
        print("🚨 TARGET IS *NOT* LOG-SCALED")
        print("You are training on RAW or BADLY SCALED values.")
    elif max_val > 20:
        print("⚠️ TARGET MAY BE PARTIALLY LOGGED OR MISPROCESSED")
    else:
        print("✅ TARGET LOOKS PROPERLY LOG-SCALED")

# =========================
# MANUAL LOG CHECK
# =========================
if RAW_VIEWS_COL in df.columns:
    print("\n========= MANUAL log1p CHECK (FIRST 5) ========")
    print("views      :", df[RAW_VIEWS_COL].head().values)
    print("log1p(views):", np.log1p(df[RAW_VIEWS_COL].head().values))

# =========================
# FINAL MESSAGE
# =========================
print("\n================ DONE =========================")
